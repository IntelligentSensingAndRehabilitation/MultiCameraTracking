#!/usr/bin/env bash
# Workspace check for the Rust acquisition backend: the WP00 acceptance bundle,
# and what the integrator (WP99) runs after every merge (plan §11).
#
#   ci/check.sh            everything below
#   ci/check.sh --quick    skip the feature builds (steps 6 and 7)
#
# Steps:
#   1. crate graph equals plan §4.1 (ci/check_workspace_graph.py)
#   2. the scaffold files the plan deletes are gone
#   3. every declared stub module and route file exists
#   4. cargo test --workspace with default features (no SDK, no GPU, no FFmpeg)
#   5. pre-commit check self-test
#   6. source env.sh && cargo build -p encoder --features ffmpeg-nvenc, and the
#      mct-acq binary on a scripted rig
#   7. the sync shim compiles with --cfg loom
#
# Hardware-free: nothing here opens a Spinnaker system, touches a camera or the
# camera network interface, or connects to DataJoint. Step 6 links the system
# FFmpeg but opens no encoder, so it does not need NVENC (EXT-4).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

quick=0
case "${1:-}" in
    "") ;;
    --quick) quick=1 ;;
    *) echo "usage: ci/check.sh [--quick]" >&2; exit 2 ;;
esac

step() { printf '\n=== %s\n' "$*"; }
fail() { printf 'check: FAIL: %s\n' "$*" >&2; exit 1; }

step "1/7 crate graph (plan §4.1)"
python3 ci/check_workspace_graph.py

step "2/7 scaffold files removed"
for gone in \
    crates/acquisition-core/src/ring.rs \
    crates/acquisition-core/src/metadata.rs \
    crates/acquisition-core/src/camera.rs \
    crates/acquisition-core/src/mock.rs \
    crates/acquisition-core/src/frame.rs \
    crates/api-server/src/routes.rs; do
    [ ! -e "$gone" ] || fail "$gone still exists"
done
if grep -nE '^[[:space:]]*(unsafe )?extern "C"' crates/spinnaker-sys/src/lib.rs >/dev/null; then
    # WP50 replaces lib.rs with an include of the bindgen output; a hand-written
    # extern block in lib.rs itself is the old scaffold FFI.
    fail "hand-declared extern \"C\" block in crates/spinnaker-sys/src/lib.rs"
fi
if grep -nE '^(rtrb|serde_yaml)\b' Cargo.toml crates/*/Cargo.toml >/dev/null; then
    fail "rtrb or serde_yaml is declared as a dependency"
fi
echo "ok"

step "3/7 declared stubs exist"
missing=0
need() { [ -f "$1" ] || { echo "missing: $1" >&2; missing=$((missing + 1)); }; }
core=crates/acquisition-core
for m in types engine_handle clock sync_shim sched \
    config naming config_meta timespread sidecar errors console serial_chunk diag \
    scripted configure status grab skip buffers eventlog aligner \
    engine teardown maintenance validate camera_status \
    lane lane_ring overflow watchdog quarantine affinity synth; do
    need "$core/src/$m.rs"
done
for t in replay_grab replay_aligner replay_engine; do need "$core/tests/$t.rs"; done
for m in sink capacity debayer csc mono mkv_nvenc x265_cpu gpu session_pool \
    segment mock mux_stage sri; do
    need "crates/encoder/src/$m.rs"
done
need crates/encoder/src/cuda/mod.rs
need crates/encoder/src/ffi/mod.rs
for m in lib traits node error; do need "crates/spin-api/src/$m.rs"; done
for r in mod session images disk db trial config cameras health preview_ws dj_proxy; do
    need "crates/api-server/src/routes/$r.rs"
done
for m in app ctl state main; do need "crates/api-server/src/$m.rs"; done
for r in session images disk db trial config cameras health preview_ws dj_proxy; do
    grep -q 'pub fn router() -> Router<AppState>' "crates/api-server/src/routes/$r.rs" ||
        { echo "routes/$r.rs lacks the stub router signature" >&2; missing=$((missing + 1)); }
done
[ "$missing" -eq 0 ] || fail "$missing declared file(s) missing"
echo "ok"

step "4/7 cargo test --workspace (default features)"
cargo test --workspace --locked

step "5/7 pre-commit check self-test"
ci/pre_commit_check_selftest.sh

if [ "$quick" -eq 1 ]; then
    printf '\ncheck: ok (quick: feature builds skipped)\n'
    exit 0
fi

step "6/7 encoder with --features ffmpeg-nvenc (system FFmpeg 4.4, libclang from env.sh)"
(
    # shellcheck source=../env.sh
    source "$ROOT/env.sh" || fail "env.sh could not provide libclang / FFmpeg"
    cargo build --locked -p encoder --features ffmpeg-nvenc
    cargo test --locked -p encoder --features ffmpeg-nvenc ffmpeg_link
    # The mct-acq binary with its own start-up: boot, configure, H.264 preview, trial.
    cargo test --locked -p api-server --features ffmpeg-nvenc,test-control --test server_boot
)

step "7/7 sync shim under --cfg loom"
# A separate target directory: --cfg loom changes every crate's fingerprint, and
# sharing the main directory would force a full rebuild in both directions.
# `cargo clean` removes it with the rest.
loom_target="$(cargo metadata --format-version 1 --no-deps --locked |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/loom"
RUSTFLAGS="--cfg loom" CARGO_TARGET_DIR="$loom_target" \
    cargo check --locked -p acquisition-core --lib

printf '\ncheck: ok\n'
