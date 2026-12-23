# Shared build environment for the Rust acquisition workspace (plan §11, "Shared
# build environment"). Source it, do not execute it:
#
#     source rust_acquisition/env.sh
#
# Every work package and CI job sources this file before running cargo. It
# exports:
#
#   LIBCLANG_PATH      directory holding libclang.so from the `libclang` pip wheel.
#                      bindgen needs it, and `ffmpeg-sys-next` runs bindgen on every
#                      build, so the `ffmpeg-nvenc` feature cannot compile without it
#                      (plan §0 B3). The container has no system clang.
#   BINDGEN_EXTRA_CLANG_ARGS
#                      the GCC built-in include directory. The wheel ships libclang
#                      without clang's resource headers (stddef.h, stdarg.h, ...).
#   PKG_CONFIG_PATH    where the FFmpeg 4.4 `.pc` files live (libavcodec 58.134.100).
#                      With MCT_FFMPEG_PREFIX set (Intel VAAPI hosts, see the README),
#                      the FFmpeg in that prefix instead; RUSTFLAGS then gets its rpath.
#   RUSTC_WRAPPER      `sccache`, only if it is installed.
#   CARGO_TARGET_DIR   /tmp/cargo-target/slot$MCT_CARGO_SLOT when the workflow driver
#                      assigned a slot (1..4); otherwise an already exported
#                      CARGO_TARGET_DIR is kept, otherwise cargo's default
#                      (rust_acquisition/target) applies.
#
# The default build needs none of this: `cargo test --workspace` works without
# sourcing the file. Nothing here touches cameras, the network interface used by the
# cameras, or DataJoint.
#
# The libclang wheel is installed with `pip install --target` into a private
# directory (default ~/.cache/mct-rust-acq/libclang), never into the system
# site-packages. Set MCT_ENV_NO_BOOTSTRAP=1 to forbid the download; the file then
# only reports what is missing.

# Sourced files must not change the caller's shell options, so everything runs in
# functions with local variables and explicit return codes.

_mct_env_say() { printf 'env.sh: %s\n' "$*" >&2; }

_mct_env_root() {
    # Directory of this file (bash).
    local src="${BASH_SOURCE[0]}"
    (cd "$(dirname "$src")" && pwd)
}

# Pinned so that every slot and CI job generates identical bindings.
MCT_LIBCLANG_WHEEL_VERSION="${MCT_LIBCLANG_WHEEL_VERSION:-14.0.6}"

_mct_env_find_libclang() {
    # Prints the directory containing libclang.so, or nothing.
    local dir="$1" hit
    hit="$(find "$dir" -maxdepth 4 -name 'libclang.so*' -print -quit 2>/dev/null)"
    [ -n "$hit" ] && dirname "$hit"
}

_mct_env_libclang() {
    local tool_dir="${MCT_TOOLCHAIN_DIR:-$HOME/.cache/mct-rust-acq}/libclang-${MCT_LIBCLANG_WHEEL_VERSION}"
    local found=""

    # 1. An explicit, valid LIBCLANG_PATH from the caller wins.
    if [ -n "${LIBCLANG_PATH:-}" ] && [ -n "$(_mct_env_find_libclang "$LIBCLANG_PATH")" ]; then
        return 0
    fi
    # 2. The private wheel directory.
    found="$(_mct_env_find_libclang "$tool_dir")"
    # 3. Bootstrap the wheel into the private directory.
    if [ -z "$found" ] && [ "${MCT_ENV_NO_BOOTSTRAP:-0}" != "1" ]; then
        if command -v python3 >/dev/null 2>&1; then
            _mct_env_say "installing libclang==${MCT_LIBCLANG_WHEEL_VERSION} into ${tool_dir}"
            mkdir -p "$tool_dir" &&
                python3 -m pip install --quiet --disable-pip-version-check --no-deps \
                    --target "$tool_dir" "libclang==${MCT_LIBCLANG_WHEEL_VERSION}" >&2
            found="$(_mct_env_find_libclang "$tool_dir")"
        else
            _mct_env_say "python3 not found; cannot bootstrap the libclang wheel"
        fi
    fi
    if [ -z "$found" ]; then
        _mct_env_say "libclang not available: builds with --features ffmpeg-nvenc or regen-bindings will fail"
        return 1
    fi
    export LIBCLANG_PATH="$found"
}

_mct_env_clang_args() {
    # The wheel has no resource directory, so point clang at GCC's built-in headers.
    local inc
    if command -v gcc >/dev/null 2>&1; then
        inc="$(gcc -print-file-name=include 2>/dev/null)"
        if [ -n "$inc" ] && [ -f "$inc/stddef.h" ]; then
            case " ${BINDGEN_EXTRA_CLANG_ARGS:-} " in
                *" -I$inc "*) ;;
                *) export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:+$BINDGEN_EXTRA_CLANG_ARGS }-I$inc" ;;
            esac
            return 0
        fi
    fi
    _mct_env_say "gcc built-in include directory not found; bindgen may miss stddef.h"
    return 1
}

_mct_env_pkg_config() {
    # FFmpeg 4.4 development files (Ubuntu 22.04 multiarch layout first).
    local d
    if [ -n "${MCT_FFMPEG_PREFIX:-}" ]; then
        d="$MCT_FFMPEG_PREFIX/lib"
        if [ ! -f "$d/pkgconfig/libavcodec.pc" ]; then
            _mct_env_say "MCT_FFMPEG_PREFIX: no $d/pkgconfig/libavcodec.pc"
            return 1
        fi
        export PKG_CONFIG_PATH="$d/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
        case "${RUSTFLAGS:-}" in
            *"-rpath,$d"*) ;;
            *) export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C link-arg=-Wl,-rpath,$d" ;;
        esac
        return 0
    fi
    for d in /usr/lib/x86_64-linux-gnu/pkgconfig /usr/lib/pkgconfig /usr/local/lib/pkgconfig; do
        if [ -f "$d/libavcodec.pc" ]; then
            case ":${PKG_CONFIG_PATH:-}:" in
                *":$d:"*) ;;
                *) export PKG_CONFIG_PATH="$d${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" ;;
            esac
            return 0
        fi
    done
    _mct_env_say "libavcodec.pc not found; --features ffmpeg-nvenc needs the FFmpeg 4.4 dev packages"
    return 1
}

_mct_env_sccache() {
    if command -v sccache >/dev/null 2>&1; then
        export RUSTC_WRAPPER="$(command -v sccache)"
    fi
    return 0
}

_mct_env_target_dir() {
    if [ -n "${MCT_CARGO_SLOT:-}" ]; then
        case "$MCT_CARGO_SLOT" in
            1 | 2 | 3 | 4) export CARGO_TARGET_DIR="/tmp/cargo-target/slot${MCT_CARGO_SLOT}" ;;
            *)
                _mct_env_say "MCT_CARGO_SLOT must be 1..4 (got '${MCT_CARGO_SLOT}'); CARGO_TARGET_DIR left unchanged"
                return 1
                ;;
        esac
    fi
    return 0
}

_mct_env_main() {
    local rc=0
    export MCT_RUST_ACQ_ROOT="$(_mct_env_root)"
    _mct_env_libclang || rc=1
    _mct_env_clang_args || rc=1
    _mct_env_pkg_config || rc=1
    _mct_env_sccache
    _mct_env_target_dir || rc=1
    return $rc
}

_mct_env_main
_mct_env_status=$?
unset -f _mct_env_say _mct_env_root _mct_env_find_libclang _mct_env_libclang \
    _mct_env_clang_args _mct_env_pkg_config _mct_env_sccache _mct_env_target_dir _mct_env_main
# `return` works because the file is sourced; the status tells callers whether the
# optional-feature toolchain is complete.
return $_mct_env_status 2>/dev/null || true
