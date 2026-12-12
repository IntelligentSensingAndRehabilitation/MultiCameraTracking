# spinnaker-sys

Raw FFI declarations for `libSpinnaker_C` 4.2.0.46 (plan §7.1, Appendix E).
The declarations are bindgen output; nothing is hand-declared. They derive from
the SDK's proprietary headers, so they are **not in the repository**: generate
them once with `regen.sh` before building, and do not commit them.

| File | Content |
|---|---|
| `src/bindings_4_2_0_46.rs` | bindgen output. Its header records the exact command and tool versions. Do not edit. |
| `src/lib.rs` | Includes the bindings; version assert (`BINDINGS_SDK_VERSION`, `check_library_version`, `assert_library_version`); `spinError::{is_success, code}`. |
| `src/appendix_e.rs` | The Appendix E symbol checklist. A symbol missing from the bindings is a compile error. |
| `build.rs` | Linking (`link-spinnaker`) and the regenerate-and-diff check (`regen-bindings`). |
| `regen.sh` | Regenerates the bindings with `bindgen-cli`, or verifies them with `--check`. |

## Features

| Feature | Effect | Needs |
|---|---|---|
| *(default)* | Declarations only; links nothing. | nothing |
| `link-spinnaker` | Links `libSpinnaker_C.so`, rpath `$SPINNAKER_DIR/lib` (default `/opt/spinnaker`). The build fails unless `libSpinnaker_C.so.4.2.0.46` is installed there. | Spinnaker SDK 4.2.0.46 |
| `regen-bindings` | The build reruns bindgen and fails if the output differs from the generated file. | `source ../../env.sh`, rustfmt, SDK headers |

## Regenerating

```bash
source rust_acquisition/env.sh                       # LIBCLANG_PATH, BINDGEN_EXTRA_CLANG_ARGS
cargo install bindgen-cli --version 0.70.1 --locked  # same version as the workspace's bindgen crate
rustup component add rustfmt                         # bindgen formats with rustfmt
rust_acquisition/crates/spinnaker-sys/regen.sh           # write the bindings
rust_acquisition/crates/spinnaker-sys/regen.sh --check   # or only compare
```

The output depends on the SDK headers, bindgen, libclang and rustfmt. If a
check fails after a toolchain update, compare your versions with the header of
the bindings file before assuming the SDK changed. A new SDK release gets a
new `bindings_<version>.rs`, a new `BINDINGS_SDK_VERSION` and a new
`SDK_VERSION` in `build.rs`.

Five functions that the headers declare are blocklisted because
`libSpinnaker_C.so` 4.2.0.46 does not export them under a C name:
`spinVideo*` (in `libSpinVideo_C.so`), `spinCameraForceIP` (exported nowhere),
and `spinSystemSendActionCommand`, `spinInterfaceSendActionCommand`,
`spinRegisterSetEx` (exported with C++ mangled names). None is on the
Appendix E list.

## Tests

```bash
cargo test -p spinnaker-sys                             # no SDK needed
cargo test -p spinnaker-sys --features link-spinnaker   # link and symbol checks, no camera
cargo build -p spinnaker-sys --features regen-bindings  # regenerate and diff
```

The `link-spinnaker` tests take function addresses and read the library's
symbol table. They call no SDK function. The runtime smoke
(`runtime_library_version_smoke`) calls `spinSystemGetInstance`, which starts
GigE discovery, so it is `#[ignore]`d and also requires
`MCT_ALLOW_SPINNAKER_SYSTEM=1`. Run it only on an acquisition host in the
hardware phase.
