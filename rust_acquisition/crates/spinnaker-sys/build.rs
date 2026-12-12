//! Build script of `spinnaker-sys` (plan §7.1).
//!
//! * Default build: nothing to do. The crate compiles the checked-in bindings
//!   and has no native dependency, so it builds on machines without the SDK.
//! * `link-spinnaker`: link `libSpinnaker_C` from `/opt/spinnaker` (or
//!   `$SPINNAKER_DIR`) with an rpath, so binaries run on an acquisition host
//!   without `LD_LIBRARY_PATH`. The build first checks that the installed
//!   library is the version the bindings were generated from; this is a file
//!   name check and loads nothing.
//! * `regen-bindings`: run bindgen (the library, same flags as `regen.sh`) on
//!   `SpinnakerC.h` and fail the build if the result differs from the checked-in
//!   `src/bindings_4_2_0_46.rs`. Needs libclang and rustfmt
//!   (`source rust_acquisition/env.sh`).
//!
//! Nothing here loads the SDK, opens a Spinnaker system or touches a camera.

use std::env;
use std::path::{Path, PathBuf};

/// Version of the SDK the checked-in bindings were generated from. Must agree
/// with `BINDINGS_SDK_VERSION` in `src/lib.rs` and with the bindings file name.
const SDK_VERSION: &str = "4.2.0.46";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SPINNAKER_DIR");
    let root =
        PathBuf::from(env::var("SPINNAKER_DIR").unwrap_or_else(|_| "/opt/spinnaker".to_owned()));

    if env::var_os("CARGO_FEATURE_LINK_SPINNAKER").is_some() {
        link(&root);
    }
    #[cfg(feature = "regen-bindings")]
    regen::check(&root);
}

/// Emits the link directives for `libSpinnaker_C` after a version check.
fn link(root: &Path) {
    let lib_dir = root.join("lib");
    check_installed_version(&lib_dir);
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=Spinnaker_C");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}

/// Build-time half of the version assert: the fully versioned shared object
/// (`libSpinnaker_C.so.4.2.0.46`) must exist next to the library we link.
///
/// The run-time half (`assert_library_version`) needs a system handle and is
/// called by the safe wrapper. Set `SPINNAKER_SYS_ALLOW_VERSION_MISMATCH=1` to
/// turn this failure into a warning (the run-time assert still applies).
fn check_installed_version(lib_dir: &Path) {
    println!("cargo:rerun-if-env-changed=SPINNAKER_SYS_ALLOW_VERSION_MISMATCH");
    println!("cargo:rerun-if-changed={}", lib_dir.display());
    let wanted = lib_dir.join(format!("libSpinnaker_C.so.{SDK_VERSION}"));
    if wanted.is_file() {
        return;
    }
    let mut found: Vec<String> = std::fs::read_dir(lib_dir)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("libSpinnaker_C.so"))
                .collect()
        })
        .unwrap_or_default();
    found.sort();
    let msg = format!(
        "spinnaker-sys: `link-spinnaker` needs {} (the bindings are generated from SDK {SDK_VERSION}); \
         found in {}: {:?}. Set SPINNAKER_DIR to the SDK root, or \
         SPINNAKER_SYS_ALLOW_VERSION_MISMATCH=1 to link anyway.",
        wanted.display(),
        lib_dir.display(),
        found
    );
    if env::var("SPINNAKER_SYS_ALLOW_VERSION_MISMATCH").as_deref() == Ok("1") {
        println!("cargo:warning={msg}");
    } else {
        panic!("{msg}");
    }
}

#[cfg(feature = "regen-bindings")]
mod regen {
    //! Regenerate with the bindgen library and diff against the checked-in file.

    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::{env, fs};

    // Keep in step with regen.sh (the two are compared through the checked-in
    // file: a drift fails this build).
    const ALLOW: &str = "spin.*|_spin.*|quickSpin.*";
    const BLOCK: &str =
        "spinVideo.*|spinCameraForceIP|spinSystemSendActionCommand|spinInterfaceSendActionCommand|spinRegisterSetEx";
    const NEWTYPE_ENUMS: [&str; 3] = ["_spinError", "_spinImageStatus", "_spinNodeType"];
    const CHECKED_IN: &str = "src/bindings_4_2_0_46.rs";
    const MARKER: &str =
        "// ---- end of generated-file header (everything below is bindgen output) ----";

    pub fn check(root: &Path) {
        let header = root.join("include/spinc/SpinnakerC.h");
        let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let checked_in_path = manifest.join(CHECKED_IN);
        println!("cargo:rerun-if-changed={}", checked_in_path.display());
        println!(
            "cargo:rerun-if-changed={}",
            root.join("include/spinc").display()
        );
        println!("cargo:rerun-if-env-changed=LIBCLANG_PATH");
        println!("cargo:rerun-if-env-changed=BINDGEN_EXTRA_CLANG_ARGS");

        assert!(
            header.is_file(),
            "spinnaker-sys: regen-bindings needs {} (set SPINNAKER_DIR)",
            header.display()
        );
        // bindgen silently emits unformatted code when rustfmt is missing, which
        // would show up as a meaningless whole-file diff.
        let rustfmt = env::var("RUSTFMT").unwrap_or_else(|_| "rustfmt".to_owned());
        let rustfmt_ok = Command::new(&rustfmt)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        assert!(
            rustfmt_ok,
            "spinnaker-sys: regen-bindings needs a working `{rustfmt}` (rustup component add rustfmt)"
        );

        let mut builder = bindgen::Builder::default()
            .header(header.to_str().expect("SDK path is UTF-8"))
            .allowlist_function(ALLOW)
            .allowlist_type(ALLOW)
            .allowlist_var(ALLOW)
            .blocklist_function(BLOCK)
            .size_t_is_usize(true);
        for name in NEWTYPE_ENUMS {
            builder = builder.newtype_enum(name);
        }
        let fresh = builder
            .generate()
            .unwrap_or_else(|e| {
                panic!("spinnaker-sys: bindgen failed ({e}); did you `source rust_acquisition/env.sh`?")
            })
            .to_string();

        let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("bindings_regen.rs");
        fs::write(&out, &fresh).expect("write regenerated bindings");

        let checked_in = fs::read_to_string(&checked_in_path).unwrap_or_else(|e| {
            panic!(
                "spinnaker-sys: cannot read {}: {e}",
                checked_in_path.display()
            )
        });
        let body = checked_in
            .split_once(MARKER)
            .map(|(_, body)| body.strip_prefix('\n').unwrap_or(body))
            .unwrap_or_else(|| {
                panic!(
                    "spinnaker-sys: {} has no header marker line",
                    checked_in_path.display()
                )
            });

        if body != fresh {
            let line = body
                .lines()
                .zip(fresh.lines())
                .position(|(a, b)| a != b)
                .map_or_else(
                    || body.lines().count().min(fresh.lines().count()) + 1,
                    |i| i + 1,
                );
            panic!(
                "spinnaker-sys: the checked-in bindings differ from a fresh bindgen run \
                 (first difference at body line {line}; {} vs {} lines).\n\
                 Fresh output: {}\n\
                 Compare the tool versions with the header of {}, then either fix the \
                 environment or run crates/spinnaker-sys/regen.sh and review the diff.",
                body.lines().count(),
                fresh.lines().count(),
                out.display(),
                checked_in_path.display()
            );
        }
        println!(
            "cargo:warning=spinnaker-sys: regen-bindings: checked-in bindings match a fresh bindgen run ({} lines)",
            fresh.lines().count()
        );
    }
}
