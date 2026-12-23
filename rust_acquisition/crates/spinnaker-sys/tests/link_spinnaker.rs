//! Link-level checks against the installed `libSpinnaker_C.so` (plan §7.1).
//! Built only with `--features link-spinnaker`.
//!
//! Everything that runs by default here is hardware-free: the tests take
//! function addresses, read the library's dynamic symbol table and file names.
//! They call no SDK function, so no Spinnaker system is opened and no packet
//! leaves the machine. The one test that calls into the SDK is `#[ignore]`d and
//! additionally refuses to run without an explicit environment opt-in.
#![cfg(feature = "link-spinnaker")]

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

use spinnaker_sys as sys;

const BINDINGS: &str = include_str!("../src/bindings_4_2_0_46.rs");

fn sdk_lib_dir() -> PathBuf {
    PathBuf::from(std::env::var("SPINNAKER_DIR").unwrap_or_else(|_| "/opt/spinnaker".to_owned()))
        .join("lib")
}

/// The linker resolved every Appendix E symbol: taking the addresses forces a
/// relocation against `libSpinnaker_C.so` for each one.
#[test]
fn appendix_e_symbols_resolve_at_link_time() {
    let addrs = sys::appendix_e_addresses();
    assert_eq!(addrs.len(), sys::APPENDIX_E_SYMBOLS.len());
    for (name, addr) in &addrs {
        assert_ne!(*addr, 0, "{name} resolved to a null address");
    }
    let distinct: BTreeSet<_> = addrs.iter().map(|(_, a)| *a).collect();
    assert_eq!(distinct.len(), addrs.len(), "two symbols share an address");
}

/// Every function the bindings declare (not only Appendix E) is exported by
/// the library under its C name, so no declaration can fail to link later.
#[test]
fn every_declared_function_is_exported_by_the_library() {
    let lib = sdk_lib_dir().join("libSpinnaker_C.so");
    let out = Command::new("nm")
        .args(["-D", "--defined-only"])
        .arg(&lib)
        .output()
        .expect("`nm` (binutils) is required for this test");
    assert!(out.status.success(), "nm failed on {}", lib.display());
    let text = String::from_utf8_lossy(&out.stdout);
    let exported: BTreeSet<&str> = text
        .lines()
        .filter_map(|l| {
            let mut parts = l.split_whitespace();
            let (_addr, kind, name) = (parts.next()?, parts.next()?, parts.next()?);
            (kind == "T").then(|| name.split('@').next().unwrap_or(name))
        })
        .collect();
    let declared: BTreeSet<&str> = BINDINGS
        .lines()
        .filter_map(|l| l.trim_start().strip_prefix("pub fn "))
        .filter_map(|rest| rest.split('(').next())
        .collect();
    assert!(
        declared.len() > 250,
        "suspiciously few declarations: {}",
        declared.len()
    );
    let missing: Vec<_> = declared.difference(&exported).collect();
    assert!(
        missing.is_empty(),
        "declared but not exported by {}: {missing:?}",
        lib.display()
    );
}

/// File-level half of the version assert: the library we link is 4.2.0.46.
#[test]
fn installed_library_is_the_bindings_version() {
    let (a, b, c, d) = sys::BINDINGS_SDK_VERSION;
    let real = std::fs::canonicalize(sdk_lib_dir().join("libSpinnaker_C.so")).expect("SDK library");
    let name = real.file_name().unwrap().to_string_lossy().into_owned();
    assert_eq!(name, format!("libSpinnaker_C.so.{a}.{b}.{c}.{d}"));
    const { assert!(sys::LINKED) };
}

/// Runtime symbol smoke: `spinSystemGetLibraryVersion` through the version
/// assert. It needs a system handle, and `spinSystemGetInstance` starts the
/// SDK's transport layers (GigE discovery on every interface), so it is
/// reserved for the hardware phase.
///
/// Run on an acquisition host, with the owner's go-ahead, as:
/// `MCT_ALLOW_SPINNAKER_SYSTEM=1 cargo test -p spinnaker-sys --features link-spinnaker -- --ignored`
#[test]
#[ignore = "opens a Spinnaker system: hardware phase only (set MCT_ALLOW_SPINNAKER_SYSTEM=1)"]
fn runtime_library_version_smoke() {
    assert_eq!(
        std::env::var("MCT_ALLOW_SPINNAKER_SYSTEM").as_deref(),
        Ok("1"),
        "refusing to open a Spinnaker system without MCT_ALLOW_SPINNAKER_SYSTEM=1"
    );
    let mut system: sys::spinSystem = std::ptr::null_mut();
    // SAFETY: `system` is a valid out-pointer; the handle is released below.
    let rc = unsafe { sys::spinSystemGetInstance(&mut system) };
    assert!(
        rc.is_success(),
        "spinSystemGetInstance failed [{}]",
        rc.code()
    );
    // SAFETY: `system` is the live handle just obtained.
    let checked = unsafe { sys::assert_library_version(system) };
    // SAFETY: `system` is live and nothing else was acquired from it.
    let rc = unsafe { sys::spinSystemReleaseInstance(system) };
    assert!(
        rc.is_success(),
        "spinSystemReleaseInstance failed [{}]",
        rc.code()
    );
    checked.expect("library version assert");
}
