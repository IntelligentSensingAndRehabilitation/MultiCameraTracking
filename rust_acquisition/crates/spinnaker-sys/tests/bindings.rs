//! Checks on the checked-in bindgen output that need neither the SDK nor a
//! camera (plan §7.1, Appendix E). They run in the default build.

use std::collections::BTreeSet;
use std::mem::{align_of, size_of};
use std::os::raw::{c_char, c_int};

use spinnaker_sys as sys;

const BINDINGS: &str = include_str!("../src/bindings_4_2_0_46.rs");
const LIB_RS: &str = include_str!("../src/lib.rs");
const MARKER: &str =
    "// ---- end of generated-file header (everything below is bindgen output) ----";

/// Names of all functions the bindings declare.
fn declared_functions() -> BTreeSet<&'static str> {
    BINDINGS
        .lines()
        .filter_map(|l| l.trim_start().strip_prefix("pub fn "))
        .filter_map(|rest| rest.split('(').next())
        .collect()
}

#[test]
fn appendix_e_list_is_complete_and_unique() {
    let unique: BTreeSet<_> = sys::APPENDIX_E_SYMBOLS.iter().copied().collect();
    assert_eq!(
        unique.len(),
        sys::APPENDIX_E_SYMBOLS.len(),
        "duplicate Appendix E entry"
    );
    // 75 symbols once the plan's `A/B/C` shorthand rows are expanded.
    assert_eq!(sys::APPENDIX_E_SYMBOLS.len(), 75);
}

#[test]
fn every_appendix_e_symbol_is_a_declared_function() {
    // `src/appendix_e.rs` already makes a missing name a compile error; this
    // checks the generated text independently and that each one is a function.
    let declared = declared_functions();
    let missing: Vec<_> = sys::APPENDIX_E_SYMBOLS
        .iter()
        .filter(|s| !declared.contains(**s))
        .collect();
    assert!(
        missing.is_empty(),
        "Appendix E symbols missing from the bindings: {missing:?}"
    );
}

#[test]
fn unlinkable_functions_are_not_declared() {
    let declared = declared_functions();
    for name in [
        "spinCameraForceIP",
        "spinSystemSendActionCommand",
        "spinInterfaceSendActionCommand",
        "spinRegisterSetEx",
    ] {
        assert!(
            !declared.contains(name),
            "{name} is not exported by libSpinnaker_C.so"
        );
    }
    assert!(
        !declared.iter().any(|n| n.starts_with("spinVideo")),
        "spinVideo* functions live in libSpinVideo_C.so, which is not linked"
    );
}

#[test]
fn only_allowlisted_functions_are_declared() {
    let declared = declared_functions();
    assert!(
        declared.len() > 250,
        "suspiciously few functions: {}",
        declared.len()
    );
    let stray: Vec<_> = declared
        .iter()
        .filter(|n| !(n.starts_with("spin") || n.starts_with("quickSpin")))
        .collect();
    assert!(
        stray.is_empty(),
        "functions outside the allowlist: {stray:?}"
    );
}

/// Signature asserts. The function is generic and never instantiated, so the
/// coercions are type-checked without emitting a reference to any SDK symbol
/// (the default build links nothing).
#[allow(dead_code, clippy::extra_unused_type_parameters)]
fn signatures_match_the_c_header<T>() {
    // The scaffold's hand-declared FFI had this one wrong: it takes `size_t`.
    let _: unsafe extern "C" fn(sys::spinNodeHandle, usize) -> sys::spinError =
        sys::spinEnumerationSetEnumValue;
    let _: unsafe extern "C" fn(sys::spinCamera, u64, *mut sys::spinImage) -> sys::spinError =
        sys::spinCameraGetNextImageEx;
    let _: unsafe extern "C" fn(
        sys::spinSystem,
        sys::bool8_t,
        sys::bool8_t,
        sys::spinCameraList,
    ) -> sys::spinError = sys::spinSystemGetCamerasEx;
    let _: unsafe extern "C" fn(
        sys::spinInterface,
        sys::bool8_t,
        sys::spinCameraList,
    ) -> sys::spinError = sys::spinInterfaceGetCamerasEx;
    // String out-parameters: buffer plus in/out `size_t` length.
    let _: unsafe extern "C" fn(sys::spinNodeHandle, *mut c_char, *mut usize) -> sys::spinError =
        sys::spinNodeGetName;
    let _: unsafe extern "C" fn(*mut c_char, *mut usize) -> sys::spinError =
        sys::spinErrorGetLastMessage;
    let _: unsafe extern "C" fn(sys::spinImageStatus, *mut c_char, *mut usize) -> sys::spinError =
        sys::spinImageGetStatusDescription;
    let _: unsafe extern "C" fn(sys::spinImage, *const c_char, *mut i64) -> sys::spinError =
        sys::spinImageChunkDataGetIntValue;
    let _: unsafe extern "C" fn(sys::spinNodeHandle, *mut sys::spinNodeType) -> sys::spinError =
        sys::spinNodeGetType;
    let _: unsafe extern "C" fn(sys::spinImage, *mut sys::spinImageStatus) -> sys::spinError =
        sys::spinImageGetStatus;
    let _: unsafe extern "C" fn(sys::spinImage, *mut sys::bool8_t) -> sys::spinError =
        sys::spinImageIsIncomplete;
    let _: unsafe extern "C" fn(sys::spinSystem, *mut sys::spinLibraryVersion) -> sys::spinError =
        sys::spinSystemGetLibraryVersion;
    let _: unsafe extern "C" fn(sys::spinNodeHandle, sys::bool8_t, i64) -> sys::spinError =
        sys::spinIntegerSetValueEx;
    let _: unsafe extern "C" fn(sys::spinNodeHandle, sys::bool8_t, f64) -> sys::spinError =
        sys::spinFloatSetValueEx;
}

#[test]
fn error_image_status_and_node_type_are_newtype_enums() {
    // Newtypes over `int`: an unknown value from a newer SDK is representable,
    // which a Rust `enum` would make undefined behaviour.
    assert_eq!(size_of::<sys::spinError>(), size_of::<c_int>());
    assert_eq!(size_of::<sys::spinImageStatus>(), size_of::<c_int>());
    assert_eq!(size_of::<sys::spinNodeType>(), size_of::<c_int>());
    let unknown = sys::spinError(-31337);
    assert_eq!(unknown.code(), -31337);

    // The codes the grab-loop classifier keys on (plan §7.2).
    assert_eq!(sys::spinError::SPINNAKER_ERR_SUCCESS.0, 0);
    assert_eq!(sys::spinError::SPINNAKER_ERR_NOT_INITIALIZED.0, -1002);
    assert_eq!(sys::spinError::SPINNAKER_ERR_INVALID_HANDLE.0, -1006);
    assert_eq!(sys::spinError::SPINNAKER_ERR_TIMEOUT.0, -1011);
    assert_eq!(sys::spinError::SPINNAKER_ERR_ABORT.0, -1012);

    assert_eq!(sys::spinImageStatus::SPINNAKER_IMAGE_STATUS_NO_ERROR.0, 0);
    assert_eq!(sys::spinNodeType::UnknownNode.0, -1);
    assert_eq!(sys::spinNodeType::IntegerNode.0, 2);
    assert_eq!(sys::spinNodeType::CommandNode.0, 5);
    assert_eq!(sys::spinNodeType::EnumerationNode.0, 8);
}

#[test]
fn basic_type_layouts() {
    assert_eq!(size_of::<sys::bool8_t>(), 1);
    assert_eq!(size_of::<sys::spinLibraryVersion>(), 16);
    assert_eq!(align_of::<sys::spinLibraryVersion>(), 4);
    // Handles are opaque pointers.
    assert_eq!(size_of::<sys::spinSystem>(), size_of::<*mut ()>());
    assert_eq!(size_of::<sys::spinCamera>(), size_of::<*mut ()>());
    assert_eq!(size_of::<sys::spinImage>(), size_of::<*mut ()>());
    assert_eq!(size_of::<sys::spinNodeHandle>(), size_of::<*mut ()>());
}

#[test]
fn bindings_header_records_command_and_versions() {
    let (header, body) = BINDINGS.split_once(MARKER).expect("header marker line");
    assert!(body
        .trim_start()
        .starts_with("/* automatically generated by rust-bindgen 0.70.1 */"));
    for needle in [
        "bindgen /opt/spinnaker/include/spinc/SpinnakerC.h",
        "--allowlist-function 'spin.*|_spin.*|quickSpin.*'",
        "--allowlist-type 'spin.*|_spin.*|quickSpin.*'",
        "--allowlist-var 'spin.*|_spin.*|quickSpin.*'",
        "--newtype-enum _spinError",
        "--newtype-enum _spinImageStatus",
        "--newtype-enum _spinNodeType",
        "size_t_is_usize",
        "libSpinnaker_C.so.4.2.0.46",
        "bindgen 0.70.1",
        "libclang-14.0.6",
        "rustfmt ",
        "rustc ",
    ] {
        assert!(header.contains(needle), "bindings header lacks `{needle}`");
    }
    assert!(
        header.lines().all(|l| l.starts_with("//")),
        "header must be plain comments"
    );
}

#[test]
fn bindings_version_constant_matches_the_file_name() {
    let (a, b, c, d) = sys::BINDINGS_SDK_VERSION;
    let file = format!("bindings_{a}_{b}_{c}_{d}.rs");
    assert!(
        LIB_RS.contains(&format!("include!(\"{file}\")")),
        "lib.rs does not include {file}"
    );
    assert_eq!(sys::LINKED, cfg!(feature = "link-spinnaker"));
}

#[test]
fn lib_rs_has_no_hand_declared_ffi() {
    // Same rule as ci/check.sh: declarations come only from bindgen.
    let offending: Vec<_> = LIB_RS
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("extern \"C\"") || t.starts_with("unsafe extern \"C\"")
        })
        .collect();
    assert!(
        offending.is_empty(),
        "hand-declared FFI in lib.rs: {offending:?}"
    );
    assert!(
        !BINDINGS.contains("usize_is_size_t"),
        "size_t must map to usize directly"
    );
}
