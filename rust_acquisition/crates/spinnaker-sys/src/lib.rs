//! `spinnaker-sys`: raw FFI for `libSpinnaker_C` 4.2.0.46 (plan §7.1).
//!
//! The declarations are **bindgen output, generated locally by `regen.sh`**
//! (`src/bindings_4_2_0_46.rs`), generated from
//! `/opt/spinnaker/include/spinc/SpinnakerC.h` with the allowlist
//! `spin.*|_spin.*|quickSpin.*`, `size_t` mapped to `usize`, and newtype enums
//! for [`spinError`], [`spinImageStatus`] and [`spinNodeType`]. The exact
//! command and tool versions are in the header of that file; `regen.sh`
//! reproduces it. Nothing in this crate is hand-declared FFI.
//!
//! # Features
//!
//! * *(default)*: compiles the declarations only. Links nothing and needs
//!   neither the SDK nor libclang, so the workspace builds and tests anywhere.
//!   Calling an FFI function in such a build is a link error, by design.
//! * `link-spinnaker`: links `libSpinnaker_C.so` with rpath
//!   `/opt/spinnaker/lib` (`$SPINNAKER_DIR` overrides the root) after checking
//!   that the installed library is version 4.2.0.46.
//! * `regen-bindings`: the build regenerates the bindings with bindgen and
//!   fails if they differ from the checked-in file (needs libclang and rustfmt:
//!   `source rust_acquisition/env.sh`).
//!
//! # What this crate adds to the raw declarations
//!
//! * [`BINDINGS_SDK_VERSION`], [`check_library_version`] and, when linked,
//!   `assert_library_version`: the version assert the safe wrapper runs right
//!   after `spinSystemGetInstance`.
//! * [`APPENDIX_E_SYMBOLS`]: the plan's Appendix E checklist, verified at
//!   compile time against the bindings.
//! * [`spinError::is_success`] and [`spinError::code`].
//!
//! # Functions deliberately absent
//!
//! `spinVideo*` (they live in `libSpinVideo_C.so`, which is not linked),
//! `spinCameraForceIP` (declared in the header, exported by no library) and
//! `spinSystemSendActionCommand`, `spinInterfaceSendActionCommand`,
//! `spinRegisterSetEx` (exported by 4.2.0.46 only under C++ mangled names) are
//! blocklisted, so every function this crate declares is one the linked library
//! exports. None is on the Appendix E list: force-IP and action commands go
//! through GenICam command nodes.
//!
//! # Rules for callers (Appendix E)
//!
//! The error code always comes from the function's return value, never from
//! `spinErrorGetLast`. The last-error state is process-global, so message
//! fetches are serialised by the safe wrapper. [`bool8_t`] converts to `bool`
//! only through `!= 0`. String out-parameters use the two-call size protocol.

// No hand-written FFI block may appear in this file (ci/check.sh enforces it);
// all declarations come from the included bindgen output.
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    missing_docs,
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    rustdoc::all
)]
mod bindings {
    include!("bindings_4_2_0_46.rs");
}
mod appendix_e;

use std::fmt;

#[cfg(feature = "link-spinnaker")]
pub use appendix_e::appendix_e_addresses;
pub use appendix_e::APPENDIX_E_SYMBOLS;
pub use bindings::*;

/// The SDK version the checked-in bindings are generated from, as
/// `(major, minor, type, build)`. The safe wrapper asserts
/// `spinSystemGetLibraryVersion` against it at startup.
pub const BINDINGS_SDK_VERSION: (u32, u32, u32, u32) = (4, 2, 0, 46);

/// `true` when the crate was built with `link-spinnaker`.
pub const LINKED: bool = cfg!(feature = "link-spinnaker");

impl spinError {
    /// `true` for `SPINNAKER_ERR_SUCCESS` (0).
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }

    /// The numeric code, for example `-1011` for a grab timeout. This is the
    /// `{code}` of the `Spinnaker: {message} [{code}]` error text.
    #[must_use]
    pub const fn code(self) -> i32 {
        self.0
    }
}

/// The loaded `libSpinnaker_C` reports a version other than
/// [`BINDINGS_SDK_VERSION`].
///
/// The bindings describe struct layouts and enum values of one SDK release, so
/// running against another release is refused instead of risking silent
/// memory or value mismatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LibraryVersionMismatch {
    /// The version the bindings were generated from.
    pub expected: (u32, u32, u32, u32),
    /// The version the library reported.
    pub found: (u32, u32, u32, u32),
}

impl fmt::Display for LibraryVersionMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (e, g) = (self.expected, self.found);
        write!(
            f,
            "libSpinnaker_C version mismatch: bindings were generated from {}.{}.{}.{}, \
             the loaded library reports {}.{}.{}.{}",
            e.0, e.1, e.2, e.3, g.0, g.1, g.2, g.3
        )
    }
}

impl std::error::Error for LibraryVersionMismatch {}

/// Compares a version reported by `spinSystemGetLibraryVersion` with
/// [`BINDINGS_SDK_VERSION`]. All four components must match.
///
/// # Errors
///
/// [`LibraryVersionMismatch`] when any component differs.
pub fn check_library_version(reported: &spinLibraryVersion) -> Result<(), LibraryVersionMismatch> {
    let found = (
        reported.major,
        reported.minor,
        reported.type_,
        reported.build,
    );
    if found == BINDINGS_SDK_VERSION {
        Ok(())
    } else {
        Err(LibraryVersionMismatch {
            expected: BINDINGS_SDK_VERSION,
            found,
        })
    }
}

/// Why [`assert_library_version`] failed.
#[cfg(feature = "link-spinnaker")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryVersionError {
    /// `spinSystemGetLibraryVersion` itself returned an error code.
    Call(spinError),
    /// The call succeeded and the version is not the one the bindings need.
    Mismatch(LibraryVersionMismatch),
}

#[cfg(feature = "link-spinnaker")]
impl fmt::Display for LibraryVersionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Call(e) => write!(f, "spinSystemGetLibraryVersion failed [{}]", e.code()),
            Self::Mismatch(m) => m.fmt(f),
        }
    }
}

#[cfg(feature = "link-spinnaker")]
impl std::error::Error for LibraryVersionError {}

/// The startup version assert: asks the loaded library for its version and
/// compares it with [`BINDINGS_SDK_VERSION`].
///
/// The safe wrapper calls this once, immediately after `spinSystemGetInstance`
/// and before any other use of the system handle.
///
/// # Errors
///
/// [`LibraryVersionError::Call`] with the returned code if the SDK call fails,
/// [`LibraryVersionError::Mismatch`] if the version differs.
///
/// # Safety
///
/// `system` must be a live handle obtained from `spinSystemGetInstance` that
/// has not been released.
#[cfg(feature = "link-spinnaker")]
pub unsafe fn assert_library_version(system: spinSystem) -> Result<(), LibraryVersionError> {
    let mut version = spinLibraryVersion {
        major: 0,
        minor: 0,
        type_: 0,
        build: 0,
    };
    // SAFETY: the caller guarantees `system` is a live system handle; `version`
    // is a valid, writable `spinLibraryVersion` for the duration of the call.
    let rc = unsafe { spinSystemGetLibraryVersion(system, &mut version) };
    if !rc.is_success() {
        return Err(LibraryVersionError::Call(rc));
    }
    check_library_version(&version).map_err(LibraryVersionError::Mismatch)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn version(major: u32, minor: u32, type_: u32, build: u32) -> spinLibraryVersion {
        spinLibraryVersion {
            major,
            minor,
            type_,
            build,
        }
    }

    #[test]
    fn matching_version_is_accepted() {
        assert_eq!(check_library_version(&version(4, 2, 0, 46)), Ok(()));
    }

    #[test]
    fn every_component_is_compared() {
        for v in [
            (5, 2, 0, 46),
            (4, 3, 0, 46),
            (4, 2, 1, 46),
            (4, 2, 0, 47),
            (4, 2, 0, 45),
        ] {
            let err = check_library_version(&version(v.0, v.1, v.2, v.3)).unwrap_err();
            assert_eq!(err.expected, (4, 2, 0, 46));
            assert_eq!(err.found, v);
        }
    }

    #[test]
    fn mismatch_message_names_both_versions() {
        let err = check_library_version(&version(4, 1, 0, 172)).unwrap_err();
        assert_eq!(
            err.to_string(),
            "libSpinnaker_C version mismatch: bindings were generated from 4.2.0.46, \
             the loaded library reports 4.1.0.172"
        );
    }

    #[test]
    fn error_code_helpers() {
        assert!(spinError::SPINNAKER_ERR_SUCCESS.is_success());
        assert!(!spinError::SPINNAKER_ERR_TIMEOUT.is_success());
        assert_eq!(spinError::SPINNAKER_ERR_TIMEOUT.code(), -1011);
        assert_eq!(spinError(-1014).code(), -1014);
    }
}
