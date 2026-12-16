//! [`SpinError`]: every error the Spinnaker layer can raise, with Python's text.
//!
//! Frozen by WP00. The Python recorder and the backend classify camera errors
//! by **substring of `str(err).lower()`** (plan Appendix C.3) and report
//! `type(err).__name__` in `trial_failed` envelopes (plan §7.10). The Rust
//! engine does the same on [`SpinError`]'s `Display` output and on
//! [`SpinError::python_type_name`], so both are part of the contract.
//!
//! Display rules (plan §7.2):
//!
//! * [`SpinError::Spinnaker`] prints `Spinnaker: {message} [{code}]`, which is
//!   PySpin's `str(SpinnakerException)`. `code` is the value **returned by the
//!   failing C function**, never `spinErrorGetLast()`: the SDK's last-error
//!   state is process-global, so another thread's call may have replaced it.
//! * [`SpinError::Camera`] and [`SpinError::Attribute`] print their text
//!   verbatim: they are raised by the `simple_pyspin` layer (`SimpleCam`), with
//!   the texts listed on the constructors below.
//! * [`SpinError::PolicyDenied`] is Rust-only (plan §9.3) and never appears in
//!   an output that is compared with Python.

use std::fmt;

use crate::node::NodeMapKind;

/// Result alias used across the Spinnaker abstraction.
pub type SpinResult<T> = Result<T, SpinError>;

/// A `spinError` value as returned by a `libSpinnaker_C` function
/// (`SpinnakerDefsC.h`, SDK 4.2.0.46).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpinErrorCode(pub i32);

impl SpinErrorCode {
    pub const SUCCESS: Self = Self(0);
    pub const ERROR: Self = Self(-1001);
    /// The camera handle is no longer initialized: the "disconnected" class.
    pub const NOT_INITIALIZED: Self = Self(-1002);
    pub const NOT_IMPLEMENTED: Self = Self(-1003);
    pub const RESOURCE_IN_USE: Self = Self(-1004);
    pub const ACCESS_DENIED: Self = Self(-1005);
    pub const INVALID_HANDLE: Self = Self(-1006);
    pub const INVALID_ID: Self = Self(-1007);
    pub const NO_DATA: Self = Self(-1008);
    pub const INVALID_PARAMETER: Self = Self(-1009);
    pub const IO: Self = Self(-1010);
    /// `GetNextImageEx` timed out (DV3: not counted, the grab loop retries).
    pub const TIMEOUT: Self = Self(-1011);
    /// The stream was aborted: the "stream aborted" class.
    pub const ABORT: Self = Self(-1012);
    pub const INVALID_BUFFER: Self = Self(-1013);
    pub const NOT_AVAILABLE: Self = Self(-1014);
    pub const INVALID_ADDRESS: Self = Self(-1015);
    pub const BUFFER_TOO_SMALL: Self = Self(-1016);
    pub const INVALID_INDEX: Self = Self(-1017);
    pub const PARSING_CHUNK_DATA: Self = Self(-1018);
    pub const INVALID_VALUE: Self = Self(-1019);
    pub const RESOURCE_EXHAUSTED: Self = Self(-1020);
    pub const OUT_OF_MEMORY: Self = Self(-1021);
    pub const BUSY: Self = Self(-1022);
    pub const GENICAM_INVALID_ARGUMENT: Self = Self(-2001);
    pub const GENICAM_OUT_OF_RANGE: Self = Self(-2002);
    pub const GENICAM_PROPERTY: Self = Self(-2003);
    pub const GENICAM_RUN_TIME: Self = Self(-2004);
    pub const GENICAM_LOGICAL: Self = Self(-2005);
    pub const GENICAM_ACCESS: Self = Self(-2006);
    pub const GENICAM_TIMEOUT: Self = Self(-2007);
    pub const GENICAM_DYNAMIC_CAST: Self = Self(-2008);
    pub const GENICAM_GENERIC: Self = Self(-2009);
    pub const GENICAM_BAD_ALLOCATION: Self = Self(-2010);

    /// `true` for [`SpinErrorCode::SUCCESS`].
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for SpinErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// What a [`SpinError::PolicyDenied`] refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolicyOp {
    /// A node write (`SetValue`, `FromString`, `SetIntValue`).
    Write,
    /// A command node `Execute`.
    Execute,
    /// `Init` on a camera outside the allowlist.
    Init,
    /// A discovery call (`GetCameras`, `UpdateCameras`).
    Discover,
    /// A side-effecting C call that is not a node access
    /// (for example `spinCameraDiscoverMaxPacketSize`).
    Call,
}

impl PolicyOp {
    /// Lower-case name used in logs and in the error text.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Write => "write",
            Self::Execute => "execute",
            Self::Init => "init",
            Self::Discover => "discover",
            Self::Call => "call",
        }
    }
}

/// An error from the Spinnaker layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpinError {
    /// `PySpin.SpinnakerException`: a `libSpinnaker_C` call returned `code`.
    Spinnaker {
        /// The value the failing function returned.
        code: SpinErrorCode,
        /// `spinErrorGetLastMessage()` fetched for that call, or the fixed
        /// per-code text when the fetched message belongs to another call.
        message: String,
    },
    /// `simple_pyspin.CameraError`: the text is the whole message.
    Camera(String),
    /// Python `AttributeError`: the text is the whole message. For an unknown
    /// camera attribute it is the **bare attribute name**.
    Attribute(String),
    /// The compiled-in safety policy refused the operation (Rust-only).
    PolicyDenied {
        kind: NodeMapKind,
        /// Node name, or the C function / serial for non-node operations.
        target: String,
        op: PolicyOp,
        reason: String,
    },
}

impl SpinError {
    /// A `SpinnakerException` with the given returned code and message.
    pub fn spinnaker(code: SpinErrorCode, message: impl Into<String>) -> Self {
        Self::Spinnaker { code, message: message.into() }
    }

    /// simple_pyspin: reading a node that is not readable.
    pub fn not_readable(name: &str) -> Self {
        Self::Camera(format!("Camera property '{name}' is not readable"))
    }

    /// simple_pyspin: writing a node that is not writable.
    pub fn not_writable(name: &str) -> Self {
        Self::Camera(format!("Property '{name}' is not currently writable!"))
    }

    /// simple_pyspin: writing an unknown attribute after `init()`.
    pub fn unknown_property(name: &str) -> Self {
        Self::Camera(format!("Unknown property '{name}'."))
    }

    /// simple_pyspin: assigning to a command node.
    pub fn assign_to_method(name: &str) -> Self {
        Self::Camera(format!(
            "Camera method '{name}' is a function -- you can't assign it a value!"
        ))
    }

    /// simple_pyspin: reading an unknown attribute (`AttributeError(name)`).
    pub fn unknown_attribute(name: &str) -> Self {
        Self::Attribute(name.to_owned())
    }

    /// The recorder used a missing system handle. The classifier matches on
    /// this exact text (plan §7.2).
    pub fn missing_system() -> Self {
        Self::Attribute("'NoneType' object has no attribute 'GetInterfaces'".to_owned())
    }

    /// The returned `spinError` code, for [`SpinError::Spinnaker`] only.
    pub fn code(&self) -> Option<SpinErrorCode> {
        match self {
            Self::Spinnaker { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// `true` if this is a `SpinnakerException` with exactly `code`.
    pub fn is_code(&self, code: SpinErrorCode) -> bool {
        self.code() == Some(code)
    }

    /// `type(err).__name__` of the Python exception this error stands for.
    /// [`SpinError::PolicyDenied`] has no Python counterpart and reports
    /// `PolicyDenied`.
    pub fn python_type_name(&self) -> &'static str {
        match self {
            Self::Spinnaker { .. } => "SpinnakerException",
            Self::Camera(_) => "CameraError",
            Self::Attribute(_) => "AttributeError",
            Self::PolicyDenied { .. } => "PolicyDenied",
        }
    }

    /// `true` for the exception classes the recorder's per-camera readers skip
    /// (`except (AttributeError, PySpin.SpinnakerException, CameraError)`,
    /// B-58). A policy denial is never swallowed.
    pub fn is_python_camera_error(&self) -> bool {
        !matches!(self, Self::PolicyDenied { .. })
    }
}

impl fmt::Display for SpinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spinnaker { code, message } => write!(f, "Spinnaker: {message} [{code}]"),
            Self::Camera(text) | Self::Attribute(text) => f.write_str(text),
            Self::PolicyDenied { kind, target, op, reason } => write!(
                f,
                "SafetyPolicy denied {} of '{target}' on the {} nodemap: {reason}",
                op.as_str(),
                kind.as_str()
            ),
        }
    }
}

impl std::error::Error for SpinError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spinnaker_display_matches_pyspin_str() {
        // Observed PySpin text (plan §7.2).
        let e = SpinError::spinnaker(SpinErrorCode::NOT_AVAILABLE, "No Stream Available");
        assert_eq!(e.to_string(), "Spinnaker: No Stream Available [-1014]");
        assert_eq!(e.python_type_name(), "SpinnakerException");
        assert!(e.is_code(SpinErrorCode::NOT_AVAILABLE));
    }

    #[test]
    fn numeric_classifier_substrings_survive() {
        for code in [SpinErrorCode::NOT_INITIALIZED, SpinErrorCode::ABORT] {
            let text = SpinError::spinnaker(code, "x").to_string().to_lowercase();
            assert!(text.contains(&code.0.to_string()), "{text}");
        }
    }

    #[test]
    fn simple_pyspin_texts_are_verbatim() {
        assert_eq!(
            SpinError::not_readable("Gain").to_string(),
            "Camera property 'Gain' is not readable"
        );
        assert_eq!(
            SpinError::not_writable("Gain").to_string(),
            "Property 'Gain' is not currently writable!"
        );
        assert_eq!(SpinError::unknown_property("Gian").to_string(), "Unknown property 'Gian'.");
        assert_eq!(
            SpinError::assign_to_method("UserSetLoad").to_string(),
            "Camera method 'UserSetLoad' is a function -- you can't assign it a value!"
        );
        let attr = SpinError::unknown_attribute("StreamDroppedFrameCount");
        assert_eq!(attr.to_string(), "StreamDroppedFrameCount");
        assert_eq!(attr.python_type_name(), "AttributeError");
        assert_eq!(
            SpinError::missing_system().to_string(),
            "'NoneType' object has no attribute 'GetInterfaces'"
        );
    }

    #[test]
    fn policy_denial_is_never_a_python_camera_error() {
        let e = SpinError::PolicyDenied {
            kind: NodeMapKind::IfaceTl,
            target: "GevDeviceAutoForceIP".into(),
            op: PolicyOp::Execute,
            reason: "denied in every mode".into(),
        };
        assert!(!e.is_python_camera_error());
        assert!(e.code().is_none());
        assert_eq!(
            e.to_string(),
            "SafetyPolicy denied execute of 'GevDeviceAutoForceIP' on the iface_tl nodemap: \
             denied in every mode"
        );
        assert!(SpinError::not_readable("x").is_python_camera_error());
    }
}
