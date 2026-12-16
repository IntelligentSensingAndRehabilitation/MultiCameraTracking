//! The PySpin surface the Rust side must reproduce (plan §7.2):
//!
//! * the **per-pointer-class capability table**: which of `GetValue`,
//!   `SetValue`, `ToString`, `FromString`, `SetIntValue`, `GetIntValue`,
//!   `Execute`, `IsDone`, `GetEntryByName` and `GetAccessMode` exist on each
//!   GenApi pointer class. simple_pyspin dispatches on exactly this with
//!   `hasattr` (`CEnumerationPtr` has no `GetValue`, so enumerations are read
//!   with `ToString()` and written with `FromString()`), and so does
//!   [`crate::simple_cam::SimpleCam`]. The table is checked against
//!   `fixtures/pyspin_surface.json`, which WP02 extracts from the installed
//!   `PySpin.py` as text (`tests/surface.rs`);
//! * which [`crate::Node`] method implements each capability, and the errors
//!   for misuse of a node of the wrong type;
//! * the **per-code fallback message table** for errors raised on the hot path,
//!   where the SDK's process-global last-error message may belong to another
//!   thread's call (plan §7.2 "SpinError Display", rule 2).

use crate::error::{SpinError, SpinErrorCode, SpinResult};
use crate::node::InterfaceType;

/// A method that decides how a node is read, written or executed. The names
/// are PySpin's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Capability {
    GetValue,
    SetValue,
    ToString,
    FromString,
    SetIntValue,
    GetIntValue,
    Execute,
    IsDone,
    GetEntryByName,
    GetAccessMode,
}

impl Capability {
    /// Every capability, in the order of `pyspin_surface.py`.
    pub const ALL: [Self; 10] = [
        Self::GetValue,
        Self::SetValue,
        Self::ToString,
        Self::FromString,
        Self::SetIntValue,
        Self::GetIntValue,
        Self::Execute,
        Self::IsDone,
        Self::GetEntryByName,
        Self::GetAccessMode,
    ];

    /// The PySpin method name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::GetValue => "GetValue",
            Self::SetValue => "SetValue",
            Self::ToString => "ToString",
            Self::FromString => "FromString",
            Self::SetIntValue => "SetIntValue",
            Self::GetIntValue => "GetIntValue",
            Self::Execute => "Execute",
            Self::IsDone => "IsDone",
            Self::GetEntryByName => "GetEntryByName",
            Self::GetAccessMode => "GetAccessMode",
        }
    }

    /// Inverse of [`Capability::name`].
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    /// The [`crate::Node`] trait method that performs this PySpin call, or
    /// `None` where the Rust side deliberately has none:
    ///
    /// * `GetIntValue`: enumerations are read as symbols only;
    /// * `IsDone`: commands execute with no `IsDone` wait (plan §7.2).
    pub const fn node_method(self) -> Option<&'static str> {
        match self {
            Self::GetValue => Some("get_value"),
            Self::SetValue => Some("set_value"),
            Self::ToString => Some("to_string_value"),
            Self::FromString => Some("from_string"),
            Self::SetIntValue => Some("enum_set_int_value"),
            Self::Execute => Some("execute"),
            Self::GetEntryByName => Some("enum_entry_int_value"),
            Self::GetAccessMode => Some("access_mode"),
            Self::GetIntValue | Self::IsDone => None,
        }
    }
}

/// A PySpin GenApi pointer class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PointerClass {
    CIntegerPtr,
    CFloatPtr,
    CBooleanPtr,
    CStringPtr,
    CEnumerationPtr,
    CCommandPtr,
    CValuePtr,
    CEnumEntryPtr,
    CNodePtr,
}

use Capability as Cap;

impl PointerClass {
    /// Every pointer class of `pyspin_surface.json`.
    pub const ALL: [Self; 9] = [
        Self::CIntegerPtr,
        Self::CFloatPtr,
        Self::CBooleanPtr,
        Self::CStringPtr,
        Self::CEnumerationPtr,
        Self::CCommandPtr,
        Self::CValuePtr,
        Self::CEnumEntryPtr,
        Self::CNodePtr,
    ];

    /// The PySpin class name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CIntegerPtr => "CIntegerPtr",
            Self::CFloatPtr => "CFloatPtr",
            Self::CBooleanPtr => "CBooleanPtr",
            Self::CStringPtr => "CStringPtr",
            Self::CEnumerationPtr => "CEnumerationPtr",
            Self::CCommandPtr => "CCommandPtr",
            Self::CValuePtr => "CValuePtr",
            Self::CEnumEntryPtr => "CEnumEntryPtr",
            Self::CNodePtr => "CNodePtr",
        }
    }

    /// Inverse of [`PointerClass::name`].
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    /// The capability table: the methods of [`Capability::ALL`] this class
    /// has in PySpin 4.2.0.46.
    pub const fn capabilities(self) -> &'static [Capability] {
        const SCALAR: &[Capability] =
            &[Cap::GetValue, Cap::SetValue, Cap::ToString, Cap::FromString, Cap::GetAccessMode];
        match self {
            Self::CIntegerPtr | Self::CFloatPtr | Self::CBooleanPtr | Self::CStringPtr => SCALAR,
            Self::CEnumerationPtr => &[
                Cap::ToString,
                Cap::FromString,
                Cap::SetIntValue,
                Cap::GetIntValue,
                Cap::GetEntryByName,
                Cap::GetAccessMode,
            ],
            Self::CCommandPtr => {
                &[Cap::ToString, Cap::FromString, Cap::Execute, Cap::IsDone, Cap::GetAccessMode]
            }
            Self::CValuePtr => &[Cap::ToString, Cap::FromString, Cap::GetAccessMode],
            Self::CEnumEntryPtr => {
                &[Cap::GetValue, Cap::ToString, Cap::FromString, Cap::GetAccessMode]
            }
            Self::CNodePtr => &[Cap::GetAccessMode],
        }
    }

    /// `hasattr(pointer, capability)`.
    pub fn has(self, capability: Capability) -> bool {
        self.capabilities().contains(&capability)
    }

    /// The class a node of principal interface type `ty` is cast to:
    /// simple_pyspin's `_attr_types` plus `CCommandPtr`, and for the remaining
    /// types the most specific class of the surface file.
    pub const fn for_interface_type(ty: InterfaceType) -> Self {
        match ty {
            InterfaceType::Integer => Self::CIntegerPtr,
            InterfaceType::Float => Self::CFloatPtr,
            InterfaceType::Boolean => Self::CBooleanPtr,
            InterfaceType::String => Self::CStringPtr,
            InterfaceType::Enumeration => Self::CEnumerationPtr,
            InterfaceType::Command => Self::CCommandPtr,
            InterfaceType::EnumEntry => Self::CEnumEntryPtr,
            InterfaceType::Value => Self::CValuePtr,
            InterfaceType::Base
            | InterfaceType::Register
            | InterfaceType::Category
            | InterfaceType::Port
            | InterfaceType::Unknown => Self::CNodePtr,
        }
    }
}

/// How simple_pyspin files a node after `init()` (`simple_pyspin/__init__.py`,
/// `Camera.init`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimpleRole {
    /// `camera_attributes[name]`: readable and writable as `cam.Name`
    /// (Float, Boolean, Integer, Enumeration and String nodes).
    Attribute,
    /// `camera_methods[name]`: callable as `cam.Name()` (Command nodes).
    Method,
    /// Neither: the name is unknown to attribute access (categories,
    /// registers, ports, ...).
    Hidden,
}

/// simple_pyspin's filing of a node type.
pub const fn simple_role(ty: InterfaceType) -> SimpleRole {
    match ty {
        InterfaceType::Float
        | InterfaceType::Boolean
        | InterfaceType::Integer
        | InterfaceType::Enumeration
        | InterfaceType::String => SimpleRole::Attribute,
        InterfaceType::Command => SimpleRole::Method,
        _ => SimpleRole::Hidden,
    }
}

/// `true` if a node of type `ty` supports `capability`.
pub fn supports(ty: InterfaceType, capability: Capability) -> bool {
    PointerClass::for_interface_type(ty).has(capability)
}

/// Python's error for calling a method a pointer class does not have:
/// `AttributeError: 'CEnumerationPtr' object has no attribute 'GetValue'`.
pub fn missing_method(class: PointerClass, capability: Capability) -> SpinError {
    SpinError::Attribute(format!(
        "'{}' object has no attribute '{}'",
        class.name(),
        capability.name()
    ))
}

/// The check a [`crate::Node`] implementation makes at the top of a typed
/// method: `Ok` if a node of type `ty` has `capability`, otherwise the error
/// PySpin raises for the same misuse ([`missing_method`]).
pub fn require(ty: InterfaceType, capability: Capability) -> SpinResult<()> {
    let class = PointerClass::for_interface_type(ty);
    if class.has(capability) {
        Ok(())
    } else {
        Err(missing_method(class, capability))
    }
}

// ---------------------------------------------------------------------------
// Per-code fallback messages
// ---------------------------------------------------------------------------

/// The fixed message for a `spinError` code, used when the message fetched
/// from the SDK cannot be attributed to the failing call.
///
/// **Provisional:** the texts for the codes the fakes raise are those of
/// `fixtures/nodemap/synthetic_bfs.json` (`errors`); the rest name the error
/// code. Hardware milestone H2 replaces them with texts observed from PySpin.
/// The classifier's numeric substrings (`-1002`, `-1012`) come from the
/// `[code]` suffix that [`SpinError`]'s `Display` adds, not from this text.
pub const fn fallback_message(code: SpinErrorCode) -> &'static str {
    match code.0 {
        0 => "Success.",
        -1001 => "Unknown error.",
        -1002 => "Camera is not initialized.",
        -1003 => "Not implemented.",
        -1004 => "Resource is in use.",
        -1005 => "Access denied.",
        -1006 => "Invalid handle.",
        -1007 => "Invalid ID.",
        -1008 => "No data.",
        -1009 => "Invalid parameter.",
        -1010 => "Camera is not started.",
        -1011 => "Failed waiting for EventData on NEW_BUFFER_DATA event.",
        -1012 => "Stream has been aborted.",
        -1013 => "Invalid buffer.",
        -1014 => "Not available.",
        -1015 => "Invalid address.",
        -1016 => "Buffer too small.",
        -1017 => "Invalid index.",
        -1018 => "Error parsing chunk data.",
        -1019 => "Invalid value.",
        -1020 => "Resource exhausted.",
        -1021 => "Out of memory.",
        -1022 => "Busy.",
        -2001 => "GenICam invalid argument.",
        -2002 => "GenICam value out of range.",
        -2003 => "GenICam property error.",
        -2004 => "GenICam runtime error.",
        -2005 => "GenICam logical error.",
        -2006 => "GenICam access error.",
        -2007 => "GenICam timeout.",
        -2008 => "GenICam dynamic cast error.",
        -2009 => "GenICam generic error.",
        -2010 => "GenICam bad allocation.",
        _ => "Unknown error.",
    }
}

/// A [`SpinError::Spinnaker`] for `code` carrying the fallback message.
pub fn fallback_error(code: SpinErrorCode) -> SpinError {
    SpinError::spinnaker(code, fallback_message(code))
}

/// Build the error for a failed C call from the code it **returned** and the
/// last-error state fetched afterwards (plan §7.2, hot-path rule).
///
/// The SDK's last-error state is process-global, so on the hot path (where the
/// call and the fetch are not under one lock) the fetched message may belong
/// to another thread's call. The returned code is always the error's code. The
/// fetched message is used only if it can be attributed to this call:
///
/// * it ends in its own ` [code]` suffix that equals `returned` (the suffix is
///   stripped, as is a leading `Spinnaker: `, because `Display` adds both); or
/// * it has no such suffix and `fetched_code` (`spinErrorGetLast()`, read
///   together with the message) equals `returned`.
///
/// Otherwise, or if no message was fetched, the text is
/// [`fallback_message`]`(returned)`.
pub fn attributed_error(
    returned: SpinErrorCode,
    fetched_message: Option<&str>,
    fetched_code: Option<SpinErrorCode>,
) -> SpinError {
    let Some(message) = fetched_message.map(str::trim).filter(|m| !m.is_empty()) else {
        return fallback_error(returned);
    };
    let message = message.strip_prefix("Spinnaker: ").unwrap_or(message);
    match split_trailing_code(message) {
        Some((text, own)) if own == returned && !text.is_empty() => {
            SpinError::spinnaker(returned, text)
        }
        Some(_) => fallback_error(returned),
        None if fetched_code == Some(returned) => SpinError::spinnaker(returned, message),
        None => fallback_error(returned),
    }
}

/// Split `"text [-1234]"` into the text and the code.
fn split_trailing_code(message: &str) -> Option<(&str, SpinErrorCode)> {
    let body = message.strip_suffix(']')?;
    let open = body.rfind('[')?;
    let code: i32 = body[open + 1..].parse().ok()?;
    Some((body[..open].trim_end(), SpinErrorCode(code)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for capability in Capability::ALL {
            assert_eq!(Capability::parse(capability.name()), Some(capability));
        }
        for class in PointerClass::ALL {
            assert_eq!(PointerClass::parse(class.name()), Some(class));
        }
        assert_eq!(Capability::parse("GetMax"), None);
        assert_eq!(PointerClass::parse("CRegisterPtr"), None);
    }

    #[test]
    fn enumerations_have_no_get_value_or_set_value() {
        let class = PointerClass::for_interface_type(InterfaceType::Enumeration);
        assert_eq!(class, PointerClass::CEnumerationPtr);
        assert!(!class.has(Capability::GetValue));
        assert!(!class.has(Capability::SetValue));
        assert!(class.has(Capability::ToString));
        assert!(class.has(Capability::FromString));
        assert!(class.has(Capability::SetIntValue));
    }

    #[test]
    fn simple_pyspin_dispatch_per_type() {
        use InterfaceType as T;
        // (type, role, read via GetValue, write via SetValue)
        let table = [
            (T::Integer, SimpleRole::Attribute, true, true),
            (T::Float, SimpleRole::Attribute, true, true),
            (T::Boolean, SimpleRole::Attribute, true, true),
            (T::String, SimpleRole::Attribute, true, true),
            (T::Enumeration, SimpleRole::Attribute, false, false),
            (T::Command, SimpleRole::Method, false, false),
            (T::Category, SimpleRole::Hidden, false, false),
            (T::Register, SimpleRole::Hidden, false, false),
            (T::Port, SimpleRole::Hidden, false, false),
            (T::Value, SimpleRole::Hidden, false, false),
            (T::Base, SimpleRole::Hidden, false, false),
            (T::EnumEntry, SimpleRole::Hidden, true, false),
            (T::Unknown, SimpleRole::Hidden, false, false),
        ];
        for (ty, role, get_value, set_value) in table {
            assert_eq!(simple_role(ty), role, "{ty:?}");
            assert_eq!(supports(ty, Capability::GetValue), get_value, "{ty:?}");
            assert_eq!(supports(ty, Capability::SetValue), set_value, "{ty:?}");
            // Every node has an access mode.
            assert!(supports(ty, Capability::GetAccessMode), "{ty:?}");
        }
        assert!(supports(T::Command, Capability::Execute));
        assert!(!supports(T::Integer, Capability::Execute));
    }

    #[test]
    fn misuse_errors_are_python_attribute_errors() {
        let err = require(InterfaceType::Enumeration, Capability::GetValue).unwrap_err();
        assert_eq!(err.to_string(), "'CEnumerationPtr' object has no attribute 'GetValue'");
        assert_eq!(err.python_type_name(), "AttributeError");
        let err = require(InterfaceType::Integer, Capability::Execute).unwrap_err();
        assert_eq!(err.to_string(), "'CIntegerPtr' object has no attribute 'Execute'");
        assert_eq!(require(InterfaceType::Command, Capability::Execute), Ok(()));
    }

    #[test]
    fn node_methods_cover_everything_but_get_int_value_and_is_done() {
        for capability in Capability::ALL {
            let expected_none =
                matches!(capability, Capability::GetIntValue | Capability::IsDone);
            assert_eq!(capability.node_method().is_none(), expected_none, "{capability:?}");
        }
    }

    const ALL_CODES: [SpinErrorCode; 33] = [
        SpinErrorCode::SUCCESS,
        SpinErrorCode::ERROR,
        SpinErrorCode::NOT_INITIALIZED,
        SpinErrorCode::NOT_IMPLEMENTED,
        SpinErrorCode::RESOURCE_IN_USE,
        SpinErrorCode::ACCESS_DENIED,
        SpinErrorCode::INVALID_HANDLE,
        SpinErrorCode::INVALID_ID,
        SpinErrorCode::NO_DATA,
        SpinErrorCode::INVALID_PARAMETER,
        SpinErrorCode::IO,
        SpinErrorCode::TIMEOUT,
        SpinErrorCode::ABORT,
        SpinErrorCode::INVALID_BUFFER,
        SpinErrorCode::NOT_AVAILABLE,
        SpinErrorCode::INVALID_ADDRESS,
        SpinErrorCode::BUFFER_TOO_SMALL,
        SpinErrorCode::INVALID_INDEX,
        SpinErrorCode::PARSING_CHUNK_DATA,
        SpinErrorCode::INVALID_VALUE,
        SpinErrorCode::RESOURCE_EXHAUSTED,
        SpinErrorCode::OUT_OF_MEMORY,
        SpinErrorCode::BUSY,
        SpinErrorCode::GENICAM_INVALID_ARGUMENT,
        SpinErrorCode::GENICAM_OUT_OF_RANGE,
        SpinErrorCode::GENICAM_PROPERTY,
        SpinErrorCode::GENICAM_RUN_TIME,
        SpinErrorCode::GENICAM_LOGICAL,
        SpinErrorCode::GENICAM_ACCESS,
        SpinErrorCode::GENICAM_TIMEOUT,
        SpinErrorCode::GENICAM_DYNAMIC_CAST,
        SpinErrorCode::GENICAM_GENERIC,
        SpinErrorCode::GENICAM_BAD_ALLOCATION,
    ];

    #[test]
    fn every_code_has_its_own_fallback_text() {
        let mut seen = std::collections::BTreeSet::new();
        for code in ALL_CODES {
            let text = fallback_message(code);
            assert!(!text.is_empty() && !text.contains('['), "{code}: {text:?}");
            if code != SpinErrorCode::ERROR {
                assert_ne!(text, "Unknown error.", "{code} has no text of its own");
            }
            assert!(seen.insert(text), "{code}: duplicate text {text:?}");
        }
        assert_eq!(fallback_message(SpinErrorCode(-3001)), "Unknown error.");
        // The classifier's numeric substrings survive through Display.
        for code in [SpinErrorCode::NOT_INITIALIZED, SpinErrorCode::ABORT] {
            assert!(fallback_error(code).to_string().contains(&code.0.to_string()));
        }
        assert_eq!(
            fallback_error(SpinErrorCode::ABORT).to_string(),
            "Spinnaker: Stream has been aborted. [-1012]"
        );
        assert!(fallback_error(SpinErrorCode::ABORT).to_string().to_lowercase().contains("aborted"));
    }

    #[test]
    fn fetched_message_is_used_only_when_attributable() {
        let timeout = SpinErrorCode::TIMEOUT;
        let abort = SpinErrorCode::ABORT;
        // Its own trailing code matches: used, suffix and prefix stripped.
        let e = attributed_error(timeout, Some("Spinnaker: Grab timed out [-1011]"), None);
        assert_eq!(e, SpinError::spinnaker(timeout, "Grab timed out"));
        assert_eq!(e.to_string(), "Spinnaker: Grab timed out [-1011]");
        // Another call's message (trailing code differs): fallback, code kept.
        let e = attributed_error(timeout, Some("Stream has been aborted. [-1012]"), Some(abort));
        assert_eq!(e, fallback_error(timeout));
        assert_eq!(e.code(), Some(timeout));
        // A trailing code wins over a matching spinErrorGetLast.
        let e = attributed_error(timeout, Some("Stream has been aborted. [-1012]"), Some(timeout));
        assert_eq!(e, fallback_error(timeout));
        // No trailing code: attributed through the fetched code.
        let e = attributed_error(abort, Some("Stream has been aborted."), Some(abort));
        assert_eq!(e, SpinError::spinnaker(abort, "Stream has been aborted."));
        let e = attributed_error(abort, Some("Some other failure"), Some(timeout));
        assert_eq!(e, fallback_error(abort));
        let e = attributed_error(abort, Some("Some other failure"), None);
        assert_eq!(e, fallback_error(abort));
        // Nothing fetched.
        assert_eq!(attributed_error(abort, None, Some(abort)), fallback_error(abort));
        assert_eq!(attributed_error(abort, Some("  "), Some(abort)), fallback_error(abort));
        // A bracket that is not a code is part of the text.
        let e = attributed_error(abort, Some("Node [Width] failed"), Some(abort));
        assert_eq!(e, SpinError::spinnaker(abort, "Node [Width] failed"));
        // Only a code and nothing else: no text to show.
        assert_eq!(attributed_error(abort, Some("[-1012]"), Some(abort)), fallback_error(abort));
    }
}
