//! Low-level GenICam node access: the [`NodeMap`] and [`Node`] traits.
//!
//! Frozen by WP00. This is the level of PySpin's `INodeMap.GetNode(name)` and
//! of the typed pointer classes (`CIntegerPtr`, `CFloatPtr`, `CBooleanPtr`,
//! `CStringPtr`, `CEnumerationPtr`, `CCommandPtr`, `CValuePtr`). Two
//! implementations exist:
//!
//! * the `spinnaker` crate, over `spinNodeMapGetNode` and the typed C getters
//!   and setters (plan Appendix E), enforcing the `SafetyPolicy` inside every
//!   write and execute;
//! * `acquisition-core::scripted` (`ScriptedSpin`), a node-level fake that
//!   mirrors the Python oracle's `fake_pyspin` and records a node-op log.
//!
//! `SimpleCam` (WP19) is written once against these traits.
//!
//! A node handle borrows its nodemap (`NodeMap::Node<'_>`), and a nodemap
//! borrows its camera or interface, so a node can never outlive an initialized
//! camera. The `spinnaker` crate proves this with `trybuild` compile-fail tests.
//!
//! Which methods a node supports depends on its [`InterfaceType`], exactly as
//! in PySpin (`CEnumerationPtr` has no `GetValue`, only `ToString` and
//! `GetIntValue`). A method called on a node of the wrong type returns the
//! error PySpin raises for the same misuse; the table lives in
//! [`crate::surface`].

use std::fmt;

use crate::error::SpinResult;

/// Which nodemap a node belongs to. The safety policy is keyed on
/// `(NodeMapKind, node name)` (plan §9.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeMapKind {
    /// The GenICam device nodemap (`GetNodeMap()`); needs `Init`.
    Camera,
    /// The transport-layer device nodemap (`GetTLDeviceNodeMap()`); no `Init`.
    TlDevice,
    /// The transport-layer stream nodemap (`GetTLStreamNodeMap()`).
    TlStream,
    /// The interface transport-layer nodemap (`iface.GetTLNodeMap()`).
    IfaceTl,
    /// The system transport-layer nodemap.
    SystemTl,
}

impl NodeMapKind {
    /// All kinds, in policy-table order.
    pub const ALL: [Self; 5] =
        [Self::Camera, Self::TlDevice, Self::TlStream, Self::IfaceTl, Self::SystemTl];

    /// The name used in `policy.toml`, node-op logs and error texts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::TlDevice => "tl_device",
            Self::TlStream => "tl_stream",
            Self::IfaceTl => "iface_tl",
            Self::SystemTl => "system_tl",
        }
    }

    /// Inverse of [`NodeMapKind::as_str`].
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == name)
    }
}

impl fmt::Display for NodeMapKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A node's principal interface type (`GetPrincipalInterfaceType()`,
/// `spinNodeGetType`). The discriminants are the SDK's `spinNodeType` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum InterfaceType {
    Value = 0,
    Base = 1,
    Integer = 2,
    Boolean = 3,
    Float = 4,
    Command = 5,
    String = 6,
    Register = 7,
    Enumeration = 8,
    EnumEntry = 9,
    Category = 10,
    Port = 11,
    Unknown = -1,
}

impl InterfaceType {
    /// Map a raw `spinNodeType`; anything unlisted is [`InterfaceType::Unknown`].
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Value,
            1 => Self::Base,
            2 => Self::Integer,
            3 => Self::Boolean,
            4 => Self::Float,
            5 => Self::Command,
            6 => Self::String,
            7 => Self::Register,
            8 => Self::Enumeration,
            9 => Self::EnumEntry,
            10 => Self::Category,
            11 => Self::Port,
            _ => Self::Unknown,
        }
    }
}

/// GenICam access mode (`spinNodeGetAccessMode`). `IsAvailable`, `IsReadable`
/// and `IsWritable` are derived from it exactly as GenApi does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessMode {
    /// Not implemented.
    NI,
    /// Not available.
    NA,
    /// Write only.
    WO,
    /// Read only.
    RO,
    /// Read and write.
    RW,
}

impl AccessMode {
    /// GenApi `IsImplemented`.
    pub const fn is_implemented(self) -> bool {
        !matches!(self, Self::NI)
    }

    /// GenApi `IsAvailable`: implemented and not `NA`.
    pub const fn is_available(self) -> bool {
        !matches!(self, Self::NI | Self::NA)
    }

    /// GenApi `IsReadable`.
    pub const fn is_readable(self) -> bool {
        matches!(self, Self::RO | Self::RW)
    }

    /// GenApi `IsWritable`.
    pub const fn is_writable(self) -> bool {
        matches!(self, Self::WO | Self::RW)
    }
}

/// A value read from or written to a node through `GetValue`/`SetValue`.
///
/// Enumeration nodes are **not** read through this type: PySpin's
/// `CEnumerationPtr` has no `GetValue`, so enums go through
/// [`Node::to_string_value`] and [`Node::from_string`] (plan §7.2).
#[derive(Debug, Clone, PartialEq)]
pub enum NodeValue {
    /// `CIntegerPtr` (`int64_t`).
    Int(i64),
    /// `CFloatPtr` (`double`).
    Float(f64),
    /// `CBooleanPtr`.
    Bool(bool),
    /// `CStringPtr`, and enumeration symbols read via `ToString()`.
    Str(String),
}

impl NodeValue {
    /// The integer, if this is [`NodeValue::Int`].
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// The float, if this is [`NodeValue::Float`]. Integers are not converted.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// The boolean, if this is [`NodeValue::Bool`].
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// The string, if this is [`NodeValue::Str`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(v) => Some(v),
            _ => None,
        }
    }
}

impl From<i64> for NodeValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}
impl From<f64> for NodeValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<bool> for NodeValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<&str> for NodeValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}
impl From<String> for NodeValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

/// One GenICam node. Every method is one SDK call (or one scripted event), so
/// the per-camera node-op log of an implementation is comparable with the
/// Python oracle's, call for call.
pub trait Node {
    /// The node name (`GetName()`).
    fn name(&self) -> &str;

    /// `GetPrincipalInterfaceType()`.
    fn interface_type(&self) -> InterfaceType;

    /// `GetAccessMode()`. `PySpin.IsAvailable/IsReadable/IsWritable(node)` are
    /// each one access-mode read followed by the [`AccessMode`] predicates.
    fn access_mode(&self) -> SpinResult<AccessMode>;

    /// `GetValue()` on an Integer, Float, Boolean or String node.
    fn get_value(&self) -> SpinResult<NodeValue>;

    /// `SetValue(value, verify)` on an Integer, Float, Boolean or String node.
    /// simple_pyspin writes with `verify = true`. The implementation applies
    /// the safety policy before any SDK call.
    fn set_value(&self, value: &NodeValue, verify: bool) -> SpinResult<()>;

    /// `GetMax()` on an Integer node.
    fn int_max(&self) -> SpinResult<i64>;

    /// `ToString()` (`spinNodeToString`): how enumerations are read.
    fn to_string_value(&self) -> SpinResult<String>;

    /// `FromString(text)` (`spinNodeFromString`): how enumerations are written.
    /// Policy-checked. Named after the SDK call, hence the `from_` prefix on a
    /// `&self` method.
    #[allow(clippy::wrong_self_convention)]
    fn from_string(&self, text: &str) -> SpinResult<()>;

    /// `GetEntryByName(symbol)` then `GetValue()` on the entry, for an
    /// Enumeration node. `Ok(None)` when the entry does not exist or is not
    /// available (`restore_camera_defaults`, B-60).
    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>>;

    /// `SetIntValue(value)` on an Enumeration node. Policy-checked.
    fn enum_set_int_value(&self, value: i64) -> SpinResult<()>;

    /// `Execute()` on a Command node, with no `IsDone` wait. Policy-checked.
    fn execute(&self) -> SpinResult<()>;
}

/// One nodemap of a camera, interface or system.
pub trait NodeMap {
    /// The node handle type; it borrows this nodemap.
    type Node<'a>: Node
    where
        Self: 'a;

    /// Which nodemap this is.
    fn kind(&self) -> NodeMapKind;

    /// `GetNode(name)`. `Ok(None)` when the nodemap has no node of that name
    /// (PySpin returns a null pointer, for which `IsAvailable` is false).
    fn node(&self, name: &str) -> SpinResult<Option<Self::Node<'_>>>;

    /// `GetNodes()` reduced to `(name, principal interface type)` in the SDK's
    /// iteration order: the walk simple_pyspin performs once after `Init` to
    /// build its attribute index (camera nodemap only, K14).
    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodemap_kind_names_round_trip() {
        for kind in NodeMapKind::ALL {
            assert_eq!(NodeMapKind::parse(kind.as_str()), Some(kind));
        }
        assert_eq!(NodeMapKind::parse("camera_nodemap"), None);
    }

    #[test]
    fn access_mode_predicates_follow_genapi() {
        use AccessMode::*;
        let table = [
            // mode, implemented, available, readable, writable
            (NI, false, false, false, false),
            (NA, true, false, false, false),
            (WO, true, true, false, true),
            (RO, true, true, true, false),
            (RW, true, true, true, true),
        ];
        for (mode, implemented, available, readable, writable) in table {
            assert_eq!(mode.is_implemented(), implemented, "{mode:?}");
            assert_eq!(mode.is_available(), available, "{mode:?}");
            assert_eq!(mode.is_readable(), readable, "{mode:?}");
            assert_eq!(mode.is_writable(), writable, "{mode:?}");
        }
    }

    #[test]
    fn interface_type_raw_values_round_trip() {
        for raw in 0..=11 {
            assert_eq!(InterfaceType::from_raw(raw) as i32, raw);
        }
        assert_eq!(InterfaceType::from_raw(42), InterfaceType::Unknown);
    }

    #[test]
    fn node_value_accessors_do_not_convert() {
        assert_eq!(NodeValue::from(3i64).as_int(), Some(3));
        assert_eq!(NodeValue::from(3i64).as_float(), None);
        assert_eq!(NodeValue::from("Off").as_str(), Some("Off"));
        assert_eq!(NodeValue::from(true).as_bool(), Some(true));
    }
}
