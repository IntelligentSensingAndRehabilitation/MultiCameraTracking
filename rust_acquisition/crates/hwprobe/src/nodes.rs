//! Read-only node access for the probe, generic over `spin_api::NodeMap`.
//!
//! This module contains the only code of `hwprobe` that touches a node, and it
//! uses exactly three `Node` methods: `access_mode`, `get_value` and
//! `to_string_value`. It never calls `set_value`, `from_string`,
//! `enum_set_int_value` or `execute`; the unit tests prove that on a counting
//! fake nodemap, and on hardware the wrapper's event log proves it again.
#![cfg_attr(not(feature = "link-spinnaker"), allow(dead_code))]

use std::collections::BTreeMap;

use serde_json::Value;
use spin_api::{InterfaceType, Node, NodeMap, NodeValue};

/// TL-device nodes read for every camera (no `Init` needed). All are
/// information nodes; command nodes (`DeviceReset`, `GevDeviceForceIP`,
/// `GevDeviceDiscoverMaximumPacketSize`, ...) are deliberately not listed, and
/// [`read_node`] would refuse them anyway.
pub const TL_DEVICE_NODES: &[&str] = &[
    "DeviceSerialNumber",
    "DeviceModelName",
    "DeviceVendorName",
    "DeviceDisplayName",
    "DeviceType",
    "DeviceAccessStatus",
    "DeviceVersion",
    "DeviceUserID",
    "GevDeviceIPAddress",
    "GevDeviceSubnetMask",
    "GevDeviceGateway",
    "GevDeviceMACAddress",
    "GevDeviceIsWrongSubnet",
    "DeviceLinkSpeed",
    "DeviceCurrentSpeed",
];

/// Interface-TL nodes read for every interface. Selector-dependent nodes are
/// read at whatever the selector currently is: no selector is written.
pub const IFACE_TL_NODES: &[&str] = &[
    "InterfaceDisplayName",
    "InterfaceID",
    "InterfaceType",
    "DeviceCount",
    "IncompatibleDeviceCount",
    "GevInterfaceMACAddress",
    "GevInterfaceSubnetIPAddress",
    "GevInterfaceSubnetMask",
];

/// The values read from one nodemap: every requested name is a key of
/// `values` (`null` when it could not be read) and `unread` says why.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct NodeReads {
    pub values: BTreeMap<String, Value>,
    pub unread: BTreeMap<String, String>,
}

impl NodeReads {
    /// The value of `name` as text, if it was read as a string.
    pub fn text(&self, name: &str) -> Option<String> {
        self.values.get(name).and_then(Value::as_str).map(str::to_owned)
    }

    /// The value of `name` as an integer, if it was read as one.
    pub fn int(&self, name: &str) -> Option<i64> {
        self.values.get(name).and_then(Value::as_i64)
    }
}

/// Read one node without side effects. `Err` carries the reason for `null`.
pub fn read_node<M: NodeMap>(map: &M, name: &str) -> Result<Value, String> {
    let node = match map.node(name) {
        Ok(Some(node)) => node,
        Ok(None) => return Err("missing".to_owned()),
        Err(error) => return Err(format!("GetNode failed: {error}")),
    };
    let ty = node.interface_type();
    let by_string = match ty {
        InterfaceType::Integer
        | InterfaceType::Float
        | InterfaceType::Boolean
        | InterfaceType::String => false,
        InterfaceType::Enumeration => true,
        other => return Err(format!("not a value node ({other:?})")),
    };
    match node.access_mode() {
        Ok(mode) if mode.is_readable() => {}
        Ok(mode) => return Err(format!("not readable ({mode:?})")),
        Err(error) => return Err(format!("GetAccessMode failed: {error}")),
    }
    if by_string {
        return node
            .to_string_value()
            .map(Value::String)
            .map_err(|error| format!("ToString failed: {error}"));
    }
    match node.get_value() {
        Ok(NodeValue::Int(v)) => Ok(Value::from(v)),
        Ok(NodeValue::Bool(v)) => Ok(Value::from(v)),
        Ok(NodeValue::Str(v)) => Ok(Value::from(v)),
        Ok(NodeValue::Float(v)) => serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| format!("non-finite float ({v})")),
        Err(error) => Err(format!("GetValue failed: {error}")),
    }
}

/// Read `names` from `map`; see [`NodeReads`].
pub fn read_nodes<M: NodeMap>(map: &M, names: &[&str]) -> NodeReads {
    let mut reads = NodeReads::default();
    for &name in names {
        match read_node(map, name) {
            Ok(value) => {
                reads.values.insert(name.to_owned(), value);
            }
            Err(reason) => {
                reads.values.insert(name.to_owned(), Value::Null);
                reads.unread.insert(name.to_owned(), reason);
            }
        }
    }
    reads
}

/// A GigE Vision IPv4 address node value as dotted-quad text.
pub fn ipv4_text(raw: i64) -> Option<String> {
    let raw = u32::try_from(raw).ok()?;
    Some(std::net::Ipv4Addr::from(raw).to_string())
}

/// A GigE Vision MAC address node value (48 bits) as `aa:bb:cc:dd:ee:ff`.
pub fn mac_text(raw: i64) -> Option<String> {
    let raw = u64::try_from(raw).ok()?;
    if raw >> 48 != 0 {
        return None;
    }
    let b = raw.to_be_bytes();
    Some(format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        b[2], b[3], b[4], b[5], b[6], b[7]
    ))
}

#[cfg(test)]
pub mod fake {
    //! A counting fake nodemap: every mutating `Node` method is counted and
    //! refused.

    use std::cell::Cell;
    use std::collections::BTreeMap;

    use spin_api::{
        AccessMode, InterfaceType, Node, NodeMap, NodeMapKind, NodeValue, SpinError, SpinResult,
    };

    #[derive(Debug, Clone)]
    pub struct FakeEntry {
        pub ty: InterfaceType,
        pub access: AccessMode,
        pub value: Option<NodeValue>,
    }

    #[derive(Debug, Default)]
    pub struct FakeMap {
        pub nodes: BTreeMap<String, FakeEntry>,
        pub mutations: Cell<usize>,
        pub reads: Cell<usize>,
    }

    impl FakeMap {
        pub fn with(mut self, name: &str, ty: InterfaceType, value: NodeValue) -> Self {
            let entry = FakeEntry { ty, access: AccessMode::RO, value: Some(value) };
            self.nodes.insert(name.to_owned(), entry);
            self
        }

        pub fn with_access(mut self, name: &str, ty: InterfaceType, access: AccessMode) -> Self {
            self.nodes.insert(name.to_owned(), FakeEntry { ty, access, value: None });
            self
        }
    }

    pub struct FakeNode<'a> {
        map: &'a FakeMap,
        name: String,
        entry: FakeEntry,
    }

    impl FakeNode<'_> {
        fn mutation<T>(&self, what: &str) -> SpinResult<T> {
            self.map.mutations.set(self.map.mutations.get() + 1);
            Err(SpinError::Camera(format!("{what} on {} in a read-only probe", self.name)))
        }

        fn read(&self) -> SpinResult<NodeValue> {
            self.map.reads.set(self.map.reads.get() + 1);
            self.entry
                .value
                .clone()
                .ok_or_else(|| SpinError::Camera(format!("{} has no value", self.name)))
        }
    }

    impl Node for FakeNode<'_> {
        fn name(&self) -> &str {
            &self.name
        }
        fn interface_type(&self) -> InterfaceType {
            self.entry.ty
        }
        fn access_mode(&self) -> SpinResult<AccessMode> {
            Ok(self.entry.access)
        }
        fn get_value(&self) -> SpinResult<NodeValue> {
            if self.entry.ty == InterfaceType::Enumeration {
                return Err(SpinError::Camera("CEnumerationPtr has no GetValue".to_owned()));
            }
            self.read()
        }
        fn set_value(&self, _value: &NodeValue, _verify: bool) -> SpinResult<()> {
            self.mutation("SetValue")
        }
        fn int_max(&self) -> SpinResult<i64> {
            Ok(i64::MAX)
        }
        fn to_string_value(&self) -> SpinResult<String> {
            match self.read()? {
                NodeValue::Str(text) => Ok(text),
                other => Ok(format!("{other:?}")),
            }
        }
        fn from_string(&self, _text: &str) -> SpinResult<()> {
            self.mutation("FromString")
        }
        fn enum_entry_int_value(&self, _symbol: &str) -> SpinResult<Option<i64>> {
            Ok(None)
        }
        fn enum_set_int_value(&self, _value: i64) -> SpinResult<()> {
            self.mutation("SetIntValue")
        }
        fn execute(&self) -> SpinResult<()> {
            self.mutation("Execute")
        }
    }

    impl NodeMap for FakeMap {
        type Node<'a> = FakeNode<'a>;

        fn kind(&self) -> NodeMapKind {
            NodeMapKind::TlDevice
        }
        fn node(&self, name: &str) -> SpinResult<Option<FakeNode<'_>>> {
            Ok(self.nodes.get(name).map(|entry| FakeNode {
                map: self,
                name: name.to_owned(),
                entry: entry.clone(),
            }))
        }
        fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
            Ok(self.nodes.iter().map(|(name, entry)| (name.clone(), entry.ty)).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::FakeMap;
    use super::*;
    use spin_api::AccessMode;

    fn camera_map() -> FakeMap {
        FakeMap::default()
            .with("DeviceSerialNumber", InterfaceType::String, "21219799".into())
            .with("DeviceModelName", InterfaceType::String, "Blackfly S BFS-PGE-31S4C".into())
            .with("DeviceAccessStatus", InterfaceType::Enumeration, "OpenReadOnly".into())
            .with("GevDeviceIPAddress", InterfaceType::Integer, NodeValue::Int(167_791_976))
            .with("GevDeviceIsWrongSubnet", InterfaceType::Boolean, NodeValue::Bool(false))
            .with("DeviceLinkSpeed", InterfaceType::Float, NodeValue::Float(1000.0))
            .with_access("DeviceCurrentSpeed", InterfaceType::Enumeration, AccessMode::NA)
            // Command nodes that must never be touched even if asked for.
            .with_access("DeviceReset", InterfaceType::Command, AccessMode::WO)
            .with_access("GevDeviceForceIP", InterfaceType::Command, AccessMode::WO)
    }

    #[test]
    fn reads_every_value_type_and_reports_nulls_with_reasons() {
        let map = camera_map();
        let reads = read_nodes(&map, TL_DEVICE_NODES);
        // Every requested name is present, so the JSON shape is fixed.
        assert_eq!(reads.values.len(), TL_DEVICE_NODES.len());
        assert_eq!(reads.text("DeviceSerialNumber").as_deref(), Some("21219799"));
        assert_eq!(reads.text("DeviceAccessStatus").as_deref(), Some("OpenReadOnly"));
        assert_eq!(reads.int("GevDeviceIPAddress"), Some(167_791_976));
        assert_eq!(reads.values["GevDeviceIsWrongSubnet"], Value::Bool(false));
        assert_eq!(reads.values["DeviceLinkSpeed"], serde_json::json!(1000.0));
        assert_eq!(reads.values["DeviceCurrentSpeed"], Value::Null);
        assert_eq!(reads.unread["DeviceCurrentSpeed"], "not readable (NA)");
        assert_eq!(reads.values["GevDeviceMACAddress"], Value::Null);
        assert_eq!(reads.unread["GevDeviceMACAddress"], "missing");
        assert_eq!(map.mutations.get(), 0);
    }

    #[test]
    fn command_nodes_are_refused_without_any_call() {
        let map = camera_map();
        let reads = read_nodes(&map, &["DeviceReset", "GevDeviceForceIP"]);
        assert_eq!(reads.values["DeviceReset"], Value::Null);
        assert!(reads.unread["DeviceReset"].contains("not a value node"));
        assert!(reads.unread["GevDeviceForceIP"].contains("not a value node"));
        assert_eq!(map.mutations.get(), 0, "no write or execute");
        assert_eq!(map.reads.get(), 0, "not even a value read");
    }

    #[test]
    fn the_node_lists_hold_no_known_command_or_selector_write_target() {
        for name in TL_DEVICE_NODES.iter().chain(IFACE_TL_NODES) {
            for banned in ["Reset", "ForceIP", "Discover", "Unlock", "UpdateList", "Selector"] {
                assert!(!name.contains(banned), "{name} must not be probed");
            }
        }
    }

    #[test]
    fn non_finite_floats_become_null() {
        let map = FakeMap::default().with("X", InterfaceType::Float, NodeValue::Float(f64::NAN));
        assert!(read_node(&map, "X").unwrap_err().contains("non-finite"));
    }

    #[test]
    fn address_formatting() {
        assert_eq!(ipv4_text(167_791_976).as_deref(), Some("10.0.77.104"));
        assert_eq!(ipv4_text(-1), None);
        assert_eq!(ipv4_text(1 << 32), None);
        assert_eq!(mac_text(0x00_2F_2F_01_02_AB).as_deref(), Some("00:2f:2f:01:02:ab"));
        assert_eq!(mac_text(1 << 48), None);
    }
}
