//! The probe's JSON report and the classification of the wrapper's event log.
//!
//! Everything here is pure: it is compiled and tested without the SDK.
#![cfg_attr(not(feature = "link-spinnaker"), allow(dead_code))]

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;
use spin_api::{discovery, NodeMapKind, NodeValue};
use spinnaker::system::WrapperEvent;

use crate::nodes::{ipv4_text, mac_text, NodeReads};

/// `schema` of the report.
pub const SCHEMA: &str = "mct-hwprobe/1";

/// One camera, read from the TL-device nodemap without `Init`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CameraRecord {
    pub serial: Option<String>,
    pub model: Option<String>,
    pub vendor: Option<String>,
    pub ip: Option<String>,
    pub subnet_mask: Option<String>,
    pub gateway: Option<String>,
    pub mac: Option<String>,
    /// `DeviceLinkSpeed` if readable, else `DeviceCurrentSpeed`, else `null`.
    pub link_speed: Value,
    /// Which node `link_speed` came from.
    pub link_speed_node: Option<String>,
    pub access_status: Option<String>,
    pub firmware_version: Option<String>,
    pub user_id: Option<String>,
    pub wrong_subnet: Option<bool>,
    /// Display name of the interface whose camera list holds this serial.
    pub interface: Option<String>,
    pub interface_index: Option<usize>,
    /// `spinCameraIsInitialized` as seen by this process (always false here).
    pub initialized_by_this_process: Option<bool>,
    /// The raw node values, keyed by node name.
    pub tl_device: BTreeMap<String, Value>,
    /// Why a node of `tl_device` is `null`.
    pub unread: BTreeMap<String, String>,
}

impl CameraRecord {
    /// Build the record from TL-device reads. The interface is filled later.
    pub fn from_tl_device(reads: NodeReads, initialized: Option<bool>) -> Self {
        let address = |name: &str| reads.int(name).and_then(ipv4_text);
        let (link_speed, link_speed_node) = ["DeviceLinkSpeed", "DeviceCurrentSpeed"]
            .into_iter()
            .find_map(|name| match reads.values.get(name) {
                Some(value) if !value.is_null() => Some((value.clone(), Some(name.to_owned()))),
                _ => None,
            })
            .unwrap_or((Value::Null, None));
        Self {
            serial: reads.text("DeviceSerialNumber").filter(|s| !s.is_empty()),
            model: reads.text("DeviceModelName"),
            vendor: reads.text("DeviceVendorName"),
            ip: address("GevDeviceIPAddress"),
            subnet_mask: address("GevDeviceSubnetMask"),
            gateway: address("GevDeviceGateway"),
            mac: reads.int("GevDeviceMACAddress").and_then(mac_text),
            link_speed,
            link_speed_node,
            access_status: reads.text("DeviceAccessStatus"),
            firmware_version: reads.text("DeviceVersion"),
            user_id: reads.text("DeviceUserID"),
            wrong_subnet: reads.values.get("GevDeviceIsWrongSubnet").and_then(Value::as_bool),
            interface: None,
            interface_index: None,
            initialized_by_this_process: initialized,
            tl_device: reads.values,
            unread: reads.unread,
        }
    }
}

/// One interface of the system's interface list.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceRecord {
    pub index: usize,
    pub display_name: Option<String>,
    /// Serials of the interface's camera list (non-updating listing).
    pub camera_serials: Vec<String>,
    pub iface_tl: BTreeMap<String, Value>,
    pub unread: BTreeMap<String, String>,
}

impl InterfaceRecord {
    pub fn new(index: usize, reads: NodeReads, camera_serials: Vec<String>) -> Self {
        Self {
            index,
            display_name: reads.text("InterfaceDisplayName"),
            camera_serials,
            iface_tl: reads.values,
            unread: reads.unread,
        }
    }
}

/// Fill `interface`/`interface_index` of every camera from the interfaces'
/// camera lists. A serial on several interfaces keeps the first.
pub fn assign_interfaces(cameras: &mut [CameraRecord], interfaces: &[InterfaceRecord]) {
    for camera in cameras {
        let Some(serial) = camera.serial.as_deref() else { continue };
        if let Some(iface) =
            interfaces.iter().find(|i| i.camera_serials.iter().any(|s| s == serial))
        {
            camera.interface.clone_from(&iface.display_name);
            camera.interface_index = Some(iface.index);
        }
    }
}

/// One entry of the wrapper's event log, in JSON form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoggedEvent {
    pub seq: usize,
    /// `discover`, `update_cameras`, `init`, `write`, `execute` or `denied`.
    pub op: &'static str,
    /// The nodemap kind the event is filed under.
    pub kind: &'static str,
    pub serial: Option<String>,
    /// Node name, discovery descriptor or refused target.
    pub target: String,
    /// The value written, or the refused operation for `denied`.
    pub value: Option<String>,
    /// Whether the call sends discovery traffic (an updating enumeration).
    pub updates: bool,
}

fn value_text(value: &NodeValue) -> String {
    match value {
        NodeValue::Int(v) => v.to_string(),
        NodeValue::Float(v) => v.to_string(),
        NodeValue::Bool(v) => v.to_string(),
        NodeValue::Str(v) => v.clone(),
    }
}

impl LoggedEvent {
    pub fn new(seq: usize, event: &WrapperEvent) -> Self {
        let base = |op, kind: NodeMapKind, serial: &Option<String>, target: String| Self {
            seq,
            op,
            kind: kind.as_str(),
            serial: serial.clone(),
            target,
            value: None,
            updates: false,
        };
        match event {
            WrapperEvent::Discover(discover) => {
                let kind = match discover.scope {
                    spin_api::DiscoverScope::System => NodeMapKind::SystemTl,
                    spin_api::DiscoverScope::Interface => NodeMapKind::IfaceTl,
                };
                Self {
                    updates: discover.update_interfaces || discover.update_cameras,
                    ..base("discover", kind, &None, discovery::event_text(*discover))
                }
            }
            WrapperEvent::UpdateCameras => Self {
                updates: true,
                ..base("update_cameras", NodeMapKind::IfaceTl, &None, "UpdateCameras".to_owned())
            },
            WrapperEvent::Init { serial } => {
                base("init", NodeMapKind::Camera, serial, "Init".to_owned())
            }
            WrapperEvent::Write { kind, serial, node, value } => {
                Self { value: Some(value_text(value)), ..base("write", *kind, serial, node.clone()) }
            }
            WrapperEvent::Execute { kind, serial, node } => {
                base("execute", *kind, serial, node.clone())
            }
            WrapperEvent::Denied { op, kind, serial, target } => Self {
                value: Some(op.as_str().to_owned()),
                ..base("denied", *kind, serial, target.clone())
            },
        }
    }

    fn describe(&self) -> String {
        let serial = self.serial.as_deref().unwrap_or("-");
        match &self.value {
            Some(value) => format!("{} {}:{} [{serial}] = {value}", self.op, self.kind, self.target),
            None => format!("{} {}:{} [{serial}]", self.op, self.kind, self.target),
        }
    }
}

/// What the event log says about the probe (H0: the camera-write log must be
/// empty, and the discovery-event count is compared with PySpin's).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EventSummary {
    /// Every discovery call (`...GetCamerasEx`, `UpdateCameras`).
    pub discovery_events: usize,
    /// Those with an update flag set, i.e. the ones that put GVCP discovery
    /// on the wire. PySpin's `GetCameras(True, True)` is one of these.
    pub discovery_events_updating: usize,
    pub discovery_calls: Vec<String>,
    /// `Init` calls (must be empty).
    pub init_calls: Vec<String>,
    /// Writes and executes on camera-owned nodemaps: `camera`, `tl_device`,
    /// `tl_stream` (must be empty).
    pub camera_writes: Vec<String>,
    /// Writes and executes on the interface TL nodemap.
    pub iface_tl_writes: Vec<String>,
    /// Writes and executes on the system TL nodemap.
    pub system_tl_writes: Vec<String>,
    /// Operations the policy refused (a probe bug if not empty).
    pub denied: Vec<String>,
    /// No `Init` and no write/execute on any camera-owned nodemap.
    pub camera_write_log_empty: bool,
    /// The above, and no interface/system TL write and no denied attempt.
    pub read_only: bool,
}

impl EventSummary {
    pub fn from_events(events: &[LoggedEvent]) -> Self {
        let mut s = Self {
            discovery_events: 0,
            discovery_events_updating: 0,
            discovery_calls: Vec::new(),
            init_calls: Vec::new(),
            camera_writes: Vec::new(),
            iface_tl_writes: Vec::new(),
            system_tl_writes: Vec::new(),
            denied: Vec::new(),
            camera_write_log_empty: false,
            read_only: false,
        };
        for event in events {
            match event.op {
                "discover" | "update_cameras" => {
                    s.discovery_events += 1;
                    s.discovery_events_updating += usize::from(event.updates);
                    s.discovery_calls.push(event.target.clone());
                }
                "init" => s.init_calls.push(event.describe()),
                "denied" => s.denied.push(event.describe()),
                // `write`, `execute`, and anything a later wrapper adds: an
                // unknown op is filed as a write so that it cannot pass.
                _ => match event.kind {
                    "iface_tl" => s.iface_tl_writes.push(event.describe()),
                    "system_tl" => s.system_tl_writes.push(event.describe()),
                    _ => s.camera_writes.push(event.describe()),
                },
            }
        }
        s.camera_write_log_empty = s.init_calls.is_empty() && s.camera_writes.is_empty();
        s.read_only = s.camera_write_log_empty
            && s.iface_tl_writes.is_empty()
            && s.system_tl_writes.is_empty()
            && s.denied.is_empty();
        s
    }
}

/// The policy the probe ran under.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PolicyInfo {
    pub mode: String,
    /// Always empty: the probe may `Init` no camera at all.
    pub allowlist: Vec<String>,
}

/// The whole report (`hwprobe probe`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProbeReport {
    pub schema: &'static str,
    pub stack: &'static str,
    pub tool: String,
    pub started_utc: String,
    pub duration_ms: u64,
    pub library_version: Option<String>,
    pub policy: PolicyInfo,
    /// The enumeration call, in the plan's notation.
    pub enumeration: String,
    pub camera_count: usize,
    pub cameras: Vec<CameraRecord>,
    pub interfaces: Vec<InterfaceRecord>,
    pub summary: EventSummary,
    pub events: Vec<LoggedEvent>,
    /// `ok`, or the error text of `spinSystemReleaseInstance`.
    pub release_instance: String,
    /// Non-fatal problems met while probing.
    pub errors: Vec<String>,
}

/// `YYYY-MM-DDTHH:MM:SSZ` for seconds since the Unix epoch.
pub fn utc_iso(unix_seconds: u64) -> String {
    let days = unix_seconds / 86_400;
    let rem = unix_seconds % 86_400;
    // Civil-from-days (proleptic Gregorian), for dates from 1970 on.
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::fake::FakeMap;
    use crate::nodes::{read_nodes, TL_DEVICE_NODES};
    use spin_api::{Discover, InterfaceType, PolicyOp};

    fn reads(serial: &str) -> NodeReads {
        let map = FakeMap::default()
            .with("DeviceSerialNumber", InterfaceType::String, serial.into())
            .with("DeviceModelName", InterfaceType::String, "Blackfly S BFS-PGE-31S4C".into())
            .with("DeviceAccessStatus", InterfaceType::Enumeration, "OpenReadOnly".into())
            .with("DeviceVersion", InterfaceType::String, "2201.0.192.0".into())
            .with("GevDeviceIPAddress", InterfaceType::Integer, NodeValue::Int(167_791_976))
            .with("GevDeviceMACAddress", InterfaceType::Integer, NodeValue::Int(0x2F_2F_01_02_AB))
            .with("DeviceLinkSpeed", InterfaceType::Integer, NodeValue::Int(1000));
        read_nodes(&map, TL_DEVICE_NODES)
    }

    fn logged(events: &[WrapperEvent]) -> Vec<LoggedEvent> {
        events.iter().enumerate().map(|(i, e)| LoggedEvent::new(i, e)).collect()
    }

    #[test]
    fn camera_record_has_the_h0_fields() {
        let record = CameraRecord::from_tl_device(reads("21219799"), Some(false));
        assert_eq!(record.serial.as_deref(), Some("21219799"));
        assert_eq!(record.ip.as_deref(), Some("10.0.77.104"));
        assert_eq!(record.mac.as_deref(), Some("00:2f:2f:01:02:ab"));
        assert_eq!(record.link_speed, serde_json::json!(1000));
        assert_eq!(record.link_speed_node.as_deref(), Some("DeviceLinkSpeed"));
        assert_eq!(record.access_status.as_deref(), Some("OpenReadOnly"));
        assert_eq!(record.firmware_version.as_deref(), Some("2201.0.192.0"));

        let json = serde_json::to_value(&record).unwrap();
        for key in [
            "serial",
            "model",
            "ip",
            "mac",
            "link_speed",
            "access_status",
            "firmware_version",
            "interface",
            "initialized_by_this_process",
            "tl_device",
        ] {
            assert!(json.get(key).is_some(), "missing key {key}");
        }
        // Unread nodes are explicit nulls, with a reason.
        assert!(json["tl_device"]["DeviceUserID"].is_null());
        assert_eq!(json["unread"]["DeviceUserID"], "missing");
        assert!(json["interface"].is_null());
    }

    #[test]
    fn interfaces_are_assigned_by_serial() {
        let mut cameras = vec![
            CameraRecord::from_tl_device(reads("1"), None),
            CameraRecord::from_tl_device(reads("2"), None),
        ];
        let mut named = NodeReads::default();
        named.values.insert("InterfaceDisplayName".to_owned(), "enp6s0".into());
        let interfaces = vec![
            InterfaceRecord::new(0, NodeReads::default(), vec![]),
            InterfaceRecord::new(1, named, vec!["2".to_owned()]),
        ];
        assign_interfaces(&mut cameras, &interfaces);
        assert_eq!(cameras[0].interface, None);
        assert_eq!(cameras[0].interface_index, None);
        assert_eq!(cameras[1].interface.as_deref(), Some("enp6s0"));
        assert_eq!(cameras[1].interface_index, Some(1));
    }

    #[test]
    fn a_clean_probe_log_is_read_only() {
        let events = logged(&[
            WrapperEvent::Discover(Discover::PYSPIN_SYSTEM),
            WrapperEvent::Discover(Discover::interface(false)),
            WrapperEvent::Discover(Discover::interface(false)),
        ]);
        let summary = EventSummary::from_events(&events);
        assert_eq!(summary.discovery_events, 3);
        assert_eq!(summary.discovery_events_updating, 1);
        assert_eq!(summary.discovery_calls[0], "discover(system, 1, 1)");
        assert_eq!(summary.discovery_calls[1], "discover(iface, 0, 0)");
        assert!(summary.camera_write_log_empty);
        assert!(summary.read_only);
        let json = serde_json::to_value(&summary).unwrap();
        assert_eq!(json["camera_writes"], serde_json::json!([]));
        assert_eq!(json["camera_write_log_empty"], true);
    }

    #[test]
    fn every_kind_of_write_is_caught() {
        let serial = Some("21219799".to_owned());
        let write = |kind| WrapperEvent::Write {
            kind,
            serial: serial.clone(),
            node: "N".to_owned(),
            value: NodeValue::Int(1),
        };
        for kind in [NodeMapKind::Camera, NodeMapKind::TlDevice, NodeMapKind::TlStream] {
            let s = EventSummary::from_events(&logged(&[write(kind)]));
            assert!(!s.camera_write_log_empty, "{kind}");
            assert_eq!(s.camera_writes.len(), 1);
            let execute =
                WrapperEvent::Execute { kind, serial: serial.clone(), node: "DeviceReset".into() };
            let s = EventSummary::from_events(&logged(&[execute]));
            assert!(!s.camera_write_log_empty, "{kind}");
            assert!(s.camera_writes[0].contains("DeviceReset"));
        }
        let s = EventSummary::from_events(&logged(&[WrapperEvent::Init { serial: serial.clone() }]));
        assert!(!s.camera_write_log_empty);
        assert_eq!(s.init_calls.len(), 1);

        // Interface-TL writes are not camera writes, but the probe makes none.
        let s = EventSummary::from_events(&logged(&[write(NodeMapKind::IfaceTl)]));
        assert!(s.camera_write_log_empty);
        assert!(!s.read_only);
        assert_eq!(s.iface_tl_writes, ["write iface_tl:N [21219799] = 1"]);

        let denied = WrapperEvent::Denied {
            op: PolicyOp::Init,
            kind: NodeMapKind::Camera,
            serial: None,
            target: "21219799".to_owned(),
        };
        let s = EventSummary::from_events(&logged(&[denied]));
        assert!(s.camera_write_log_empty, "a denied call never reached the SDK");
        assert!(!s.read_only);
        assert_eq!(s.denied, ["denied camera:21219799 [-] = init"]);

        let s = EventSummary::from_events(&logged(&[WrapperEvent::UpdateCameras]));
        assert_eq!((s.discovery_events, s.discovery_events_updating), (1, 1));
    }

    #[test]
    fn an_unknown_op_cannot_pass_as_clean() {
        let mut event = LoggedEvent::new(0, &WrapperEvent::UpdateCameras);
        event.op = "something_new";
        event.kind = "camera";
        assert!(!EventSummary::from_events(&[event]).camera_write_log_empty);
    }

    #[test]
    fn utc_timestamps() {
        assert_eq!(utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_iso(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_iso(1_796_821_200), "2026-12-09T13:00:00Z");
    }
}
