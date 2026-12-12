//! The camera-reachability check (`h:492-1011`) and its two enumerators.
//!
//! Three sources feed the check:
//!
//! * **Held handles.** When the recorder holds camera handles, serial, IP,
//!   link speed and throughput limit are read off those handles through
//!   [`RecorderView`] (the engine takes its per-camera lock for each read).
//!   No enumeration happens, which is what makes the check safe next to a
//!   configured rig.
//! * **Transport-layer enumeration** ([`spin_camera_enumerator`]): one
//!   `GetCameras()` with PySpin's default flags, then reads of the TL device
//!   nodemap. It never calls `Init` and writes no camera node.
//! * **Wrong-subnet enumeration** ([`spin_wrong_subnet_enumerator`]): the
//!   "incompatible devices" of each interface. Its only writes are to the
//!   interface TL node `IncompatibleDeviceSelector` (policy allowlist, plan
//!   §9.3).
//!
//! Whether any enumeration may run at all is decided by the caller
//! (`run::should_skip_camera_enumeration`): never while the recorder is busy.

use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv4Addr;

use spin_api::{
    Discover, InterfaceOps, InterfaceType, Node, NodeMap, NodeMapKind, NodeValue, RawCamera,
    SimpleCamOps, SpinApi, SpinResult,
};

use crate::host_network::Ipv4Network;
use crate::models::{
    CameraReachability, CameraReachabilityReport, DetectedCamera, Finding, Severity,
    WrongSubnetCamera,
};

/// A fresh transport-layer enumeration: the cameras found, or the `str()` of
/// the exception the Python enumerator would have raised.
pub type CameraEnumerator = dyn Fn() -> Result<Vec<DetectedCamera>, String> + Send + Sync;

/// The wrong-subnet enumeration, with the same error convention.
pub type WrongSubnetEnumerator =
    dyn Fn() -> Result<Vec<WrongSubnetCamera>, String> + Send + Sync;

/// The attributes [`snapshot_from_recorder`] reads from a held camera.
pub const SNAPSHOT_ATTRIBUTES: [&str; 4] =
    ["DeviceSerialNumber", "GevCurrentIPAddress", "GevLinkSpeed", "DeviceLinkThroughputLimit"];

/// The recorder as the health checks see it (`RecorderLike`): the camera
/// handles it holds and its exclusion set.
///
/// The implementation serialises each read with the engine's per-camera
/// control lock (plan §7.11); the health crate never touches a handle
/// directly.
pub trait RecorderView: Send + Sync {
    /// `len(recorder.cams)`.
    fn camera_count(&self) -> usize;

    /// `_read_camera_attribute(recorder.cams[index], attr)`: the attribute
    /// value, or `None` when the read fails for any reason (unknown
    /// attribute, dead handle, index out of range).
    fn read_camera_attribute(&self, index: usize, attr: &str) -> Option<NodeValue>;

    /// `getattr(recorder, "excluded_serials", None)`.
    fn excluded_serials(&self) -> Option<BTreeSet<String>> {
        None
    }
}

/// `_read_camera_attribute` for a `simple_pyspin`-style handle: any error is
/// `None`. A building block for [`RecorderView`] implementations.
pub fn read_simple_cam_attribute<C: SimpleCamOps + ?Sized>(cam: &C, attr: &str) -> Option<NodeValue> {
    cam.get(attr).ok()
}

/// `_int_to_ipv4` (`h:548-552`): dotted quad of a 32-bit integer; `None`
/// outside `0..=0xFFFF_FFFF`.
pub fn int_to_ipv4(value: i64) -> Option<String> {
    u32::try_from(value).ok().map(|v| Ipv4Addr::from(v).to_string())
}

/// Python `isinstance(value, int)`: integers, and booleans as 0/1.
fn python_int(value: Option<&NodeValue>) -> Option<i64> {
    match value {
        Some(NodeValue::Int(v)) => Some(*v),
        Some(NodeValue::Bool(v)) => Some(i64::from(*v)),
        _ => None,
    }
}

/// `_snapshot_from_recorder` (`h:526-545`) over an attribute reader: a
/// [`DetectedCamera`] built from a handle the recorder holds. `None` when the
/// serial is unreadable or falsy.
pub fn snapshot_from_attributes(
    mut read: impl FnMut(&str) -> Option<NodeValue>,
) -> Option<DetectedCamera> {
    let serial = match read("DeviceSerialNumber")? {
        NodeValue::Str(s) if !s.is_empty() => s,
        NodeValue::Int(v) if v != 0 => v.to_string(),
        NodeValue::Float(v) if v != 0.0 => crate::models::pyfmt::float_repr(v),
        NodeValue::Bool(true) => "True".to_owned(),
        _ => return None,
    };
    let ip = python_int(read("GevCurrentIPAddress").as_ref()).and_then(int_to_ipv4);
    let link_speed_mbps =
        python_int(read("GevLinkSpeed").as_ref()).filter(|v| *v > 0).map(|v| v / 1_000_000);
    let link_throughput_bytes_per_sec = python_int(read("DeviceLinkThroughputLimit").as_ref());
    Some(DetectedCamera { serial, ip, link_speed_mbps, link_throughput_bytes_per_sec })
}

/// [`snapshot_from_attributes`] for camera `index` of a recorder.
pub fn snapshot_from_recorder(recorder: &dyn RecorderView, index: usize) -> Option<DetectedCamera> {
    snapshot_from_attributes(|attr| recorder.read_camera_attribute(index, attr))
}

/// `_read_tl_int` (`h:571-581`): an available, readable Integer node's value;
/// every failure is `None`.
fn read_tl_int<M: NodeMap>(node_map: &M, name: &str) -> Option<i64> {
    let node = node_map.node(name).ok()??;
    if node.interface_type() != InterfaceType::Integer {
        return None;
    }
    let mode = node.access_mode().ok()?;
    if !(mode.is_available() && mode.is_readable()) {
        return None;
    }
    node.get_value().ok()?.as_int()
}

/// `_read_tl_string` (`h:559-568`): an available, readable String node's
/// value; every failure is `None`.
fn read_tl_string<M: NodeMap>(node_map: &M, name: &str) -> Option<String> {
    let node = node_map.node(name).ok()??;
    if node.interface_type() != InterfaceType::String {
        return None;
    }
    let mode = node.access_mode().ok()?;
    if !(mode.is_available() && mode.is_readable()) {
        return None;
    }
    match node.get_value().ok()? {
        NodeValue::Str(text) => Some(text),
        _ => None,
    }
}

/// `":".join(f"{mac:012x}"[j:j+2] for j in range(0, 12, 2))`.
fn format_mac(mac: i64) -> String {
    let hex = if mac < 0 {
        format!("-{:011x}", mac.unsigned_abs())
    } else {
        format!("{mac:012x}")
    };
    let chars: Vec<char> = hex.chars().take(12).collect();
    chars.chunks(2).map(|pair| pair.iter().collect::<String>()).collect::<Vec<_>>().join(":")
}

/// `_default_wrong_subnet_enumerator` (`h:584-650`): the cameras each GigE
/// interface lists as "incompatible devices" (visible, but on another
/// subnet), read from interface TL nodes without `Init`.
///
/// Per interface: read `IncompatibleDeviceCount`; for each index write
/// `IncompatibleDeviceSelector` and read the MAC, IP and model. Those
/// selector writes are the only writes of the health checks. An SDK error
/// outside the guarded reads aborts the whole enumeration, as in Python
/// (the caller then reports no wrong-subnet cameras).
pub fn spin_wrong_subnet_enumerator<S: SpinApi>(spin: &S) -> SpinResult<Vec<WrongSubnetCamera>> {
    let mut found = Vec::new();
    for iface in spin.interfaces()? {
        let tl_node_map = iface.tl_node_map()?;
        let Some(count_node) = tl_node_map.node("IncompatibleDeviceCount")? else {
            continue;
        };
        if count_node.interface_type() != InterfaceType::Integer {
            continue;
        }
        let mode = count_node.access_mode()?;
        if !(mode.is_available() && mode.is_readable()) {
            continue;
        }
        let count = count_node.get_value()?.as_int().unwrap_or(0);
        if count <= 0 {
            continue;
        }
        let Some(selector) = tl_node_map.node("IncompatibleDeviceSelector")? else {
            continue;
        };
        if selector.interface_type() != InterfaceType::Integer {
            continue;
        }
        let mode = selector.access_mode()?;
        if !(mode.is_available() && mode.is_writable()) {
            continue;
        }
        for idx in 0..count {
            selector.set_value(&NodeValue::Int(idx), true)?;
            let mac_int = read_tl_int(&tl_node_map, "IncompatibleGevDeviceMACAddress");
            let ip_int = read_tl_int(&tl_node_map, "IncompatibleGevDeviceIPAddress");
            let model = read_tl_string(&tl_node_map, "IncompatibleDeviceModelName");
            let Some(mac_int) = mac_int else {
                continue;
            };
            found.push(WrongSubnetCamera {
                mac: format_mac(mac_int),
                current_ip: ip_int.and_then(int_to_ipv4),
                model,
            });
        }
    }
    Ok(found)
}

/// `_default_camera_enumerator` (`h:653-701`): every camera a full GigE
/// discovery finds, described from its TL device nodemap.
///
/// The discovery is `system.GetCameras()` with PySpin's defaults, i.e.
/// [`Discover::PYSPIN_SYSTEM`] (`spinSystemGetCamerasEx(h, 1, 1, list)`), so
/// hot-plugged, removed and re-IP'd cameras show up exactly as in Python.
/// Read-only: no `Init`, no node write. The handles are dropped before
/// returning.
pub fn spin_camera_enumerator<S: SpinApi>(spin: &S) -> SpinResult<Vec<DetectedCamera>> {
    let mut detected = Vec::new();
    for cam in spin.cameras(Discover::PYSPIN_SYSTEM)? {
        let tl_node_map = cam.node_map(NodeMapKind::TlDevice)?;
        let Some(serial) = read_tl_string(&tl_node_map, "DeviceSerialNumber").filter(|s| !s.is_empty())
        else {
            continue;
        };
        let ip_int = read_tl_int(&tl_node_map, "GevDeviceIPAddress");
        let link_speed = read_tl_int(&tl_node_map, "GevDeviceLinkSpeed");
        detected.push(DetectedCamera {
            serial,
            ip: ip_int.and_then(int_to_ipv4),
            link_speed_mbps: link_speed.filter(|v| *v > 0).map(|v| v / 1_000_000),
            link_throughput_bytes_per_sec: None,
        });
    }
    Ok(detected)
}

/// The inputs of [`check_camera_reachability`].
pub struct CameraCheck<'a> {
    pub expected_serials: &'a [String],
    pub recorder: Option<&'a dyn RecorderView>,
    /// Default 1000.
    pub minimum_link_speed_mbps: i64,
    /// Report detected-but-unexpected cameras. Off by default: in network
    /// mode the subnet is shared with other lab setups.
    pub include_unexpected: bool,
    pub enumerator: &'a CameraEnumerator,
    pub excluded_serials: Option<&'a BTreeSet<String>>,
    /// The host interface's network; `None` skips the off-subnet check.
    pub host_interface_subnet: Option<Ipv4Network>,
    pub wrong_subnet_enumerator: Option<&'a WrongSubnetEnumerator>,
}

const WRONG_SUBNET_REMEDIATION: [&str; 2] = [
    "Click 'Force IP' on this camera's row to re-IP it onto the camera subnet.",
    "If Force IP fails, run `make reset` to power-cycle the camera.",
];

const THROUGHPUT_OUTLIER_REMEDIATION: [&str; 3] = [
    "Unplug and re-plug the camera's ethernet cable at both ends to force PHY renegotiation.",
    "If the issue returns within a session, swap the cable with a known-good one to rule out cable damage.",
    "If a fresh cable doesn't help, move the camera to a different switch port.",
];

const OFF_SUBNET_REMEDIATION: [&str; 3] = [
    "Run `python3 scripts/acquisition/force_camera_ips.py` \
     inside the test container to ForceIP affected cameras.",
    "Power-cycle the camera so it re-requests a DHCP lease.",
    "If this happens repeatedly, the camera's DHCP request is \
     racing the switch link-up; investigate dhcpd start order.",
];

/// `check_camera_reachability` (`h:704-1011`): which expected cameras are
/// reachable right now.
///
/// * With held handles (`recorder` has cameras): read them; no enumeration.
/// * Otherwise enumerate through `enumerator`.
/// * With neither held cameras nor expected serials: short-circuit with
///   `cameras_not_configured` (discovery would be slow and say nothing).
///
/// Wrong-subnet cameras are reported in every case, because that is how an
/// operator discovers them before any config is selected.
pub fn check_camera_reachability(check: &CameraCheck<'_>) -> CameraReachabilityReport {
    let expected: Vec<String> = check.expected_serials.to_vec();
    let held = check.recorder.filter(|r| r.camera_count() > 0);

    let mut wrong_subnet_findings = Vec::new();
    let mut wrong_subnet_list = Vec::new();
    if let Some(enumerate) = check.wrong_subnet_enumerator {
        wrong_subnet_list = enumerate().unwrap_or_default();
        for cam in &wrong_subnet_list {
            let current_ip = cam.current_ip.as_deref().filter(|ip| !ip.is_empty()).unwrap_or("unknown");
            wrong_subnet_findings.push(
                Finding::new(
                    Severity::Error,
                    "camera_wrong_subnet",
                    format!(
                        "Camera {} is visible to the GigE interface but \
                         on the wrong subnet (current IP {current_ip}).",
                        cam.mac
                    ),
                )
                .detail("mac", cam.mac.as_str())
                .detail("current_ip", cam.current_ip.as_deref())
                .detail("model", cam.model.as_deref())
                .remediation(&WRONG_SUBNET_REMEDIATION),
            );
        }
    }

    if held.is_none() && expected.is_empty() {
        let mut findings = wrong_subnet_findings;
        findings.push(Finding::new(
            Severity::Ok,
            "cameras_not_configured",
            "No camera config loaded — select a config to enable \
             camera reachability checks.",
        ));
        return CameraReachabilityReport {
            expected: Vec::new(),
            detected: Vec::new(),
            missing: Vec::new(),
            extra: Vec::new(),
            cameras: Vec::new(),
            enumerated: false,
            wrong_subnet: wrong_subnet_list,
            findings,
        };
    }

    let enumerated_fresh = held.is_none();
    let detected_cams: Vec<DetectedCamera> = match held {
        Some(recorder) => (0..recorder.camera_count())
            .filter_map(|index| snapshot_from_recorder(recorder, index))
            .collect(),
        None => match (check.enumerator)() {
            Ok(cams) => cams,
            Err(error) => {
                // The early return drops the wrong-subnet list, as in Python.
                return CameraReachabilityReport {
                    expected: expected.clone(),
                    detected: Vec::new(),
                    missing: expected.clone(),
                    extra: Vec::new(),
                    cameras: expected
                        .iter()
                        .map(|serial| CameraReachability {
                            last_error: Some(error.clone()),
                            ..CameraReachability::new(serial.as_str(), false, true)
                        })
                        .collect(),
                    enumerated: true,
                    wrong_subnet: Vec::new(),
                    findings: vec![Finding::new(
                        Severity::Error,
                        "camera_enumeration_failed",
                        "Could not enumerate cameras via PySpin.",
                    )
                    .detail("error", error)],
                };
            }
        },
    };

    // A dict keyed by serial: a repeated serial keeps the last snapshot.
    let detected_by_serial: BTreeMap<&str, &DetectedCamera> =
        detected_cams.iter().map(|cam| (cam.serial.as_str(), cam)).collect();
    let detected_serials: Vec<String> = detected_by_serial.keys().map(|s| (*s).to_owned()).collect();
    let expected_set: BTreeSet<&str> = expected.iter().map(String::as_str).collect();
    let detected_set: BTreeSet<&str> = detected_by_serial.keys().copied().collect();
    let missing: Vec<String> =
        expected_set.difference(&detected_set).map(|s| (*s).to_owned()).collect();
    let extra: Vec<String> =
        detected_set.difference(&expected_set).map(|s| (*s).to_owned()).collect();

    let excluded_set: BTreeSet<&str> =
        check.excluded_serials.map(|set| set.iter().map(String::as_str).collect()).unwrap_or_default();
    let all_serials: BTreeSet<&str> =
        expected_set.iter().chain(&detected_set).chain(&excluded_set).copied().collect();
    let cameras: Vec<CameraReachability> = all_serials
        .into_iter()
        .map(|serial| {
            let cam = detected_by_serial.get(serial);
            CameraReachability {
                serial: serial.to_owned(),
                detected: cam.is_some(),
                expected: expected_set.contains(serial),
                excluded: excluded_set.contains(serial),
                ip: cam.and_then(|c| c.ip.clone()),
                link_speed_mbps: cam.and_then(|c| c.link_speed_mbps),
                link_throughput_bytes_per_sec: cam.and_then(|c| c.link_throughput_bytes_per_sec),
                locked_by_other_process: false,
                last_error: None,
            }
        })
        .collect();

    let mut findings = Vec::new();
    for serial in &missing {
        findings.push(
            Finding::new(
                Severity::Warn,
                "camera_unreachable",
                format!("Camera {serial} is not reachable. Check its ethernet cable and power."),
            )
            .detail("serial", serial.as_str()),
        );
    }

    // When some expected cameras are missing, confirm which ones ARE working
    // so the operator can tell a per-camera issue from a system-wide one.
    if !missing.is_empty() {
        for cam in cameras.iter().filter(|c| c.detected && c.expected) {
            let speed_str = cam.link_speed_mbps.map_or_else(String::new, |s| format!(" at {s} Mbps"));
            findings.push(
                Finding::new(
                    Severity::Ok,
                    "camera_reachable",
                    format!("Camera {} is reachable{speed_str}.", cam.serial),
                )
                .detail("serial", cam.serial.as_str())
                .detail("ip", cam.ip.as_deref())
                .detail("link_speed_mbps", cam.link_speed_mbps),
            );
        }
    }

    if check.include_unexpected {
        for serial in &extra {
            findings.push(
                Finding::new(
                    Severity::Ok,
                    "unexpected_camera",
                    format!("Camera {serial} is on the network but not in the current config."),
                )
                .detail("serial", serial.as_str()),
            );
        }
    }

    let minimum = check.minimum_link_speed_mbps;
    for cam in &cameras {
        if let Some(speed) = cam.link_speed_mbps.filter(|s| cam.detected && *s < minimum) {
            findings.push(
                Finding::new(
                    Severity::Warn,
                    "camera_link_speed_low",
                    format!(
                        "Camera {} is negotiated at {speed} Mbps \
                         (expected ≥{minimum}). Check cable/switch.",
                        cam.serial
                    ),
                )
                .detail("serial", cam.serial.as_str())
                .detail("link_speed_mbps", speed),
            );
        }
    }

    // Throughput-outlier detector: DeviceLinkThroughputLimit is derived from
    // the link speed negotiated at Init, so a camera far below the others
    // most likely fell back to a slower link (e.g. 100 Mbps), even when
    // GevDeviceLinkSpeed still reports 1000. Fires below half the median.
    let mut throughputs: Vec<i64> = cameras
        .iter()
        .filter(|c| c.detected)
        .filter_map(|c| c.link_throughput_bytes_per_sec)
        .collect();
    if throughputs.len() >= 3 {
        throughputs.sort_unstable();
        let median = throughputs[throughputs.len() / 2];
        let threshold = median.div_euclid(2);
        let as_mbps = |bytes_per_sec: i64| (i128::from(bytes_per_sec) * 8).div_euclid(1_000_000);
        for cam in &cameras {
            let Some(throughput) =
                cam.link_throughput_bytes_per_sec.filter(|t| cam.detected && *t < threshold)
            else {
                continue;
            };
            findings.push(
                Finding::new(
                    Severity::Error,
                    "camera_throughput_outlier",
                    format!(
                        "Camera {} link is at ~{} Mbps \
                         (others at ~{} Mbps) — recordings unusable.",
                        cam.serial,
                        as_mbps(throughput),
                        as_mbps(median)
                    ),
                )
                .detail("serial", cam.serial.as_str())
                .detail("link_throughput_bytes_per_sec", throughput)
                .detail("median_throughput_bytes_per_sec", median)
                .remediation(&THROUGHPUT_OUTLIER_REMEDIATION),
            );
        }
    }

    // GigE Vision discovery is a link-local broadcast that crosses subnets,
    // so a camera with a stale persistent IP or a 169.254.x.x fallback still
    // enumerates; Init() would then fail with "wrong subnet" (-1015).
    if let Some(subnet) = check.host_interface_subnet {
        for cam in cameras.iter().filter(|c| c.detected) {
            let Some(ip) = cam.ip.as_deref() else {
                continue;
            };
            let Ok(address) = ip.parse::<Ipv4Addr>() else {
                continue;
            };
            if subnet.contains(address) {
                continue;
            }
            findings.push(
                Finding::new(
                    Severity::Error,
                    "camera_off_subnet",
                    format!(
                        "Camera {} has IP {ip}, not on \
                         the host subnet {subnet}. Init() will \
                         fail with 'wrong subnet'.",
                        cam.serial
                    ),
                )
                .detail("serial", cam.serial.as_str())
                .detail("camera_ip", ip)
                .detail("host_subnet", subnet.to_string())
                .remediation(&OFF_SUBNET_REMEDIATION),
            );
        }
    }

    if missing.is_empty() && !expected.is_empty() {
        findings.push(Finding::new(
            Severity::Ok,
            "cameras_ok",
            format!("All {} expected cameras are reachable.", expected.len()),
        ));
    }

    findings.extend(wrong_subnet_findings);

    if findings.is_empty() {
        findings.push(Finding::new(
            Severity::Ok,
            "cameras_ok",
            "Camera reachability check complete.",
        ));
    }

    CameraReachabilityReport {
        expected,
        detected: detected_serials,
        missing,
        extra,
        cameras,
        enumerated: enumerated_fresh,
        wrong_subnet: wrong_subnet_list,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ToJson;

    fn detected(serial: &str, ip: Option<&str>, speed: Option<i64>, tput: Option<i64>) -> DetectedCamera {
        DetectedCamera {
            serial: serial.to_owned(),
            ip: ip.map(str::to_owned),
            link_speed_mbps: speed,
            link_throughput_bytes_per_sec: tput,
        }
    }

    /// Optional inputs of a test check; the rest are the Python defaults.
    #[derive(Default)]
    struct Opts<'a> {
        recorder: Option<&'a dyn RecorderView>,
        excluded: Option<&'a BTreeSet<String>>,
        subnet: Option<Ipv4Network>,
        wrong_subnet: Option<&'a WrongSubnetEnumerator>,
    }

    fn run(expected: &[&str], cams: Vec<DetectedCamera>, opts: Opts<'_>) -> CameraReachabilityReport {
        let expected: Vec<String> = expected.iter().map(|s| (*s).to_owned()).collect();
        let enumerator: Box<CameraEnumerator> = Box::new(move || Ok(cams.clone()));
        check_camera_reachability(&CameraCheck {
            expected_serials: &expected,
            recorder: opts.recorder,
            minimum_link_speed_mbps: 1000,
            include_unexpected: false,
            enumerator: &*enumerator,
            excluded_serials: opts.excluded,
            host_interface_subnet: opts.subnet,
            wrong_subnet_enumerator: opts.wrong_subnet,
        })
    }

    fn codes(report: &CameraReachabilityReport) -> Vec<&str> {
        report.findings.iter().map(|f| f.code.as_str()).collect()
    }

    #[test]
    fn ipv4_and_mac_formatting() {
        assert_eq!(int_to_ipv4(3_232_235_826).as_deref(), Some("192.168.1.50"));
        assert_eq!(int_to_ipv4(0).as_deref(), Some("0.0.0.0"));
        assert_eq!(int_to_ipv4(0xFFFF_FFFF).as_deref(), Some("255.255.255.255"));
        assert_eq!(int_to_ipv4(-1), None);
        assert_eq!(int_to_ipv4(0x1_0000_0000), None);
        assert_eq!(format_mac(0xaabb_ccdd_eeff), "aa:bb:cc:dd:ee:ff");
        assert_eq!(format_mac(0x2c_dda3), "00:00:00:2c:dd:a3");
        assert_eq!(format_mac(0), "00:00:00:00:00:00");
        // f"{-1:012x}" is "-00000000001".
        assert_eq!(format_mac(-1), "-0:00:00:00:00:01");
        // More than 12 hex digits: Python keeps the first 12.
        assert_eq!(format_mac(0x1_aabb_ccdd_eeff), "1a:ab:bc:cd:de:ef");
    }

    #[test]
    fn snapshot_type_rules_follow_python() {
        let read = |serial: Option<NodeValue>, ip: Option<NodeValue>, speed: Option<NodeValue>, tput: Option<NodeValue>| {
            snapshot_from_attributes(move |attr| match attr {
                "DeviceSerialNumber" => serial.clone(),
                "GevCurrentIPAddress" => ip.clone(),
                "GevLinkSpeed" => speed.clone(),
                "DeviceLinkThroughputLimit" => tput.clone(),
                other => panic!("unexpected attribute {other}"),
            })
        };
        assert_eq!(read(None, None, None, None), None);
        assert_eq!(read(Some("".into()), None, None, None), None);
        assert_eq!(read(Some(0_i64.into()), None, None, None), None);
        let s = read(
            Some("22315678".into()),
            Some(3_232_235_826_i64.into()),
            Some(1_000_000_000_i64.into()),
            Some(125_000_000_i64.into()),
        )
        .unwrap();
        assert_eq!(s, detected("22315678", Some("192.168.1.50"), Some(1000), Some(125_000_000)));
        // Non-integers are ignored; zero or negative link speed is unknown.
        let s = read(Some(42_i64.into()), Some(1.5.into()), Some(0_i64.into()), Some("x".into())).unwrap();
        assert_eq!(s, detected("42", None, None, None));
        let s = read(Some("1".into()), Some((-1_i64).into()), Some(999_999_i64.into()), None).unwrap();
        assert_eq!(s, detected("1", None, Some(0), None));
    }

    #[test]
    fn missing_and_reachable_messages() {
        let cams = vec![detected("111", Some("192.168.1.51"), Some(1000), None), detected("333", None, None, None)];
        let r = run(&["111", "222", "333"], cams, Opts::default());
        assert_eq!(codes(&r), ["camera_unreachable", "camera_reachable", "camera_reachable"]);
        assert_eq!(
            r.findings[0].to_json(),
            "{\"level\":\"warn\",\"code\":\"camera_unreachable\",\"message\":\"Camera 222 is not reachable. \
             Check its ethernet cable and power.\",\"details\":{\"serial\":\"222\"},\"remediation\":null}"
        );
        assert_eq!(
            r.findings[1].to_json(),
            "{\"level\":\"ok\",\"code\":\"camera_reachable\",\"message\":\"Camera 111 is reachable at 1000 \
             Mbps.\",\"details\":{\"serial\":\"111\",\"ip\":\"192.168.1.51\",\"link_speed_mbps\":1000},\
             \"remediation\":null}"
        );
        assert_eq!(r.findings[2].message, "Camera 333 is reachable.");
        assert_eq!(r.missing, ["222"]);
        assert!(r.enumerated);
    }

    #[test]
    fn excluded_serials_get_rows_and_duplicates_keep_the_last() {
        let cams = vec![detected("111", None, Some(100), None), detected("111", None, Some(1000), None)];
        let excluded: BTreeSet<String> = ["999".to_owned(), "111".to_owned()].into();
        let r = run(&["111"], cams, Opts { excluded: Some(&excluded), ..Opts::default() });
        assert_eq!(codes(&r), ["cameras_ok"]);
        assert_eq!(r.cameras.len(), 2);
        assert!(r.cameras[0].excluded && r.cameras[0].detected);
        assert_eq!(r.cameras[0].link_speed_mbps, Some(1000));
        assert_eq!(
            r.cameras[1].to_json(),
            r#"{"serial":"999","detected":false,"expected":false,"excluded":true,"ip":null,"link_speed_mbps":null,"link_throughput_bytes_per_sec":null,"locked_by_other_process":false,"last_error":null}"#
        );
    }

    #[test]
    fn only_unexpected_cameras_completes_quietly() {
        // Held cameras, nothing expected, nothing wrong: the generic summary.
        struct Held;
        impl RecorderView for Held {
            fn camera_count(&self) -> usize {
                1
            }
            fn read_camera_attribute(&self, index: usize, attr: &str) -> Option<NodeValue> {
                assert_eq!(index, 0);
                (attr == "DeviceSerialNumber").then(|| "555".into())
            }
        }
        let r = run(&[], vec![], Opts { recorder: Some(&Held), ..Opts::default() });
        assert_eq!(codes(&r), ["cameras_ok"]);
        assert_eq!(r.findings[0].message, "Camera reachability check complete.");
        assert_eq!(r.extra, ["555"]);
        assert!(!r.enumerated);
    }

    #[test]
    fn wrong_subnet_with_unknown_ip_and_failing_enumerator() {
        let wrong: Box<WrongSubnetEnumerator> = Box::new(|| {
            Ok(vec![WrongSubnetCamera { mac: "aa:bb:cc:dd:ee:ff".into(), current_ip: None, model: None }])
        });
        let opts = Opts { wrong_subnet: Some(&*wrong), ..Opts::default() };
        let r = run(&["111"], vec![detected("111", None, None, None)], opts);
        assert_eq!(codes(&r), ["cameras_ok", "camera_wrong_subnet"]);
        assert_eq!(
            r.findings[1].to_json(),
            "{\"level\":\"error\",\"code\":\"camera_wrong_subnet\",\"message\":\"Camera aa:bb:cc:dd:ee:ff is \
             visible to the GigE interface but on the wrong subnet (current IP unknown).\",\"details\":\
             {\"mac\":\"aa:bb:cc:dd:ee:ff\",\"current_ip\":null,\"model\":null},\"remediation\":[\"Click \
             'Force IP' on this camera's row to re-IP it onto the camera subnet.\",\"If Force IP fails, run \
             `make reset` to power-cycle the camera.\"]}"
        );
        let failing: Box<WrongSubnetEnumerator> = Box::new(|| Err("boom".into()));
        let opts = Opts { wrong_subnet: Some(&*failing), ..Opts::default() };
        let r = run(&["111"], vec![detected("111", None, None, None)], opts);
        assert_eq!(codes(&r), ["cameras_ok"]);
        assert!(r.wrong_subnet.is_empty());
    }

    #[test]
    fn off_subnet_ignores_unparseable_addresses() {
        let cams = vec![
            detected("111", Some("169.254.7.7"), None, None),
            detected("222", Some("not-an-ip"), None, None),
            detected("333", Some("192.168.1.9"), None, None),
        ];
        let opts = Opts { subnet: Ipv4Network::parse("192.168.1.0/24"), ..Opts::default() };
        let r = run(&["111", "222", "333"], cams, opts);
        assert_eq!(codes(&r), ["camera_off_subnet", "cameras_ok"]);
        assert_eq!(
            r.findings[0].message,
            "Camera 111 has IP 169.254.7.7, not on the host subnet 192.168.1.0/24. Init() will fail with \
             'wrong subnet'."
        );
    }
}
