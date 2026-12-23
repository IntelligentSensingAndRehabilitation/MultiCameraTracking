//! Shared test support: fixture loading, scripted health sources, a fake
//! recorder and a counting, hardware-free `SpinApi`.
//!
//! Nothing here opens a socket, loads a vendor library or touches a camera.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use chrono::{DateTime, Utc};
use serde_json::Value;

use health::cameras::RecorderView;
use health::config::HealthConfig;
use health::host_network::{Ipv4Network, LinkState};
use health::models::{
    CameraReachability, CameraReachabilityReport, DeploymentMode, DetectedCamera, DetailValue,
    DhcpServerStatus, Finding, HealthCheckReport, HostNetworkStatus, PowerStatus, Severity,
    WrongSubnetCamera,
};
use health::run::HealthSources;
use spin_api::NodeValue;

pub mod fake_spin;
pub mod replay;

/// `rust_acquisition/`.
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("workspace root")
}

/// Parse a JSON file.
pub fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Compact JSON with the document's key order: the bytes pydantic-core
/// writes for the same data.
pub fn compact(value: &Value) -> String {
    serde_json::to_string(value).expect("serialise")
}

/// `{"$datetime": "..."}` or a bare ISO string, as UTC.
pub fn datetime(value: &Value) -> DateTime<Utc> {
    let text = value.get("$datetime").unwrap_or(value).as_str().expect("datetime text");
    DateTime::parse_from_rfc3339(text).unwrap_or_else(|e| panic!("{text}: {e}")).with_timezone(&Utc)
}

pub fn opt_str(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

pub fn str_list(value: &Value) -> Vec<String> {
    value.as_array().expect("list").iter().map(|v| v.as_str().expect("string").to_owned()).collect()
}

/// Write `text` at `path` (creating parents) with the given mtime.
pub fn write_with_mtime(path: &Path, text: &str, mtime: DateTime<Utc>) {
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    std::fs::write(path, text).expect("write");
    set_mtime(path, mtime);
}

pub fn set_mtime(path: &Path, mtime: DateTime<Utc>) {
    let file = if path.is_dir() {
        std::fs::File::open(path)
    } else {
        std::fs::File::options().write(true).open(path)
    }
    .expect("open");
    file.set_modified(SystemTime::from(mtime)).expect("set mtime");
}

pub fn seconds(s: f64) -> chrono::Duration {
    chrono::Duration::microseconds((s * 1e6).round() as i64)
}

// ---------------------------------------------------------------------------
// Models from JSON (the inverse of `ToJson`, for fixtures that pass reports in)
// ---------------------------------------------------------------------------

pub fn detected_camera(v: &Value) -> DetectedCamera {
    DetectedCamera {
        serial: v["serial"].as_str().expect("serial").to_owned(),
        ip: v.get("ip").and_then(opt_str),
        link_speed_mbps: v.get("link_speed_mbps").and_then(Value::as_i64),
        link_throughput_bytes_per_sec: v.get("link_throughput_bytes_per_sec").and_then(Value::as_i64),
    }
}

pub fn wrong_subnet_camera(v: &Value) -> WrongSubnetCamera {
    WrongSubnetCamera {
        mac: v["mac"].as_str().expect("mac").to_owned(),
        current_ip: v.get("current_ip").and_then(opt_str),
        model: v.get("model").and_then(opt_str),
    }
}

pub fn link_state(v: &Value) -> LinkState {
    LinkState {
        present: v["present"].as_bool().expect("present"),
        carrier: v["carrier"].as_bool(),
        mtu: v["mtu"].as_i64(),
    }
}

pub fn finding(v: &Value) -> Finding {
    Finding {
        level: Severity::parse(v["level"].as_str().expect("level")).expect("severity"),
        code: v["code"].as_str().expect("code").to_owned(),
        message: v["message"].as_str().expect("message").to_owned(),
        details: v["details"]
            .as_object()
            .expect("details")
            .iter()
            .map(|(k, v)| {
                let value = match v {
                    Value::Null => DetailValue::Null,
                    Value::Bool(b) => DetailValue::Bool(*b),
                    Value::Number(n) => DetailValue::Int(n.as_i64().expect("integer detail")),
                    Value::String(s) => DetailValue::Str(s.clone()),
                    other => panic!("unsupported detail {other}"),
                };
                (k.clone(), value)
            })
            .collect(),
        remediation: v["remediation"].as_array().map(|_| str_list(&v["remediation"])),
    }
}

fn findings(v: &Value) -> Vec<Finding> {
    v.as_array().expect("findings").iter().map(finding).collect()
}

pub fn report(v: &Value) -> HealthCheckReport {
    let dhcp = &v["dhcp"];
    let cameras = &v["cameras"];
    let host = &v["host_network"];
    let power = &v["power"];
    HealthCheckReport {
        generated_at: datetime(&v["generated_at"]),
        deployment_mode: DeploymentMode::parse(v["deployment_mode"].as_str().expect("mode")).expect("mode"),
        overall: Severity::parse(v["overall"].as_str().expect("overall")).expect("severity"),
        dhcp: DhcpServerStatus {
            applicable: dhcp["applicable"].as_bool().expect("applicable"),
            service_active: dhcp["service_active"].as_bool(),
            lease_file_path: opt_str(&dhcp["lease_file_path"]),
            lease_count: dhcp["lease_count"].as_i64().expect("lease_count"),
            interface_ip: opt_str(&dhcp["interface_ip"]),
            findings: findings(&dhcp["findings"]),
        },
        cameras: CameraReachabilityReport {
            expected: str_list(&cameras["expected"]),
            detected: str_list(&cameras["detected"]),
            missing: str_list(&cameras["missing"]),
            extra: str_list(&cameras["extra"]),
            cameras: cameras["cameras"]
                .as_array()
                .expect("cameras")
                .iter()
                .map(|c| CameraReachability {
                    serial: c["serial"].as_str().expect("serial").to_owned(),
                    detected: c["detected"].as_bool().expect("detected"),
                    expected: c["expected"].as_bool().expect("expected"),
                    excluded: c["excluded"].as_bool().expect("excluded"),
                    ip: opt_str(&c["ip"]),
                    link_speed_mbps: c["link_speed_mbps"].as_i64(),
                    link_throughput_bytes_per_sec: c["link_throughput_bytes_per_sec"].as_i64(),
                    locked_by_other_process: c["locked_by_other_process"].as_bool().expect("locked"),
                    last_error: opt_str(&c["last_error"]),
                })
                .collect(),
            enumerated: cameras["enumerated"].as_bool().expect("enumerated"),
            wrong_subnet: cameras["wrong_subnet"].as_array().expect("ws").iter().map(wrong_subnet_camera).collect(),
            findings: findings(&cameras["findings"]),
        },
        host_network: HostNetworkStatus {
            interface: host["interface"].as_str().expect("interface").to_owned(),
            interface_present: host["interface_present"].as_bool().expect("present"),
            carrier_up: host["carrier_up"].as_bool(),
            mtu: host["mtu"].as_i64(),
            expected_mtu: host["expected_mtu"].as_i64().expect("expected_mtu"),
            rmem_max: host["rmem_max"].as_i64(),
            expected_rmem_max: host["expected_rmem_max"].as_i64().expect("expected_rmem_max"),
            findings: findings(&host["findings"]),
        },
        power: PowerStatus {
            ac_online: power["ac_online"].as_bool(),
            battery_percent: power["battery_percent"].as_i64(),
            power_profile: opt_str(&power["power_profile"]),
            findings: findings(&power["findings"]),
        },
        recording_state: v["recording_state"].as_str().expect("recording_state").to_owned(),
        findings: findings(&v["findings"]),
    }
}

/// A `HealthConfig` from its JSON dump, with `<tmp>` in the lease path
/// replaced by `tmp`.
pub fn config(v: &Value, tmp: &Path) -> HealthConfig {
    let f = |key: &str| v[key].as_f64().unwrap_or_else(|| panic!("{key}"));
    HealthConfig {
        deployment_mode: DeploymentMode::parse(v["deployment_mode"].as_str().expect("mode")).expect("mode"),
        network_interface: v["network_interface"].as_str().expect("iface").to_owned(),
        dhcp_lease_file: untoken(v["dhcp_lease_file"].as_str().expect("lease"), tmp).into(),
        dhcp_expected_interface_ip: v["dhcp_expected_interface_ip"].as_str().expect("ip").to_owned(),
        cache_ttl_s: f("cache_ttl_s"),
        dhcp_timeout_s: f("dhcp_timeout_s"),
        camera_timeout_s: f("camera_timeout_s"),
        host_network_timeout_s: f("host_network_timeout_s"),
        total_timeout_s: f("total_timeout_s"),
        idle_poll_s: f("idle_poll_s"),
        inter_trial_health_check: v["inter_trial_health_check"].as_bool().expect("bool"),
        preflight_camera_check: v["preflight_camera_check"].as_bool().expect("bool"),
        minimum_link_speed_mbps: v["minimum_link_speed_mbps"].as_i64().expect("int"),
    }
}

pub const TMP_TOKEN: &str = "<tmp>";

/// Replace the `<tmp>` token with the scratch directory.
pub fn untoken(text: &str, tmp: &Path) -> String {
    text.replace(TMP_TOKEN, &tmp.to_string_lossy())
}

/// Replace the scratch directory with `token` (the inverse, for results).
pub fn retoken(text: &str, tmp: &Path, token: &str) -> String {
    text.replace(&*tmp.to_string_lossy(), token)
}

// ---------------------------------------------------------------------------
// Fake recorder
// ---------------------------------------------------------------------------

/// One readable attribute or a failing read.
pub type CamAttrs = BTreeMap<String, NodeValue>;

/// A recorder holding fake camera handles. An attribute missing from a
/// camera's map is unreadable (the read "raises").
#[derive(Default)]
pub struct FakeRecorder {
    pub cams: Mutex<Vec<CamAttrs>>,
    pub excluded: Mutex<Option<BTreeSet<String>>>,
    pub reads: AtomicUsize,
}

impl FakeRecorder {
    pub fn new(cams: Vec<CamAttrs>) -> Self {
        Self { cams: Mutex::new(cams), ..Self::default() }
    }

    /// The exporter's camera encoding: per attribute `{"int"|"str"|"bool"|
    /// "float": v}`, `{"none": true}` or `{"unreadable": class}`.
    pub fn cam_from_case(cam: &Value) -> CamAttrs {
        let mut attrs = CamAttrs::new();
        for (name, spec) in cam.as_object().expect("cam") {
            let (kind, value) = spec.as_object().expect("attr").iter().next().expect("one key");
            let value = match kind.as_str() {
                "int" => NodeValue::Int(value.as_i64().expect("int")),
                "str" => NodeValue::Str(value.as_str().expect("str").to_owned()),
                "bool" => NodeValue::Bool(value.as_bool().expect("bool")),
                "float" => NodeValue::Float(value.as_f64().expect("float")),
                // `None` and a raising read both end as "no value".
                "none" | "unreadable" => continue,
                other => panic!("unknown attribute encoding {other}"),
            };
            attrs.insert(name.clone(), value);
        }
        attrs
    }

    /// The stub scenarios' camera spec: `{serial, ip?, link_speed?, throughput?}`.
    pub fn cam_from_scenario(cam: &Value) -> CamAttrs {
        let mut attrs = CamAttrs::new();
        if let Some(serial) = cam.get("serial").and_then(Value::as_str) {
            attrs.insert("DeviceSerialNumber".into(), serial.into());
        }
        if let Some(ip) = cam.get("ip").and_then(Value::as_str) {
            let ip: std::net::Ipv4Addr = ip.parse().expect("ip");
            attrs.insert("GevCurrentIPAddress".into(), NodeValue::Int(i64::from(u32::from(ip))));
        }
        if let Some(speed) = cam.get("link_speed").and_then(Value::as_i64) {
            attrs.insert("GevLinkSpeed".into(), NodeValue::Int(speed));
        }
        if let Some(throughput) = cam.get("throughput").and_then(Value::as_i64) {
            attrs.insert("DeviceLinkThroughputLimit".into(), NodeValue::Int(throughput));
        }
        attrs
    }
}

impl RecorderView for FakeRecorder {
    fn camera_count(&self) -> usize {
        self.cams.lock().unwrap().len()
    }

    fn read_camera_attribute(&self, index: usize, attr: &str) -> Option<NodeValue> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.cams.lock().unwrap().get(index)?.get(attr).cloned()
    }

    fn excluded_serials(&self) -> Option<BTreeSet<String>> {
        self.excluded.lock().unwrap().clone()
    }
}

// ---------------------------------------------------------------------------
// Scripted sources (the exporter's `sources` section)
// ---------------------------------------------------------------------------

/// The recorded calls of every source role, consumed in order.
pub struct Scripts {
    calls: Mutex<BTreeMap<String, VecDeque<Value>>>,
    problems: Mutex<Vec<String>>,
}

pub const ROLES: [&str; 9] = [
    "ip_addr_runner",
    "camera_enumerator",
    "wrong_subnet_enumerator",
    "host_interface_network",
    "link_state",
    "sysctl_int",
    "ac_online",
    "battery_percent",
    "power_profile",
];

impl Scripts {
    pub fn new(sources: &Value) -> Arc<Self> {
        let mut calls = BTreeMap::new();
        for (role, list) in sources.as_object().expect("sources") {
            assert!(ROLES.contains(&role.as_str()), "unknown source role {role}");
            calls.insert(role.clone(), list.as_array().expect("calls").iter().cloned().collect());
        }
        Arc::new(Self { calls: Mutex::new(calls), problems: Mutex::new(Vec::new()) })
    }

    /// The next recorded call of `role`; its arguments must equal `args`.
    /// A call the recording does not contain is a failure (recorded, and
    /// reported by [`Scripts::finish`]), answered with `null`.
    fn next(&self, role: &str, args: Value) -> Value {
        let call = self.calls.lock().unwrap().get_mut(role).and_then(VecDeque::pop_front);
        let Some(call) = call else {
            self.problems.lock().unwrap().push(format!("unexpected call of {role}{args}"));
            return serde_json::json!({"returns": null});
        };
        if let Some(delay_s) = call.get("delay_s").and_then(Value::as_f64) {
            // A slow source: the lock is not held while it sleeps.
            std::thread::sleep(std::time::Duration::from_secs_f64(delay_s));
        }
        if call["args"] != args {
            self.problems
                .lock()
                .unwrap()
                .push(format!("{role} called with {args}, recorded {}", call["args"]));
        }
        call
    }

    /// Every recorded call was made, none was unexpected, arguments matched.
    pub fn finish(&self) -> Result<(), String> {
        let mut problems = self.problems.lock().unwrap().clone();
        for (role, left) in self.calls.lock().unwrap().iter() {
            // `optional` calls sit behind a source that outlives its check's
            // timeout; the oracle may or may not have reached them either.
            let left = left.iter().filter(|c| c.get("optional").and_then(Value::as_bool) != Some(true)).count();
            if left > 0 {
                problems.push(format!("{left} recorded call(s) of {role} were not made"));
            }
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("; "))
        }
    }

    /// Sources that replay this script.
    pub fn sources(self: &Arc<Self>) -> HealthSources {
        fn raised(call: &Value) -> Option<String> {
            call.get("raises").map(|r| r["text"].as_str().expect("text").to_owned())
        }
        let s = self.clone();
        let ip_addr_runner = move |iface: &str| {
            let call = s.next("ip_addr_runner", serde_json::json!([iface]));
            match raised(&call) {
                Some(text) => Err(text),
                None => Ok(call["returns"].as_str().unwrap_or_default().to_owned()),
            }
        };
        let s = self.clone();
        let camera_enumerator = move || {
            let call = s.next("camera_enumerator", serde_json::json!([]));
            match raised(&call) {
                Some(text) => Err(text),
                None => Ok(call["returns"].as_array().map(|l| l.iter().map(detected_camera).collect()).unwrap_or_default()),
            }
        };
        let s = self.clone();
        let wrong_subnet_enumerator = move || {
            let call = s.next("wrong_subnet_enumerator", serde_json::json!([]));
            match raised(&call) {
                Some(text) => Err(text),
                None => Ok(call["returns"].as_array().map(|l| l.iter().map(wrong_subnet_camera).collect()).unwrap_or_default()),
            }
        };
        let s = self.clone();
        let host_interface_network = move |iface: &str| {
            let call = s.next("host_interface_network", serde_json::json!([iface]));
            call["returns"].as_str().map(|net| Ipv4Network::parse(net).expect("network"))
        };
        let s = self.clone();
        let link = move |iface: &str| {
            let call = s.next("link_state", serde_json::json!([iface]));
            if call["returns"].is_null() {
                LinkState::ABSENT
            } else {
                link_state(&call["returns"])
            }
        };
        let s = self.clone();
        let sysctl_int = move |key: &str| s.next("sysctl_int", serde_json::json!([key]))["returns"].as_i64();
        let s = self.clone();
        let ac_online = move || s.next("ac_online", serde_json::json!([]))["returns"].as_bool();
        let s = self.clone();
        let battery_percent = move || s.next("battery_percent", serde_json::json!([]))["returns"].as_i64();
        let s = self.clone();
        let power_profile = move || opt_str(&s.next("power_profile", serde_json::json!([]))["returns"]);
        HealthSources {
            ip_addr_runner: Arc::new(ip_addr_runner),
            camera_enumerator: Arc::new(camera_enumerator),
            wrong_subnet_enumerator: Arc::new(wrong_subnet_enumerator),
            host_interface_network: Arc::new(host_interface_network),
            link_state: Arc::new(link),
            sysctl_int: Arc::new(sysctl_int),
            ac_online: Arc::new(ac_online),
            battery_percent: Arc::new(battery_percent),
            power_profile: Arc::new(power_profile),
        }
    }
}

// ---------------------------------------------------------------------------
// Server-state stand-ins (the stub scenarios' vocabulary)
// ---------------------------------------------------------------------------

/// The server state the health routes and the poller read.
#[derive(Default)]
pub struct TestContext {
    pub status: Mutex<Option<String>>,
    pub expected: Mutex<Vec<String>>,
    pub recorder: Mutex<Option<Arc<FakeRecorder>>>,
}

impl TestContext {
    pub fn new(status: Option<&str>, expected: &[&str], recorder: Option<Arc<FakeRecorder>>) -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(status.map(str::to_owned)),
            expected: Mutex::new(expected.iter().map(|s| (*s).to_owned()).collect()),
            recorder: Mutex::new(recorder),
        })
    }

    pub fn set_status(&self, status: Option<&str>) {
        *self.status.lock().unwrap() = status.map(str::to_owned);
    }
}

impl health::run::HealthContext for TestContext {
    fn recording_status(&self) -> Option<String> {
        self.status.lock().unwrap().clone()
    }
    fn expected_serials(&self) -> Vec<String> {
        self.expected.lock().unwrap().clone()
    }
    fn recorder(&self) -> Option<Arc<dyn RecorderView>> {
        self.recorder.lock().unwrap().clone().map(|r| r as Arc<dyn RecorderView>)
    }
}

/// Health data sources in the stub scenarios' format
/// (`fixtures/stub_scenarios/README.md`, section `health`): `ip_addr`,
/// `host_subnet`, `link_state`, `rmem_max`, `power`, `enumerated`,
/// `wrong_subnet`. A `control` step updates the top-level keys.
pub struct ScenarioHealth {
    pub state: Mutex<serde_json::Map<String, Value>>,
    pub enumerator_calls: AtomicUsize,
    pub wrong_subnet_calls: AtomicUsize,
}

impl ScenarioHealth {
    /// `_lib.yaml` `health.default` (the all-green laptop deployment),
    /// without the lease file, which lives on disk.
    pub fn all_green() -> Arc<Self> {
        let state = serde_json::json!({
            "ip_addr": "    inet 192.168.1.1/24",
            "host_subnet": "192.168.1.0/24",
            "link_state": {"present": true, "carrier": true, "mtu": 9000},
            "rmem_max": 10_000_000,
            "power": {"ac_online": true, "battery_percent": null, "power_profile": "performance"},
            "enumerated": [],
            "wrong_subnet": [],
        });
        Arc::new(Self {
            state: Mutex::new(state.as_object().expect("object").clone()),
            enumerator_calls: AtomicUsize::new(0),
            wrong_subnet_calls: AtomicUsize::new(0),
        })
    }

    /// `self.health.update(value)`: a shallow update.
    pub fn update(&self, value: &Value) {
        let mut state = self.state.lock().unwrap();
        for (k, v) in value.as_object().expect("health update") {
            state.insert(k.clone(), v.clone());
        }
    }

    fn get(&self, key: &str) -> Value {
        self.state.lock().unwrap().get(key).cloned().unwrap_or(Value::Null)
    }

    pub fn sources(self: &Arc<Self>) -> HealthSources {
        fn raised(v: &Value) -> Option<String> {
            v.get("raise").map(|r| r["text"].as_str().expect("text").to_owned())
        }
        let (s1, s2, s3, s4, s5, s6, s7, s8, s9) = (
            self.clone(),
            self.clone(),
            self.clone(),
            self.clone(),
            self.clone(),
            self.clone(),
            self.clone(),
            self.clone(),
            self.clone(),
        );
        let power = |s: &Arc<Self>, key: &str| s.get("power").get(key).cloned().unwrap_or(Value::Null);
        HealthSources {
            ip_addr_runner: Arc::new(move |_iface| {
                let src = s1.get("ip_addr");
                match raised(&src) {
                    Some(text) => Err(text),
                    None => Ok(src.as_str().unwrap_or_default().to_owned()),
                }
            }),
            host_interface_network: Arc::new(move |_iface| {
                s2.get("host_subnet").as_str().map(|net| Ipv4Network::parse(net).expect("network"))
            }),
            camera_enumerator: Arc::new(move || {
                s3.enumerator_calls.fetch_add(1, Ordering::SeqCst);
                let src = s3.get("enumerated");
                match raised(&src) {
                    Some(text) => Err(text),
                    None => Ok(src.as_array().map(|l| l.iter().map(detected_camera).collect()).unwrap_or_default()),
                }
            }),
            wrong_subnet_enumerator: Arc::new(move || {
                s4.wrong_subnet_calls.fetch_add(1, Ordering::SeqCst);
                Ok(s4
                    .get("wrong_subnet")
                    .as_array()
                    .map(|l| l.iter().map(wrong_subnet_camera).collect())
                    .unwrap_or_default())
            }),
            link_state: Arc::new(move |_iface| {
                let src = s5.get("link_state");
                if src.is_null() {
                    LinkState::ABSENT
                } else {
                    link_state(&src)
                }
            }),
            sysctl_int: Arc::new(move |key| {
                if key == "net.core.rmem_max" {
                    s6.get("rmem_max").as_i64()
                } else {
                    None
                }
            }),
            ac_online: Arc::new(move || power(&s7, "ac_online").as_bool()),
            battery_percent: Arc::new(move || power(&s8, "battery_percent").as_i64()),
            power_profile: Arc::new(move || opt_str(&power(&s9, "power_profile"))),
        }
    }
}

/// The default lease file text of the stub scenarios (two live leases).
pub const SCENARIO_LEASES: &str = "lease 192.168.1.51 {\n  ends 1 2099/01/01 12:00:00;\n}\nlease 192.168.1.52 {\n  ends 1 2099/01/01 12:00:00;\n}\n";

/// `_lib.yaml` `cams.two` as held handles.
pub fn scenario_cams_two() -> Vec<CamAttrs> {
    [("20000001", "192.168.1.51"), ("20000002", "192.168.1.52")]
        .iter()
        .map(|(serial, ip)| {
            FakeRecorder::cam_from_scenario(&serde_json::json!({
                "serial": serial, "ip": ip, "link_speed": 1_000_000_000_i64, "throughput": 125_000_000,
            }))
        })
        .collect()
}
