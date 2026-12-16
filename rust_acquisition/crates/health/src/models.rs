//! The health report models of `health.py:29-149` and their JSON form.
//!
//! Each model is the pydantic model of the same name, field for field and in
//! the same order. [`ToJson::to_json`] produces the bytes of
//! `model.model_dump_json()`, which is what the `/health*` routes serve
//! (they declare response models, so FastAPI serialises through
//! pydantic-core): compact, fields in declaration order, `details` in
//! insertion order, non-ASCII text unescaped.

use std::fmt;

use chrono::{DateTime, Datelike, Timelike, Utc};

pub mod json;
pub mod pyfmt;

use json::ObjectWriter;

/// `Severity = Literal["ok", "warn", "error", "unknown"]`.
///
/// The derived order is `_SEVERITY_ORDER`: `unknown < ok < warn < error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Severity {
    Unknown,
    Ok,
    Warn,
    Error,
}

impl Severity {
    /// The wire text.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }

    /// Inverse of [`Severity::as_str`].
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "unknown" => Some(Self::Unknown),
            "ok" => Some(Self::Ok),
            "warn" => Some(Self::Warn),
            "error" => Some(Self::Error),
            _ => None,
        }
    }
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `max_severity`: the worst level of the list; `ok` for an empty list. Among
/// equal levels Python's `max` keeps the first, which is indistinguishable
/// here.
pub fn max_severity(levels: impl IntoIterator<Item = Severity>) -> Severity {
    levels.into_iter().max().unwrap_or(Severity::Ok)
}

/// `deployment_mode: Literal["laptop", "network"]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeploymentMode {
    Laptop,
    Network,
}

impl DeploymentMode {
    /// The wire text.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Laptop => "laptop",
            Self::Network => "network",
        }
    }

    /// Inverse of [`DeploymentMode::as_str`] (exact match, as pydantic's
    /// `Literal` validation).
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "laptop" => Some(Self::Laptop),
            "network" => Some(Self::Network),
            _ => None,
        }
    }
}

impl fmt::Display for DeploymentMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A value inside `Finding.details`. The health checks only store these JSON
/// scalar kinds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetailValue {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
}

impl DetailValue {
    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(v) => json::write_bool(out, *v),
            Self::Int(v) => json::write_int(out, *v),
            Self::Str(v) => json::write_str(out, v),
        }
    }
}

impl From<bool> for DetailValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<i64> for DetailValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}
impl From<&str> for DetailValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}
impl From<String> for DetailValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}
impl<T: Into<DetailValue>> From<Option<T>> for DetailValue {
    fn from(v: Option<T>) -> Self {
        v.map_or(Self::Null, Into::into)
    }
}

/// `Finding.details`: a dict in insertion order.
pub type Details = Vec<(String, DetailValue)>;

/// Serialisation to the bytes of pydantic's `model_dump_json()`.
pub trait ToJson {
    /// Append the JSON text to `out`.
    fn write_json(&self, out: &mut String);

    /// The JSON text.
    fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }
}

fn write_models<T: ToJson>(out: &mut String, items: &[T]) {
    json::write_array(out, items, |out, item| item.write_json(out));
}

/// A single plain-English health observation for display to the operator
/// (`h:41-55`). `message` is the banner text; `remediation` is an optional
/// ordered list of recovery steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub level: Severity,
    pub code: String,
    pub message: String,
    pub details: Details,
    pub remediation: Option<Vec<String>>,
}

impl Finding {
    /// A finding with empty `details` and no `remediation`.
    pub fn new(level: Severity, code: &str, message: impl Into<String>) -> Self {
        Self {
            level,
            code: code.to_owned(),
            message: message.into(),
            details: Vec::new(),
            remediation: None,
        }
    }

    /// Append one `details` entry.
    #[must_use]
    pub fn detail(mut self, key: &str, value: impl Into<DetailValue>) -> Self {
        self.details.push((key.to_owned(), value.into()));
        self
    }

    /// Set the remediation steps.
    #[must_use]
    pub fn remediation(mut self, steps: &[&str]) -> Self {
        self.remediation = Some(steps.iter().map(|s| (*s).to_owned()).collect());
        self
    }
}

impl ToJson for Finding {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("level"), self.level.as_str());
        json::write_str(w.key("code"), &self.code);
        json::write_str(w.key("message"), &self.message);
        {
            let out = w.key("details");
            let mut d = ObjectWriter::begin(out);
            // A Python dict keeps the first position of a repeated key and
            // the last value; no check repeats a key.
            for (key, value) in &self.details {
                value.write_json(d.key(key));
            }
            d.end();
        }
        match &self.remediation {
            Some(steps) => json::write_str_array(w.key("remediation"), steps),
            None => w.key("remediation").push_str("null"),
        }
        w.end();
    }
}

fn findings_severity(findings: &[Finding]) -> Severity {
    max_severity(findings.iter().map(|f| f.level))
}

/// `DhcpServerStatus` (`h:58-68`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DhcpServerStatus {
    pub applicable: bool,
    pub service_active: Option<bool>,
    pub lease_file_path: Option<String>,
    pub lease_count: i64,
    pub interface_ip: Option<String>,
    pub findings: Vec<Finding>,
}

impl DhcpServerStatus {
    /// The model with its defaults (`DhcpServerStatus(applicable=...)`).
    pub fn new(applicable: bool) -> Self {
        Self {
            applicable,
            service_active: None,
            lease_file_path: None,
            lease_count: 0,
            interface_ip: None,
            findings: Vec::new(),
        }
    }

    /// The worst finding level (`ok` without findings).
    pub fn severity(&self) -> Severity {
        findings_severity(&self.findings)
    }
}

impl ToJson for DhcpServerStatus {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_bool(w.key("applicable"), self.applicable);
        json::write_opt_bool(w.key("service_active"), self.service_active);
        json::write_opt_str(w.key("lease_file_path"), self.lease_file_path.as_deref());
        json::write_int(w.key("lease_count"), self.lease_count);
        json::write_opt_str(w.key("interface_ip"), self.interface_ip.as_deref());
        write_models(w.key("findings"), &self.findings);
        w.end();
    }
}

/// `CameraReachability` (`h:71-80`): one row per expected, detected or
/// excluded serial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraReachability {
    pub serial: String,
    pub detected: bool,
    pub expected: bool,
    pub excluded: bool,
    pub ip: Option<String>,
    pub link_speed_mbps: Option<i64>,
    pub link_throughput_bytes_per_sec: Option<i64>,
    pub locked_by_other_process: bool,
    pub last_error: Option<String>,
}

impl CameraReachability {
    /// The model with its defaults.
    pub fn new(serial: impl Into<String>, detected: bool, expected: bool) -> Self {
        Self {
            serial: serial.into(),
            detected,
            expected,
            excluded: false,
            ip: None,
            link_speed_mbps: None,
            link_throughput_bytes_per_sec: None,
            locked_by_other_process: false,
            last_error: None,
        }
    }
}

impl ToJson for CameraReachability {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("serial"), &self.serial);
        json::write_bool(w.key("detected"), self.detected);
        json::write_bool(w.key("expected"), self.expected);
        json::write_bool(w.key("excluded"), self.excluded);
        json::write_opt_str(w.key("ip"), self.ip.as_deref());
        json::write_opt_int(w.key("link_speed_mbps"), self.link_speed_mbps);
        json::write_opt_int(
            w.key("link_throughput_bytes_per_sec"),
            self.link_throughput_bytes_per_sec,
        );
        json::write_bool(w.key("locked_by_other_process"), self.locked_by_other_process);
        json::write_opt_str(w.key("last_error"), self.last_error.as_deref());
        w.end();
    }
}

/// `WrongSubnetCamera` (`h:83-91`): a camera visible to the GigE interface
/// but unreachable because its IP is outside the host's subnet. Identified by
/// MAC because the serial is not readable without `Init`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrongSubnetCamera {
    pub mac: String,
    pub current_ip: Option<String>,
    pub model: Option<String>,
}

impl ToJson for WrongSubnetCamera {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("mac"), &self.mac);
        json::write_opt_str(w.key("current_ip"), self.current_ip.as_deref());
        json::write_opt_str(w.key("model"), self.model.as_deref());
        w.end();
    }
}

/// `CameraReachabilityReport` (`h:94-106`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraReachabilityReport {
    pub expected: Vec<String>,
    pub detected: Vec<String>,
    pub missing: Vec<String>,
    pub extra: Vec<String>,
    pub cameras: Vec<CameraReachability>,
    pub enumerated: bool,
    pub wrong_subnet: Vec<WrongSubnetCamera>,
    pub findings: Vec<Finding>,
}

impl CameraReachabilityReport {
    /// The worst finding level (`ok` without findings).
    pub fn severity(&self) -> Severity {
        findings_severity(&self.findings)
    }
}

impl ToJson for CameraReachabilityReport {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str_array(w.key("expected"), &self.expected);
        json::write_str_array(w.key("detected"), &self.detected);
        json::write_str_array(w.key("missing"), &self.missing);
        json::write_str_array(w.key("extra"), &self.extra);
        write_models(w.key("cameras"), &self.cameras);
        json::write_bool(w.key("enumerated"), self.enumerated);
        write_models(w.key("wrong_subnet"), &self.wrong_subnet);
        write_models(w.key("findings"), &self.findings);
        w.end();
    }
}

/// `HostNetworkStatus` (`h:109-123`): host-side network configuration the
/// cameras depend on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostNetworkStatus {
    pub interface: String,
    pub interface_present: bool,
    pub carrier_up: Option<bool>,
    pub mtu: Option<i64>,
    pub expected_mtu: i64,
    pub rmem_max: Option<i64>,
    pub expected_rmem_max: i64,
    pub findings: Vec<Finding>,
}

impl HostNetworkStatus {
    /// `expected_mtu` default.
    pub const DEFAULT_EXPECTED_MTU: i64 = 9000;
    /// `expected_rmem_max` default.
    pub const DEFAULT_EXPECTED_RMEM_MAX: i64 = 10_000_000;

    /// The model with its defaults.
    pub fn new(interface: impl Into<String>, interface_present: bool) -> Self {
        Self {
            interface: interface.into(),
            interface_present,
            carrier_up: None,
            mtu: None,
            expected_mtu: Self::DEFAULT_EXPECTED_MTU,
            rmem_max: None,
            expected_rmem_max: Self::DEFAULT_EXPECTED_RMEM_MAX,
            findings: Vec::new(),
        }
    }

    /// The worst finding level (`ok` without findings).
    pub fn severity(&self) -> Severity {
        findings_severity(&self.findings)
    }
}

impl ToJson for HostNetworkStatus {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("interface"), &self.interface);
        json::write_bool(w.key("interface_present"), self.interface_present);
        json::write_opt_bool(w.key("carrier_up"), self.carrier_up);
        json::write_opt_int(w.key("mtu"), self.mtu);
        json::write_int(w.key("expected_mtu"), self.expected_mtu);
        json::write_opt_int(w.key("rmem_max"), self.rmem_max);
        json::write_int(w.key("expected_rmem_max"), self.expected_rmem_max);
        write_models(w.key("findings"), &self.findings);
        w.end();
    }
}

/// `PowerStatus` (`h:126-136`): laptop power source and performance profile.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PowerStatus {
    pub ac_online: Option<bool>,
    pub battery_percent: Option<i64>,
    pub power_profile: Option<String>,
    pub findings: Vec<Finding>,
}

impl PowerStatus {
    /// The worst finding level (`ok` without findings).
    pub fn severity(&self) -> Severity {
        findings_severity(&self.findings)
    }
}

impl ToJson for PowerStatus {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_opt_bool(w.key("ac_online"), self.ac_online);
        json::write_opt_int(w.key("battery_percent"), self.battery_percent);
        json::write_opt_str(w.key("power_profile"), self.power_profile.as_deref());
        write_models(w.key("findings"), &self.findings);
        w.end();
    }
}

/// `HealthCheckReport` (`h:139-150`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthCheckReport {
    pub generated_at: DateTime<Utc>,
    pub deployment_mode: DeploymentMode,
    pub overall: Severity,
    pub dhcp: DhcpServerStatus,
    pub cameras: CameraReachabilityReport,
    pub host_network: HostNetworkStatus,
    pub power: PowerStatus,
    pub recording_state: String,
    pub findings: Vec<Finding>,
}

impl ToJson for HealthCheckReport {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("generated_at"), &pydantic_datetime(&self.generated_at));
        json::write_str(w.key("deployment_mode"), self.deployment_mode.as_str());
        json::write_str(w.key("overall"), self.overall.as_str());
        self.dhcp.write_json(w.key("dhcp"));
        self.cameras.write_json(w.key("cameras"));
        self.host_network.write_json(w.key("host_network"));
        self.power.write_json(w.key("power"));
        json::write_str(w.key("recording_state"), &self.recording_state);
        write_models(w.key("findings"), &self.findings);
        w.end();
    }
}

/// `DetectedCamera` (`h:496-507`): a camera seen by a transport-layer
/// enumeration or read off a handle the recorder holds. The throughput limit
/// is only readable from an initialised device, so the enumerator path leaves
/// it `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedCamera {
    pub serial: String,
    pub ip: Option<String>,
    pub link_speed_mbps: Option<i64>,
    pub link_throughput_bytes_per_sec: Option<i64>,
}

impl ToJson for DetectedCamera {
    fn write_json(&self, out: &mut String) {
        let mut w = ObjectWriter::begin(out);
        json::write_str(w.key("serial"), &self.serial);
        json::write_opt_str(w.key("ip"), self.ip.as_deref());
        json::write_opt_int(w.key("link_speed_mbps"), self.link_speed_mbps);
        json::write_opt_int(
            w.key("link_throughput_bytes_per_sec"),
            self.link_throughput_bytes_per_sec,
        );
        w.end();
    }
}

fn date_time_prefix(t: &DateTime<Utc>) -> String {
    let micros = t.timestamp_subsec_micros().min(999_999);
    let mut text = format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        t.year(),
        t.month(),
        t.day(),
        t.hour(),
        t.minute(),
        t.second()
    );
    if micros != 0 {
        text.push_str(&format!(".{micros:06}"));
    }
    text
}

/// A UTC datetime as pydantic-core serialises it: `2026-04-22T12:00:00Z`,
/// with six fractional digits when the microsecond is not zero.
pub fn pydantic_datetime(t: &DateTime<Utc>) -> String {
    format!("{}Z", date_time_prefix(t))
}

/// `datetime.isoformat()` of a UTC-aware datetime:
/// `2026-04-22T11:00:00+00:00`, with six fractional digits when the
/// microsecond is not zero.
pub fn python_isoformat(t: &DateTime<Utc>) -> String {
    format!("{}+00:00", date_time_prefix(t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn severity_order_and_max() {
        assert!(Severity::Unknown < Severity::Ok);
        assert!(Severity::Ok < Severity::Warn);
        assert!(Severity::Warn < Severity::Error);
        assert_eq!(max_severity([]), Severity::Ok);
        assert_eq!(max_severity([Severity::Unknown]), Severity::Unknown);
        assert_eq!(max_severity([Severity::Ok, Severity::Error, Severity::Warn]), Severity::Error);
        for s in [Severity::Unknown, Severity::Ok, Severity::Warn, Severity::Error] {
            assert_eq!(Severity::parse(s.as_str()), Some(s));
        }
        assert_eq!(Severity::parse("fatal"), None);
    }

    #[test]
    fn finding_json_is_the_pydantic_dump() {
        let f = Finding::new(Severity::Ok, "dhcp_ok", "DHCP server is healthy.");
        assert_eq!(
            f.to_json(),
            r#"{"level":"ok","code":"dhcp_ok","message":"DHCP server is healthy.","details":{},"remediation":null}"#
        );
        let f = Finding::new(Severity::Error, "x", "a — b ≥ c")
            .detail("serial", "111")
            .detail("n", 5_i64)
            .detail("flag", false)
            .detail("none", None::<i64>)
            .remediation(&["one", "two"]);
        assert_eq!(
            f.to_json(),
            "{\"level\":\"error\",\"code\":\"x\",\"message\":\"a — b ≥ c\",\"details\":{\"serial\":\"111\",\
             \"n\":5,\"flag\":false,\"none\":null},\"remediation\":[\"one\",\"two\"]}"
        );
    }

    #[test]
    fn datetimes_follow_pydantic_and_isoformat() {
        let t = Utc.with_ymd_and_hms(2026, 4, 22, 12, 0, 0).unwrap();
        assert_eq!(pydantic_datetime(&t), "2026-04-22T12:00:00Z");
        assert_eq!(python_isoformat(&t), "2026-04-22T12:00:00+00:00");
        let t = t + chrono::Duration::microseconds(123_456);
        assert_eq!(pydantic_datetime(&t), "2026-04-22T12:00:00.123456Z");
        assert_eq!(python_isoformat(&t), "2026-04-22T12:00:00.123456+00:00");
        let t = Utc.with_ymd_and_hms(2026, 4, 22, 12, 0, 0).unwrap() + chrono::Duration::microseconds(7);
        assert_eq!(pydantic_datetime(&t), "2026-04-22T12:00:00.000007Z");
    }

    #[test]
    fn default_models_serialise_with_defaults() {
        assert_eq!(
            PowerStatus::default().to_json(),
            r#"{"ac_online":null,"battery_percent":null,"power_profile":null,"findings":[]}"#
        );
        assert_eq!(
            HostNetworkStatus::new("enp5s0", false).to_json(),
            r#"{"interface":"enp5s0","interface_present":false,"carrier_up":null,"mtu":null,"expected_mtu":9000,"rmem_max":null,"expected_rmem_max":10000000,"findings":[]}"#
        );
        assert_eq!(
            DhcpServerStatus::new(true).to_json(),
            r#"{"applicable":true,"service_active":null,"lease_file_path":null,"lease_count":0,"interface_ip":null,"findings":[]}"#
        );
    }
}
