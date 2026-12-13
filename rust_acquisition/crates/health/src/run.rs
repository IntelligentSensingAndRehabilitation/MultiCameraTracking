//! `run_health_check` (`h:1319-1502`): the four checks run concurrently, each
//! with its own timeout, and are merged into one [`HealthCheckReport`].
//!
//! Also here: the injectable data sources ([`HealthSources`]), the rule for
//! when camera enumeration must be skipped ([`BUSY_PYSPIN_STATES`],
//! [`should_skip_camera_enumeration`], [`no_cameras_to_enumerate`]) and the
//! glue that turns the server's state into a check request
//! ([`HealthContext`], [`request_for`]).
//!
//! # Timeouts
//!
//! Each check runs on its own thread. The caller waits for them in the fixed
//! order DHCP, cameras, host network, power, each wait bounded by that
//! check's timeout, exactly as Python waits on its four futures. A check that
//! does not answer in time is replaced by a placeholder section carrying a
//! `*_check_timeout` warning, and its thread is left to finish on its own (a
//! hung SDK call must not hold up the HTTP response).

use std::collections::BTreeSet;
use std::fmt;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, DurationRound, Utc};
use spin_api::{SpinApi, SpinResult};

use crate::cameras::{
    self, CameraCheck, CameraEnumerator, RecorderView, WrongSubnetEnumerator,
};
use crate::config::HealthConfig;
use crate::dhcp::{self, DhcpCheck, IpAddrRunner};
use crate::host_network::{self, HostRoots, Ipv4Network, LinkState};
use crate::models::pyfmt::float_repr;
use crate::models::{
    max_severity, CameraReachabilityReport, DeploymentMode, DhcpServerStatus, Finding,
    HealthCheckReport, HostNetworkStatus, PowerStatus, Severity,
};
use crate::power;

/// `_BUSY_PYSPIN_STATES` (`fa:1388-1398`): the recorder statuses in which it
/// is holding handles, writing registers or resetting cameras. The health
/// checks make no discovery call in these states, and the recovery endpoints
/// answer 409.
pub const BUSY_PYSPIN_STATES: [&str; 7] = [
    "Configuring",
    "Synchronizing",
    "Synchronized",
    "Starting",
    "Recording",
    "Resetting",
    "Reset complete. Waiting to reconfigure.",
];

/// The power check's fixed timeout (`power_future.result(timeout=2.0)`).
pub const POWER_CHECK_TIMEOUT_S: f64 = 2.0;

/// `_should_skip_camera_enumeration` (`fa:1401-1402`): true while the
/// recorder status is one of [`BUSY_PYSPIN_STATES`]. Re-enumerating while
/// configuring or streaming can invalidate handles (the `-1002` path).
pub fn should_skip_camera_enumeration(recording_status: Option<&str>) -> bool {
    recording_status.is_some_and(|status| BUSY_PYSPIN_STATES.contains(&status))
}

/// `_no_cameras_to_enumerate` (`fa:445-455`): true when neither the config
/// names any camera nor the recorder holds one. There is then nothing to
/// compare an enumeration against, so the slow GigE discovery is skipped.
pub fn no_cameras_to_enumerate(
    expected_serials: &[String],
    recorder: Option<&dyn RecorderView>,
) -> bool {
    expected_serials.is_empty() && recorder.is_none_or(|r| r.camera_count() == 0)
}

/// `_get_host_interface_network(interface)`.
pub type HostInterfaceNetwork = dyn Fn(&str) -> Option<Ipv4Network> + Send + Sync;
/// `_read_link_state(interface)`.
pub type LinkStateReader = dyn Fn(&str) -> LinkState + Send + Sync;
/// `_read_sysctl_int(key)`.
pub type SysctlReader = dyn Fn(&str) -> Option<i64> + Send + Sync;

/// The data sources of the health checks. Every field is replaceable, so the
/// checks run against a scratch tree, a scripted backend or the real host.
#[derive(Clone)]
pub struct HealthSources {
    /// `ip_addr_runner(interface)`.
    pub ip_addr_runner: Arc<IpAddrRunner>,
    /// A fresh transport-layer camera enumeration.
    pub camera_enumerator: Arc<CameraEnumerator>,
    /// The wrong-subnet ("incompatible device") enumeration.
    pub wrong_subnet_enumerator: Arc<WrongSubnetEnumerator>,
    /// `_get_host_interface_network(interface)`.
    pub host_interface_network: Arc<HostInterfaceNetwork>,
    /// `_read_link_state(interface)`.
    pub link_state: Arc<LinkStateReader>,
    /// `_read_sysctl_int(key)`.
    pub sysctl_int: Arc<SysctlReader>,
    /// `_read_ac_online()`.
    pub ac_online: Arc<dyn Fn() -> Option<bool> + Send + Sync>,
    /// `_read_battery_percent()`.
    pub battery_percent: Arc<dyn Fn() -> Option<i64> + Send + Sync>,
    /// `_read_power_profile()`.
    pub power_profile: Arc<dyn Fn() -> Option<String> + Send + Sync>,
}

impl HealthSources {
    /// The host readers over `roots`, without a camera backend: both
    /// enumerators find nothing, which is what Python does when PySpin cannot
    /// be imported. Add a backend with [`HealthSources::with_spin`].
    pub fn host(roots: HostRoots) -> Self {
        let roots = Arc::new(roots);
        let (r1, r2, r3, r4, r5, r6) =
            (roots.clone(), roots.clone(), roots.clone(), roots.clone(), roots.clone(), roots);
        Self {
            ip_addr_runner: Arc::new(move |iface| dhcp::default_ip_addr_runner(&r1.ip_program, iface)),
            camera_enumerator: Arc::new(|| Ok(Vec::new())),
            wrong_subnet_enumerator: Arc::new(|| Ok(Vec::new())),
            host_interface_network: Arc::new(host_network::host_interface_network),
            link_state: Arc::new(move |iface| host_network::read_link_state(&r2.sys_class_net, iface)),
            sysctl_int: Arc::new(move |key| host_network::read_sysctl_int(&r3.proc_sys, key)),
            ac_online: Arc::new(move || power::read_ac_online(&r4.power_supply)),
            battery_percent: Arc::new(move || power::read_battery_percent(&r5.power_supply)),
            power_profile: Arc::new(move || power::read_power_profile(&r6.powerprofilesctl_program)),
        }
    }

    /// Enumerate cameras through the system `open` returns (TL nodes only, no
    /// `Init`). Each enumeration opens it and drops it, as Python's does: a
    /// reference kept for longer would hold the SDK open past the engine's
    /// close, and the SDK aborts a process that exits with it open.
    #[must_use]
    pub fn with_spin<S, F>(mut self, open: F) -> Self
    where
        S: SpinApi,
        F: Fn() -> SpinResult<S> + Send + Sync + 'static,
    {
        let open = Arc::new(open);
        let for_cameras = Arc::clone(&open);
        self.camera_enumerator = Arc::new(move || {
            for_cameras().and_then(|s| cameras::spin_camera_enumerator(&s)).map_err(|e| e.to_string())
        });
        self.wrong_subnet_enumerator = Arc::new(move || {
            open().and_then(|s| cameras::spin_wrong_subnet_enumerator(&s)).map_err(|e| e.to_string())
        });
        self
    }
}

impl fmt::Debug for HealthSources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HealthSources").finish_non_exhaustive()
    }
}

/// The per-call arguments of [`run_health_check`].
#[derive(Clone)]
pub struct CheckRequest {
    /// The serials the loaded config names.
    pub expected_serials: Vec<String>,
    /// The recorder, when one exists.
    pub recorder: Option<Arc<dyn RecorderView>>,
    /// Echoed in the report (`recording_state`).
    pub recording_state: String,
    /// Emit findings for detected-but-unexpected cameras.
    pub include_unexpected_cameras: bool,
    /// Skip the camera check entirely (no enumeration of either kind). Set
    /// while the recorder is busy or when there is nothing to enumerate
    /// against. DHCP, host-network and power checks still run.
    pub skip_camera_enumeration: bool,
    /// The report time; the wall clock when `None`.
    pub now: Option<DateTime<Utc>>,
}

impl Default for CheckRequest {
    fn default() -> Self {
        Self {
            expected_serials: Vec::new(),
            recorder: None,
            recording_state: "Idle".to_owned(),
            include_unexpected_cameras: false,
            skip_camera_enumeration: false,
            now: None,
        }
    }
}

impl fmt::Debug for CheckRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CheckRequest")
            .field("expected_serials", &self.expected_serials)
            .field("has_recorder", &self.recorder.is_some())
            .field("recording_state", &self.recording_state)
            .field("include_unexpected_cameras", &self.include_unexpected_cameras)
            .field("skip_camera_enumeration", &self.skip_camera_enumeration)
            .field("now", &self.now)
            .finish()
    }
}

/// The server state the `/health*` routes and the idle poller read
/// (`state.recording_status`, `_expected_serials(state.acquisition)`,
/// `state.acquisition`).
pub trait HealthContext: Send + Sync {
    /// The recorder status, `None` before the first status.
    fn recording_status(&self) -> Option<String>;
    /// The serials of the loaded camera config, in config order.
    fn expected_serials(&self) -> Vec<String>;
    /// The recorder.
    fn recorder(&self) -> Option<Arc<dyn RecorderView>>;
}

/// The request `_get_health_report` and the poller's `run_check` build
/// (`fa:482-497`, `fa:632-648`): the status is reported as `Idle` when
/// absent or empty, and enumeration is skipped when the recorder is busy or
/// there are no cameras to enumerate against.
pub fn request_for(context: &dyn HealthContext) -> CheckRequest {
    let expected_serials = context.expected_serials();
    let recorder = context.recorder();
    let status = context.recording_status();
    let skip_camera_enumeration = should_skip_camera_enumeration(status.as_deref())
        || no_cameras_to_enumerate(&expected_serials, recorder.as_deref());
    CheckRequest {
        expected_serials,
        recorder,
        recording_state: status.filter(|s| !s.is_empty()).unwrap_or_else(|| "Idle".to_owned()),
        include_unexpected_cameras: false,
        skip_camera_enumeration,
        now: None,
    }
}

/// A health check that could not produce a report. Python would propagate
/// the worker's exception out of `run_health_check`; the routes answer 500.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealthError {
    /// A check's worker thread panicked.
    CheckPanicked { check: &'static str, message: String },
    /// A worker thread could not be started.
    Spawn { check: &'static str, message: String },
}

impl fmt::Display for HealthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CheckPanicked { check, message } => {
                write!(f, "health check '{check}' failed: {message}")
            }
            Self::Spawn { check, message } => {
                write!(f, "health check '{check}' could not start: {message}")
            }
        }
    }
}

impl std::error::Error for HealthError {}

/// One submitted check.
struct Pending<T> {
    check: &'static str,
    rx: Receiver<Result<T, String>>,
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_owned())
}

fn submit<T: Send + 'static>(
    check: &'static str,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<Pending<T>, HealthError> {
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name(format!("health_{check}"))
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                .map_err(|payload| panic_text(&*payload));
            // The receiver is gone when the caller timed out; nothing to do.
            let _ = tx.send(outcome);
        })
        .map_err(|e| HealthError::Spawn { check, message: e.to_string() })?;
    Ok(Pending { check, rx })
}

impl<T> Pending<T> {
    /// `future.result(timeout=timeout_s)`: `Ok(None)` on timeout.
    fn result(self, timeout_s: f64) -> Result<Option<T>, HealthError> {
        let failed = |message: String| HealthError::CheckPanicked { check: self.check, message };
        let received = match Duration::try_from_secs_f64(timeout_s) {
            Ok(timeout) => self.rx.recv_timeout(timeout),
            // Negative or NaN: only an already-finished check is accepted.
            Err(_) if timeout_s.is_nan() || timeout_s <= 0.0 => {
                self.rx.recv_timeout(Duration::ZERO)
            }
            // Too large to represent: wait without bound.
            Err(_) => self.rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        match received {
            Ok(Ok(value)) => Ok(Some(value)),
            Ok(Err(message)) => Err(failed(message)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(failed("worker exited".to_owned())),
        }
    }
}

/// `datetime.now(timezone.utc)`: the wall clock at microsecond resolution.
fn utc_now() -> DateTime<Utc> {
    let now = Utc::now();
    now.duration_trunc(chrono::Duration::microseconds(1)).unwrap_or(now)
}

/// `_prioritize_findings` (`h:1500-1502`): worst first, stable within a level.
pub fn prioritize_findings(mut findings: Vec<Finding>) -> Vec<Finding> {
    findings.sort_by_key(|f| std::cmp::Reverse(f.level));
    findings
}

/// Run the DHCP, camera-reachability, host-network and power checks
/// concurrently and merge them.
///
/// `overall` is the worst section severity; `findings` are all sections'
/// findings (host network, DHCP, cameras, power) sorted worst first.
///
/// With `request.skip_camera_enumeration` the camera section is a
/// placeholder that reports the expected serials as detected, with
/// `enumerated = false` and no findings, and **no enumerator is called**.
pub fn run_health_check(
    config: &HealthConfig,
    request: &CheckRequest,
    sources: &HealthSources,
) -> Result<HealthCheckReport, HealthError> {
    let now = request.now.unwrap_or_else(utc_now);

    let dhcp_pending = {
        let mode = config.deployment_mode;
        let lease_file = config.dhcp_lease_file.clone();
        let interface = config.network_interface.clone();
        let expected_ip = config.dhcp_expected_interface_ip.clone();
        let runner = sources.ip_addr_runner.clone();
        submit("dhcp", move || {
            dhcp::check_dhcp_server(&DhcpCheck {
                mode,
                lease_file: &lease_file,
                interface: Some(&interface),
                expected_interface_ip: &expected_ip,
                ip_addr_runner: &*runner,
                now,
            })
        })?
    };

    let camera_pending = if request.skip_camera_enumeration {
        None
    } else {
        let expected = request.expected_serials.clone();
        let recorder = request.recorder.clone();
        let excluded: Option<BTreeSet<String>> =
            recorder.as_ref().and_then(|r| r.excluded_serials());
        let minimum_link_speed_mbps = config.minimum_link_speed_mbps;
        let include_unexpected = request.include_unexpected_cameras;
        let enumerator = sources.camera_enumerator.clone();
        let wrong_subnet = sources.wrong_subnet_enumerator.clone();
        // Evaluated by the caller before the submit, as in Python.
        let host_interface_subnet = (sources.host_interface_network)(&config.network_interface);
        Some(submit("cameras", move || {
            cameras::check_camera_reachability(&CameraCheck {
                expected_serials: &expected,
                recorder: recorder.as_deref(),
                minimum_link_speed_mbps,
                include_unexpected,
                enumerator: &*enumerator,
                excluded_serials: excluded.as_ref(),
                host_interface_subnet,
                wrong_subnet_enumerator: Some(&*wrong_subnet),
            })
        })?)
    };

    let host_pending = {
        let interface = config.network_interface.clone();
        let link_state = sources.link_state.clone();
        let sysctl_int = sources.sysctl_int.clone();
        submit("host_network", move || {
            let link = link_state(&interface);
            let rmem_max = sysctl_int("net.core.rmem_max");
            host_network::check_host_network(
                &interface,
                HostNetworkStatus::DEFAULT_EXPECTED_MTU,
                HostNetworkStatus::DEFAULT_EXPECTED_RMEM_MAX,
                link,
                rmem_max,
            )
        })?
    };

    let power_pending = {
        let ac_online = sources.ac_online.clone();
        let battery_percent = sources.battery_percent.clone();
        let power_profile = sources.power_profile.clone();
        submit("power", move || power::check_power(ac_online(), battery_percent(), power_profile()))?
    };

    let dhcp = match dhcp_pending.result(config.dhcp_timeout_s)? {
        Some(status) => status,
        None => DhcpServerStatus {
            lease_file_path: Some(config.dhcp_lease_file_text()),
            findings: vec![Finding::new(
                Severity::Warn,
                "dhcp_check_timeout",
                format!("DHCP check timed out after {}s.", float_repr(config.dhcp_timeout_s)),
            )],
            ..DhcpServerStatus::new(config.deployment_mode == DeploymentMode::Laptop)
        },
    };

    let cameras = match camera_pending {
        None => CameraReachabilityReport {
            expected: request.expected_serials.clone(),
            detected: request.expected_serials.clone(),
            missing: Vec::new(),
            extra: Vec::new(),
            cameras: Vec::new(),
            enumerated: false,
            wrong_subnet: Vec::new(),
            findings: Vec::new(),
        },
        Some(pending) => match pending.result(config.camera_timeout_s)? {
            Some(report) => report,
            None => CameraReachabilityReport {
                expected: request.expected_serials.clone(),
                detected: Vec::new(),
                missing: request.expected_serials.clone(),
                extra: Vec::new(),
                cameras: Vec::new(),
                enumerated: request.recorder.is_none(),
                wrong_subnet: Vec::new(),
                findings: vec![Finding::new(
                    Severity::Warn,
                    "camera_check_timeout",
                    format!(
                        "Camera reachability check timed out after {}s.",
                        float_repr(config.camera_timeout_s)
                    ),
                )],
            },
        },
    };

    let host_network = match host_pending.result(config.host_network_timeout_s)? {
        Some(status) => status,
        None => HostNetworkStatus {
            findings: vec![Finding::new(
                Severity::Warn,
                "host_network_check_timeout",
                format!(
                    "Host-network check timed out after {}s.",
                    float_repr(config.host_network_timeout_s)
                ),
            )],
            ..HostNetworkStatus::new(config.network_interface.as_str(), false)
        },
    };

    let power = match power_pending.result(POWER_CHECK_TIMEOUT_S)? {
        Some(status) => status,
        None => PowerStatus {
            findings: vec![Finding::new(
                Severity::Warn,
                "power_check_timeout",
                "Power check timed out.",
            )],
            ..PowerStatus::default()
        },
    };

    let all_findings: Vec<Finding> = host_network
        .findings
        .iter()
        .chain(&dhcp.findings)
        .chain(&cameras.findings)
        .chain(&power.findings)
        .cloned()
        .collect();
    let overall = max_severity([
        host_network.severity(),
        dhcp.severity(),
        cameras.severity(),
        power.severity(),
    ]);

    Ok(HealthCheckReport {
        generated_at: now,
        deployment_mode: config.deployment_mode,
        overall,
        dhcp,
        cameras,
        host_network,
        power,
        recording_state: request.recording_state.clone(),
        findings: prioritize_findings(all_findings),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_states_are_the_python_set() {
        for status in BUSY_PYSPIN_STATES {
            assert!(should_skip_camera_enumeration(Some(status)), "{status}");
        }
        for status in [Some("Idle"), Some("Uninitialized"), Some(""), None, Some("recording")] {
            assert!(!should_skip_camera_enumeration(status), "{status:?}");
        }
    }

    #[test]
    fn prioritising_is_a_stable_sort_worst_first() {
        let f = |level, code: &str| Finding::new(level, code, "m");
        let sorted = prioritize_findings(vec![
            f(Severity::Ok, "a"),
            f(Severity::Warn, "b"),
            f(Severity::Error, "c"),
            f(Severity::Unknown, "d"),
            f(Severity::Ok, "e"),
            f(Severity::Error, "f"),
            f(Severity::Warn, "g"),
        ]);
        let codes: Vec<&str> = sorted.iter().map(|f| f.code.as_str()).collect();
        assert_eq!(codes, ["c", "f", "b", "g", "a", "e", "d"]);
    }

    #[test]
    fn a_panicking_source_is_an_error_not_a_hang() {
        let mut sources = HealthSources::host(HostRoots {
            sys_class_net: "/nonexistent/mct/net".into(),
            proc_sys: "/nonexistent/mct/proc".into(),
            power_supply: "/nonexistent/mct/power".into(),
            ip_program: "/nonexistent/mct/ip".into(),
            powerprofilesctl_program: "/nonexistent/mct/ppctl".into(),
        });
        sources.host_interface_network = Arc::new(|_| None);
        sources.ac_online = Arc::new(|| panic!("sysfs exploded"));
        let config = HealthConfig {
            deployment_mode: DeploymentMode::Network,
            network_interface: "mct-no-such0".into(),
            ..HealthConfig::default()
        };
        let err = run_health_check(&config, &CheckRequest::default(), &sources).unwrap_err();
        assert_eq!(
            err,
            HealthError::CheckPanicked { check: "power", message: "sysfs exploded".into() }
        );
        assert_eq!(err.to_string(), "health check 'power' failed: sysfs exploded");
    }
}
