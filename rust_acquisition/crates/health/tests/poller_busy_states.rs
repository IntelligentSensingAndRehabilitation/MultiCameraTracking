//! Port of `tests/acquisition/test_health_poller_busy_states.py` (plan
//! Appendix F.2) as far as the health crate reaches, plus the camera-safety
//! properties of plan §7.11 and §9.3 on a counting `SpinApi`:
//!
//! * the predicate tests keep the Python names and parameters;
//! * a full idle-poller cycle performs **zero camera-nodemap writes** (its
//!   only writes are `IncompatibleDeviceSelector` on the interface TL
//!   nodemap), never calls `Init`, and makes exactly one discovery call with
//!   PySpin's default flags;
//! * while the recorder is BUSY a full poller cycle makes **no SDK call at
//!   all** (no discovery, no interface listing).
//!
//! Not portable to this crate (they test the recorder and the route
//! handlers, which live in the engine and api-server packages):
//! `TestFlirRecorderConfigureCameras`, `TestOperatorActionGuards`,
//! `TestPollerDeferredStart`. `the_poller_runs_only_after_start` below pins
//! the poller half of the last one.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::fake_spin::{FakeSpin, NodeSpec, Nodes, Op, Table};
use common::{FakeRecorder, ScenarioHealth, TestContext};
use health::config::HealthConfig;
use health::models::{HealthCheckReport, Severity};
use health::poller::HealthIdlePoller;
use health::run::{should_skip_camera_enumeration, HealthSources, BUSY_PYSPIN_STATES};
use spin_api::{AccessMode, Discover, InterfaceType, NodeMapKind, NodeValue};

const BUSY_STATUSES: [&str; 7] = [
    "Configuring",
    "Synchronizing",
    "Synchronized",
    "Starting",
    "Recording",
    "Resetting",
    "Reset complete. Waiting to reconfigure.",
];
const FREE_STATUSES: [Option<&str>; 4] = [Some("Idle"), Some("Uninitialized"), None, Some("")];

// --- TestShouldSkipCameraEnumeration ----------------------------------------

#[test]
fn test_skip_during_busy() {
    for status in BUSY_STATUSES {
        assert!(should_skip_camera_enumeration(Some(status)), "{status}");
    }
    // The exported set is exactly the Python frozenset.
    let mut exported = BUSY_PYSPIN_STATES.to_vec();
    let mut python = BUSY_STATUSES.to_vec();
    exported.sort_unstable();
    python.sort_unstable();
    assert_eq!(exported, python);
}

#[test]
fn test_do_not_skip_when_free() {
    for status in FREE_STATUSES {
        assert!(!should_skip_camera_enumeration(status), "{status:?}");
    }
}

// --- the poller on a counting SpinApi ---------------------------------------

fn ip(text: &str) -> i64 {
    i64::from(u32::from(text.parse::<std::net::Ipv4Addr>().expect("ip")))
}

fn camera(serial: &str, address: &str) -> Arc<Table> {
    let mut nodes = Nodes::new();
    nodes.insert("DeviceSerialNumber".into(), NodeSpec::string(AccessMode::RO, serial));
    nodes.insert("GevDeviceIPAddress".into(), NodeSpec::int(AccessMode::RO, ip(address)));
    nodes.insert("GevDeviceLinkSpeed".into(), NodeSpec::int(AccessMode::RO, 1_000_000_000));
    Table::new(nodes)
}

/// An interface listing two incompatible (wrong-subnet) devices.
fn interface_with_two_incompatible_devices() -> Arc<Table> {
    let mut nodes = Nodes::new();
    nodes.insert("IncompatibleDeviceCount".into(), NodeSpec::int(AccessMode::RO, 2));
    nodes.insert("IncompatibleDeviceSelector".into(), NodeSpec::int(AccessMode::RW, 0));
    nodes.insert(
        "IncompatibleGevDeviceMACAddress".into(),
        NodeSpec::per_index(
            InterfaceType::Integer,
            vec![Some(NodeValue::Int(0x0011_2233_4455)), Some(NodeValue::Int(0x0011_2233_4466))],
        ),
    );
    nodes.insert(
        "IncompatibleGevDeviceIPAddress".into(),
        NodeSpec::per_index(InterfaceType::Integer, vec![Some(NodeValue::Int(ip("169.254.12.7"))), None]),
    );
    nodes.insert(
        "IncompatibleDeviceModelName".into(),
        NodeSpec::per_index(InterfaceType::String, vec![Some("Blackfly S BFS-PGE-31S4C".into()), None]),
    );
    Table::new(nodes)
}

struct Rig {
    _dir: tempfile::TempDir,
    spin: Arc<FakeSpin>,
    context: Arc<TestContext>,
    reports: Arc<Mutex<Vec<Arc<HealthCheckReport>>>>,
    poller: HealthIdlePoller,
}

/// A poller built exactly as the server builds it
/// (`HealthIdlePoller::for_context`), enumerating through the counting fake.
fn rig(status: Option<&str>, expected: &[&str], recorder: Option<Arc<FakeRecorder>>) -> Rig {
    let dir = tempfile::tempdir().expect("tempdir");
    let lease_file = dir.path().join("dhcpd.leases");
    std::fs::write(&lease_file, common::SCENARIO_LEASES).expect("lease");
    let spin = Arc::new(FakeSpin::new(
        vec![Table::new(Nodes::new()), interface_with_two_incompatible_devices()],
        vec![camera("20000001", "192.168.1.51"), camera("20000002", "192.168.1.52")],
    ));
    // Host readers from the scenario stand-in; cameras through the fake SDK.
    let host = ScenarioHealth::all_green().sources();
    let system = FakeSpin::clone(&spin);
    let via_spin = HealthSources::host(health::host_network::HostRoots::default())
        .with_spin(move || Ok(system.clone()));
    let sources = HealthSources {
        camera_enumerator: via_spin.camera_enumerator,
        wrong_subnet_enumerator: via_spin.wrong_subnet_enumerator,
        ..host
    };
    let context = TestContext::new(status, expected, recorder);
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = reports.clone();
    let poller = HealthIdlePoller::for_context(
        HealthConfig { dhcp_lease_file: lease_file, idle_poll_s: 0.02, ..HealthConfig::default() },
        context.clone(),
        Arc::new(sources),
        Box::new(move |new, _previous| sink.lock().unwrap().push(new.clone())),
    );
    Rig { _dir: dir, spin, context, reports, poller }
}

impl Rig {
    /// Start, wait for `n` completed polls, stop.
    fn run_cycles(&self, n: usize) -> Vec<Arc<HealthCheckReport>> {
        self.reports.lock().unwrap().clear();
        self.poller.start();
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.reports.lock().unwrap().len() < n {
            assert!(Instant::now() < deadline, "the poller completed fewer than {n} cycles");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(self.poller.stop_within(Duration::from_secs(5)));
        self.reports.lock().unwrap().clone()
    }
}

fn writes(ops: &[Op]) -> Vec<(NodeMapKind, String)> {
    ops.iter()
        .filter_map(|op| match op {
            Op::Write(kind, name, _) => Some((*kind, name.clone())),
            _ => None,
        })
        .collect()
}

fn discoveries(ops: &[Op]) -> Vec<Discover> {
    ops.iter()
        .filter_map(|op| match op {
            Op::Discover(d) => Some(*d),
            _ => None,
        })
        .collect()
}

/// Ops that must never appear in a health check: `Init` and friends,
/// commands, lookups or reads on a nodemap that needs an initialised camera.
fn forbidden(ops: &[Op]) -> Vec<&Op> {
    ops.iter()
        .filter(|op| match op {
            Op::Other(_) | Op::Execute(..) => true,
            Op::NodeMap(kind) | Op::Lookup(kind, _) | Op::Access(kind, _) | Op::Read(kind, _) => {
                matches!(kind, NodeMapKind::Camera | NodeMapKind::TlStream | NodeMapKind::SystemTl)
            }
            Op::Write(kind, _, _) => *kind != NodeMapKind::IfaceTl,
            Op::Interfaces | Op::Discover(_) => false,
        })
        .collect()
}

#[test]
fn idle_poller_cycle_writes_only_the_interface_selector() {
    let rig = rig(Some("Idle"), &["20000001", "20000002"], None);
    let reports = rig.run_cycles(1);
    let ops = rig.spin.ops();
    let cycles = discoveries(&ops).len();
    assert!(cycles >= 1);

    // Zero camera-nodemap writes; every write is the iface-TL selector.
    let all_writes = writes(&ops);
    assert!(!all_writes.is_empty(), "the wrong-subnet scan selects each incompatible device");
    for (kind, name) in &all_writes {
        assert_eq!((*kind, name.as_str()), (NodeMapKind::IfaceTl, "IncompatibleDeviceSelector"));
    }
    assert!(
        !all_writes.iter().any(|(kind, _)| matches!(
            kind,
            NodeMapKind::Camera | NodeMapKind::TlDevice | NodeMapKind::TlStream
        )),
        "no camera nodemap is ever written"
    );
    assert!(forbidden(&ops).is_empty(), "forbidden SDK calls: {:?}", forbidden(&ops));

    // One discovery per cycle, with PySpin's default flags:
    // spinSystemGetCamerasEx(h, 1, 1, list).
    assert!(discoveries(&ops).iter().all(|d| *d == Discover::PYSPIN_SYSTEM));
    let interface_listings = ops.iter().filter(|op| **op == Op::Interfaces).count();
    assert!(
        interface_listings.abs_diff(cycles) <= 1,
        "one GetInterfaces per cycle ({interface_listings} vs {cycles} discoveries)"
    );

    // And the cycle did its job: both cameras reachable, two wrong-subnet devices.
    let report = &reports[0];
    assert_eq!(report.cameras.detected, ["20000001", "20000002"]);
    assert!(report.cameras.enumerated);
    assert_eq!(report.cameras.wrong_subnet.len(), 2);
    assert_eq!(report.cameras.wrong_subnet[0].mac, "00:11:22:33:44:55");
    assert_eq!(report.cameras.wrong_subnet[0].current_ip.as_deref(), Some("169.254.12.7"));
    assert_eq!(report.cameras.wrong_subnet[1].mac, "00:11:22:33:44:66");
    assert_eq!(report.cameras.wrong_subnet[1].current_ip, None);
    assert_eq!(report.overall, Severity::Error);
}

#[test]
fn one_cycle_issues_the_exact_python_call_sequence() {
    // A single check, outside the poller thread, for an exact op list.
    let rig = rig(Some("Idle"), &["20000001"], None);
    let spin = FakeSpin::new(
        vec![interface_with_two_incompatible_devices()],
        vec![camera("20000001", "192.168.1.51")],
    );
    let found = health::cameras::spin_wrong_subnet_enumerator(&spin).expect("enumerate");
    assert_eq!(found.len(), 2);
    use NodeMapKind::{IfaceTl, TlDevice};
    let lookup = |k, n: &str| Op::Lookup(k, n.to_owned());
    let access = |k, n: &str| Op::Access(k, n.to_owned());
    let read = |k, n: &str| Op::Read(k, n.to_owned());
    let per_device = |index: i64, ip_and_model_readable: bool| {
        let mut ops = vec![
            Op::Write(IfaceTl, "IncompatibleDeviceSelector".into(), format!("Int({index})")),
            lookup(IfaceTl, "IncompatibleGevDeviceMACAddress"),
            access(IfaceTl, "IncompatibleGevDeviceMACAddress"),
            read(IfaceTl, "IncompatibleGevDeviceMACAddress"),
            lookup(IfaceTl, "IncompatibleGevDeviceIPAddress"),
            access(IfaceTl, "IncompatibleGevDeviceIPAddress"),
            read(IfaceTl, "IncompatibleGevDeviceIPAddress"),
            lookup(IfaceTl, "IncompatibleDeviceModelName"),
            access(IfaceTl, "IncompatibleDeviceModelName"),
            read(IfaceTl, "IncompatibleDeviceModelName"),
        ];
        let _ = ip_and_model_readable;
        ops.shrink_to_fit();
        ops
    };
    let mut expected = vec![
        Op::Interfaces,
        Op::NodeMap(IfaceTl),
        lookup(IfaceTl, "IncompatibleDeviceCount"),
        access(IfaceTl, "IncompatibleDeviceCount"),
        read(IfaceTl, "IncompatibleDeviceCount"),
        lookup(IfaceTl, "IncompatibleDeviceSelector"),
        access(IfaceTl, "IncompatibleDeviceSelector"),
    ];
    expected.extend(per_device(0, true));
    expected.extend(per_device(1, false));
    assert_eq!(spin.ops(), expected);

    spin.clear_log();
    let cams = health::cameras::spin_camera_enumerator(&spin).expect("enumerate");
    assert_eq!(cams.len(), 1);
    assert_eq!(cams[0].ip.as_deref(), Some("192.168.1.51"));
    assert_eq!(cams[0].link_speed_mbps, Some(1000));
    assert_eq!(cams[0].link_throughput_bytes_per_sec, None);
    let mut expected = vec![Op::Discover(Discover::PYSPIN_SYSTEM), Op::NodeMap(TlDevice)];
    for name in ["DeviceSerialNumber", "GevDeviceIPAddress", "GevDeviceLinkSpeed"] {
        expected.extend([lookup(TlDevice, name), access(TlDevice, name), read(TlDevice, name)]);
    }
    assert_eq!(spin.ops(), expected);
    drop(rig);
}

#[test]
fn busy_poller_cycles_make_no_sdk_call() {
    for status in BUSY_STATUSES {
        let rig = rig(Some(status), &["20000001", "20000002"], None);
        let reports = rig.run_cycles(2);
        assert_eq!(rig.spin.ops(), Vec::<Op>::new(), "{status}: no discovery, no interface listing");
        for report in &reports {
            assert_eq!(report.recording_state, status);
            assert!(!report.cameras.enumerated);
            assert_eq!(report.cameras.detected, ["20000001", "20000002"]);
            assert!(report.cameras.findings.is_empty());
            // The other arms still ran.
            assert_eq!(report.dhcp.findings[0].code, "dhcp_ok");
            assert_eq!(report.host_network.findings[0].code, "host_network_ok");
            assert_eq!(report.overall, Severity::Ok);
        }
    }
}

#[test]
fn busy_poller_does_not_read_held_handles_either() {
    // While recording, the grab threads own the cameras: the poller neither
    // enumerates nor reads attributes off the held handles.
    let recorder = Arc::new(FakeRecorder::new(common::scenario_cams_two()));
    let rig = rig(Some("Recording"), &["20000001", "20000002"], Some(recorder.clone()));
    rig.run_cycles(2);
    assert_eq!(rig.spin.ops(), Vec::<Op>::new());
    assert_eq!(recorder.reads.load(Ordering::SeqCst), 0);
}

#[test]
fn idle_poller_with_held_cameras_never_discovers() {
    let recorder = Arc::new(FakeRecorder::new(common::scenario_cams_two()));
    let rig = rig(Some("Idle"), &["20000001", "20000002"], Some(recorder.clone()));
    let reports = rig.run_cycles(1);
    let ops = rig.spin.ops();
    assert!(discoveries(&ops).is_empty(), "held handles are read; no GigE re-discovery");
    assert!(forbidden(&ops).is_empty());
    assert!(writes(&ops).iter().all(|(kind, _)| *kind == NodeMapKind::IfaceTl));
    assert!(recorder.reads.load(Ordering::SeqCst) >= 8);
    assert!(!reports[0].cameras.enumerated);
    assert_eq!(reports[0].cameras.detected, ["20000001", "20000002"]);
    assert_eq!(reports[0].cameras.cameras[0].link_throughput_bytes_per_sec, Some(125_000_000));
}

#[test]
fn nothing_configured_and_nothing_held_makes_no_sdk_call() {
    for status in FREE_STATUSES {
        let rig = rig(status, &[], Some(Arc::new(FakeRecorder::default())));
        let reports = rig.run_cycles(2);
        assert_eq!(rig.spin.ops(), Vec::<Op>::new(), "{status:?}");
        assert_eq!(reports[0].recording_state, status.filter(|s| !s.is_empty()).unwrap_or("Idle"));
    }
}

#[test]
fn the_status_is_sampled_at_every_poll() {
    // Idle -> Recording -> Idle: discovery stops and resumes with the status.
    let rig = rig(Some("Recording"), &["20000001", "20000002"], None);
    rig.run_cycles(2);
    assert!(discoveries(&rig.spin.ops()).is_empty());
    rig.context.set_status(Some("Idle"));
    rig.run_cycles(1);
    assert!(!discoveries(&rig.spin.ops()).is_empty());
    rig.context.set_status(Some("Starting"));
    // A poll that sampled `Idle` just before the change may still finish.
    std::thread::sleep(Duration::from_millis(50));
    rig.spin.clear_log();
    rig.run_cycles(2);
    assert!(discoveries(&rig.spin.ops()).is_empty());
}

#[test]
fn the_poller_runs_only_after_start() {
    // TestPollerDeferredStart, poller half: constructing the poller (server
    // startup) does not poll; `start()` (first non-empty configure) does.
    let rig = rig(Some("Idle"), &["20000001", "20000002"], None);
    std::thread::sleep(Duration::from_millis(120));
    assert_eq!(rig.spin.ops(), Vec::<Op>::new());
    assert!(!rig.poller.is_started());
    rig.run_cycles(1);
    assert!(!rig.spin.ops().is_empty());
    let _ = AtomicUsize::new(0);
}
