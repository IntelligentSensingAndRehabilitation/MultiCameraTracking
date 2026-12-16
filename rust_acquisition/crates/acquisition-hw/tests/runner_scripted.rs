//! `acquisition_hw::runner` (everything `rs_engine` does after parsing) on
//! `ScriptedSpin` with a fixed gate: no SDK, no hardware, no Python.
//!
//! Covered: the refusals before the SDK is opened (`MCT_NO_HW`, MTU, the
//! `/data` root, the gate, lock contention, output confinement); the exit
//! status mapping 0 / 1 / 2 / 3; `REPORT.json` and `ABORTED.json`; a stop
//! request before the SDK is opened, while it is opened, during configure,
//! during the trial and from the run watchdog; the PTP gate
//! (`allow_ptp_enable` AND idle window AND no `Master`); the PTP watchdog
//! samples between runs and its verdict on the engine's own in-run offsets;
//! `status`; the `--recording` / `--trial` / `--stop-after-frames` contract
//! of the harness drivers; `--synth-lanes` under the test-mode policy the
//! hardware path builds.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use acquisition_core::console::CaptureConsole;
use acquisition_core::engine::{MonitorFactory, NoMonitors, TrialMonitor};
use acquisition_core::scripted::{RigSpec, ScriptedRig, ScriptedSpin};
use acquisition_core::synth::{BankSpec, SynthBank, SynthOptions, SynthRig, DEFAULT_STREAM_BUFFER_COUNT};
use acquisition_hw::cli::{exit, Cli};
use acquisition_hw::gate::{now_epoch, Gate, GateReport};
use acquisition_hw::runner::{self, lock_hardware, Host, Opener};
use acquisition_hw::spin_real::{AccessRule, HostEvidence};
use acquisition_hw::tap::NpyU8;
use serde_json::{json, Value};
use spin_api::policy::{PolicyTarget, SafetyPolicy};

const A: &str = "24000001";
const B: &str = "24000002";

fn rig_with(extra_a: &Value, rate_hz: f64) -> ScriptedRig {
    rig_with_offsets(extra_a, rate_hz, &[10, 20])
}

/// `ptp_offsets_a`: what camera A's successive PTP latches read (the last
/// value repeats).
fn rig_with_offsets(extra_a: &Value, rate_hz: f64, ptp_offsets_a: &[i64]) -> ScriptedRig {
    let camera = |serial: &str, offset: i64, nodes: &Value| {
        json!({"serial": serial, "sensor": {"width": 128, "height": 96},
               "timestamp_offset_ns": offset,
               "ptp_offsets_ns": if serial == A { json!(ptp_offsets_a) } else { json!([10, 20]) },
               "temperatures_c": [40.0, 41.5], "nodes": nodes})
    };
    let slave = json!({"GevIEEE1588": true, "GevIEEE1588Status": "Slave", "GevSCPSPacketSize": 9000});
    let mut nodes_a = slave.clone();
    for (key, value) in extra_a.as_object().into_iter().flatten() {
        nodes_a[key] = value.clone();
    }
    let spec = RigSpec::from_json(&json!({
        "pacing": {"mode": "realtime", "rate_hz": rate_hz},
        "cameras": [camera(B, 1000, &slave), camera(A, 0, &nodes_a)],
    }))
    .expect("the rig spec parses");
    ScriptedRig::new(&spec).expect("the rig builds")
}

fn rig() -> ScriptedRig {
    rig_with(&json!({}), 200.0)
}

/// A gate with fixed answers.
struct FixedGate {
    start: Value,
    watch_calls: AtomicUsize,
    /// `watch` fails from this call on (1-based); 0 never.
    watch_fails_from: usize,
    evidence_calls: AtomicUsize,
    /// Set when the pre-Init gate asks for host evidence, that is, while
    /// configure runs: a stop request that arrives during configure.
    stop_on_evidence: Mutex<Option<Arc<AtomicBool>>>,
}

impl FixedGate {
    fn new(overrides: &Value) -> Arc<Self> {
        let mut start = json!({
            "mode": "start", "ok": true,
            "checks": [{"name": "allocation-window", "ok": true, "detail": "ok"}],
            "allocation": {
                "serials": [A, B], "allow_ptp_enable": false, "gpio_serials": [], "expendable": [],
                "sacrificial_force_ip": [], "allow_packet_size_change": [], "idle_window_epoch": null,
            },
            "link": {"mtu": 9000, "speed": 10000}, "ptp_window_open": false, "endpoints": [],
            "rx_dropped": 0, "test_config": null,
        });
        for (pointer, value) in overrides.as_object().into_iter().flatten() {
            *start.pointer_mut(pointer).unwrap_or_else(|| panic!("no {pointer}")) = value.clone();
        }
        Arc::new(Self {
            start,
            watch_calls: AtomicUsize::new(0),
            watch_fails_from: 0,
            evidence_calls: AtomicUsize::new(0),
            stop_on_evidence: Mutex::new(None),
        })
    }

    fn failing_watch(from: usize) -> Arc<Self> {
        let gate = Self::new(&json!({}));
        Arc::new(Self {
            start: gate.start.clone(),
            watch_calls: AtomicUsize::new(0),
            watch_fails_from: from,
            evidence_calls: AtomicUsize::new(0),
            stop_on_evidence: Mutex::new(None),
        })
    }
}

impl HostEvidence for FixedGate {
    fn check(&self) -> Result<(), String> {
        self.evidence_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(stop) = self.stop_on_evidence.lock().unwrap().as_ref() {
            stop.store(true, Ordering::Release);
        }
        Ok(())
    }
}

impl Gate for FixedGate {
    fn start(&self) -> GateReport {
        GateReport::parse(&self.start.to_string())
    }

    fn generate_test_config(&self, base_config: &Path, out_dir: &Path) -> GateReport {
        std::fs::create_dir_all(out_dir).unwrap();
        let path = out_dir.join(format!("test_{}", base_config.file_name().unwrap().to_string_lossy()));
        match std::fs::copy(base_config, &path) {
            Ok(_) => GateReport::parse(
                &json!({"ok": true, "checks": [{"name": "test-config", "ok": true, "detail": "ok"}],
                        "test_config": path})
                .to_string(),
            ),
            Err(error) => GateReport::failed("test-config", error.to_string()),
        }
    }

    fn synth_config(&self, test_config: &Path, serials: &[String]) -> GateReport {
        // As the helper's `synth-config`: the lanes are appended to camera-info.
        let mut text = std::fs::read_to_string(test_config).unwrap();
        for serial in serials {
            text.push_str(&format!("  {serial}: {{lens_info: synthetic}}\n"));
        }
        let path = test_config.with_file_name(format!(
            "synth_{}",
            test_config.file_name().unwrap().to_string_lossy()
        ));
        std::fs::write(&path, text).unwrap();
        GateReport::parse(
            &json!({"ok": true, "checks": [{"name": "synth-config", "ok": true, "detail": "ok"}],
                    "test_config": path})
            .to_string(),
        )
    }

    fn watch(&self, _root: &Path, _baseline: &Value) -> GateReport {
        let call = self.watch_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.watch_fails_from != 0 && call >= self.watch_fails_from {
            GateReport::failed("production-endpoints", "endpoint lab turned busy (recording_status 'Recording')")
        } else {
            GateReport::parse(
                &json!({"ok": true, "checks": [{"name": "free-space", "ok": true, "detail": "ok"}],
                        "rx_dropped": 0})
                .to_string(),
            )
        }
    }
}

/// One `rs_engine` invocation on the scripted rig.
struct Fixture {
    dir: tempfile::TempDir,
    rig: ScriptedRig,
    gate: Arc<FixedGate>,
    stop: Arc<AtomicBool>,
    opens: Arc<AtomicUsize>,
    no_hw: bool,
    data_root: Option<PathBuf>,
    /// The opener requests a stop: a signal that arrives while the SDK is opened.
    stop_on_open: bool,
    /// The run's policy; `None` is the scripted rig's own (parity).
    policy: Option<Arc<SafetyPolicy>>,
    /// The engine's monitor factory; `None` is no monitor.
    monitors: Option<Arc<dyn MonitorFactory>>,
}

/// Stands where the engine starts a trial's system monitor and records what
/// the run's policy says there: the rig it was told, and whether the
/// interface's `ActionCommand` is allowed.
struct PolicyProbe {
    policy: Arc<SafetyPolicy>,
    seen: Mutex<Vec<Seen>>,
}

/// The policy's rig and its verdict on the interface's `ActionCommand`.
type Seen = (BTreeSet<String>, Result<(), String>);

impl MonitorFactory for PolicyProbe {
    fn start(&self, _nic: Option<&str>, _disk: Option<&str>) -> Option<Arc<dyn TrialMonitor>> {
        let verdict = self.policy.check_execute(PolicyTarget::interface(), "ActionCommand");
        self.seen.lock().unwrap().push((self.policy.rig(), verdict.map_err(|e| e.to_string())));
        None
    }
}

impl Fixture {
    fn new(rig: ScriptedRig, gate: Arc<FixedGate>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("two_cam.yaml"),
            "meta-info: {setup: synthetic, note: wp60}\n\
             acquisition-type: max_frames\n\
             acquisition-settings: {exposure_time: 15000, frame_rate: 30, chunk_data: [], video_segment_len: 0}\n\
             gpio-settings: {line0: 'Off', line2: 'Off', line3: 'Off'}\n\
             camera-info:\n  24000001: {lens_info: synthetic}\n  24000002: {lens_info: synthetic}\n",
        )
        .unwrap();
        Self {
            dir,
            rig,
            gate,
            stop: Arc::new(AtomicBool::new(false)),
            opens: Arc::new(AtomicUsize::new(0)),
            no_hw: false,
            data_root: None,
            stop_on_open: false,
            policy: None,
            monitors: None,
        }
    }

    fn root(&self) -> PathBuf {
        std::fs::canonicalize(self.dir.path()).unwrap()
    }

    fn run_dir(&self) -> PathBuf {
        self.root().join("r1")
    }

    fn host(&self, with_sdk: bool) -> Host<ScriptedSpin> {
        let (rig, opens) = (self.rig.clone(), Arc::clone(&self.opens));
        let stop_on_open = self.stop_on_open.then(|| Arc::clone(&self.stop));
        let open: Opener<ScriptedSpin> = Arc::new(move |_policy, _log| {
            opens.fetch_add(1, Ordering::SeqCst);
            if let Some(stop) = &stop_on_open {
                stop.store(true, Ordering::Release);
            }
            Ok(rig.system())
        });
        let stop = Arc::clone(&self.stop);
        Host {
            open: with_sdk.then_some(open),
            gate: Some(self.gate.clone()),
            stop: Arc::new(move || stop.load(Ordering::Acquire)),
            no_hw: self.no_hw,
            data_root: self.data_root.clone(),
            console: Arc::new(CaptureConsole::new()),
            monitors: Some(self.monitors.clone().unwrap_or_else(|| Arc::new(NoMonitors))),
            access: AccessRule::IfPresent,
            policy: Some(self.policy.clone().unwrap_or_else(|| Arc::clone(self.rig.policy()))),
            abort_grace: Duration::from_secs(2),
            synth: Some(Arc::new(small_synth_rig)),
        }
    }

    /// Run `command line` (the config, root and run id are appended).
    fn run(&self, line: &str) -> i32 {
        self.run_on(line, true)
    }

    fn run_on(&self, line: &str, with_sdk: bool) -> i32 {
        let mut args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        let root = self.dir.path().to_str().unwrap().to_owned();
        let needs_config = !matches!(args[0].as_str(), "status" | "h2-errors" | "plan");
        if needs_config {
            args.extend(["--config".to_owned(), format!("{root}/two_cam.yaml")]);
        }
        args.extend(["--root".to_owned(), root, "--run-id".to_owned(), "r1".to_owned()]);
        args.extend(["--video".to_owned(), "none".to_owned()]);
        let cli = Cli::parse(&args).expect("the command line parses").expect("not --help");
        runner::run(&cli, self.host(with_sdk))
    }

    fn report(&self) -> Value {
        let path = self.run_dir().join("REPORT.json");
        serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
            .unwrap()
    }

    fn aborted(&self) -> Option<Value> {
        std::fs::read(self.run_dir().join("ABORTED.json")).ok().map(|b| serde_json::from_slice(&b).unwrap())
    }

    /// After a run: every handle is back and the locks are free.
    fn assert_released(&self) {
        assert!(self.rig.handle_balance().is_zero(), "{:?}", self.rig.handle_balance());
        let serials: BTreeSet<String> = [A.to_owned(), B.to_owned()].into();
        lock_hardware(&self.root(), &serials).expect("the hardware locks are free again");
    }

    /// Nothing was opened and nothing was written for the run.
    fn assert_untouched(&self) {
        assert_eq!(self.opens.load(Ordering::SeqCst), 0, "the SDK was never opened");
        assert!(!self.run_dir().join("REPORT.json").exists());
    }
}

fn statuses(report: &Value) -> Vec<String> {
    report["statuses"].as_array().into_iter().flatten().map(|s| s.as_str().unwrap().to_owned()).collect()
}

// ---------------------------------------------------------------------------
// The happy paths and the exit status
// ---------------------------------------------------------------------------

#[test]
fn validate_sync_runs_restores_releases_and_reports() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let code = fixture.run("validate-sync --frames 12 --settings-dump");
    let report = fixture.report();
    let passed = report["validation"]["passed"] == true;
    // 0 with a positive verdict, 1 with a negative one: never 3, the run completed.
    assert_eq!(code, if passed { exit::OK } else { exit::FAILED }, "{report:#}");
    assert_eq!(report["status"], if passed { "ok" } else { "failed" });
    assert_eq!(report["released"], true, "{report:#}");
    assert_eq!(report["restored"], true);
    assert_eq!(report["validation"]["n_frames"], 12);
    assert_eq!(report["ptp_gate_open"], false);
    assert_eq!(report["ptp_master_seen"], false);
    assert!(report["settings_dump"]["dumps"]["after_run"][A].is_object());
    // Two between-run PTP samples (before and after) of each camera, none during the trial.
    let samples = report["ptp_samples"].as_array().unwrap();
    assert_eq!(samples.len(), 4, "{samples:?}");
    assert!(samples.iter().all(|s| s["kind"] == "between_runs" && s["status"] == "Slave"));
    assert!(fixture.aborted().is_none(), "no ABORTED.json on a completed run");
    assert!(fixture.run_dir().join("rust_write_log.jsonl").exists());
    assert!(fixture.root().join("configs/test_two_cam.yaml").exists(), "the generated test config");
    assert!(fixture.gate.evidence_calls.load(Ordering::SeqCst) >= 1, "the pre-Init gate asked the host");
    fixture.assert_released();
}

#[test]
fn the_single_cam_contract_records_under_the_given_path() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let recording = fixture.run_dir().join("rust/rec");
    let code = fixture.run(&format!("record --frames 10 --recording {}", recording.display()));
    let report = fixture.report();
    assert_eq!(code, exit::OK, "{report:#}");
    assert_eq!(report["status"], "ok");
    assert_eq!(report["released"], true);
    assert!(report["restore"][A]["steps"].is_array(), "restore per serial, as settings_diff reads it");
    assert!(fixture.run_dir().join("rust/rec.json").exists(), "the sidecar next to the recording path");
    assert_eq!(report["recording"], json!(["rec.json"]));
    assert_eq!(report["records"].as_array().unwrap().len(), 1);
    fixture.assert_released();
}

#[test]
fn the_run_diff_contract_names_the_trial_saves_the_records_and_stops_after_n_rows() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let started = Instant::now();
    let code = fixture.run("record --frames 100000 --trial walk --stop-after-frames 20");
    assert!(started.elapsed() < Duration::from_secs(60), "the row stop ended the trial");
    let report = fixture.report();
    assert_eq!(code, exit::OK, "a planned stop is not an abort: {report:#}");
    assert_eq!(report["status"], "ok");
    assert!(fixture.aborted().is_none());
    assert_eq!(report["stop_after_frames"], 20);
    assert_eq!(report["stop_requested_at"], 20);
    let names: Vec<String> = std::fs::read_dir(fixture.run_dir().join("rust"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names.len(), 1, "{names:?}");
    // harness/run_diff.py: SIDECAR_NAME = <trial>_<YYYYMMDD>_<HHMMSS>.json
    let stem = names[0].strip_suffix(".json").expect("a sidecar");
    let stamp = stem.strip_prefix("walk_").expect("the trial name");
    assert!(stamp.len() == 15 && stamp.as_bytes()[8] == b'_', "{stamp}");
    let records: Value =
        serde_json::from_slice(&std::fs::read(fixture.run_dir().join("records.json")).unwrap()).unwrap();
    assert_eq!(records.as_array().unwrap().len(), 1);
    for key in ["filename", "timestamp_spread", "recording_timestamp", "duration", "frame_skip_count"] {
        assert!(records[0].get(key).is_some(), "{key}");
    }
    assert_eq!(report["records_file"], "records.json");
    fixture.assert_released();
}

// ---------------------------------------------------------------------------
// Refusals before the SDK is opened (exit 2)
// ---------------------------------------------------------------------------

#[test]
fn refusals_happen_before_the_sdk_is_opened() {
    // No SDK in the build.
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    assert_eq!(fixture.run_on("validate-sync --frames 5", false), exit::REFUSED);
    fixture.assert_untouched();

    // MCT_NO_HW=1.
    let mut fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    fixture.no_hw = true;
    assert_eq!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
    fixture.assert_untouched();

    // The gate failed.
    let failed = FixedGate::new(&json!({
        "/ok": false,
        "/checks": [{"name": "allocation-window", "ok": false, "detail": "outside the allocation window"}],
    }));
    let fixture = Fixture::new(rig(), failed);
    assert_eq!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
    fixture.assert_untouched();

    // The NIC is not jumbo (plan §9.6); --allow-non-jumbo overrides.
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({"/link/mtu": 1500})));
    assert_eq!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
    fixture.assert_untouched();
    assert_ne!(fixture.run("validate-sync --frames 5 --allow-non-jumbo"), exit::REFUSED);
    assert_eq!(fixture.report()["released"], true);

    // The run root's real path is not under /data (plan §9.4).
    let mut fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    fixture.data_root = Some(PathBuf::from("/data"));
    assert_eq!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
    fixture.assert_untouched();
    assert!(!fixture.run_dir().exists(), "nothing is created for a refused root");

    // The allocation names no camera.
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({"/allocation/serials": []})));
    assert_eq!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
    fixture.assert_untouched();
}

#[test]
fn a_held_hardware_lock_refuses_the_run() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    // Another run holds one camera's lock (harness/alloc.py: HwLock layout).
    let other: BTreeSet<String> = [B.to_owned()].into();
    std::fs::create_dir_all(fixture.root().join("locks")).unwrap();
    let held = std::fs::File::create(fixture.root().join(format!("locks/{B}.lock"))).unwrap();
    held.try_lock().unwrap();
    assert_eq!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
    fixture.assert_untouched();
    drop(held);
    // The refused run released the locks it had taken before the contended one.
    let all = lock_hardware(&fixture.root(), &other).unwrap();
    drop(all);
    assert_ne!(fixture.run("validate-sync --frames 5"), exit::REFUSED);
}

#[test]
fn outputs_are_confined_to_the_run_root() {
    let outside = tempfile::tempdir().unwrap();
    let cases = |fixture: &Fixture| {
        let root = fixture.root();
        vec![
            format!("record --frames 5 --write-log {}/log.jsonl", outside.path().display()),
            format!("record --frames 5 --write-log {}/r1/../../escaped.jsonl", root.display()),
            format!("diag-recording --frames 5 --output-dir {}/../../x", root.display()),
            format!("diag-recording --frames 5 --output-dir {}", outside.path().display()),
            format!("record --frames 5 --recording {}/other-run/rust/rec", root.display()),
            format!("record --frames 5 --recording {}/rec", outside.path().display()),
        ]
    };
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    for line in cases(&fixture) {
        assert_eq!(fixture.run(&line), exit::REFUSED, "{line}");
        fixture.assert_untouched();
        assert!(!fixture.run_dir().exists(), "{line}: nothing is created for a refused path");
    }
    assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
}

// ---------------------------------------------------------------------------
// Stops and aborts (exit 3, ABORTED.json, cameras restored and released)
// ---------------------------------------------------------------------------

fn assert_aborted(fixture: &Fixture, code: i32, needle: &str) -> Value {
    let report = fixture.report();
    assert_eq!(code, exit::ABORTED, "{report:#}");
    assert_eq!(report["status"], "aborted");
    assert!(report["reason"].as_str().unwrap().contains(needle), "{}", report["reason"]);
    let aborted = fixture.aborted().expect("ABORTED.json");
    assert_eq!(aborted["schema"], "mct-hw-aborted");
    assert_eq!(aborted["reason"], report["reason"]);
    assert_eq!(aborted["run_id"], "r1");
    assert_eq!(aborted["released"], report["released"]);
    assert!(aborted.get("found_state").is_some() && aborted.get("restore").is_some());
    fixture.assert_released();
    report
}

/// A stop that is already latched when the command starts (a signal during
/// the gate's NIC measurement, the locks, the encoder probe): the SDK is not
/// opened, so no camera is initialised or written.
#[test]
fn a_stop_requested_before_the_sdk_is_opened_opens_nothing() {
    for line in ["record --frames 100000", "validate-sync --frames 5", "configure", "status"] {
        let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
        fixture.stop.store(true, Ordering::Release);
        let code = fixture.run(line);
        let report = assert_aborted(&fixture, code, "stop requested (SIGINT / SIGTERM)");
        assert_eq!(fixture.opens.load(Ordering::SeqCst), 0, "{line}: the SDK was never opened");
        assert_eq!(fixture.gate.evidence_calls.load(Ordering::SeqCst), 0, "{line}: no Init was attempted");
        assert_eq!(report["initialised"], json!([]), "{line}: {report:#}");
        assert_eq!(report["restore"], json!({}), "{line}: nothing was written, nothing to restore");
        assert!(report.get("camera_status").is_none(), "{line}: configure did not run");
        assert!(statuses(&report).is_empty(), "{line}: {report:#}");
        assert_eq!(report["released"], true);
        assert_eq!(report["restored"], true);
    }
}

/// A stop that arrives while the SDK is opened (the engine's construction
/// enumerates, it writes nothing): configure is skipped.
#[test]
fn a_stop_requested_while_the_sdk_is_opened_skips_configure() {
    let mut fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    fixture.stop_on_open = true;
    let code = fixture.run("record --frames 100000");
    let report = assert_aborted(&fixture, code, "stop requested (SIGINT / SIGTERM)");
    assert_eq!(fixture.opens.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.gate.evidence_calls.load(Ordering::SeqCst), 0, "no Init was attempted");
    assert_eq!(report["initialised"], json!([]), "{report:#}");
    assert!(report.get("camera_status").is_none(), "configure did not run");
    assert!(!statuses(&report).iter().any(|s| s == "Recording"));
    assert_eq!(report["released"], true);
}

/// The WP60a verifier's case: SIGINT while configure runs. The engine drops
/// a stop that arrives with no trial active, so the runner itself must not
/// start the trial; what configure wrote is restored.
#[test]
fn a_stop_requested_during_configure_prevents_the_trial() {
    let gate = FixedGate::new(&json!({}));
    let fixture = Fixture::new(rig(), gate.clone());
    *gate.stop_on_evidence.lock().unwrap() = Some(Arc::clone(&fixture.stop));
    let started = Instant::now();
    let code = fixture.run("record --frames 100000");
    assert!(started.elapsed() < Duration::from_secs(30));
    let report = assert_aborted(&fixture, code, "stop requested (SIGINT / SIGTERM)");
    assert!(gate.evidence_calls.load(Ordering::SeqCst) >= 1, "the stop arrived during configure");
    assert!(!statuses(&report).iter().any(|s| s == "Recording"), "no trial started: {report:#}");
    assert!(report.get("records").is_none());
    assert_eq!(report["released"], true);
    assert_eq!(report["restored"], true, "configure's writes were restored: {report:#}");
    assert_eq!(report["restore"][A]["ok"], true);
}

#[test]
fn a_stop_during_the_trial_ends_it_and_leaves_the_cameras_as_found() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let stop = Arc::clone(&fixture.stop);
    let signaller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(700));
        stop.store(true, Ordering::Release);
    });
    let started = Instant::now();
    let code = fixture.run("record --frames 100000");
    signaller.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(60), "the trial was bounded by the stop, not by --frames");
    let report = assert_aborted(&fixture, code, "stop requested (SIGINT / SIGTERM)");
    assert_eq!(report["released"], true);
    assert_eq!(report["restored"], true);
}

#[test]
fn a_stop_file_aborts_too() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let stop_file = fixture.root().join("STOP");
    std::fs::write(&stop_file, "").unwrap();
    let code = fixture.run(&format!("validate-sync --frames 100000 --stop-file {}", stop_file.display()));
    let report = assert_aborted(&fixture, code, "stop requested (stop file)");
    assert!(report.get("validation").is_none());
}

#[test]
fn a_run_watchdog_rule_aborts_the_trial() {
    let gate = FixedGate::failing_watch(2);
    let fixture = Fixture::new(rig(), gate.clone());
    let started = Instant::now();
    let code = fixture.run("record --frames 100000 --watch-interval-s 0.2");
    assert!(started.elapsed() < Duration::from_secs(60));
    let report = assert_aborted(&fixture, code, "watchdog: production-endpoints: endpoint lab turned busy");
    assert!(gate.watch_calls.load(Ordering::SeqCst) >= 2);
    let rounds = report["watchdog_rounds"].as_array().unwrap();
    assert_eq!(rounds[0]["ok"], true);
    assert_eq!(rounds.last().unwrap()["ok"], false);
    assert_eq!(report["released"], true);
    assert_eq!(report["restored"], true);
}

// ---------------------------------------------------------------------------
// PTP (plan §9.3)
// ---------------------------------------------------------------------------

fn ptp_gate(allow: bool, idle_window: bool, harness_open: bool) -> Arc<FixedGate> {
    let now = now_epoch();
    FixedGate::new(&json!({
        "/allocation/allow_ptp_enable": allow,
        "/allocation/idle_window_epoch": if idle_window { json!([now - 60.0, now + 3600.0]) } else { Value::Null },
        "/ptp_window_open": harness_open,
    }))
}

/// A camera found with IEEE1588 off may be initialised (and PTP-enabled by
/// configure) only with `allow_ptp_enable` AND an idle window that contains
/// now. The verifier's cases (a) and (b).
#[test]
fn a_camera_found_with_ptp_off_needs_the_permission_and_the_idle_window() {
    let off = json!({"GevIEEE1588": false});
    for (allow, window, harness, what) in [
        (true, false, false, "the owner's allocation: allow_ptp_enable without an idle window"),
        (false, true, false, "an idle window without allow_ptp_enable"),
        (true, true, false, "the harness says closed"),
    ] {
        let fixture = Fixture::new(rig_with(&off, 200.0), ptp_gate(allow, window, harness));
        let code = fixture.run("validate-sync --frames 5");
        let report = assert_aborted(&fixture, code, "GevIEEE1588 is Some(false) and the PTP gate is closed");
        assert_eq!(report["ptp_gate_open"], false, "{what}");
        assert_eq!(report["found_state"][A]["accepted"], false, "{what}");
        assert_eq!(report["found_state"][A]["GevIEEE1588"], false);
        assert!(!fixture.rig.policy().facts(Some(A)).ptp_window, "{what}: the policy's PTP window stays closed");
        assert!(!statuses(&report).iter().any(|s| s == "Recording"), "{what}");
        // Refused before any write: nothing to restore on that camera.
        assert!(report["restore"].get(A).is_none_or(|r| r["ok"] == true), "{what}: {report:#}");
    }

    let fixture = Fixture::new(rig_with(&off, 200.0), ptp_gate(true, true, true));
    let code = fixture.run("validate-sync --frames 5");
    let report = fixture.report();
    assert_eq!(report["ptp_gate_open"], true);
    assert_eq!(report["found_state"][A]["accepted"], true, "{report:#}");
    assert_eq!(report["ptp_enabled"], json!([A]), "the convergence gate is armed for the camera");
    assert!(report["ptp_samples"].as_array().unwrap().iter().any(|s| s["serial"] == A && s["converging"] == true));
    assert_ne!(code, exit::REFUSED);
    assert_eq!(report["released"], true);
    fixture.assert_released();
}

/// Condition (c): an allowlisted camera that reads `Master` closes the gate
/// and aborts the run before a trial.
#[test]
fn a_camera_that_reads_master_closes_the_ptp_gate_and_aborts() {
    let master = json!({"GevIEEE1588Status": "Master"});
    let fixture = Fixture::new(rig_with(&master, 200.0), ptp_gate(true, true, true));
    let code = fixture.run("record --frames 50");
    let report = assert_aborted(&fixture, code, "PTP watchdog (before the run)");
    assert!(report["reason"].as_str().unwrap().contains(&format!("camera {A} is PTP Master")));
    assert_eq!(report["ptp_gate_open"], true, "the gate was open at the start");
    assert_eq!(report["ptp_master_seen"], true);
    assert_eq!(report["found_state"][A]["GevIEEE1588Status"], "Master");
    assert!(!fixture.rig.policy().facts(Some(A)).ptp_window, "the policy's PTP window was closed");
    assert!(!statuses(&report).iter().any(|s| s == "Recording"), "no trial started");
    assert_eq!(report["released"], true);
    assert_eq!(report["restored"], true);

    // Found with PTP off while another camera is Master: refused at Init even
    // inside an idle window. Camera B is initialised first or second; either
    // way no camera is PTP-enabled after the Master was seen.
    let both = json!({"GevIEEE1588Status": "Master", "GevIEEE1588": false});
    let fixture = Fixture::new(rig_with(&both, 200.0), ptp_gate(true, true, true));
    let code = fixture.run("validate-sync --frames 5");
    let report = assert_aborted(&fixture, code, "the PTP gate is closed");
    assert_eq!(report["ptp_master_seen"], true);
    assert_eq!(report["ptp_enabled"], json!([]));
}

/// Plan §9.3 Watchdog (b): the offsets the engine itself read at the start
/// and the end of the trial (the sidecar's `ptp_offset_start` /
/// `ptp_offset_end`) are judged after it, without a camera access.
#[test]
fn the_engines_own_in_run_offsets_are_judged_after_the_trial() {
    // A good run: both kinds of sample are in the report, nothing is violated.
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let code = fixture.run("record --frames 100000 --trial walk --stop-after-frames 10");
    let report = fixture.report();
    assert_eq!(code, exit::OK, "{report:#}");
    let samples = report["ptp_samples"].as_array().unwrap();
    for kind in ["between_runs", "ptp_offset_start", "ptp_offset_end"] {
        for serial in [A, B] {
            assert!(samples.iter().any(|s| s["kind"] == kind && s["serial"] == serial), "{kind} {serial}: {samples:?}");
        }
    }

    // Camera A is in tolerance at the between-run sample and 5 ms off at
    // the engine's own reads.
    let fixture = Fixture::new(rig_with_offsets(&json!({}), 200.0, &[10, 5_000_000]), FixedGate::new(&json!({})));
    let code = fixture.run("record --frames 100000 --trial walk --stop-after-frames 10");
    let report = assert_aborted(&fixture, code, "PTP watchdog (in-run offsets)");
    let reason = report["reason"].as_str().unwrap();
    assert!(reason.contains(&format!("camera {A} ptp_offset_start is 5000000 ns (limit 1000000 ns)")), "{reason}");
    assert!(!reason.contains(&format!("camera {B}")), "{reason}");
    let samples = report["ptp_samples"].as_array().unwrap();
    assert!(samples.iter().any(|s| s["kind"] == "between_runs" && s["serial"] == A && s["offset_ns"] == 10));
    assert!(samples.iter().any(|s| s["kind"] == "ptp_offset_start" && s["serial"] == A && s["offset_ns"] == 5_000_000));
    // The trial itself completed and is reported; the run is not a pass.
    assert!(report["records"].is_array(), "{report:#}");
    assert_eq!(report["released"], true);
    assert_eq!(report["restored"], true);
}

/// `rs_engine status`: the between-run PTP sample (plan §9.3 Watchdog (a)).
#[test]
fn status_reads_the_ptp_state_of_every_allowlisted_camera() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let code = fixture.run("status");
    let report = fixture.report();
    assert_eq!(code, exit::OK, "{report:#}");
    assert_eq!(report["status"], "ok");
    let result = &report["result"];
    for serial in [A, B] {
        assert_eq!(result["ptp"][serial]["status"], "Slave", "{result:#}");
        assert!(result["ptp"][serial]["offset_ns"].is_i64(), "the latched offset: {result:#}");
    }
    assert_eq!(result["violations"], json!([]));
    assert_eq!(result["visible"].as_array().unwrap().len(), 2);
    assert_eq!(report["released"], true, "every camera was DeInit-ed again: {report:#}");
    assert_eq!(report["initialised"], json!([A, B]));
    // (Node operations reach the write log through the SDK wrapper's event
    // sink, which ScriptedSpin does not have: the log's content is covered by
    // tests/c_fake.)
    fixture.assert_released();

    // A Master is a violation: exit 1 (the sample completed), and it is reported.
    let fixture = Fixture::new(rig_with(&json!({"GevIEEE1588Status": "Master"}), 200.0), FixedGate::new(&json!({})));
    let code = fixture.run("status");
    let report = fixture.report();
    assert_eq!(code, exit::FAILED, "{report:#}");
    assert_eq!(report["status"], "failed");
    assert_eq!(report["result"]["ptp"][A]["status"], "Master");
    assert!(report["result"]["violations"][0].as_str().unwrap().contains("is PTP Master"));
    assert_eq!(report["ptp_master_seen"], true);
    assert_eq!(report["released"], true);
    fixture.assert_released();
}

// ---------------------------------------------------------------------------
// The WP61 / WP70 record options and the REPORT.json metrics
// ---------------------------------------------------------------------------

/// The SynthSpin lanes of the tests: small frames, the same machinery.
fn small_synth_rig(lanes: usize, fps: f64) -> Result<SynthRig, String> {
    let bank = Arc::new(SynthBank::generate(&BankSpec::small(128, 96, 4)).map_err(|e| e.to_string())?);
    let spec = SynthRig::rig_spec(lanes, &bank, fps, DEFAULT_STREAM_BUFFER_COUNT);
    SynthRig::with_spec(&spec, bank, &SynthOptions::default()).map_err(|e| e.to_string())
}

#[test]
fn a_recorded_trial_reports_the_metrics_the_harness_reads() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let code = fixture.run("record --frames 100000 --trial walk --stop-after-frames 20");
    let report = fixture.report();
    assert_eq!(code, exit::OK, "{report:#}");
    for serial in [A, B] {
        // harness/run_diff.py H3: first GetNextImage return after the action command.
        assert!(report["first_frame_latency_ns"][serial].as_u64().is_some_and(|ns| ns > 0), "{report:#}");
        // The start stall: the action command to the grab thread's first GetNextImage call.
        // Hardware loses frames once it exceeds 0.25 s + StreamBufferCount frame periods.
        let stall = report["grab_start_delay_ns"][serial].as_u64().expect("grab_start_delay_ns");
        assert!(stall < 200_000_000, "the grab thread of {serial} started {stall} ns after the action command");
        assert!(stall <= report["first_frame_latency_ns"][serial].as_u64().unwrap());
        // harness/bench.py TL_ZERO.
        let delta = &report["tl_stream_delta"][serial];
        assert!(delta.is_object(), "{report:#}");
        assert!(report["stream_buffer"][serial].is_object());
        let cam = &report["metrics"]["per_camera"][serial];
        assert!(cam["frames_complete"].as_u64().unwrap() >= 20, "{cam:#}");
        assert_eq!(cam["synthetic"], false);
    }
    assert_eq!(report["discovery_calls_during_recording"], 0, "{report:#}");
    assert!(report["discovery_calls_total"].as_u64().unwrap() >= 1);
    assert_eq!(report["recorder_overflow_drops"], 0, "{report:#}");
    assert_eq!(report["nvenc_sessions"], json!({"opened": 0, "closed": 0}));
    assert_eq!(report["lane_count"], 2);
    assert_eq!(report["lanes"].as_array().unwrap().len(), 2);
    let metrics = &report["metrics"];
    assert_eq!(metrics["recorder_overflow_drops"], 0);
    assert_eq!(metrics["synth_drops"], 0);
    assert!(metrics["rows"].as_u64().unwrap() >= 20);
    for path in [("grab_service_ms", "p99"), ("grab_service_ms", "max"), ("grab_gap_periods", "p999"),
                 ("lane_lag_s", "p99"), ("lane_lag_s", "max"), ("aligner_row_latency_ms", "p99")] {
        assert!(metrics[path.0][path.1].is_number(), "{path:?}: {metrics:#}");
    }
    assert!(report["task_affinity"].is_object(), "{report:#}");
    assert!(report.get("raw_tap").is_none() && !fixture.run_dir().join("raw_tap").exists());
    fixture.assert_released();
}

#[test]
fn validate_sync_reports_the_grab_side_figures_only() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    fixture.run("validate-sync --frames 12");
    let report = fixture.report();
    assert!(report["first_frame_latency_ns"][A].is_number(), "{report:#}");
    assert!(report["lane_count"].is_null() && report["recorder_overflow_drops"].is_null());
    assert!(report["metrics"]["grab_service_ms"]["n"].as_u64().unwrap() >= 24);
    fixture.assert_released();
}

#[test]
fn raw_tap_writes_the_first_and_last_frames_of_every_lane() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let code = fixture.run("record --frames 100000 --trial walk --stop-after-frames 20 --raw-tap 3");
    let report = fixture.report();
    assert_eq!(code, exit::OK, "{report:#}");
    let tap_dir = fixture.run_dir().join("raw_tap");
    let index: Value = serde_json::from_slice(&std::fs::read(tap_dir.join("tap.json")).unwrap()).unwrap();
    assert!(index["pixel_format"].is_string() && index["fps"].is_number(), "{index:#}");
    assert_eq!(report["raw_tap"]["frames_per_end"], 3);
    for serial in [A, B] {
        let array = NpyU8::parse(&std::fs::read(tap_dir.join(format!("{serial}.raw.npy"))).unwrap()).unwrap();
        assert_eq!(array.shape, vec![6, 96, 128], "(2N, H, W)");
        assert_eq!(array.data.len(), 6 * 96 * 128);
    }
    fixture.assert_released();
}

#[test]
fn synth_lanes_join_the_real_cameras_in_one_engine() {
    let fixture = Fixture::new(rig(), FixedGate::new(&json!({})));
    let code = fixture.run("record --frames 100000 --trial mixed --stop-after-frames 15 --synth-lanes 2");
    let report = fixture.report();
    assert_eq!(code, exit::OK, "{report:#}");
    assert_eq!(report["synth_lanes"], 2);
    let synth: Vec<String> =
        report["synth_serials"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect();
    assert_eq!(synth, ["24100001", "24100002"]);
    assert_eq!(report["lane_count"], 4, "{report:#}");
    for serial in &synth {
        let cam = &report["metrics"]["per_camera"][serial];
        assert_eq!(cam["synthetic"], true, "{report:#}");
        assert!(cam["frames_complete"].as_u64().unwrap() >= 15);
        assert!(report["first_frame_latency_ns"][serial].is_number(), "one action command starts both kinds");
        assert!(report["synth"][serial]["delivered"].as_u64().unwrap() >= 15);
    }
    for serial in [A, B] {
        assert_eq!(report["metrics"]["per_camera"][serial]["synthetic"], false);
    }
    assert!(report["metrics"]["synth_drops"].is_u64());
    assert!(report["metrics"]["synth_drops_tail"].is_u64());
    for serial in &synth {
        assert!(report["synth"][serial]["dropped_tail"].is_u64(), "{report:#}");
    }
    assert_eq!(report["recorder_overflow_drops"], 0, "{report:#}");
    // The real cameras were restored and released; the synthetic ones never touched the rig.
    assert_eq!(report["released"], true);
    assert!(report["restore"].as_object().unwrap().keys().all(|serial| !synth.contains(serial)), "{report:#}");
    assert!(fixture.root().join("configs/synth_test_two_cam.yaml").exists());
    fixture.assert_released();
}

/// The H4m case on the policy the hardware path builds: test mode, allowlist
/// = the allocated real serials. The engine reports the whole mixed rig to
/// the policy at configure; with the synthetic serials in it the policy
/// would deny the real interface's `ActionCommand` (`holds_cameras`) and no
/// trial could start on hardware.
#[test]
fn synth_lanes_start_a_trial_under_the_test_mode_policy_of_the_allocation() {
    for (line, lanes) in [
        ("record --frames 100000 --trial mixed --stop-after-frames 15 --synth-lanes 2", 4),
        ("record --frames 100000 --trial plain --stop-after-frames 15", 2),
    ] {
        let gate = FixedGate::new(&json!({}));
        let policy = Arc::new(SafetyPolicy::test(gate.start().grants()).expect("the grants are valid"));
        let probe = Arc::new(PolicyProbe { policy: Arc::clone(&policy), seen: Mutex::new(Vec::new()) });
        let mut fixture = Fixture::new(rig(), gate);
        fixture.policy = Some(Arc::clone(&policy));
        fixture.monitors = Some(probe.clone());
        let code = fixture.run(line);
        let report = fixture.report();
        assert_eq!(code, exit::OK, "{line}: {report:#}");
        assert_eq!(report["lane_count"], lanes, "{line}: {report:#}");
        let seen = probe.seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "{line}: one trial start");
        let (held, verdict) = &seen[0];
        assert_eq!(held, &BTreeSet::from([A.to_owned(), B.to_owned()]), "{line}: the rig is the real cameras");
        assert_eq!(verdict, &Ok(()), "{line}: the action command is allowed at the trial start");
        assert!(policy.rig().is_empty(), "{line}: close cleared the rig");
        fixture.assert_released();
    }
}

/// The engine schedules the action command from the timestamp latch of the
/// first camera in string order, which must be a real one.
#[test]
fn synth_lanes_are_refused_when_a_synthetic_serial_would_sort_first() {
    let gate = FixedGate::new(&json!({"/allocation/serials": ["24200001", "24200002"]}));
    let fixture = Fixture::new(rig(), gate);
    let code = fixture.run("record --frames 10 --synth-lanes 2");
    assert_eq!(code, exit::REFUSED);
    fixture.assert_untouched();
    // An exact clash is refused too.
    let gate = FixedGate::new(&json!({"/allocation/serials": [A, "24100002"]}));
    let fixture = Fixture::new(rig(), gate);
    assert_eq!(fixture.run("record --frames 10 --synth-lanes 2"), exit::REFUSED);
    fixture.assert_untouched();
}
