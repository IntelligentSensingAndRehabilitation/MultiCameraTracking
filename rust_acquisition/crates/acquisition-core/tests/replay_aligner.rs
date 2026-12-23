//! The aligner against the Python oracle (work package WP23, plan §8 L-B3 and
//! QA §6.2 T4b/T4c).
//!
//! # Part 1: B3 interleaving replay
//!
//! Every trial of `rust_acquisition/fixtures/engine/` has a trace of what the
//! oracle's threads observed. Here the Rust aligner
//! ([`acquisition_core::aligner::Aligner`]) and the Rust JSON writer
//! ([`acquisition_core::sidecar::Writer`]) consume that trace through
//! [`ReplaySched`] and must produce
//!
//! * the oracle's sidecar files, byte for byte, and its records;
//! * its progress sequence (`status.json`) and preview sequence
//!   (`preview.json`);
//! * its row count and its `_timespread_alerts` (`trial.json`).
//!
//! What is under test and what is an input:
//!
//! | Sidecar content | Comes from |
//! |---|---|
//! | every per-row list, `ptp_jump_events`, `timespread_alerts`, `sync_timeout_events` | the Rust aligner, from the trace |
//! | file boundaries, live cuts, key order, compaction, bytes, records | the Rust writer, from the trace |
//! | `camera_error_summary`, lengths of the live lists | the trace (`live_config`) |
//! | `system_snapshots` | the trace (`monitor_snapshots`) |
//! | `frame_skip_events` entries (grab loop, WP22), `camera_stream_stats`, `ptp_offset_*`, `camera_temperature_*` (start and teardown, WP24), `camera_config_hash`, `camera_info`, `meta_info`, `system_info` (WP11) | read back from the golden file: they belong to other stages and are constant inputs here |
//!
//! The trial parameters (`max_frames`, mode, diagnostics level, thresholds,
//! preview) come from the scenario; the frame rate from the oracle's node-op
//! log (the last camera's `AcquisitionFrameRate` read, K10).
//!
//! Hang-class trials have a trace that ends where the oracle hung. There the
//! replay must run exactly to the end of the recorded stream (a divergence
//! anywhere earlier fails), and everything the oracle produced up to that
//! point must be reproduced.
//!
//! # Part 2: live runs (real channels, [`LiveSched`])
//!
//! * **T4b, aligner part:** the six silent-camera scenarios, driven by the
//!   items the oracle's grab threads delivered. Python hangs (K45); the Rust
//!   expectation is the scenario's `rust_expect.json` (DV25).
//! * **Self-replay:** the trace recorded from each T4b run replays to the same
//!   sidecar bytes, including the Rust-only observation kinds.
//! * **T4c:** the aligner exits while grab threads are blocked on full
//!   metadata channels; each leaves its send at once (`Closed`).
//!
//! No cameras, no SDK, no network: everything here is fixtures and channels.
//!
//! ```text
//! cargo test -p acquisition-core --test replay_aligner
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Once, Weak};
use std::time::{Duration, Instant};

use acquisition_core::aligner::{
    Aligner, AlignerConfig, AlignerDeath, AlignerDeps, AlignerEnd, AlignerReport, AlignerState,
    NoPreviewSlots, PreviewRow, PreviewSlots, PreviewTap, ProgressSink, SnapshotSource,
    TimespreadAlerts, ALIGNER_POLL, DEFAULT_STOP_LIVENESS,
};
use acquisition_core::console::CaptureConsole;
use acquisition_core::engine_handle::PreviewFrame;
use acquisition_core::sched::{
    CamIdx, ErrorCounters, JsonChannel, JsonItem, LateKey, LiveSched, MetaChannel, MetaPutOutcome,
    Observation, Producer, RecordOptions, ReplaySched, Role, Sched, SchedValue, StopClearSite,
    Trace, TrialSetup,
};
use acquisition_core::sidecar::{
    FrameSkipEvent, LiveState, PtpJumpEvent, SegmentNames, SidecarConfig, Writer, WriterOutcome,
};
use acquisition_core::{
    BufferMode, CamAbort, Clock, FrameMeta, HardAbort, ManualClock, MetaItem, SegTag, SerialMsg,
    SystemClock, TrialEpoch, TrialRecord,
};
use chrono::{NaiveDate, NaiveDateTime};
use parking_lot::Mutex;
use pycompat::pyjson::{self, PyValue};
use serde_json::Value;

type Failure = String;

/// The root the oracle's artifacts use in place of its run directory.
const FIXTURE_ROOT: &str = "/mct-fixture";

/// How a replay ends when the trace ends before the state machine does.
const EXHAUSTED: &str = "has no more events in this stream";

// ---------------------------------------------------------------------------
// Fixture access
// ---------------------------------------------------------------------------

fn engine_fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/engine")
}

fn read_gz(path: &Path) -> String {
    let output = Command::new("gzip").arg("-dc").arg(path).output().expect("run gzip -dc");
    assert!(output.status.success(), "gzip -dc {} failed", path.display());
    String::from_utf8(output.stdout).expect("gzip output is UTF-8")
}

fn json(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn py(path: &Path) -> PyValue {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    pyjson::loads_bytes(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// One recorded trial of one scenario.
struct Trial {
    scenario: String,
    index: usize,
    dir: PathBuf,
    scenario_dir: PathBuf,
    meta: Value,
    scenario_doc: Value,
    trace: Trace,
}

impl Trial {
    fn load(scenario: &str, index: usize) -> Self {
        let scenario_dir = engine_fixtures().join(scenario);
        let dir = scenario_dir.join(format!("trials/{index}"));
        let trace_path = dir.join("trace.json.gz");
        let trace = Trace::from_json_str(&read_gz(&trace_path))
            .unwrap_or_else(|e| panic!("{}: {e:?}", trace_path.display()));
        assert_eq!(trace.producer, Producer::PythonOracle, "{scenario}: goldens come from the oracle");
        Self {
            scenario: scenario.to_owned(),
            index,
            meta: json(&dir.join("trial.json")),
            scenario_doc: json(&scenario_dir.join("scenario.json")),
            dir,
            scenario_dir,
            trace,
        }
    }

    fn label(&self) -> String {
        format!("{}#{}", self.scenario, self.index)
    }

    fn serials(&self) -> &[String] {
        &self.trace.cam_serials
    }

    /// The scenario step that ran this trial.
    fn step(&self) -> &Value {
        let step = self.meta["step"].as_u64().expect("trial.json: step") as usize;
        &self.scenario_doc["steps"][step]
    }

    fn op(&self) -> &str {
        self.meta["op"].as_str().expect("trial.json: op")
    }

    /// `true` if the oracle's run did not come to a normal end (a hang golden,
    /// or `start_acquisition` raised): the trace of a thread may then be a
    /// prefix of what a complete run would hold.
    fn truncated(&self) -> bool {
        let outcome = json(&self.scenario_dir.join("outcome.json"));
        self.meta["ended_by"].as_str() != Some("return") || outcome["kind"] != "return"
    }

    fn golden_sidecars(&self) -> Vec<String> {
        self.meta["sidecars"]
            .as_array()
            .map(|names| names.iter().map(|n| n.as_str().expect("sidecar name").to_owned()).collect())
            .unwrap_or_default()
    }

    /// The camera YAML the trial ran with, unless it was configured without
    /// one.
    fn camera_config(&self) -> Option<&Value> {
        let config = self.scenario_doc.get("config")?;
        let step = self.meta["step"].as_u64().expect("trial.json: step") as usize;
        let no_config = self.scenario_doc["steps"]
            .as_array()
            .expect("steps")
            .iter()
            .take(step)
            .filter(|s| s["op"] == "configure")
            .last()
            .is_some_and(|s| s["no_config"] == true);
        (!no_config && config.is_object()).then_some(config)
    }

    /// `self.acquisition_frame_rate`: the value the oracle read from the last
    /// camera at the start of this trial (`fra:1664`, K10).
    fn frame_rate(&self) -> f64 {
        let last = self.serials().last().expect("at least one camera");
        let phase = format!("{}#{}", self.op(), self.meta["step"]);
        let path = self.scenario_dir.join(format!("nodeops/{last}.cst.jsonl"));
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        text.lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|e| e["op"] == "read" && e["node"] == "AcquisitionFrameRate" && e["phase"] == phase.as_str())
            .filter_map(|e| e["value"].as_f64())
            .last()
            .unwrap_or_else(|| panic!("{}: no AcquisitionFrameRate read in phase {phase}", self.label()))
    }

    /// The aligner's configuration, from the scenario as the oracle ran it.
    fn aligner_config(&self) -> AlignerConfig {
        let step = self.step();
        let number = |key: &str, default: f64| step.get(key).and_then(Value::as_f64).unwrap_or(default);
        let integer = |key: &str, default: i64| step.get(key).and_then(Value::as_i64).unwrap_or(default);
        let (argument, level, threshold, sync_timeout) = match self.op() {
            "start" => (
                integer("max_frames", 20),
                integer("diagnostics_level", 1),
                number("timespread_alert_threshold_ms", 5.0),
                number("sync_timeout_s", 5.0),
            ),
            // `validate_sync` (`fra:2256-2262`).
            "validate_sync" => (integer("n_frames", 100), 1, number("timespread_threshold_ms", 5.0), 5.0),
            other => panic!("{}: unexpected trial op {other}", self.label()),
        };
        // `_prepare_config_metadata` (`fra:1334-1356`), then `fra:1597`.
        let config = self.camera_config();
        let continuous = config.is_some_and(|c| c["acquisition-type"] == "continuous");
        let max_frames = if continuous {
            config.expect("continuous needs a config")["acquisition-settings"]["video_segment_len"]
                .as_i64()
                .expect("video_segment_len")
        } else {
            argument
        };
        AlignerConfig {
            cam_count: self.serials().len(),
            max_frames,
            continuous,
            recording: self.trace.recording,
            chunk_data: self.trace.chunk_data,
            serial_enabled: self.trace.serial_enabled,
            diagnostics_level: level,
            sync_timeout_s: sync_timeout,
            timespread_alert_threshold_ms: threshold,
            acquisition_frame_rate: self.frame_rate(),
            stop_liveness: DEFAULT_STOP_LIVENESS,
        }
    }

    fn has_preview(&self) -> bool {
        self.op() == "start" && self.step()["preview"] == true
    }

    /// The oracle's progress values of this trial: the entries after the
    /// trial's `Recording` status in `status.json`.
    fn golden_progress(&self) -> Vec<f64> {
        // Parsed with `pyjson`: its float parsing is correctly rounded, which
        // a bit-exact comparison needs (serde_json's default is not).
        let status = py(&self.scenario_dir.join("status.json"));
        let mut recordings = 0usize;
        let mut out = Vec::new();
        for entry in status.as_list().expect("status.json is a list") {
            let text = |key: &str| entry.get(key).and_then(PyValue::as_str);
            match text("kind") {
                Some("status") if text("status") == Some("Recording") => recordings += 1,
                Some("progress") if recordings == self.index + 1 => {
                    assert_eq!(text("status"), Some("Recording"), "{}: progress status", self.label());
                    out.push(entry.get("progress").and_then(PyValue::as_f64).expect("progress is a number"));
                }
                _ => {}
            }
        }
        out
    }

    /// The oracle's preview-callback sequence without the teardown `None`.
    fn golden_preview(&self) -> Option<Vec<Vec<(String, i64)>>> {
        let path = self.dir.join("preview.json");
        if !path.exists() {
            return None;
        }
        let calls = json(&path);
        Some(
            calls
                .as_array()
                .expect("preview.json is a list")
                .iter()
                .filter(|call| !call.is_null())
                .map(|call| {
                    call.as_array()
                        .expect("a preview call is a list")
                        .iter()
                        .map(|f| (f[0].as_str().expect("serial").to_owned(), f[1].as_i64().expect("frame id")))
                        .collect()
                })
                .collect(),
        )
    }

    fn golden_alerts(&self) -> Option<TimespreadAlerts> {
        let meta = py(&self.dir.join("trial.json"));
        let alerts = meta.get("timespread_alerts")?;
        Some(TimespreadAlerts {
            count: alerts.get("count")?.as_i64()? as u64,
            first_frame: alerts.get("first_frame")?.as_i64()?,
            last_frame: alerts.get("last_frame")?.as_i64()?,
            max_spread_ms: alerts.get("max_spread_ms")?.as_f64()?,
        })
    }
}

/// Every trial of every scenario that has a trace.
fn all_trials() -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut scenarios: Vec<_> = fs::read_dir(engine_fixtures())
        .expect("fixtures/engine")
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    scenarios.sort();
    for scenario in scenarios {
        let trials = engine_fixtures().join(&scenario).join("trials");
        let Ok(entries) = fs::read_dir(&trials) else { continue };
        let mut indices: Vec<usize> = entries
            .filter_map(Result::ok)
            .filter(|e| e.path().join("trace.json.gz").exists())
            .filter_map(|e| e.file_name().to_string_lossy().parse().ok())
            .collect();
        indices.sort_unstable();
        out.extend(indices.into_iter().map(|i| (scenario.clone(), i)));
    }
    out
}

// ---------------------------------------------------------------------------
// Test doubles
// ---------------------------------------------------------------------------

/// A clock whose `sleep` returns at once (TRACE.md §8) and counts the polls.
#[derive(Default)]
struct ReplayClock {
    sleeps: AtomicU64,
}

impl Clock for ReplayClock {
    fn monotonic(&self) -> Duration {
        panic!("the aligner must read monotonic time through Sched")
    }
    fn utc_now(&self) -> NaiveDateTime {
        panic!("the aligner must read wall time through Sched")
    }
    fn local_now(&self) -> NaiveDateTime {
        panic!("the aligner must read wall time through Sched")
    }
    fn sleep(&self, duration: Duration) {
        assert_eq!(duration, ALIGNER_POLL, "K30: the aligner polls every 100 ms");
        self.sleeps.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct ProgressLog(Mutex<Vec<f64>>);

impl ProgressSink for ProgressLog {
    fn set_progress(&self, progress: f64) {
        self.0.lock().push(progress);
    }
}

/// Records Python's `real_time_images` of every row as `(serial, frame_id)`.
struct PreviewLog {
    serials: Vec<String>,
    rows: Mutex<Vec<Vec<(String, i64)>>>,
}

impl PreviewTap for PreviewLog {
    fn on_row(&self, row: &PreviewRow<'_>) {
        let entry = row
            .cams
            .iter()
            .zip(row.frame_ids)
            .map(|(cam, id)| (self.serials[cam.index()].clone(), *id))
            .collect();
        self.rows.lock().push(entry);
    }
}

#[derive(Default)]
struct SlotCounter {
    clears: AtomicU64,
}

impl PreviewSlots for SlotCounter {
    fn latest(&self, _cam: CamIdx) -> Option<PreviewFrame> {
        None
    }
    fn clear_all(&self) {
        self.clears.fetch_add(1, Ordering::SeqCst);
    }
}

/// A running monitor. Under replay its answer is replaced by the trace's.
struct NoSnapshotYet;

impl SnapshotSource for NoSnapshotYet {
    fn latest_snapshot(&self) -> Option<SchedValue> {
        None
    }
}

/// The live `config_metadata` the writer reads (K8).
struct TrialLive {
    serials: Vec<String>,
    aligner: Arc<AlignerState>,
    /// `diagnostics_level >= 1`: teardown attaches the aligner's two keys.
    diagnostics: bool,
    /// Set by "teardown": from then on the late keys exist.
    torn_down: AtomicBool,
    skips: Vec<FrameSkipEvent>,
    late: BTreeMap<LateKey, PyValue>,
}

impl LiveState for TrialLive {
    fn error_counters(&self, out: &mut [ErrorCounters]) {
        // Replay takes the counters from the trace; a live test has no grab
        // errors.
        out.fill(ErrorCounters::default());
    }

    fn frame_skip_events_since(&self, start: usize, out: &mut Vec<FrameSkipEvent>) {
        out.extend_from_slice(&self.skips[start.min(self.skips.len())..]);
    }

    fn ptp_jump_events_since(&self, start: usize, out: &mut Vec<PtpJumpEvent>) {
        self.aligner.ptp_jump_events_since(start, out);
    }

    fn late_value(&self, key: LateKey) -> Option<PyValue> {
        if !self.torn_down.load(Ordering::SeqCst) {
            return None;
        }
        match key {
            LateKey::TimespreadAlerts | LateKey::SyncTimeoutEvents => {
                self.diagnostics.then(|| self.aligner.late_value(key, &self.serials)).flatten()
            }
            _ => self.late.get(&key).cloned(),
        }
    }
}

struct NameMap(HashMap<u32, String>);

impl SegmentNames for NameMap {
    fn base_filename(&self, seg: SegTag) -> Option<String> {
        self.0.get(&seg.0).cloned()
    }
}

/// Keep the expected end-of-trace panics of the hang-class replays out of the
/// test output; every other panic is printed as usual.
fn quiet_expected_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let message = info
                .payload()
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| info.payload().downcast_ref::<&str>().copied())
                .unwrap_or("");
            if !message.ends_with(EXHAUSTED) {
                default(info);
            }
        }));
    });
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "non-string panic".to_owned())
}

// ---------------------------------------------------------------------------
// Golden sidecar values used as inputs of other stages
// ---------------------------------------------------------------------------

fn cam_index(serial: &PyValue, serials: &[String]) -> CamIdx {
    let serial = serial.as_str().expect("camera serial");
    CamIdx(serials.iter().position(|s| s == serial).expect("serial in cam_serials") as u16)
}

/// `frame_skip_events` of a golden file: the grab loop's output (WP22).
fn golden_skip_events(file: &PyValue, serials: &[String]) -> Vec<FrameSkipEvent> {
    let int = |event: &PyValue, key: &str| event.get(key).and_then(PyValue::as_i64).expect("int");
    file.get("frame_skip_events")
        .and_then(PyValue::as_list)
        .expect("frame_skip_events")
        .iter()
        .map(|event| FrameSkipEvent {
            frame_idx: int(event, "frame_idx"),
            cam: cam_index(event.get("camera_serial").expect("camera_serial"), serials),
            expected_frame_id: int(event, "expected_frame_id"),
            actual_frame_id: int(event, "actual_frame_id"),
            gap_size: int(event, "gap_size"),
            recovered: event.get("recovered").and_then(PyValue::as_bool).expect("recovered"),
        })
        .collect()
}

fn sched_value_to_py(value: &SchedValue) -> PyValue {
    acquisition_core::aligner::sched_value_to_py(value)
}

/// The writer's fixed configuration, from the first golden file of the trial
/// (the config-metadata stage's output, WP11/WP24).
fn sidecar_config(trial: &Trial, first: Option<&PyValue>, json_file: String) -> SidecarConfig {
    let mut config = SidecarConfig::no_config(json_file, trial.serials().to_vec());
    config.chunk_data = trial.trace.chunk_data;
    config.serial_enabled = trial.trace.serial_enabled;
    if let Some(file) = first {
        let get = |key: &str| file.get(key).unwrap_or_else(|| panic!("golden file has no `{key}`")).clone();
        config.camera_config_hash = get("camera_config_hash").as_str().map(str::to_owned);
        config.camera_info = get("camera_info");
        config.meta_info = get("meta_info");
        config.system_info = get("system_info");
        config.ptp_offset_start = file.get("ptp_offset_start").cloned();
        config.camera_temperature_start = file.get("camera_temperature_start").cloned();
    }
    config
}

// ---------------------------------------------------------------------------
// Part 1: replay
// ---------------------------------------------------------------------------

/// What one replay produced.
struct Replayed {
    /// `None` if the trace ended before the aligner did (a hang golden).
    report: Option<AlignerReport>,
    state: Arc<AlignerState>,
    progress: Vec<f64>,
    preview: Vec<Vec<(String, i64)>>,
    console: Vec<String>,
    polls: u64,
    slot_clears: u64,
    /// Sidecar files written, name to bytes.
    files: BTreeMap<String, Vec<u8>>,
    /// `None` if the writer did not run to its end.
    writer: Option<WriterOutcome>,
    /// The temporary directory standing in for `/mct-fixture`.
    root: PathBuf,
    _tmp: tempfile::TempDir,
}

impl Replayed {
    fn report(&self) -> &AlignerReport {
        self.report.as_ref().expect("the aligner ran to its end")
    }

    fn file(&self, name: &str) -> PyValue {
        pyjson::loads_bytes(&self.files[name]).expect("sidecar is JSON")
    }
}

/// Replay `trace` (the trial's own, or a variation of it) through the Rust
/// aligner and writer. `Err` on any divergence that is not the end of a
/// truncated trace.
fn replay(trial: &Trial, trace: &Trace) -> Result<Replayed, Failure> {
    quiet_expected_panics();
    let label = trial.label();
    let serials = trial.serials().to_vec();
    let config = trial.aligner_config();
    let sched = Arc::new(ReplaySched::new(trace).map_err(|e| format!("{label}: bad trace: {e:?}"))?);

    // --- the aligner ---
    let state = Arc::new(AlignerState::new());
    let clock = Arc::new(ReplayClock::default());
    let console = Arc::new(CaptureConsole::new());
    let progress = Arc::new(ProgressLog::default());
    let preview = Arc::new(PreviewLog { serials: serials.clone(), rows: Mutex::default() });
    let slots = Arc::new(SlotCounter::default());
    let epoch = TrialEpoch::new();
    let cam_abort: Vec<Arc<CamAbort>> = serials.iter().map(|_| Arc::new(CamAbort::new())).collect();
    let deps = AlignerDeps {
        sched: sched.clone(),
        clock: clock.clone(),
        console: console.clone(),
        progress: progress.clone(),
        // `fra:1729-1732`: a monitor runs at level >= 1 (every scenario host
        // has an interface that is up). A wrong guess diverges on
        // `latest_snapshot`.
        monitor: (config.diagnostics_level >= 1).then(|| Arc::new(NoSnapshotYet) as Arc<dyn SnapshotSource>),
        preview: trial.has_preview().then(|| preview.clone() as Arc<dyn PreviewTap>),
        slots: slots.clone(),
        cam_abort: cam_abort.clone(),
        epoch: epoch.begin_trial(),
        hard_abort: Arc::new(HardAbort::new()),
        state: state.clone(),
    };
    let aligner = Aligner::new(config.clone(), deps).map_err(|e| format!("{label}: {e}"))?;
    let report = match catch_unwind(AssertUnwindSafe(|| aligner.run())) {
        Ok(report) => {
            sched.finish(&[Role::Aligner]).map_err(|d| format!("{label}: {d}"))?;
            Some(report)
        }
        Err(payload) => {
            let message = panic_message(&*payload);
            if !(trial.truncated() && message.ends_with(EXHAUSTED) && message.contains("stream aligner")) {
                return Err(format!("{label}: aligner: {message}"));
            }
            None
        }
    };
    if cam_abort.iter().any(|latch| latch.is_active(&epoch)) && report.is_some() {
        return Err(format!("{label}: a camera was aborted while replaying the oracle"));
    }

    // --- the JSON writer ---
    let tmp = tempfile::tempdir().map_err(|e| format!("{label}: temp dir: {e}"))?;
    let root = tmp.path().to_path_buf();
    // Mirror the oracle's run directory: `rec/` exists, anything else (the
    // ENOENT cases) does not.
    fs::create_dir_all(root.join("rec")).map_err(|e| format!("{label}: {e}"))?;
    let localize = |name: &str| -> String {
        match name.strip_prefix(FIXTURE_ROOT) {
            Some(rest) => format!("{}{rest}", root.display()),
            None => name.to_owned(),
        }
    };
    let mut files = BTreeMap::new();
    let mut writer_outcome = None;
    if trace.recording {
        let golden_names = trial.golden_sidecars();
        let golden: Vec<PyValue> =
            golden_names.iter().map(|name| py(&trial.dir.join("sidecars").join(name))).collect();

        // Segment names: the grab loop's `update_filename` results (WP11),
        // carried by the trace's items. A row's segment is the last camera's
        // (`fra:2143`), and tags are per camera (K9), so only the last
        // camera's names are used.
        let last_serial = serials.last().expect("at least one camera");
        let mut names = HashMap::new();
        for event in &trace.events {
            if let Observation::AlignerGet { serial, item: Some(frame) } = &event.obs {
                if let (true, Some(name)) = (serial == last_serial, &frame.base_filename) {
                    names.entry(frame.seg).or_insert_with(|| localize(name));
                }
            }
        }
        let json_file = localize(trial.meta["recording_path"].as_str().expect("recording_path"));

        let mut late = BTreeMap::new();
        if let Some(last) = golden.last() {
            for (key, name) in [
                (LateKey::CameraStreamStats, "camera_stream_stats"),
                (LateKey::PtpOffsetEnd, "ptp_offset_end"),
                (LateKey::CameraTemperatureEnd, "camera_temperature_end"),
            ] {
                if let Some(value) = last.get(name) {
                    late.insert(key, value.clone());
                }
            }
        }
        if trace.events.iter().any(|e| matches!(e.obs, Observation::MonitorSnapshots { .. })) {
            let snapshots = sched.monitor_snapshots(Vec::new());
            late.insert(
                LateKey::SystemSnapshots,
                PyValue::List(snapshots.iter().map(sched_value_to_py).collect()),
            );
        }
        let live = Arc::new(TrialLive {
            serials: serials.clone(),
            aligner: state.clone(),
            diagnostics: config.diagnostics_level >= 1,
            // The replayed writer runs after the aligner; the trace's
            // `live_config.present` says which keys each file saw.
            torn_down: AtomicBool::new(true),
            skips: golden.last().map(|file| golden_skip_events(file, &serials)).unwrap_or_default(),
            late,
        });

        let writer = Writer::new(
            sidecar_config(trial, golden.first(), json_file),
            Arc::new(NameMap(names)),
            live,
            Arc::new(CaptureConsole::new()),
        );
        let hard_abort = HardAbort::new();
        match catch_unwind(AssertUnwindSafe(|| writer.run(&*sched, &hard_abort))) {
            Ok(outcome) => {
                if report.is_some() {
                    sched.finish(&[Role::Aligner, Role::Writer]).map_err(|d| format!("{label}: {d}"))?;
                }
                writer_outcome = Some(outcome);
            }
            Err(payload) => {
                let message = panic_message(&*payload);
                if !(trial.truncated() && message.ends_with(EXHAUSTED) && message.contains("stream writer")) {
                    return Err(format!("{label}: writer: {message}"));
                }
            }
        }
        for entry in fs::read_dir(root.join("rec")).map_err(|e| format!("{label}: {e}"))? {
            let entry = entry.map_err(|e| format!("{label}: {e}"))?;
            let bytes = fs::read(entry.path()).map_err(|e| format!("{label}: {e}"))?;
            files.insert(entry.file_name().to_string_lossy().into_owned(), bytes);
        }
    }

    let preview_rows = preview.rows.lock().clone();
    let progress_values = progress.0.lock().clone();
    Ok(Replayed {
        report,
        state,
        progress: progress_values,
        preview: preview_rows,
        console: console.lines(),
        polls: clock.sleeps.load(Ordering::SeqCst),
        slot_clears: slots.clears.load(Ordering::SeqCst),
        files,
        writer: writer_outcome,
        root,
        _tmp: tmp,
    })
}

fn first_difference(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()))
}

fn excerpt(bytes: &[u8], at: usize) -> String {
    let start = at.saturating_sub(60);
    let end = (at + 60).min(bytes.len());
    String::from_utf8_lossy(&bytes[start..end]).into_owned()
}

/// Statistics of one compared trial.
#[derive(Debug, Default, Clone, Copy)]
struct Compared {
    files: usize,
    bytes: usize,
    records: usize,
    rows: u64,
    truncated: bool,
}

fn golden_records(trial: &Trial) -> Option<Vec<(String, f64, NaiveDateTime, f64, i64)>> {
    let path = trial.dir.join("records.json");
    if !path.exists() {
        return None;
    }
    let records = py(&path);
    Some(
        records
            .as_list()
            .expect("records.json is a list")
            .iter()
            .map(|r| {
                let get = |key: &str| r.get(key).unwrap_or_else(|| panic!("record has no `{key}`"));
                (
                    get("filename").as_str().expect("filename").to_owned(),
                    // `-1` (an int) for an unusable spread.
                    get("timestamp_spread").as_f64().expect("timestamp_spread"),
                    NaiveDateTime::parse_from_str(
                        get("recording_timestamp").as_str().expect("recording_timestamp"),
                        "%Y-%m-%dT%H:%M:%S%.f",
                    )
                    .expect("ISO datetime"),
                    get("duration").as_f64().expect("duration"),
                    get("frame_skip_count").as_i64().expect("frame_skip_count"),
                )
            })
            .collect(),
    )
}

/// Compare everything the oracle recorded for the trial with the replay.
fn compare(trial: &Trial, got: &Replayed) -> Result<Compared, Failure> {
    let label = trial.label();
    let mut stats = Compared { truncated: got.report.is_none(), ..Compared::default() };

    // Sidecars: the same set of files with the same bytes.
    let golden_names = trial.golden_sidecars();
    let got_names: Vec<&String> = got.files.keys().collect();
    let mut want_names: Vec<&String> = golden_names.iter().collect();
    want_names.sort();
    if got_names != want_names {
        return Err(format!("{label}: sidecar files {got_names:?}, the oracle wrote {want_names:?}"));
    }
    for name in &golden_names {
        let want = fs::read(trial.dir.join("sidecars").join(name)).map_err(|e| format!("{label}: {e}"))?;
        let have = &got.files[name];
        if *have != want {
            let at = first_difference(have, &want);
            return Err(format!(
                "{label}: {name} differs at byte {at} (rust {} bytes, oracle {} bytes)\n  rust:   …{}…\n  oracle: …{}…",
                have.len(),
                want.len(),
                excerpt(have, at),
                excerpt(&want, at)
            ));
        }
        stats.files += 1;
        stats.bytes += want.len();
    }

    // Records (returned by `start_acquisition`; absent when the oracle hung).
    if let (Some(want), Some(outcome)) = (golden_records(trial), &got.writer) {
        if let Some(err) = &outcome.error {
            return Err(format!("{label}: the writer stopped with {err}"));
        }
        let have: Vec<TrialRecord> = outcome.records();
        if have.len() != want.len() {
            return Err(format!("{label}: {} records, the oracle returned {}", have.len(), want.len()));
        }
        let root = got.root.display().to_string();
        for (i, (record, (filename, spread, timestamp, duration, skips))) in have.iter().zip(&want).enumerate() {
            let same = record.filename.replacen(&root, FIXTURE_ROOT, 1) == *filename
                && record.timestamp_spread.to_bits() == spread.to_bits()
                && record.recording_timestamp == *timestamp
                && record.duration.to_bits() == duration.to_bits()
                && record.frame_skip_count == *skips;
            if !same {
                return Err(format!(
                    "{label}: record {i} is {record:?}, the oracle returned \
                     ({filename}, {spread}, {timestamp}, {duration}, {skips})"
                ));
            }
        }
        stats.records = have.len();
    } else if !trial.truncated() && trial.trace.recording && golden_records(trial).is_some() {
        return Err(format!("{label}: the writer did not finish although the oracle returned"));
    }

    // Progress (`set_progress` once per row, before the row).
    let want = trial.golden_progress();
    let same = got.progress.len() == want.len()
        && got.progress.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
    if !same {
        return Err(format!(
            "{label}: progress has {} values, the oracle {}; first difference at {:?}",
            got.progress.len(),
            want.len(),
            got.progress.iter().zip(&want).position(|(a, b)| a.to_bits() != b.to_bits())
        ));
    }

    // Preview tuples, including the empty ones (K34).
    match trial.golden_preview() {
        Some(want) if got.preview != want => {
            return Err(format!("{label}: preview rows {:?}, the oracle's {want:?}", got.preview));
        }
        None if !got.preview.is_empty() => {
            return Err(format!("{label}: a preview row without a preview callback"));
        }
        _ => {}
    }

    // Row count and the aligner-owned alert state.
    let rows = got.state.frame_counter();
    if Some(rows) != trial.meta["rows"].as_u64() {
        return Err(format!("{label}: {rows} rows, the oracle formed {}", trial.meta["rows"]));
    }
    stats.rows = rows;
    if let Some(want) = trial.golden_alerts() {
        let have = got.state.timespread_alerts();
        if have != want || have.max_spread_ms.to_bits() != want.max_spread_ms.to_bits() {
            return Err(format!("{label}: timespread alerts {have:?}, the oracle's {want:?}"));
        }
    }

    // The exit protocol ran exactly once on every path.
    if got.slot_clears != 1 || !got.state.has_exited() {
        return Err(format!(
            "{label}: exit protocol: {} slot clears, exited = {}",
            got.slot_clears,
            got.state.has_exited()
        ));
    }
    Ok(stats)
}

fn replay_named(scenario: &str) -> (Trial, Replayed) {
    let trial = Trial::load(scenario, 0);
    let got = replay(&trial, &trial.trace).unwrap_or_else(|e| panic!("{e}"));
    compare(&trial, &got).unwrap_or_else(|e| panic!("{e}"));
    (trial, got)
}

#[test]
fn every_b3_trace_replays_to_the_oracles_sidecars_records_progress_and_preview() {
    let trials = all_trials();
    // WP05 recorded 101 traced trials; a missing fixture must not pass.
    assert!(trials.len() >= 101, "only {} traced trials found", trials.len());

    let mut failures = Vec::new();
    let mut total = Compared::default();
    let (mut complete, mut truncated) = (0, 0);
    for (scenario, index) in &trials {
        let trial = Trial::load(scenario, *index);
        match replay(&trial, &trial.trace).and_then(|got| compare(&trial, &got)) {
            Ok(stats) => {
                total.files += stats.files;
                total.bytes += stats.bytes;
                total.records += stats.records;
                total.rows += stats.rows;
                if stats.truncated {
                    truncated += 1;
                } else {
                    complete += 1;
                }
            }
            Err(failure) => failures.push(failure),
        }
    }
    println!(
        "replayed {} trials ({complete} to the aligner's end, {truncated} to the end of a hang trace): \
         {} rows, {} sidecar files ({} bytes) byte-identical, {} records equal",
        trials.len(),
        total.rows,
        total.files,
        total.bytes,
        total.records
    );
    assert!(failures.is_empty(), "{} of {} trials differ:\n{}", failures.len(), trials.len(), failures.join("\n"));
    // The matrix is not vacuous.
    assert!(total.files >= 147, "only {} sidecar files were compared", total.files);
    assert!(total.records >= 137, "only {} records were compared", total.records);
    assert!(complete >= 80 && truncated >= 5, "{complete} complete, {truncated} truncated");
}

#[test]
fn stale_stop_gives_max_frames_rows() {
    // K31 retired (round 3): a stop requested before the trial is cleared at
    // the start of `start_acquisition`, so the trial runs to `max_frames`.
    let (trial, got) = replay_named("stale-stop");
    let steps = trial.scenario_doc["steps"].as_array().unwrap();
    let stop = steps.iter().position(|s| s["op"] == "stop").expect("a stop step");
    let start = steps.iter().position(|s| s["op"] == "start").expect("a start step");
    assert!(stop < start, "the stop precedes the trial");
    // The oracle's first statements of the trial clear the latches.
    assert!(matches!(trial.trace.events[0].obs, Observation::StopClear { site: StopClearSite::Start }));

    let config = trial.aligner_config();
    assert_eq!(config.max_frames, 1000);
    let report = got.report();
    assert_eq!(report.end, AlignerEnd::MaxFrames);
    assert_eq!(report.frame_counter, 1000);
    assert_eq!(got.progress.len(), 1000);
    assert!(got.console.is_empty(), "no stop was seen: {:?}", got.console);
    let file = got.file("trial0_20260101_120000.json");
    assert_eq!(file.get("timestamps").and_then(PyValue::as_list).map(<[_]>::len), Some(1000));
}

#[test]
fn stop_and_cleanup_follow_the_oracle() {
    // Max-frame mode: the stop lets ten more rows through and the aligner
    // leaves at `frame_idx == stop_frame`.
    for scenario in ["start-stop-1cam", "start-stop-2cam", "start-stop-4cam", "start-stop-12cam"] {
        let (trial, got) = replay_named(scenario);
        let report = got.report();
        assert_eq!(report.end, AlignerEnd::StopFrame, "{scenario}");
        let set = trial
            .trace
            .events
            .iter()
            .find_map(|e| match e.obs {
                Observation::SetStopFrame { frame_counter, stop_frame } => Some((frame_counter, stop_frame)),
                _ => None,
            })
            .expect("the oracle set a stop frame");
        assert_eq!(set.1, set.0 + 10);
        assert_eq!(report.frame_counter, set.1, "{scenario}");
        assert_eq!(got.console[0], "setting stop frame");
        assert_eq!(got.console[1], format!("stop_frame {}", set.1));
        assert_eq!(got.console.last().map(String::as_str), Some("exiting metadata loop"));
        let max_frames = trial.aligner_config().max_frames;
        assert_eq!(
            got.console[got.console.len() - 2],
            format!("cleaning_up {} {} {max_frames}", set.1, set.1)
        );
    }
}

#[test]
fn k6_continuous_stop_ends_on_the_end_marker() {
    // After the first segment the segment-relative `frame_idx` cannot match
    // the global stop frame; a grab thread's end marker ends the aligner.
    for scenario in ["continuous-rollover-stop-2cam", "continuous-rollover-stop-4cam"] {
        let (trial, got) = replay_named(scenario);
        let report = got.report();
        assert_eq!(report.end, AlignerEnd::EndItem, "{scenario}");
        assert!(trial.aligner_config().continuous);
        assert!(got.console.iter().any(|l| l == "setting stop frame"));
        assert!(got.console.iter().all(|l| l != "exiting metadata loop"));
        // The discarded tuple: more items were popped than rows were formed.
        let popped = trial
            .trace
            .events
            .iter()
            .filter(|e| matches!(e.obs, Observation::AlignerGet { .. }))
            .count() as u64;
        let n = trial.serials().len() as u64;
        assert_eq!(popped, (report.frame_counter + 1) * n, "{scenario}: one whole tuple is discarded");
        assert!(got.files.len() > 1, "{scenario}: rollover files");
        // Progress restarts with every segment (K6/K7).
        assert!(got.progress.windows(2).any(|w| w[1] < w[0]), "{scenario}");
    }
}

#[test]
fn k6_k46_a_camera_ending_mid_trial_ends_the_aligner_only() {
    for scenario in ["minus1012-max-frame", "minus1002-max-frame"] {
        let (trial, got) = replay_named(scenario);
        let report = got.report();
        assert_eq!(report.end, AlignerEnd::EndItem, "{scenario}");
        assert!(report.aborted.is_empty(), "{scenario}: K46, nobody is stopped");
        assert!(report.frame_counter < trial.aligner_config().max_frames as u64);
        assert!(got.console.is_empty(), "{scenario}: no stop was requested");
    }
}

#[test]
fn ptp_jump_events_match_the_oracle() {
    for (scenario, direction) in [("ptp-jump-forward", "forward"), ("ptp-jump-backward", "backward")] {
        let (_, got) = replay_named(scenario);
        let file = got.file("trial0_20260101_120000.json");
        let events = file.get("ptp_jump_events").and_then(PyValue::as_list).expect("ptp_jump_events");
        assert!(!events.is_empty(), "{scenario}: the scenario has a jump");
        assert_eq!(events.len(), got.state.ptp_jump_event_count());
        assert!(
            events.iter().any(|e| e.get("direction").and_then(PyValue::as_str) == Some(direction)),
            "{scenario}: {events:?}"
        );
    }
    // A clean trial has none.
    let (_, got) = replay_named("clean-2cam");
    assert_eq!(got.state.ptp_jump_event_count(), 0);
}

#[test]
fn timespread_alert_threshold_is_exact() {
    let (_, above) = replay_named("timespread-threshold-above");
    let alerts = above.state.timespread_alerts();
    assert!(alerts.count > 0);
    assert_eq!((alerts.first_frame, alerts.last_frame), (0, alerts.count as i64 - 1));
    let file = above.file("trial0_20260101_120000.json");
    assert!(file.get("timespread_alerts").is_some());

    // A spread equal to the threshold is not an alert, and the key is absent.
    for scenario in ["timespread-threshold-at", "timespread-threshold-below"] {
        let (_, got) = replay_named(scenario);
        assert_eq!(got.state.timespread_alerts(), TimespreadAlerts::default(), "{scenario}");
        assert!(got.file("trial0_20260101_120000.json").get("timespread_alerts").is_none());
    }

    // `validate_sync` returns from the same state.
    let (trial, got) = replay_named("validate-sync-alerts");
    assert_eq!(trial.op(), "validate_sync");
    assert!(got.state.timespread_alerts().count > 0);
    assert!(got.files.is_empty(), "validate_sync writes nothing");
}

#[test]
fn sync_timeout_events_and_wait_cycles_match_the_oracle() {
    let (trial, got) = replay_named("sync-timeout-stall");
    let events = got.state.sync_timeout_events();
    assert!(!events.is_empty());
    let file = got.file("trial0_20260101_120000.json");
    let written = file.get("sync_timeout_events").and_then(PyValue::as_list).expect("sync_timeout_events");
    assert_eq!(written.len(), events.len());
    // K30: one 100 ms poll per waiting iteration.
    let waits = trial
        .trace
        .events
        .iter()
        .filter(|e| matches!(e.obs, Observation::EmptyScanSecond { .. }))
        .count() as u64;
    assert!(waits > 50, "a 5 s stall is at least 50 polls, got {waits}");
    assert_eq!(got.polls, waits);
    let cycles: i64 = file
        .get("sync_wait_cycles")
        .and_then(PyValue::as_list)
        .expect("sync_wait_cycles")
        .iter()
        .map(|v| v.as_i64().unwrap())
        .sum();
    assert_eq!(cycles as u64, waits);

    // Level 0: the same stall leaves no event.
    let (trial, got) = replay_named("diagnostics-level-0");
    assert_eq!(trial.aligner_config().diagnostics_level, 0);
    assert!(got.state.sync_timeout_events().is_empty());
    assert!(!trial
        .trace
        .events
        .iter()
        .any(|e| matches!(e.obs, Observation::AlignerMonotonic { site: acquisition_core::sched::MonoSite::WaitElapsed, .. })));
}

#[test]
fn k34_an_all_placeholder_row_gives_an_empty_preview_tuple() {
    let (_, got) = replay_named("all-placeholder-row-preview");
    let empty = got.preview.iter().filter(|row| row.is_empty()).count();
    assert_eq!(empty, 2, "{:?}", got.preview);
    assert_eq!(got.preview.len() as u64, got.report().frame_counter);

    // A preview without recording: rows are formed, nothing is written.
    let (trial, got) = replay_named("preview");
    assert!(!trial.trace.recording);
    assert_eq!(got.preview.len(), 10);
    assert!(got.files.is_empty());
}

#[test]
fn k28_serial_without_chunk_data_ends_like_the_oracles_aligner() {
    for scenario in ["k28-serial-on-without-chunk", "k28-serial-on-without-chunk-recording"] {
        let trial = Trial::load(scenario, 0);
        let got = replay(&trial, &trial.trace).unwrap_or_else(|e| panic!("{e}"));
        compare(&trial, &got).unwrap_or_else(|e| panic!("{e}"));
        let report = got.report();
        assert_eq!(report.end, AlignerEnd::Died(AlignerDeath::SerialWithoutChunk), "{scenario}");
        assert_eq!(report.frame_counter, 1);
        assert_eq!(got.progress, vec![0.0]);
        assert!(got.files.is_empty());
    }
}

#[test]
fn late_writer_rollover_files_carry_the_aligners_teardown_values() {
    // K8: a rollover file written after teardown holds the teardown keys.
    let (trial, got) = replay_named("late-writer-rollover");
    let late = trial.trace.events.iter().any(|e| {
        matches!(&e.obs, Observation::LiveConfig { file_index, present, .. }
            if *file_index + 1 < got.files.len() as u32 && !present.is_empty())
    });
    assert!(late, "the scenario has a rollover file that saw teardown keys");
}

/// Variations of an oracle trace: the outputs must follow the trace, which
/// shows that the comparison above is not satisfied by construction.
#[test]
fn outputs_follow_the_trace() {
    let trial = Trial::load("sync-wait-cycles", 0);
    let name = "trial0_20260101_120000.json";
    let serials = trial.serials().to_vec();
    assert_eq!(serials.len(), 2);

    // (1) A changed `queue_depths` observation changes exactly that value.
    let mut trace = trial.trace.clone();
    let (position, old) = trace
        .events
        .iter_mut()
        .filter_map(|e| match &mut e.obs {
            Observation::RowQueueDepths { depths } => Some(depths),
            _ => None,
        })
        .enumerate()
        .nth(3)
        .map(|(i, depths)| {
            let old = depths[1];
            depths[1] = old + 41;
            (i, old)
        })
        .expect("a fourth row");
    let got = replay(&trial, &trace).unwrap_or_else(|e| panic!("{e}"));
    assert!(compare(&trial, &got).is_err(), "a changed trace must not reproduce the golden bytes");
    let depths = got.file(name).get("queue_depths").and_then(PyValue::as_list).unwrap()[position]
        .get(&serials[1])
        .and_then(PyValue::as_i64);
    assert_eq!(depths, Some(old as i64 + 41));

    // (2) The two `empty()` scans are separate observations: when the second
    // differs from the first, the second is what the row stores.
    let mut trace = trial.trace.clone();
    let mut waits_before_rows = Vec::new();
    let mut rows = 0usize;
    for (i, event) in trace.events.iter().enumerate() {
        match &event.obs {
            Observation::EmptyScanSecond { .. } => waits_before_rows.push((i, rows)),
            Observation::RowQueueDepths { .. } => rows += 1,
            _ => {}
        }
    }
    // The last wait before some row: its second scan becomes that row's
    // `sync_bottleneck_cameras`.
    let (event_index, row) = *waits_before_rows
        .iter()
        .rev()
        .find(|(i, row)| {
            *row < rows && !waits_before_rows.iter().any(|(j, r)| r == row && j > i)
        })
        .expect("a wait before a row");
    let first_scan = trace.events[..event_index]
        .iter()
        .rev()
        .find_map(|e| match &e.obs {
            Observation::EmptyScanFirst { empty } => Some(empty.clone()),
            _ => None,
        })
        .expect("the first scan of the same iteration");
    let flipped: Vec<bool> = first_scan.iter().map(|e| !e).collect();
    assert_ne!(flipped, first_scan);
    trace.events[event_index].obs = Observation::EmptyScanSecond { empty: flipped.clone() };
    let got = replay(&trial, &trace).unwrap_or_else(|e| panic!("{e}"));
    let file = got.file(name);
    let stored: Vec<String> = file.get("sync_bottleneck_cameras").and_then(PyValue::as_list).unwrap()[row]
        .as_list()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_owned())
        .collect();
    let expected: Vec<String> =
        serials.iter().zip(&flipped).filter(|(_, empty)| **empty).map(|(s, _)| s.clone()).collect();
    assert_eq!(stored, expected, "the second scan, not the first, is stored");
    // The wait count is decided by the first scan and does not change.
    let golden = py(&trial.dir.join("sidecars").join(name));
    assert_eq!(file.get("sync_wait_cycles"), golden.get("sync_wait_cycles"));

    // (3) A trace in which the aligner would have to behave differently is a
    // divergence, not a silent pass: drop one popped item.
    let mut trace = trial.trace.clone();
    let get = trace
        .events
        .iter()
        .position(|e| matches!(e.obs, Observation::AlignerGet { .. }))
        .expect("an aligner get");
    trace.events.remove(get);
    for (seq, event) in trace.events.iter_mut().enumerate() {
        event.seq = seq as u64;
    }
    match ReplaySched::new(&trace) {
        // The loader may already reject the inconsistent trace.
        Err(_) => {}
        Ok(_) => assert!(replay(&trial, &trace).is_err(), "a diverging replay must fail"),
    }
}

// ---------------------------------------------------------------------------
// Part 2: live runs
// ---------------------------------------------------------------------------

fn wall(micro: u32) -> NaiveDateTime {
    NaiveDate::from_ymd_opt(2026, 1, 1).unwrap().and_hms_micro_opt(12, 0, 0, micro).unwrap()
}

/// A manual clock that plays the operator: at the first aligner poll after
/// `rows` rows exist it presses Stop. Sleeping advances the clock instead of
/// blocking, so a 5 s stop-liveness wait takes no real time.
struct OperatorClock {
    inner: ManualClock,
    sched: Mutex<Weak<LiveSched>>,
    aligner: Arc<AlignerState>,
    stop_after_rows: u64,
    stopped_at: Mutex<Option<Duration>>,
}

impl Clock for OperatorClock {
    fn monotonic(&self) -> Duration {
        self.inner.monotonic()
    }
    fn utc_now(&self) -> NaiveDateTime {
        self.inner.utc_now()
    }
    fn local_now(&self) -> NaiveDateTime {
        self.inner.local_now()
    }
    fn sleep(&self, duration: Duration) {
        let mut stopped_at = self.stopped_at.lock();
        if stopped_at.is_none() && self.aligner.frame_counter() >= self.stop_after_rows {
            if let Some(sched) = self.sched.lock().upgrade() {
                sched.stop_request();
                *stopped_at = Some(self.inner.monotonic());
            }
        }
        drop(stopped_at);
        self.inner.sleep(duration);
    }
}

/// What the oracle's grab threads delivered to each metadata queue.
fn delivered_items(trace: &Trace) -> Vec<Vec<MetaItem>> {
    let mut items = vec![Vec::new(); trace.cam_serials.len()];
    for event in &trace.events {
        if let Observation::MetaPut { serial, item, closed: false } = &event.obs {
            let cam = trace.cam_serials.iter().position(|s| s == serial).expect("serial");
            items[cam].push(match item {
                Some(frame) => MetaItem::Frame(frame.to_meta().expect("item converts")),
                None => MetaItem::End,
            });
        }
    }
    items
}

struct LiveRun {
    report: AlignerReport,
    state: Arc<AlignerState>,
    aborted: Vec<bool>,
    console: Vec<String>,
    outcome: WriterOutcome,
    file: Vec<u8>,
    trace: Trace,
    stop_to_exit: Duration,
    slot_clears: u64,
    _tmp: tempfile::TempDir,
}

fn live_writer(
    serials: &[String],
    state: &Arc<AlignerState>,
    diagnostics: bool,
    dir: &Path,
) -> (Writer, Arc<TrialLive>) {
    let live = Arc::new(TrialLive {
        serials: serials.to_vec(),
        aligner: state.clone(),
        diagnostics,
        torn_down: AtomicBool::new(false),
        skips: Vec::new(),
        late: BTreeMap::new(),
    });
    let mut config = SidecarConfig::no_config("trial", serials.to_vec());
    config.base_dir = Some(dir.to_path_buf());
    let names: Arc<dyn SegmentNames> = Arc::new(|_seg: SegTag| Some("trial".to_owned()));
    (Writer::new(config, names, live.clone(), Arc::new(CaptureConsole::new())), live)
}

/// Run the Rust aligner and JSON writer live on the items the oracle's grab
/// threads delivered in a silent-camera scenario, with the stop arriving
/// where it arrived for the oracle (while the aligner waited).
fn run_silent_camera_live(trial: &Trial) -> LiveRun {
    let serials = trial.serials().to_vec();
    let n = serials.len();
    let config = trial.aligner_config();
    let items = delivered_items(&trial.trace);

    // Rows the oracle had formed when it first saw the stop.
    let mut rows_before_stop = 0u64;
    for event in &trial.trace.events {
        match event.obs {
            Observation::RowTimes { .. } => rows_before_stop += 1,
            Observation::AlignerStopRecording { value: true } => break,
            _ => {}
        }
    }
    let alignable = items
        .iter()
        .map(|cam| cam.iter().take_while(|item| matches!(item, MetaItem::Frame(_))).count() as u64)
        .min()
        .expect("cameras");
    assert_eq!(
        rows_before_stop, alignable,
        "{}: the oracle saw the stop while waiting for the silent camera",
        trial.label()
    );

    let state = Arc::new(AlignerState::new());
    let clock = Arc::new(OperatorClock {
        inner: ManualClock::new(Duration::from_secs(1000), wall(0), wall(0)),
        sched: Mutex::new(Weak::new()),
        aligner: state.clone(),
        stop_after_rows: rows_before_stop,
        stopped_at: Mutex::new(None),
    });
    let sched = Arc::new(LiveSched::new(clock.clone()));
    *clock.sched.lock() = Arc::downgrade(&sched);

    let capacity = items.iter().map(Vec::len).max().unwrap_or(0).max(1);
    sched.begin_trial(TrialSetup {
        cam_serials: serials.clone(),
        meta: (0..n).map(|_| MetaChannel::bounded(capacity)).collect(),
        json: JsonChannel::bounded(capacity),
        recording: true,
        chunk_data: trial.trace.chunk_data,
        serial_enabled: trial.trace.serial_enabled,
        buffer_mode: BufferMode::Parity,
        record: Some(RecordOptions { scenario: Some(trial.scenario.clone()), meta: BTreeMap::new() }),
    });
    // D13: the stop latches are cleared at the start of the trial.
    sched.stop_clear(StopClearSite::Start);

    // The grab threads' part: every delivered item, each completed grab
    // stamped (`last_grab_mono`). After this the cameras are silent.
    for (cam, cam_items) in items.iter().enumerate() {
        let cam = CamIdx(cam as u16);
        for item in cam_items {
            if matches!(item, MetaItem::Frame(_)) {
                assert!(!sched.grab_timeout(cam, &mut || false));
            }
            assert_eq!(sched.meta_put(cam, *item, Duration::from_secs(5)), MetaPutOutcome::Sent);
        }
    }

    let tmp = tempfile::tempdir().expect("temp dir");
    let (writer, live) = live_writer(&serials, &state, config.diagnostics_level >= 1, tmp.path());
    let hard_abort = Arc::new(HardAbort::new());
    let writer_thread = {
        let (sched, hard_abort) = (sched.clone(), hard_abort.clone());
        std::thread::spawn(move || writer.run(&*sched, &hard_abort))
    };

    let console = Arc::new(CaptureConsole::new());
    let slots = Arc::new(SlotCounter::default());
    let epoch = TrialEpoch::new();
    let cam_abort: Vec<Arc<CamAbort>> = (0..n).map(|_| Arc::new(CamAbort::new())).collect();
    let deps = AlignerDeps {
        sched: sched.clone(),
        clock: clock.clone(),
        console: console.clone(),
        progress: Arc::new(ProgressLog::default()),
        monitor: None,
        preview: None,
        slots: slots.clone(),
        cam_abort: cam_abort.clone(),
        epoch: epoch.begin_trial(),
        hard_abort: hard_abort.clone(),
        state: state.clone(),
    };
    let report = Aligner::new(config, deps).expect("aligner").run();
    let exited_at = clock.monotonic();
    let stopped_at = (*clock.stopped_at.lock()).expect("the stop was requested");

    // Teardown's part: attach the late keys, then the end marker.
    live.torn_down.store(true, Ordering::SeqCst);
    let mut end = JsonItem::End;
    while let Err(back) = sched.json_put(end, Duration::from_millis(100)) {
        end = back;
    }
    let outcome = writer_thread.join().expect("the JSON writer does not panic");
    let trace = sched.end_trial().expect("the trial was recorded");
    let file = fs::read(tmp.path().join("trial.json")).unwrap_or_default();
    LiveRun {
        report,
        state,
        aborted: cam_abort.iter().map(|latch| latch.is_active(&epoch)).collect(),
        console: console.lines(),
        outcome,
        file,
        trace,
        stop_to_exit: exited_at - stopped_at,
        slot_clears: slots.clears.load(Ordering::SeqCst),
        _tmp: tmp,
    }
}

const SILENT_CAMERA_SCENARIOS: [&str; 6] = [
    "stop-silent-camera",
    "stop-silent-camera-level0",
    "stop-silent-camera-continuous",
    "stop-silent-camera-grab-crash",
    "stop-silent-after-others-finished",
    "continuous-silent-camera-60s",
];

/// T4b, aligner part (QA §6.2): a stop while one camera is silent. The oracle
/// hangs (K45, the golden is the hang); Rust follows `rust_expect.json`.
#[test]
fn t4b_stop_with_a_silent_camera_matches_rust_expect() {
    for scenario in SILENT_CAMERA_SCENARIOS {
        let trial = Trial::load(scenario, 0);
        let expect = json(&trial.scenario_dir.join("rust_expect.json"));
        assert_eq!(expect["deviation"], "DV25", "{scenario}");
        assert_eq!(expect["python_oracle"]["outcome_kind"], "hang", "{scenario}");
        assert_eq!(expect["rust"]["outcome"], "return", "{scenario}");
        assert_eq!(expect["rust"]["hang"], false, "{scenario}");
        let serials = trial.serials().to_vec();
        let level = trial.aligner_config().diagnostics_level;

        let run = run_silent_camera_live(&trial);

        // The aligner returns: it aborts exactly the cameras of rust_expect.
        assert_eq!(run.report.end, AlignerEnd::StopLiveness, "{scenario}");
        let aborted: Vec<&str> = run.report.aborted.iter().map(|c| serials[c.index()].as_str()).collect();
        let want: Vec<&str> =
            expect["rust"]["aborted_cameras"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
        assert_eq!(aborted, want, "{scenario}: aborted cameras");
        // `cam_abort` is set for those cameras only.
        for (cam, serial) in serials.iter().enumerate() {
            assert_eq!(run.aborted[cam], want.contains(&serial.as_str()), "{scenario}: cam_abort of {serial}");
        }
        // Liveness bound (T4b): within stop_liveness_s + 1.1 s of the stop.
        assert!(
            run.stop_to_exit >= DEFAULT_STOP_LIVENESS
                && run.stop_to_exit <= DEFAULT_STOP_LIVENESS + Duration::from_millis(1100),
            "{scenario}: the aligner exited {:?} after the stop",
            run.stop_to_exit
        );
        // Exit protocol.
        let exit = run.state.exit().expect("aligner_exited");
        assert_eq!((exit.end, exit.frame_counter), (AlignerEnd::StopLiveness, run.report.frame_counter));
        assert_eq!(run.slot_clears, 1, "{scenario}: preview slots cleared");
        let recorded_exit = run.trace.events.iter().find_map(|e| match &e.obs {
            Observation::AlignerExit { aborted, .. } => Some(aborted.clone()),
            _ => None,
        });
        assert_eq!(
            recorded_exit.as_deref(),
            Some(&want.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()[..]),
            "{scenario}: the exit and its aborted cameras are recorded"
        );

        // The rows aligned before the camera went silent, as the oracle formed.
        assert_eq!(Some(run.report.frame_counter), trial.meta["rows"].as_u64(), "{scenario}: rows");
        // The stop frame equals the oracle's: its last console line.
        let oracle_tail = json(&trial.scenario_dir.join("outcome.json"));
        let oracle_cleanup = oracle_tail["stdout_tail"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .filter_map(Value::as_str)
            .find(|l| l.starts_with("cleaning_up"))
            .expect("the oracle printed cleaning_up")
            .to_owned();
        assert_eq!(
            run.console.iter().rev().find(|l| l.starts_with("cleaning_up")),
            Some(&oracle_cleanup),
            "{scenario}"
        );
        assert!(run.console.iter().all(|l| l != "exiting metadata loop"), "{scenario}");

        // The JSON writer ignored the camera abort and drained to the end
        // marker: one sidecar with every row, one normal record.
        assert!(run.outcome.error.is_none() && !run.outcome.truncated, "{scenario}: {:?}", run.outcome);
        assert_eq!(run.outcome.rows, run.report.frame_counter, "{scenario}");
        assert_eq!(run.outcome.files.len(), 1, "{scenario}: sidecar written");
        assert_eq!(run.outcome.records().len(), 1, "{scenario}: records normal");
        let file = pyjson::loads_bytes(&run.file).expect("sidecar is JSON");
        assert_eq!(
            file.get("timestamps").and_then(PyValue::as_list).map(|rows| rows.len() as u64),
            Some(run.report.frame_counter),
            "{scenario}"
        );

        // Python's timeout event names the silent camera, only at level >= 1.
        let events = run.state.sync_timeout_events();
        if level >= 1 {
            assert!(!events.is_empty(), "{scenario}: a timeout event at level {level}");
            for event in &events {
                let named: Vec<&str> = event.empty_cameras.iter().map(|c| serials[c.index()].as_str()).collect();
                assert_eq!(named, want, "{scenario}: the timeout event names the silent camera");
            }
            let written = file.get("sync_timeout_events").and_then(PyValue::as_list).expect("sync_timeout_events");
            assert_eq!(written.len(), events.len(), "{scenario}");
        } else {
            assert_eq!(scenario, "stop-silent-camera-level0");
            assert!(events.is_empty(), "{scenario}: no timeout event at level 0");
            assert!(file.get("sync_timeout_events").is_none(), "{scenario}");
        }
    }
}

/// A recorded live run replays to the same bytes: the Rust-only observation
/// kinds (`stop_liveness`, `aligner_exit`) are replay-exact (plan A.4).
#[test]
fn a_live_dv25_run_self_replays_to_the_same_sidecar() {
    for scenario in ["stop-silent-camera", "stop-silent-camera-level0", "stop-silent-camera-continuous"] {
        let trial = Trial::load(scenario, 0);
        let live = run_silent_camera_live(&trial);
        assert_eq!(live.trace.producer, Producer::RustLive);
        let kinds: BTreeSet<&str> = live
            .trace
            .events
            .iter()
            .map(|e| match e.obs {
                Observation::StopLiveness { .. } => "stop_liveness",
                Observation::AlignerExit { .. } => "aligner_exit",
                _ => "",
            })
            .collect();
        assert!(kinds.contains("stop_liveness") && kinds.contains("aligner_exit"), "{scenario}");
        // The trace survives its file format.
        let trace = Trace::from_json_str(&live.trace.to_json_string()).expect("the recorded trace is valid");

        let serials = trial.serials().to_vec();
        let config = trial.aligner_config();
        let sched = Arc::new(ReplaySched::new(&trace).expect("replayable"));
        let state = Arc::new(AlignerState::new());
        let epoch = TrialEpoch::new();
        let cam_abort: Vec<Arc<CamAbort>> = serials.iter().map(|_| Arc::new(CamAbort::new())).collect();
        let deps = AlignerDeps {
            sched: sched.clone(),
            clock: Arc::new(ReplayClock::default()),
            console: Arc::new(CaptureConsole::new()),
            progress: Arc::new(ProgressLog::default()),
            monitor: None,
            preview: None,
            slots: Arc::new(NoPreviewSlots),
            cam_abort: cam_abort.clone(),
            epoch: epoch.begin_trial(),
            hard_abort: Arc::new(HardAbort::new()),
            state: state.clone(),
        };
        let report = Aligner::new(config.clone(), deps).expect("aligner").run();
        assert_eq!(report, live.report, "{scenario}");
        assert_eq!(state.sync_timeout_events(), live.state.sync_timeout_events(), "{scenario}");
        assert_eq!(
            cam_abort.iter().map(|latch| latch.is_active(&epoch)).collect::<Vec<_>>(),
            live.aborted,
            "{scenario}"
        );

        let tmp = tempfile::tempdir().expect("temp dir");
        let (writer, writer_live) = live_writer(&serials, &state, config.diagnostics_level >= 1, tmp.path());
        writer_live.torn_down.store(true, Ordering::SeqCst);
        let outcome = writer.run(&*sched, &HardAbort::new());
        sched.finish(&[Role::Aligner, Role::Writer]).unwrap_or_else(|d| panic!("{scenario}: {d}"));
        assert_eq!(outcome.files.len(), 1, "{scenario}");
        let replayed = fs::read(tmp.path().join("trial.json")).expect("replayed sidecar");
        assert!(!replayed.is_empty());
        assert_eq!(replayed, live.file, "{scenario}: live and replayed sidecars differ");
    }
}

fn live_frame(frame_id: i64) -> MetaItem {
    MetaItem::Frame(FrameMeta {
        timestamp: 1_000_000_000 + frame_id * 10_000_000,
        frame_id,
        frame_id_abs: frame_id,
        serial_frame_count: -1,
        serial_msg: SerialMsg::EMPTY,
        seg_tag: SegTag(0),
        skipped: false,
    })
}

/// T4c (QA §6.2): the aligner exits while the metadata channels are full and
/// the grab threads are blocked in their send. Each send returns `Closed` at
/// once (the receivers were dropped), not after its timeout.
#[test]
fn t4c_an_exiting_aligner_releases_grab_threads_blocked_on_full_channels() {
    const CAMERAS: usize = 4;
    const CAPACITY: usize = 4; // the parity bound: `max_frames` items
    const ROWS: i64 = 5;
    // Far longer than the test: a send that returns was woken by the close.
    const SEND_TIMEOUT: Duration = Duration::from_secs(30);

    let serials: Vec<String> = (0..CAMERAS).map(|i| format!("2400000{}", i + 1)).collect();
    let sched = Arc::new(LiveSched::new(Arc::new(SystemClock)));
    sched.begin_trial(TrialSetup {
        cam_serials: serials.clone(),
        meta: (0..CAMERAS).map(|_| MetaChannel::bounded(CAPACITY)).collect(),
        json: JsonChannel::bounded(64),
        recording: false,
        chunk_data: false,
        serial_enabled: false,
        buffer_mode: BufferMode::Parity,
        record: None,
    });
    sched.stop_clear(StopClearSite::Start);

    // Camera 0 delivers ROWS frames, pauses until every other camera is
    // blocked on its full channel, then ends (as on -1012). The others
    // deliver as fast as they can.
    let blocked = Arc::new(AtomicU64::new(0));
    let grab_threads: Vec<_> = (0..CAMERAS)
        .map(|cam| {
            let (sched, blocked) = (sched.clone(), blocked.clone());
            std::thread::spawn(move || {
                let cam_idx = CamIdx(cam as u16);
                let mut sent = 0i64;
                loop {
                    let item = if cam == 0 && sent == ROWS {
                        while blocked.load(Ordering::SeqCst) < (CAMERAS - 1) as u64 {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        // Let the last camera actually park in its send.
                        std::thread::sleep(Duration::from_millis(50));
                        MetaItem::End
                    } else {
                        live_frame(sent + 1)
                    };
                    if cam != 0 && sent == ROWS + CAPACITY as i64 {
                        // The aligner takes no more than ROWS items from this
                        // camera before camera 0 ends, so the channel is full
                        // now and this send blocks.
                        blocked.fetch_add(1, Ordering::SeqCst);
                    }
                    let started = Instant::now();
                    match sched.meta_put(cam_idx, item, SEND_TIMEOUT) {
                        MetaPutOutcome::Sent => sent += 1,
                        MetaPutOutcome::Closed => return (sent, started.elapsed(), Instant::now()),
                        MetaPutOutcome::TimedOut => panic!("camera {cam}: a send timed out"),
                    }
                }
            })
        })
        .collect();

    let state = Arc::new(AlignerState::new());
    let epoch = TrialEpoch::new();
    let cam_abort: Vec<Arc<CamAbort>> = (0..CAMERAS).map(|_| Arc::new(CamAbort::new())).collect();
    let deps = AlignerDeps {
        sched: sched.clone(),
        clock: Arc::new(SystemClock),
        console: Arc::new(CaptureConsole::new()),
        progress: Arc::new(ProgressLog::default()),
        monitor: None,
        preview: None,
        slots: Arc::new(NoPreviewSlots),
        cam_abort: cam_abort.clone(),
        epoch: epoch.begin_trial(),
        hard_abort: Arc::new(HardAbort::new()),
        state: state.clone(),
    };
    let config = AlignerConfig {
        cam_count: CAMERAS,
        max_frames: 1000,
        continuous: false,
        recording: false,
        chunk_data: false,
        serial_enabled: false,
        diagnostics_level: 1,
        sync_timeout_s: 5.0,
        timespread_alert_threshold_ms: 5.0,
        acquisition_frame_rate: 100.0,
        stop_liveness: DEFAULT_STOP_LIVENESS,
    };
    let report = Aligner::new(config, deps).expect("aligner").run();
    let exited = Instant::now();

    assert_eq!(report.end, AlignerEnd::EndItem);
    assert_eq!(report.frame_counter, ROWS as u64);
    assert!(state.has_exited());
    // K46: the aligner's death aborts nobody.
    assert!(cam_abort.iter().all(|latch| !latch.is_active(&epoch)));

    for (cam, thread) in grab_threads.into_iter().enumerate() {
        let (sent, in_send, closed_at) = thread.join().expect("grab thread");
        let after_exit = closed_at.saturating_duration_since(exited);
        assert!(
            after_exit <= Duration::from_millis(100),
            "camera {cam}: left its send {after_exit:?} after the aligner exited"
        );
        assert!(in_send < SEND_TIMEOUT, "camera {cam}: the send ran into its timeout");
        if cam != 0 {
            // It was blocked with a full channel: ROWS items taken for rows
            // and CAPACITY queued. The discarded tuple frees one more slot;
            // the blocked send either gets it or sees the close first.
            let full = ROWS + CAPACITY as i64;
            assert!(sent == full || sent == full + 1, "camera {cam}: {sent} items sent");
        }
    }
    sched.end_trial();
}
