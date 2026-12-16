//! Trace replay of the grab loop against the Python oracle (WP22; plan §8
//! L-B3, Appendix D.4, queue architecture §4.4).
//!
//! For every trial of every engine fixture (`fixtures/engine/*/trials/*`) the
//! real grab loop ([`acquisition_core::grab::run_grab`], parity mode) runs
//! once per camera, on its own thread, on a `ScriptedSpin` rig that
//! `grab_oracle_rig` has driven into the state the oracle's cameras were in
//! when the oracle's grab threads ran. Every interleaving-dependent input (the
//! stop latch at each loop top, the stop frame, the throttle clock, the
//! skip-event slots) comes from the trial's recorded trace through
//! [`ReplaySched`], which also **checks** every lane push and every metadata
//! put the loop makes against the trace, item by item.
//!
//! What must equal the oracle, per camera and trial:
//!
//! | Output | Oracle artifact |
//! |---|---|
//! | metadata item sequence (frames, placeholders, `End`), with timestamps, frame ids, chunk and serial fields, segment index | the trace's `meta_put` events |
//! | lane item sequence (frames and placeholders, in order, with their segment) | the trace's `lane_put` events and `image_queue/<serial>.json` |
//! | the pixels in each lane frame | the pixel code of `(serial, frame id)` |
//! | the stop observations (`stop_frame_set` at each `frame_idx`, `stop_frame`) | the trace's `grab_stop_frame_set` / `grab_stop_frame` events |
//! | throttled prints and skip events, in number and position | the trace's `throttle_monotonic` and `skip_event` events |
//! | `camera_error_counters` | `trial.json` |
//! | `frame_skip_events` (contents and slots) | the trial's sidecars |
//! | segment names (K9) | `base_filename` of the trace's items |
//! | diagnostics fired on the grab thread | the trace's `diagnostic_fired` events of that thread |
//! | SDK calls of the grab loop (`GetNextImage`, chunk and serial reads, `Release`) | `nodeops/<serial>.grab.jsonl.gz` |
//!
//! The quirk cases are the fixtures the scenario index names for them: K3
//! `drop-at-max-frames`, K4 `drop-crossing-segment-boundary` and
//! `continuous-gap-after-first-segment`, K9 `k9-double-update-filename`, K12
//! `gap-before-shape-known` and `gap-not-recording`, the B-29 frame-id wrap
//! `frame-id-wrap-to-0` / `frame-id-wrap-to-1`, K46 `minus1012-max-frame` /
//! `minus1002-max-frame`.
//!
//! # Where the Rust loop differs from the oracle, and how the test treats it
//!
//! * **DV3**: the image wait is timed. An expired wait logs a `GetNextImage`
//!   entry with the timeout error that the oracle (infinite wait) never has;
//!   those entries are removed before the node-op comparison.
//! * **The SDK buffer is always released.** Where the oracle leaves an image
//!   unreleased (an exception between `GetNextImage` and the `finally`), the
//!   Rust log has one more `Release`. The expected log gets that `Release`
//!   inserted at the end of the image's entries; the number of such insertions
//!   is reported.
//! * **A grab thread the oracle never ended** (K45: blocked for ever in
//!   `GetNextImage`, or in a put on a queue nobody reads). The trace of such a
//!   thread is a prefix. The Rust thread reaches the same point and is then
//!   ended by its camera abort (DV25 in the engine; here the test sets it once
//!   the phase's teardown has been replayed). Such threads may exist only in
//!   fixtures whose oracle outcome is `hang`.

#[path = "grab_oracle_rig.rs"]
mod oracle_rig;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use chrono::NaiveDate;
use crossbeam_channel::{Receiver, Sender};
use parking_lot::Mutex;
use serde_json::{json, Value};

use acquisition_core::clock::ManualClock;
use acquisition_core::console::CaptureConsole;
use acquisition_core::diag::DiagnosticsOnce;
use acquisition_core::engine_handle::{BusEvent, RecordingStatusBus};
use acquisition_core::grab::{
    run_grab, spawn_grab, GrabConfig, GrabCtx, GrabExit, GrabFaults, GrabParts, GrabRecording,
    GrabReport, LanePush, LaneSink, TrialShared,
};
use acquisition_core::buffers::{parity_slabs, ArenaSpec};
use acquisition_core::scripted::{default_nodemap_dir, diff_oracle_log, pixel_code, Part, ScriptedRig};
use acquisition_core::sched::{
    Admission, AlignerExit, CamIdx, JsonItem, LiveConfig, MetaPutOutcome, MonoSite, Observation,
    ObservationClass, Producer, RecordCounts, ReplaySched, Role, RowTimes, Sched, SchedValue,
    StopClearSite, Trace,
};
use acquisition_core::types::{
    Arena, BufferMode, CamAbort, LaneItem, LanePool, MetaItem, SegTag, TrialEpoch,
};
use spin_api::{GrabTimeout, NodeValue, RawCamera, SimpleCamOps, SpinResult};

use oracle_rig::{fixture_dirs, read_gz, replay_with, text, GrabHook, GrabPhase, Shared};

/// The image wait of the replayed loop. Short, so that a camera that stays
/// silent is recognised quickly; the rig is unpaced, so a frame that exists is
/// delivered at once and a wait expires only on a silent stream.
const GRAB_WAIT: Duration = Duration::from_millis(20);

/// How long a phase may take before the replay is declared stuck.
const STUCK_AFTER: Duration = Duration::from_secs(120);

// ---------------------------------------------------------------------------
// The scheduler of a replayed trial
// ---------------------------------------------------------------------------

/// Per-camera bookkeeping around the replay stream.
#[derive(Default)]
struct CamReplay {
    /// Events of the camera's grab stream that are not consumed yet.
    remaining: AtomicUsize,
    /// Consecutive image waits that expired.
    idle: AtomicU32,
    /// The test ended the trial for this camera: its abort is active.
    over: AtomicBool,
    /// The loop asked for a put the oracle's thread never completed.
    parked: AtomicBool,
    /// Lane pushes beyond the end of the trace (the put the oracle's thread
    /// was blocked in).
    lane_past_end: AtomicU32,
}

/// [`ReplaySched`] for the grab role of one trial, plus what a replay needs
/// at the end of an oracle trace that is a prefix (see the module docs).
struct GrabReplaySched {
    inner: ReplaySched,
    cams: Vec<CamReplay>,
}

impl GrabReplaySched {
    fn new(trace: &Trace) -> Self {
        assert_eq!(trace.producer, Producer::PythonOracle, "the grab replay expects oracle traces");
        // K28: `line3: SerialOn` without chunk data. The oracle's grab loop
        // decodes the serial chunk only inside `if self.chunk_data`, so its
        // items carry no serial fields although `serial_enabled` is true; the
        // items are then compared on the fields they have.
        let mut compared = trace.clone();
        compared.serial_enabled = trace.serial_enabled && trace.chunk_data;
        let inner = ReplaySched::new(&compared).expect("the trace is valid");
        let cams: Vec<CamReplay> = trace.cam_serials.iter().map(|_| CamReplay::default()).collect();
        for event in &trace.events {
            let kind = event.obs.kind();
            if kind.role() != Role::Grab || kind.class() == ObservationClass::Marker {
                continue;
            }
            let serial = event.obs.serial().expect("grab events carry a serial");
            let cam = trace.cam_serials.iter().position(|s| s == serial).expect("known serial");
            cams[cam].remaining.fetch_add(1, Ordering::Relaxed);
        }
        Self { inner, cams }
    }

    fn cam(&self, cam: CamIdx) -> &CamReplay {
        &self.cams[cam.index()]
    }

    /// One event of the camera's stream is about to be consumed.
    fn consume(&self, cam: CamIdx) {
        let state = self.cam(cam);
        state.idle.store(0, Ordering::Relaxed);
        let left = state.remaining.load(Ordering::Relaxed);
        state.remaining.store(left.saturating_sub(1), Ordering::Relaxed);
    }

    fn exhausted(&self, cam: CamIdx) -> bool {
        self.cam(cam).remaining.load(Ordering::Relaxed) == 0
    }

    /// The camera's thread is waiting for something only the end of the
    /// trial brings.
    fn quiescent(&self, cam: usize) -> bool {
        self.cams[cam].idle.load(Ordering::Relaxed) >= 2 || self.cams[cam].parked.load(Ordering::Relaxed)
    }
}

impl Sched for GrabReplaySched {
    fn stop_clear(&self, site: StopClearSite) {
        self.inner.stop_clear(site);
    }
    fn stop_request(&self) {
        self.inner.stop_request();
    }
    fn aligner_stop_recording(&self) -> bool {
        self.inner.aligner_stop_recording()
    }
    fn aligner_stop_frame_set(&self) -> bool {
        self.inner.aligner_stop_frame_set()
    }
    fn set_stop_frame(&self, frame_counter: u64, stop_frame: u64) {
        self.inner.set_stop_frame(frame_counter, stop_frame);
    }
    fn aligner_stop_frame(&self) -> u64 {
        self.inner.aligner_stop_frame()
    }
    fn empty_scan_first(&self, empty: &mut [bool]) {
        self.inner.empty_scan_first(empty);
    }
    fn empty_scan_second(&self, empty: &mut [bool]) {
        self.inner.empty_scan_second(empty);
    }
    fn aligner_monotonic(&self, site: MonoSite) -> f64 {
        self.inner.aligner_monotonic(site)
    }
    fn timeout_queue_depths(&self, depths: &mut [u64]) {
        self.inner.timeout_queue_depths(depths);
    }
    fn latest_snapshot(&self, live: Option<SchedValue>) -> Option<SchedValue> {
        self.inner.latest_snapshot(live)
    }
    fn row_queue_depths(&self, depths: &mut [u64]) {
        self.inner.row_queue_depths(depths);
    }
    fn aligner_get(&self, cam: CamIdx) -> MetaItem {
        self.inner.aligner_get(cam)
    }
    fn row_times(&self) -> RowTimes {
        self.inner.row_times()
    }
    fn json_put(&self, item: JsonItem, timeout: Duration) -> Result<(), JsonItem> {
        self.inner.json_put(item, timeout)
    }
    fn stop_liveness(&self, last_grab_ns: &mut [Option<u64>]) -> u64 {
        self.inner.stop_liveness(last_grab_ns)
    }
    fn aligner_exit(&self, reason: AlignerExit, aborted: &[CamIdx]) {
        self.inner.aligner_exit(reason, aborted);
    }
    fn json_get(&self, timeout: Duration) -> Option<JsonItem> {
        self.inner.json_get(timeout)
    }
    fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig {
        self.inner.live_config(file_index, live)
    }
    fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts {
        self.inner.record_counts(file_index, live)
    }
    fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue> {
        self.inner.monitor_snapshots(live)
    }

    fn thread_map(&self, cam: CamIdx) {
        self.inner.thread_map(cam);
    }

    fn grab_stop_frame_set(&self, cam: CamIdx, frame_idx: u64) -> bool {
        if self.cam(cam).over.load(Ordering::Acquire) {
            // Past the end of the oracle's trace: the loop is on its way to
            // the camera abort.
            return false;
        }
        self.consume(cam);
        self.inner.grab_stop_frame_set(cam, frame_idx)
    }

    fn grab_stop_frame(&self, cam: CamIdx) -> u64 {
        self.consume(cam);
        self.inner.grab_stop_frame(cam)
    }

    fn grab_cam_abort(&self, cam: CamIdx, live: bool) -> bool {
        self.cam(cam).over.load(Ordering::Acquire) || self.inner.grab_cam_abort(cam, live)
    }

    fn grab_timeout(&self, cam: CamIdx, wait: &mut dyn FnMut() -> bool) -> bool {
        // An oracle trace has no expired wait: the oracle waits for ever.
        // An expiry here is the replay's own and is retried until the test
        // ends the trial for this camera.
        let state = self.cam(cam);
        loop {
            if state.over.load(Ordering::Acquire) {
                return true;
            }
            if !wait() {
                state.idle.store(0, Ordering::Relaxed);
                return false;
            }
            state.idle.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn admission(&self, cam: CamIdx, live: Admission) -> Admission {
        self.inner.admission(cam, live)
    }

    fn throttle_monotonic(&self, cam: CamIdx) -> f64 {
        self.consume(cam);
        self.inner.throttle_monotonic(cam)
    }

    fn skip_event(&self, cam: CamIdx) -> u64 {
        self.consume(cam);
        self.inner.skip_event(cam)
    }

    fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag) {
        if self.exhausted(cam) {
            // The oracle's thread never returned from this put.
            self.cam(cam).lane_past_end.fetch_add(1, Ordering::Relaxed);
            return;
        }
        self.consume(cam);
        self.inner.lane_put(cam, placeholder, seg);
    }

    fn meta_put(&self, cam: CamIdx, item: MetaItem, timeout: Duration) -> MetaPutOutcome {
        if self.exhausted(cam) {
            // The oracle's thread never returned from this put (a full queue
            // that nobody reads): the channel stays full until the abort.
            let state = self.cam(cam);
            state.parked.store(true, Ordering::Release);
            if !state.over.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            return MetaPutOutcome::TimedOut;
        }
        self.consume(cam);
        self.inner.meta_put(cam, item, timeout)
    }

    fn diagnostic_fired(&self, serial: &str, code: &str) -> u64 {
        self.inner.diagnostic_fired(serial, code)
    }
}

// ---------------------------------------------------------------------------
// Lane, faults
// ---------------------------------------------------------------------------

/// What the lane's consumer saw of one item.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LaneSeen {
    /// A frame: the frame id its pixel code decodes to, if the format carries
    /// one.
    Frame { code: Option<u32>, seg: u32 },
    /// One placeholder.
    Zero { frame_id: i64, seg: u32 },
}

/// The producer end of a replayed lane: an unbounded channel when the trial
/// records, nothing otherwise. (Blocking on a full lane is not what this test
/// is about: the lane push is not an observation, and the oracle's blocking
/// shows only in the interleaving the trace already fixes.)
enum ReplayLane {
    Recording(Sender<LaneItem>),
    None,
}

impl LaneSink for ReplayLane {
    fn push(&mut self, item: LaneItem, timeout: Duration) -> LanePush {
        match self {
            Self::Recording(sender) => sender.push(item, timeout),
            Self::None => panic!("a lane push in a trial that does not record"),
        }
    }
}

/// The pixel layout of one camera's frames.
#[derive(Debug, Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    channels: usize,
    bytes_per_sample: usize,
}

impl Layout {
    fn frame_len(self) -> usize {
        self.width * self.height * self.channels * self.bytes_per_sample
    }

    /// The frame id in the pixel code, for the formats that carry one.
    fn decode(self, data: &[u8]) -> Option<u32> {
        if self.channels != 1 || self.bytes_per_sample != 1 {
            return None;
        }
        pixel_code::decode(data, self.width, self.height, self.width, 1).map(|code| code.frame_id)
    }
}

fn consume_lane(receiver: Receiver<LaneItem>, layout: Layout, serial_code: u32) -> Vec<LaneSeen> {
    let mut seen = Vec::new();
    for item in receiver {
        match item {
            LaneItem::Frame { slab, seg_tag, .. } => {
                if layout.channels == 1 && layout.bytes_per_sample == 1 {
                    if let Some(code) = pixel_code::decode(slab.as_slice(), layout.width, layout.height, layout.width, 1) {
                        assert_eq!(code.serial_code, serial_code, "a lane frame carries another camera's pixels");
                    }
                }
                seen.push(LaneSeen::Frame { code: layout.decode(slab.as_slice()), seg: seg_tag.0 });
            }
            LaneItem::Zero { count, first_fid, seg_tag } => {
                for n in 0..i64::from(count) {
                    seen.push(LaneSeen::Zero { frame_id: first_fid + n, seg: seg_tag.0 });
                }
            }
        }
    }
    seen
}

/// The scenario harness's two grab faults (`MANIFEST.json` → `harness`).
struct HarnessFaults {
    /// Raise in the N-th metadata put of a real frame of this trial.
    put_raise_at: Option<u64>,
    puts: u64,
    /// Raise after the N-th `Release()` of this camera, counted over the run.
    release_raise_at: Option<u64>,
    releases: Arc<AtomicU64>,
}

impl GrabFaults for HarnessFaults {
    fn before_meta_send(&mut self, _frame_id: i64) -> Result<(), String> {
        self.puts += 1;
        if self.put_raise_at == Some(self.puts) {
            return Err("injected by the scenario harness: acquisition put failed".to_owned());
        }
        Ok(())
    }

    fn after_release(&mut self, _frame_id: Option<i64>) -> Option<String> {
        let count = self.releases.fetch_add(1, Ordering::Relaxed) + 1;
        (self.release_raise_at == Some(count))
            .then(|| "injected by the scenario harness: Release failed".to_owned())
    }
}

// ---------------------------------------------------------------------------
// One trial
// ---------------------------------------------------------------------------

/// What the grab threads of one trial borrow.
struct TrialCtx {
    sched: GrabReplaySched,
    clock: ManualClock,
    console: Arc<CaptureConsole>,
    bus: Arc<RecordingStatusBus>,
    diagnostics: DiagnosticsOnce,
    shared: TrialShared,
    pools: Vec<Option<LanePool>>,
    aborts: Vec<CamAbort>,
    epoch: TrialEpoch,
}

struct CamRun {
    serial: String,
    thread: JoinHandle<GrabReport>,
    lane: Option<JoinHandle<Vec<LaneSeen>>>,
}

struct TrialRun {
    name: String,
    phase: String,
    trial_dir: PathBuf,
    info: Value,
    trace: Trace,
    ctx: Arc<TrialCtx>,
    cams: Vec<CamRun>,
    rig: ScriptedRig,
    /// Length of the rig's node-op log when the grab threads were started.
    mark: usize,
    /// The oracle's grab entries of this phase, by serial.
    oracle_grab: BTreeMap<String, Vec<Value>>,
}

/// Totals over everything replayed, for the summary line.
#[derive(Debug, Default)]
struct Totals {
    fixtures: usize,
    trials: usize,
    cameras: usize,
    grab_events: usize,
    meta_items: usize,
    lane_items: usize,
    lane_frames_decoded: usize,
    skip_events: usize,
    node_ops: usize,
    inserted_releases: usize,
    grab_timeouts_removed: usize,
    never_ended: Vec<String>,
    exits: BTreeMap<String, usize>,
}

struct GrabReplay {
    harness: Value,
    /// `Release()` calls per camera over the whole run (the harness counts
    /// them that way).
    releases: HashMap<String, Arc<AtomicU64>>,
    pixel_formats: Value,
    totals: Totals,
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The trial directory of scenario step `step`, if that step ran a trial.
fn trial_of_step(dir: &Path, step: usize) -> Option<(PathBuf, Value)> {
    let trials = std::fs::read_dir(dir.join("trials")).ok()?;
    trials.filter_map(Result::ok).map(|e| e.path()).find_map(|path| {
        let info = read_json(&path.join("trial.json"));
        (info["step"].as_u64() == Some(step as u64)).then_some((path, info))
    })
}

fn has_trace(dir: &Path, step: usize) -> bool {
    trial_of_step(dir, step).is_some_and(|(path, _)| path.join("trace.json.gz").is_file())
}

/// A node read with the rig's log switched off (the test's own reads are not
/// part of the run).
fn quiet_get(rig: &ScriptedRig, simple: &Shared, name: &str) -> SpinResult<NodeValue> {
    rig.oplog().set_enabled(false);
    let value = simple.lock().get(name);
    rig.oplog().set_enabled(true);
    value
}

impl GrabReplay {
    fn new(dir: &Path) -> Self {
        let manifest = read_json(&dir.join("MANIFEST.json"));
        let nodemap = read_json(&default_nodemap_dir().join("synthetic_bfs.json"));
        Self {
            harness: manifest.get("harness").cloned().unwrap_or(Value::Null),
            releases: HashMap::new(),
            pixel_formats: nodemap["pixel_formats"].clone(),
            totals: Totals::default(),
        }
    }

    fn layout(&self, rig: &ScriptedRig, simple: &Shared) -> Option<Layout> {
        let int = |name: &str| match quiet_get(rig, simple, name) {
            Ok(NodeValue::Int(v)) => usize::try_from(v).ok(),
            _ => None,
        };
        let (width, height) = (int("Width")?, int("Height")?);
        let format = match quiet_get(rig, simple, "PixelFormat") {
            Ok(NodeValue::Str(name)) => self.pixel_formats.get(&name).cloned(),
            _ => None,
        };
        let channels = format.as_ref().and_then(|f| f["channels"].as_u64()).unwrap_or(1) as usize;
        let wide = format.as_ref().is_some_and(|f| f["dtype"] == "uint16");
        Some(Layout { width, height, channels, bytes_per_sample: if wide { 2 } else { 1 } })
    }

    fn faults(&mut self, serial: &str, trial: u64) -> HarnessFaults {
        let pick = |key: &str, at: &str, trial_scoped: bool| {
            self.harness.get(key).and_then(Value::as_array).and_then(|specs| {
                specs
                    .iter()
                    .find(|spec| {
                        spec["serial"] == serial
                            && (!trial_scoped || spec.get("trial").and_then(Value::as_u64).unwrap_or(0) == trial)
                    })
                    .and_then(|spec| spec[at].as_u64())
            })
        };
        let put_raise_at = pick("acq_put_raise", "at_put", true);
        let release_raise_at = pick("release_raise", "at_release", false);
        let releases = Arc::clone(self.releases.entry(serial.to_owned()).or_default());
        HarnessFaults { put_raise_at, puts: 0, release_raise_at, releases }
    }
}

/// `acquisition_frame_rate` as the oracle's `start_acquisition` left it: the
/// last camera's `AcquisitionFrameRate` read of the phase (K10).
fn acquisition_frame_rate(global: &[Value]) -> f64 {
    global
        .iter()
        .rev()
        .find(|e| text(e, "op") == "read" && text(e, "node") == "AcquisitionFrameRate")
        .and_then(|e| e["value"].as_f64())
        .unwrap_or(0.0)
}

impl GrabHook for GrabReplay {
    type Running = TrialRun;

    fn start(&mut self, phase: GrabPhase<'_>) -> TrialRun {
        let name = phase.name.to_owned();
        let (trial_dir, info) = trial_of_step(phase.dir, phase.step)
            .unwrap_or_else(|| panic!("{name}: grab entries in {} but step {} has no trial", phase.phase, phase.step));
        let trace = Trace::from_json_str(&read_gz(&trial_dir.join("trace.json.gz")))
            .unwrap_or_else(|e| panic!("{name}: {}: {e}", trial_dir.display()));
        let trial_index = info["trial"].as_u64().expect("trial index");

        // The trial's parameters, from the scenario as run.
        let document = read_json(&phase.dir.join("scenario.json"));
        let step = &document["steps"][phase.step];
        let config = &document["config"];
        let continuous = config["acquisition-type"] == "continuous";
        let max_frames = step
            .get("max_frames")
            .or_else(|| step.get("n_frames"))
            .and_then(Value::as_i64)
            .unwrap_or_else(|| panic!("{name}: step {} has no frame count", phase.step));
        let video_segment_len = if continuous {
            config["acquisition-settings"]["video_segment_len"].as_i64().expect("video_segment_len")
        } else {
            max_frames
        };
        let line3 = config["gpio-settings"]["line3"].as_str().unwrap_or("Off").to_owned();
        let recovery = step.get("frame_skip_recovery").and_then(Value::as_bool).unwrap_or(true);
        let recording = info["recording_path"].as_str().map(GrabRecording::from_recording_path);
        assert_eq!(recording.is_some(), trace.recording, "{name}: recording flag");
        let frame_rate = acquisition_frame_rate(phase.global);

        // Per camera: layout, arena, lane.
        let serials = trace.cam_serials.clone();
        let mut pools = Vec::new();
        let mut lanes = Vec::new();
        let mut parts = Vec::new();
        for serial in &serials {
            let simple = phase
                .cams
                .get(serial)
                .unwrap_or_else(|| panic!("{name}: the trace names {serial}, which has no facade"))
                .clone();
            let layout = self.layout(phase.rig, &simple);
            let (pool, lane, consumer) = match (&recording, layout) {
                (Some(_), Some(layout)) => {
                    // Parity sizing: the arena must never bind (a grab thread
                    // that waited for a slab would read the stop latch more
                    // often than the oracle's did). Chunks are mapped on
                    // demand, so the generous capacity costs nothing.
                    let slabs = parity_slabs(u64::try_from(max_frames).unwrap_or(0)).max(4096);
                    let spec = ArenaSpec::growing(layout.frame_len().max(1), slabs);
                    let pool = LanePool::new(Arena::with_spec(&spec).expect("arena"));
                    let (sender, receiver) = crossbeam_channel::unbounded();
                    let code = pixel_code::serial_code(serial);
                    let consumer = std::thread::spawn(move || consume_lane(receiver, layout, code));
                    (Some(pool), ReplayLane::Recording(sender), Some(consumer))
                }
                // A camera whose geometry cannot be read is dead: it never
                // delivers a frame.
                (Some(_), None) => {
                    let (sender, receiver) = crossbeam_channel::unbounded();
                    let layout = Layout { width: 0, height: 0, channels: 1, bytes_per_sample: 1 };
                    let consumer = std::thread::spawn(move || consume_lane(receiver, layout, 0));
                    (
                        Some(LanePool::new(Arena::new(1, 1).expect("arena"))),
                        ReplayLane::Recording(sender),
                        Some(consumer),
                    )
                }
                (None, _) => (None, ReplayLane::None, None),
            };
            pools.push(pool);
            lanes.push(consumer);
            let faults = self.faults(serial, trial_index);
            parts.push((simple, lane, faults));
        }

        let console = Arc::new(CaptureConsole::new());
        let bus = Arc::new(RecordingStatusBus::new());
        let day = NaiveDate::from_ymd_opt(2026, 1, 1).unwrap().and_hms_opt(12, 0, 0).unwrap();
        let epoch = TrialEpoch::new();
        epoch.begin_trial();
        let ctx = Arc::new(TrialCtx {
            sched: GrabReplaySched::new(&trace),
            clock: ManualClock::new(Duration::from_secs(1000), day, day),
            console: Arc::clone(&console),
            bus: Arc::clone(&bus),
            diagnostics: DiagnosticsOnce::new(bus, console),
            shared: TrialShared::new(&serials),
            pools,
            aborts: serials.iter().map(|_| CamAbort::new()).collect(),
            epoch,
        });
        ctx.shared.begin_trial();

        let mark = phase.rig.oplog().len();
        let mut cams = Vec::new();
        for (index, ((simple, lane, faults), consumer)) in parts.into_iter().zip(lanes).enumerate() {
            let serial = serials[index].clone();
            let mut cfg = GrabConfig::new(CamIdx(index as u16), serial.clone(), video_segment_len);
            cfg.mode = BufferMode::Parity;
            cfg.continuous = continuous;
            cfg.recording = recording.clone();
            cfg.acquisition_frame_rate = frame_rate;
            cfg.chunk_data = trace.chunk_data;
            cfg.line3 = line3.clone();
            cfg.frame_skip_recovery = recovery;
            cfg.grab_timeout = GrabTimeout::After(GRAB_WAIT);
            let ctx = Arc::clone(&ctx);
            let thread = spawn_grab(&serial, move || {
                let stream = simple.lock().raw().expect("the facade holds its handle").stream().expect("stream");
                let nodes = move |name: &str| simple.lock().get(name);
                let grab_ctx = GrabCtx {
                    sched: &ctx.sched,
                    clock: &ctx.clock,
                    console: ctx.console.as_ref(),
                    diagnostics: &ctx.diagnostics,
                    shared: &ctx.shared,
                    pool: ctx.pools[index].as_ref(),
                    cam_abort: &ctx.aborts[index],
                    epoch: &ctx.epoch,
                    preview: None,
                };
                run_grab(&cfg, &grab_ctx, GrabParts { stream, nodes, lane, faults })
            })
            .expect("spawn a grab thread");
            cams.push(CamRun { serial, thread, lane: consumer });
        }

        let run = TrialRun {
            name,
            phase: phase.phase.to_owned(),
            trial_dir,
            info,
            trace,
            ctx,
            cams,
            rig: phase.rig.clone(),
            mark,
            oracle_grab: phase.grab,
        };
        run.wait_quiescent();
        run
    }

    fn finish(&mut self, run: TrialRun) {
        // Threads the teardown woke (a blocked wait ended by EndAcquisition)
        // finish their last iteration first.
        run.wait_quiescent();
        let mut never_ended = Vec::new();
        for (index, cam) in run.cams.iter().enumerate() {
            if !cam.thread.is_finished() {
                // The oracle never ended this thread. End it as the engine
                // does: the camera abort.
                run.ctx.sched.cams[index].over.store(true, Ordering::Release);
                run.ctx.aborts[index].set(run.ctx.epoch.current());
                never_ended.push(cam.serial.clone());
            }
        }
        run.check(self, &never_ended);
    }
}

impl TrialRun {
    /// Wait until every grab thread has ended or waits for something only the
    /// end of the trial brings.
    fn wait_quiescent(&self) {
        let give_up = Instant::now() + STUCK_AFTER;
        for (index, cam) in self.cams.iter().enumerate() {
            while !cam.thread.is_finished() && !self.ctx.sched.quiescent(index) {
                assert!(
                    Instant::now() < give_up,
                    "{} {}: the grab thread of {} is stuck",
                    self.name,
                    self.phase,
                    cam.serial
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    /// Join the threads and compare everything with the oracle.
    fn check(self, replay: &mut GrabReplay, never_ended: &[String]) {
        let TrialRun { name, phase, trial_dir, info, trace, ctx, cams, rig, mark, oracle_grab } = self;
        let at = format!("{name} {phase}");
        let give_up = Instant::now() + STUCK_AFTER;

        let mut reports = Vec::new();
        let mut lanes = Vec::new();
        for cam in cams {
            while !cam.thread.is_finished() {
                assert!(Instant::now() < give_up, "{at}: the grab thread of {} does not end", cam.serial);
                std::thread::sleep(Duration::from_millis(1));
            }
            let report = cam.thread.join().expect("grab threads catch their panics");
            // The thread dropped its lane sink: the consumer sees end of stream.
            lanes.push(cam.lane.map(|lane| lane.join().expect("lane consumer")));
            reports.push((cam.serial, report));
        }

        // 1. The trace: nothing diverged, every grab event was consumed.
        for (serial, report) in &reports {
            if let GrabExit::Panicked(message) = &report.exit {
                panic!("{at}: the grab loop of {serial} left the oracle's trace: {message}");
            }
        }
        if let Err(divergence) = ctx.sched.inner.finish(&[Role::Grab]) {
            panic!("{at}: {divergence}");
        }

        // The oracle's grab threads (a pool thread can serve one camera after
        // another, so a thread does not identify a camera).
        let grab_threads: BTreeSet<u64> = trace
            .events
            .iter()
            .filter(|e| matches!(e.obs, Observation::ThreadMap { .. }))
            .map(|e| e.thread)
            .collect();

        for (index, (serial, report)) in reports.iter().enumerate() {
            let cam = CamIdx(index as u16);
            let who = format!("{at} camera {serial}");
            let ended_by_test = never_ended.contains(serial);
            let state = &ctx.sched.cams[index];

            // 2. How the thread ended.
            let puts: Vec<&Option<_>> = trace
                .events
                .iter()
                .filter_map(|e| match &e.obs {
                    Observation::MetaPut { serial: s, item, .. } if s == serial => Some(item),
                    _ => None,
                })
                .collect();
            let end_in_trace = puts.iter().any(|item| item.is_none());
            if ended_by_test {
                assert_eq!(report.exit, GrabExit::Aborted, "{who}: ended by the test's camera abort");
                assert!(!end_in_trace, "{who}: the oracle's thread put its end marker, yet the Rust thread did not end");
            } else {
                assert_eq!(
                    report.exit.sends_end(),
                    end_in_trace,
                    "{who}: exit {:?}; the oracle's thread {} its end marker",
                    report.exit,
                    if end_in_trace { "put" } else { "did not put" }
                );
                assert!(
                    !state.parked.load(Ordering::Relaxed) && state.lane_past_end.load(Ordering::Relaxed) == 0,
                    "{who}: the loop went past the end of the trace but ended by itself"
                );
            }
            *replay.totals.exits.entry(format!("{:?}", report.exit).split('(').next().unwrap().to_owned()).or_default() += 1;

            // 3. Counters.
            let want = &info["camera_error_counters"][serial];
            let got = ctx.shared.cam(cam).counters.python();
            let got = json!({
                "incomplete_frames": got.incomplete_frames,
                "exceptions": got.exceptions,
                "image_none": got.image_none,
                "bad_frames": got.bad_frames,
                "total_acquired": got.total_acquired,
                "frame_id_gaps": got.frame_id_gaps,
            });
            assert_eq!(&got, want, "{who}: camera_error_counters");
            assert_eq!(
                i64::try_from(ctx.shared.cam(cam).counters.rust().frame_idx).unwrap(),
                report.frame_idx,
                "{who}: published frame_idx"
            );
            assert_eq!(ctx.shared.cam(cam).counters.rust().recorder_overflow_drops, 0, "{who}: parity never refuses");

            // 4. Segment names (K9): every item's `base_filename`.
            for item in puts.iter().filter_map(|item| item.as_ref()) {
                if let Some(base) = &item.base_filename {
                    assert_eq!(
                        ctx.shared.segment_name(cam, SegTag(item.seg)).as_deref(),
                        Some(base.as_str()),
                        "{who}: name of segment {}",
                        item.seg
                    );
                }
            }
            replay.totals.meta_items += puts.len();

            // 5. The lane: the oracle's image-queue put sequence.
            let image_queue = trial_dir.join(format!("image_queue/{serial}.json"));
            match &lanes[index] {
                None => assert!(!trace.recording, "{who}: a recording trial has a lane"),
                Some(seen) => {
                    let want: Vec<Value> = if image_queue.is_file() {
                        read_json(&image_queue).as_array().expect("image queue list").clone()
                    } else {
                        Vec::new()
                    };
                    let past_end = state.lane_past_end.load(Ordering::Relaxed) as usize;
                    assert!(past_end <= 1, "{who}: {past_end} lane pushes past the end of the trace");
                    assert!(
                        seen.len() == want.len() || seen.len() == want.len() + past_end,
                        "{who}: {} lane items, the oracle put {} images",
                        seen.len(),
                        want.len()
                    );
                    for (position, (got, want)) in seen.iter().zip(&want).enumerate() {
                        match (got, want.as_i64()) {
                            (LaneSeen::Zero { .. }, None) => {}
                            (LaneSeen::Frame { code, .. }, Some(frame_id)) => {
                                if let Some(code) = code {
                                    assert_eq!(
                                        u64::from(*code),
                                        (frame_id as u64) & pixel_code::FRAME_ID_MASK,
                                        "{who}: pixels of lane item {position}"
                                    );
                                    replay.totals.lane_frames_decoded += 1;
                                }
                            }
                            _ => panic!("{who}: lane item {position} is {got:?}, the oracle put {want}"),
                        }
                    }
                    // Placeholders carry the missing ids, in the order of the
                    // placeholder items of the metadata channel.
                    let zero_ids: Vec<i64> = seen
                        .iter()
                        .filter_map(|s| if let LaneSeen::Zero { frame_id, .. } = s { Some(*frame_id) } else { None })
                        .collect();
                    let skipped_ids: Vec<i64> = puts
                        .iter()
                        .filter_map(|item| item.as_ref())
                        .filter(|item| item.skipped)
                        .map(|item| item.frame_id)
                        .collect();
                    assert!(
                        zero_ids == skipped_ids || zero_ids[..zero_ids.len().saturating_sub(past_end)] == skipped_ids[..],
                        "{who}: placeholder ids in the lane {zero_ids:?}, on the metadata channel {skipped_ids:?}"
                    );
                    replay.totals.lane_items += seen.len();
                }
            }

            // 6. Diagnostics fired on this camera's grab thread.
            let want: BTreeSet<&str> = trace
                .events
                .iter()
                .filter_map(|e| match &e.obs {
                    Observation::DiagnosticFired { serial: s, code, .. }
                        if s == serial && grab_threads.contains(&e.thread) =>
                    {
                        Some(code.as_str())
                    }
                    _ => None,
                })
                .collect();
            let events = ctx.bus.events();
            let got: BTreeSet<&str> = events
                .iter()
                .filter_map(|event| match event {
                    BusEvent::Diagnostic(envelope) if envelope.serial == *serial => Some(envelope.code.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(got, want, "{who}: diagnostics fired by the grab thread");

            // 7. The SDK calls of the grab loop.
            let scope = format!("cam:{serial}");
            let all: Vec<Value> = rig
                .oplog()
                .since(mark)
                .into_iter()
                .filter(|e| *e.scope == *scope && e.part == Part::Grab)
                .map(|e| e.to_json())
                .collect();
            let before = all.len();
            let rust: Vec<Value> = all
                .into_iter()
                .filter(|e| !(text(e, "op") == "GetNextImage" && text(e, "error").contains("[-1011]")))
                .collect();
            replay.totals.grab_timeouts_removed += before - rust.len();
            let (oracle, inserted) = with_releases(oracle_grab.get(serial).map_or(&[][..], Vec::as_slice));
            replay.totals.inserted_releases += inserted;
            if let Err(difference) = diff_oracle_log(&rust, &oracle) {
                panic!(
                    "{who}: SDK calls of the grab loop: {difference}\n  rust: {}\n  oracle: {}",
                    serde_json::to_string(&rust).unwrap(),
                    serde_json::to_string(&oracle).unwrap()
                );
            }
            replay.totals.node_ops += oracle.len();
            replay.totals.cameras += 1;
        }

        // 8. `frame_skip_events`: every sidecar holds a prefix of the list
        //    (K8: the list is live), and the list has one entry per slot the
        //    oracle handed out.
        let events: Vec<Value> = ctx
            .shared
            .skip_events()
            .snapshot()
            .iter()
            .map(|e| {
                json!({
                    "frame_idx": e.frame_idx,
                    "camera_serial": trace.cam_serials[e.cam.index()],
                    "expected_frame_id": e.expected_frame_id,
                    "actual_frame_id": e.actual_frame_id,
                    "gap_size": e.gap_size,
                    "recovered": e.recovered,
                })
            })
            .collect();
        let slots = trace.events.iter().filter(|e| matches!(e.obs, Observation::SkipEvent { .. })).count();
        assert_eq!(events.len(), slots, "{at}: frame_skip_events entries");
        assert_eq!(ctx.shared.skip_events().unpublished(), 0, "{at}: a skip-event slot was left empty");
        for sidecar in info["sidecars"].as_array().into_iter().flatten() {
            let file = trial_dir.join("sidecars").join(sidecar.as_str().expect("sidecar name"));
            let written = read_json(&file)["frame_skip_events"].as_array().cloned().unwrap_or_default();
            assert!(
                written.len() <= events.len() && written[..] == events[..written.len()],
                "{at}: {} holds frame_skip_events {written:?}, the grab loops appended {events:?}",
                file.display()
            );
        }
        replay.totals.skip_events += events.len();
        replay.totals.grab_events += trace
            .events
            .iter()
            .filter(|e| e.obs.kind().role() == Role::Grab && e.obs.kind().class() != ObservationClass::Marker)
            .count();
        replay.totals.trials += 1;
        replay.totals.never_ended.extend(never_ended.iter().map(|serial| format!("{name}:{serial}")));
    }
}

/// The oracle's grab entries with a `Release` added for every image the
/// oracle's loop left unreleased, where the Rust loop releases it: after the
/// image's last entry. Returns the list and the number of insertions.
fn with_releases(oracle: &[Value]) -> (Vec<Value>, usize) {
    let mut out = Vec::with_capacity(oracle.len());
    let mut open: Option<Value> = None;
    let mut inserted = 0;
    let close = |out: &mut Vec<Value>, open: &mut Option<Value>, inserted: &mut usize| {
        if let Some(image) = open.take() {
            let mut release = image;
            release["op"] = json!("Release");
            out.push(release);
            *inserted += 1;
        }
    };
    for entry in oracle {
        match text(entry, "op") {
            "GetNextImage" => {
                close(&mut out, &mut open, &mut inserted);
                if entry.get("error").is_none_or(Value::is_null) {
                    open = Some(entry.clone());
                }
            }
            "Release" => open = None,
            _ => {}
        }
        out.push(entry.clone());
    }
    close(&mut out, &mut open, &mut inserted);
    (out, inserted)
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

/// Replay one fixture; returns its totals.
fn replay_fixture(dir: &Path) -> Totals {
    let mut replay = GrabReplay::new(dir);
    let wants = |step: usize| has_trace(dir, step);
    replay_with(dir, &mut replay, &wants);
    replay.totals.fixtures = 1;

    // A thread the oracle never ended exists only where the oracle hung, and
    // then as one of its blocked `get_camera_image` threads.
    let outcome = read_json(&dir.join("outcome.json"));
    let blocked = outcome["threads"]
        .as_array()
        .map_or(0, |threads| threads.iter().filter(|t| t["function"] == "get_camera_image").count());
    assert_eq!(
        replay.totals.never_ended.len(),
        blocked,
        "{}: grab threads the test had to end {:?}; the oracle's outcome ({}) has {blocked} blocked grab threads",
        dir.display(),
        replay.totals.never_ended,
        outcome["kind"]
    );
    replay.totals
}

fn merge(into: &mut Totals, from: Totals) {
    into.fixtures += from.fixtures;
    into.trials += from.trials;
    into.cameras += from.cameras;
    into.grab_events += from.grab_events;
    into.meta_items += from.meta_items;
    into.lane_items += from.lane_items;
    into.lane_frames_decoded += from.lane_frames_decoded;
    into.skip_events += from.skip_events;
    into.node_ops += from.node_ops;
    into.inserted_releases += from.inserted_releases;
    into.grab_timeouts_removed += from.grab_timeouts_removed;
    into.never_ended.extend(from.never_ended);
    for (exit, count) in from.exits {
        *into.exits.entry(exit).or_default() += count;
    }
}

fn fixture(name: &str) -> PathBuf {
    let dir = oracle_rig::fixtures().join("engine").join(name);
    assert!(dir.is_dir(), "no fixture {name}");
    dir
}

#[test]
fn every_oracle_trial_replays_through_the_grab_loop() {
    let dirs = fixture_dirs();
    assert!(dirs.len() >= 125, "only {} engine fixtures", dirs.len());
    let next = AtomicUsize::new(0);
    let totals = Mutex::new(Totals::default());
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(dir) = dirs.get(index) else { break };
                let done = replay_fixture(dir);
                merge(&mut totals.lock(), done);
            });
        }
    });
    let totals = totals.into_inner();
    println!("grab replay: {totals:#?}");
    // Every trial with a trace was replayed (`no-live-cameras` raises before
    // a trace exists).
    assert_eq!(totals.fixtures, dirs.len());
    assert!(totals.trials >= 101, "{} trials replayed", totals.trials);
    assert!(totals.meta_items > 10_000 && totals.node_ops > 20_000, "{totals:?}");
    assert!(totals.lane_frames_decoded > 5_000, "{totals:?}");
    assert!(totals.skip_events >= 10, "{totals:?}");
}

/// The named quirk cases, one by one, so that a regression names its quirk.
#[test]
fn k3_gap_at_max_frames() {
    let totals = replay_fixture(&fixture("drop-at-max-frames"));
    assert!(totals.skip_events >= 1);
}

#[test]
fn k4_gap_across_a_segment_boundary() {
    for name in ["drop-crossing-segment-boundary", "continuous-gap-after-first-segment"] {
        let totals = replay_fixture(&fixture(name));
        assert!(totals.skip_events >= 1, "{name}");
    }
}

#[test]
fn k9_double_update_filename() {
    replay_fixture(&fixture("k9-double-update-filename"));
}

#[test]
fn k12_no_placeholders_without_shape_or_recording() {
    for name in ["gap-before-shape-known", "gap-not-recording"] {
        let totals = replay_fixture(&fixture(name));
        assert!(totals.skip_events >= 1, "{name}");
    }
}

#[test]
fn b29_frame_id_wrap() {
    for name in ["frame-id-wrap-to-0", "frame-id-wrap-to-1", "negative-gap"] {
        let totals = replay_fixture(&fixture(name));
        assert!(totals.skip_events >= 1, "{name}");
    }
}

#[test]
fn k46_one_camera_ends_and_the_others_keep_recording() {
    for name in ["minus1012-max-frame", "minus1002-max-frame"] {
        let totals = replay_fixture(&fixture(name));
        assert!(totals.exits.contains_key("MaxFrames"), "{name}: {:?}", totals.exits);
    }
}

/// The comparison is real: a tampered trace or grab log is detected.
#[test]
fn a_tampered_golden_is_detected() {
    let source = fixture("gap-3");
    // The copy itself replays cleanly, so a failure below is the edit's.
    {
        let temp = tempfile::tempdir().expect("temp dir");
        let copy = temp.path().join("gap-3");
        copy_dir(&source, &copy);
        assert_eq!(replay_fixture(&copy).skip_events, 1);
    }
    let detected = |what: &str, by: &str, edit: &dyn Fn(&Path)| {
        let temp = tempfile::tempdir().expect("temp dir");
        let copy = temp.path().join("gap-3");
        copy_dir(&source, &copy);
        edit(&copy);
        let payload = std::panic::catch_unwind(|| replay_fixture(&copy))
            .err()
            .unwrap_or_else(|| panic!("tampering with {what} went unnoticed"));
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_default();
        assert!(message.contains(by), "tampering with {what} was reported as: {message}");
    };
    let edit_trace = |dir: &Path, edit: &dyn Fn(&mut Value)| {
        let path = dir.join("trials/0/trace.json.gz");
        let mut trace: Value = serde_json::from_str(&read_gz(&path)).unwrap();
        edit(&mut trace);
        write_gz(&path, &serde_json::to_string(&trace).unwrap());
    };
    // Edit the n-th real item camera 24000002 put, and the same item where
    // the aligner got it, so that the trace stays consistent in itself.
    let nth_meta_put = |trace: &mut Value, nth: usize, edit: &dyn Fn(&mut Value)| {
        let events = trace["events"].as_array_mut().unwrap();
        let put = events
            .iter_mut()
            .filter(|e| e["kind"] == "meta_put" && e["serial"] == "24000002" && !e["item"].is_null())
            .nth(nth)
            .expect("a metadata put");
        let before = put["item"].clone();
        edit(put);
        let after = put["item"].clone();
        for got in events
            .iter_mut()
            .filter(|e| e["kind"] == "aligner_get" && e["serial"] == "24000002" && e["item"] == before)
        {
            got["item"] = after.clone();
        }
    };
    detected("a timestamp", "left the oracle's trace", &|dir| {
        edit_trace(dir, &|trace| {
            nth_meta_put(trace, 2, &|e| e["item"]["timestamp"] = json!(e["item"]["timestamp"].as_i64().unwrap() + 1));
        });
    });
    detected("a placeholder flag", "left the oracle's trace", &|dir| {
        edit_trace(dir, &|trace| nth_meta_put(trace, 4, &|e| e["item"]["skipped"] = json!(false)));
    });
    detected("a frame id", "left the oracle's trace", &|dir| {
        edit_trace(dir, &|trace| nth_meta_put(trace, 9, &|e| e["item"]["frame_id"] = json!(999)));
    });
    detected("the lane order", "left the oracle's trace", &|dir| {
        edit_trace(dir, &|trace| {
            let event = trace["events"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|e| e["kind"] == "lane_put" && e["serial"] == "24000002" && e["placeholder"] == true)
                .expect("a placeholder lane put");
            event["placeholder"] = json!(false);
        });
    });
    detected("a counter", "camera_error_counters", &|dir| {
        let path = dir.join("trials/0/trial.json");
        let mut info = read_json(&path);
        info["camera_error_counters"]["24000002"]["frame_id_gaps"] = json!(2);
        std::fs::write(&path, serde_json::to_string(&info).unwrap()).unwrap();
    });
    detected("a skip event", "frame_skip_events", &|dir| {
        let info = read_json(&dir.join("trials/0/trial.json"));
        let path = dir.join("trials/0/sidecars").join(info["sidecars"][0].as_str().unwrap());
        let mut sidecar = read_json(&path);
        sidecar["frame_skip_events"][0]["frame_idx"] = json!(5);
        std::fs::write(&path, serde_json::to_string(&sidecar).unwrap()).unwrap();
    });
    detected("the image queue", "lane item", &|dir| {
        let path = dir.join("trials/0/image_queue/24000002.json");
        let mut queue = read_json(&path);
        queue[5] = json!(6);
        std::fs::write(&path, serde_json::to_string(&queue).unwrap()).unwrap();
    });
    detected("the grab log", "SDK calls of the grab loop", &|dir| {
        let path = dir.join("nodeops/24000002.grab.jsonl.gz");
        let lines: Vec<String> = read_gz(&path).lines().map(str::to_owned).collect();
        // (Dropping a `Release` would only make the oracle look as if it had
        // leaked the image, which the comparison allows by design.)
        let third_grab = lines
            .iter()
            .enumerate()
            .filter(|(_, line)| line.contains("\"GetNextImage\""))
            .nth(2)
            .map(|(index, _)| index)
            .expect("a third GetNextImage");
        let kept: Vec<&str> =
            lines.iter().enumerate().filter(|(i, _)| *i != third_grab).map(|(_, line)| line.as_str()).collect();
        write_gz(&path, &(kept.join("\n") + "\n"));
    });
    detected("a serial of the grab log", "SDK calls of the grab loop", &|dir| {
        let path = dir.join("nodeops/24000002.grab.jsonl.gz");
        let text = read_gz(&path);
        let needle = "\"op\":\"Release\",\"value\":9";
        assert!(text.contains(needle), "the grab log has a Release of frame 9");
        write_gz(&path, &text.replacen(needle, "\"op\":\"Release\",\"value\":10", 1));
    });
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().filter_map(Result::ok) {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn write_gz(path: &Path, text: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("gzip")
        .arg("-nc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("run gzip");
    child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    std::fs::write(path, output.stdout).unwrap();
}
