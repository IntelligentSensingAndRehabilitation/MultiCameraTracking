//! Whole-engine tests of `acquisition_core::engine::Engine` on `ScriptedSpin`
//! (WP24; plan §8 L-C, queue architecture §6.2).
//!
//! # Part 1: replay against the Python oracle
//!
//! For every engine fixture whose oracle run returned or raised
//! (`fixtures/engine/<scenario>`, `outcome.json`), the scenario's steps are
//! driven through the real engine: the real `configure_cameras`, the real
//! start order, one real grab loop per camera, the real aligner and JSON
//! writer, the encoder lanes (a recording `EncoderSink`) and the real
//! teardown and maintenance flows. The cameras are a `ScriptedRig` built from
//! the scenario; every interleaving-dependent observation of a trial comes
//! from the trial's recorded trace through one `ReplaySched` that all the
//! engine's threads share.
//!
//! What must equal the oracle:
//!
//! | Output | Oracle artifact |
//! |---|---|
//! | what each step returned or raised (type and text) | `steps.json` |
//! | `records` of every trial | `steps.json` / `trials/<k>/records.json` |
//! | every sidecar, byte for byte | `trials/<k>/sidecars/*.json` |
//! | each lane's item sequence (frames by pixel code, placeholders) | `trials/<k>/image_queue/<serial>.json` |
//! | the status and progress sequence | `status.json` |
//! | the diagnostic envelopes, as a multiset | `diagnostics.json` |
//! | the start, teardown, status, close, restore, force-IP and reset node-op sub-logs, per camera and for the system and interface | `nodeops/global.jsonl` |
//! | every trace consumed to its end by every role | `trials/<k>/trace.json.gz` |
//! | handle balance zero after the last step | - |
//!
//! Configure's own node-op sub-log is compared by the configure tests
//! (`configure.rs`); here configure only has to succeed or raise as the
//! oracle did.
//!
//! # Part 2: the hang-class scenarios, live
//!
//! Where the oracle hung, there is no trace of a finished run. Those
//! scenarios run live (`LiveSched`, the scenario's pacing) and are checked
//! against `rust_expect.json`.
//!
//! # Part 3: exit paths and epochs (T4, T5, T16)

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::NaiveDateTime;
use parking_lot::Mutex;
use serde_json::{json, Value};

use acquisition_core::buffers::{FixedMemory, MemoryProbe, MemorySnapshot};
use acquisition_core::config::CameraConfig;
use acquisition_core::config_meta::SystemInfo;
use acquisition_core::console::{CaptureConsole, Console};
use acquisition_core::engine::{
    Engine, EngineDeps, EngineOptions, GrabFaultPlan, LiveSchedSource, MonitorFactory, SchedSource, STAGES_AFTER_ACTION,
    TrialMonitor, TrialOutcome,
};
use acquisition_core::engine_handle::{
    is_busy_state, BusEvent, DiagnosticEnvelope, EngineError, RecordingStatusBus, StatusBus, StatusEvent,
};
use acquisition_core::aligner::AlignerEnd;
use acquisition_core::grab::{GrabExit, GrabFaults};
use acquisition_core::maintenance::{Ipv4Network, NetEnv};
use acquisition_core::sched::{
    Admission, AlignerExit, CamIdx, JsonItem, LiveConfig, MetaPutOutcome, MonoSite,
    RecordCounts, ReplaySched, Role, RowTimes, Sched, SchedValue, StopClearSite, Trace, TrialSetup,
};
use acquisition_core::types::{MetaItem, SegTag};
use acquisition_core::scripted::{
    diff_oracle_log, pixel_code, OpEntry, Part, RigOptions, Scenario, ScriptedRig, ScriptedSpin,
};
use acquisition_core::{
    BufferMode, Clock, ConfigureRequest, EngineHandle, ForceIpRequest, TrialRecord, TrialRequest,
};
use encoder::capacity::{CpuCapacity, Host, LaneAssignment};
use encoder::sink::{
    Codec, EncoderSetting, EncoderSink, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkError,
    SinkFactory, TrialEnd,
};
use spin_api::{Discover, DiscoverScope, GrabTimeout, SpinApi};

/// The root the oracle's artifacts use in place of its run directory.
const FIXTURE_ROOT: &str = "/mct-fixture";

/// How long one scenario may take before it is declared stuck.
const STUCK_AFTER: Duration = Duration::from_secs(240);

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `read_json` with every float parsed exactly.
///
/// `serde_json` (without `float_roundtrip`) may parse a decimal one ulp off.
/// The goldens hold Python floats in `repr` form, so each number token is
/// parsed again with `str::parse`, which is correctly rounded, and put in
/// place of the value `serde_json` produced (documents keep their order).
fn read_json_exact(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut value: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut tokens = Vec::new();
    let bytes = text.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'"' => {
                at += 1;
                while bytes[at] != b'"' {
                    at += if bytes[at] == b'\\' { 2 } else { 1 };
                }
                at += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = at;
                while at < bytes.len() && matches!(bytes[at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    at += 1;
                }
                tokens.push(&text[start..at]);
            }
            _ => at += 1,
        }
    }
    fn patch(value: &mut Value, tokens: &mut std::slice::Iter<'_, &str>) {
        match value {
            Value::Number(number) => {
                let token = tokens.next().expect("a number token per number");
                if number.is_f64() {
                    let exact: f64 = token.parse().expect("float token");
                    *value = json!(exact);
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| patch(item, tokens)),
            Value::Object(map) => map.values_mut().for_each(|item| patch(item, tokens)),
            _ => {}
        }
    }
    let mut iter = tokens.iter();
    patch(&mut value, &mut iter);
    assert!(iter.next().is_none(), "{}: number tokens left over", path.display());
    value
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("jsonl"))
        .collect()
}

fn read_gz(path: &Path) -> String {
    let output = Command::new("gzip").arg("-dc").arg(path).output().expect("run gzip -dc");
    assert!(output.status.success(), "gzip -dc {} failed", path.display());
    String::from_utf8(output.stdout).expect("utf-8")
}

// ---------------------------------------------------------------------------
// Test doubles for the engine's seams
// ---------------------------------------------------------------------------

/// Real monotonic time; sleeps are recorded and shortened to `scale`.
struct TestClock {
    start: Instant,
    scale: f64,
    sleeps: Mutex<Vec<f64>>,
}

impl TestClock {
    fn new(scale: f64) -> Self {
        Self { start: Instant::now(), scale, sleeps: Mutex::new(Vec::new()) }
    }
}

impl Clock for TestClock {
    fn monotonic(&self) -> Duration {
        self.start.elapsed()
    }
    fn utc_now(&self) -> NaiveDateTime {
        chrono::Utc::now().naive_utc()
    }
    fn local_now(&self) -> NaiveDateTime {
        chrono::Local::now().naive_local()
    }
    fn sleep(&self, duration: Duration) {
        self.sleeps.lock().push(duration.as_secs_f64());
        let scaled = duration.mul_f64(self.scale);
        if scaled.is_zero() {
            std::thread::yield_now();
        } else {
            std::thread::sleep(scaled);
        }
    }
}

/// The captured console; it can panic on a named thread (an injected panic
/// of a thread that has no fault seam of its own).
#[derive(Default)]
struct TestConsole {
    capture: CaptureConsole,
    panic_on_thread: Mutex<Option<String>>,
    /// Called with every line after it was captured (DV28: a fault at a
    /// chosen point of the trial start).
    on_line: Mutex<Option<LineHook>>,
}

type LineHook = Arc<dyn Fn(&str) + Send + Sync>;

impl Console for TestConsole {
    fn line(&self, text: &str) {
        self.capture.line(text);
        let hook = self.on_line.lock().clone();
        if let Some(hook) = hook {
            hook(text);
        }
        let target = self.panic_on_thread.lock().clone();
        if let Some(target) = target {
            assert!(std::thread::current().name() != Some(target.as_str()), "injected panic on {target}");
        }
    }
}

/// A status bus that records everything and calls a hook with the number of
/// progress events of the current trial (the oracle harness's `during` and
/// `stop_after_rows` fire on its status callback the same way).
type ProgressHook = Box<dyn Fn(usize) + Send + Sync>;

#[derive(Default)]
struct HookBus {
    record: RecordingStatusBus,
    progress: AtomicUsize,
    hook: Mutex<Option<ProgressHook>>,
}

impl StatusBus for HookBus {
    fn publish_status(&self, event: StatusEvent) {
        let is_progress = event.progress.is_some();
        self.record.publish_status(event);
        if is_progress {
            let count = self.progress.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(hook) = self.hook.lock().as_ref() {
                hook(count);
            }
        }
    }
    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        self.record.publish_diagnostic(envelope);
    }
}

/// A replay in which the JSON writer starts once teardown has put the end
/// marker.
///
/// The writer's stream of a trace is independent of the other streams, so a
/// free-running writer would reach a file before the grab threads and
/// teardown produced the state the oracle's writer saw when it wrote that
/// file (error counters, skip events, the teardown keys). Held back until
/// the end marker, it finds at least that state, and the trace's recorded
/// progress point of each file cuts it back to exactly what Python wrote.
struct GatedReplay {
    inner: ReplaySched,
    end_put: AtomicBool,
}

impl GatedReplay {
    fn finish(&self, roles: &[Role]) -> Result<(), String> {
        self.inner.finish(roles).map_err(|e| e.to_string())
    }
}

macro_rules! forward {
    ($( fn $name:ident ( &self $(, $arg:ident : $ty:ty )* ) $( -> $ret:ty )? ; )*) => {
        $( fn $name(&self $(, $arg: $ty)*) $(-> $ret)? { self.inner.$name($($arg),*) } )*
    };
}

impl Sched for GatedReplay {
    forward! {
        fn stop_clear(&self, site: StopClearSite);
        fn stop_request(&self);
        fn aligner_stop_recording(&self) -> bool;
        fn aligner_stop_frame_set(&self) -> bool;
        fn set_stop_frame(&self, frame_counter: u64, stop_frame: u64);
        fn aligner_stop_frame(&self) -> u64;
        fn empty_scan_first(&self, empty: &mut [bool]);
        fn empty_scan_second(&self, empty: &mut [bool]);
        fn aligner_monotonic(&self, site: MonoSite) -> f64;
        fn timeout_queue_depths(&self, depths: &mut [u64]);
        fn latest_snapshot(&self, live: Option<SchedValue>) -> Option<SchedValue>;
        fn row_queue_depths(&self, depths: &mut [u64]);
        fn aligner_get(&self, cam: CamIdx) -> MetaItem;
        fn row_times(&self) -> RowTimes;
        fn stop_liveness(&self, last_grab_ns: &mut [Option<u64>]) -> u64;
        fn aligner_exit(&self, reason: AlignerExit, aborted: &[CamIdx]);
        fn thread_map(&self, cam: CamIdx);
        fn grab_stop_frame_set(&self, cam: CamIdx, frame_idx: u64) -> bool;
        fn grab_stop_frame(&self, cam: CamIdx) -> u64;
        fn grab_cam_abort(&self, cam: CamIdx, live: bool) -> bool;
        fn grab_timeout(&self, cam: CamIdx, wait: &mut dyn FnMut() -> bool) -> bool;
        fn admission(&self, cam: CamIdx, live: Admission) -> Admission;
        fn throttle_monotonic(&self, cam: CamIdx) -> f64;
        fn skip_event(&self, cam: CamIdx) -> u64;
        fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag);
        fn meta_put(&self, cam: CamIdx, item: MetaItem, timeout: Duration) -> MetaPutOutcome;
        fn diagnostic_fired(&self, serial: &str, code: &str) -> u64;
        fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig;
        fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts;
        fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue>;
    }

    fn json_put(&self, item: JsonItem, timeout: Duration) -> Result<(), JsonItem> {
        let end = matches!(item, JsonItem::End);
        let result = self.inner.json_put(item, timeout);
        if end {
            self.end_put.store(true, Ordering::SeqCst);
        }
        result
    }

    fn json_get(&self, timeout: Duration) -> Option<JsonItem> {
        let deadline = Instant::now() + STUCK_AFTER;
        while !self.end_put.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_micros(200));
        }
        self.inner.json_get(timeout)
    }
}

/// Replays queued traces, one per trial; live when the queue is empty.
struct TestSched {
    replays: Mutex<VecDeque<Arc<GatedReplay>>>,
    current: Mutex<Option<Arc<GatedReplay>>>,
    problems: Mutex<Vec<String>>,
    recording_expected: AtomicBool,
    live: LiveSchedSource,
}

impl TestSched {
    fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            replays: Mutex::new(VecDeque::new()),
            current: Mutex::new(None),
            problems: Mutex::new(Vec::new()),
            recording_expected: AtomicBool::new(false),
            live: LiveSchedSource::new(clock),
        }
    }
}

impl SchedSource for TestSched {
    fn stop_clear(&self, site: StopClearSite) {
        self.live.stop_clear(site);
    }
    fn stop_request(&self) {
        self.live.stop_request();
    }
    fn begin_trial(&self, setup: TrialSetup) -> Arc<dyn Sched> {
        let Some(replay) = self.replays.lock().pop_front() else {
            return self.live.begin_trial(setup);
        };
        *self.current.lock() = Some(Arc::clone(&replay));
        replay
    }
    fn end_trial(&self) {
        match self.current.lock().take() {
            Some(replay) => {
                if let Err(divergence) = replay.finish(&[Role::Aligner, Role::Grab, Role::Writer]) {
                    self.problems.lock().push(format!("trace: {divergence}"));
                }
                if !replay.end_put.load(Ordering::SeqCst) && self.recording_expected.load(Ordering::SeqCst) {
                    self.problems.lock().push("teardown put no end marker on the JSON channel".to_owned());
                }
            }
            None => self.live.end_trial(),
        }
    }
}

/// One item a lane received.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Seen {
    /// A frame, with the frame id of its pixel code if it decodes.
    Frame(Option<u32>),
    /// One placeholder frame.
    Zero,
}

type LaneLog = Arc<Mutex<BTreeMap<String, Vec<(String, Seen)>>>>;

/// An `EncoderSink` that records what it is given, per camera, with the
/// segment's base file name.
struct RecSink {
    spec: LaneSpec,
    log: LaneLog,
    pushed: u64,
    files: Vec<PathBuf>,
    /// Fail every push (video I/O failure of this camera).
    fail: bool,
    /// Sleep this long once, after that many items (a stalled writer).
    stall: Option<(u64, Duration)>,
    /// Sleep this long in every push (a slow encoder).
    delay: Option<Duration>,
    /// Panic in the push after that many items.
    panic_at: Option<u64>,
    ended: Arc<AtomicU64>,
}

impl RecSink {
    fn note(&mut self, segment: SegmentRef<'_>, seen: Seen) -> Result<(), SinkError> {
        if self.fail {
            return Err(SinkError::Io {
                serial: self.spec.serial.clone(),
                path: segment.base_filename.to_path_buf(),
                source: std::io::Error::from_raw_os_error(libc_enoent()),
            });
        }
        if let Some((after, pause)) = self.stall {
            if self.pushed == after {
                std::thread::sleep(pause);
            }
        }
        if let Some(delay) = self.delay {
            std::thread::sleep(delay);
        }
        assert!(self.panic_at != Some(self.pushed), "injected encoder-lane panic");
        self.pushed += 1;
        if !self.files.iter().any(|f| f == segment.base_filename) {
            self.files.push(segment.base_filename.to_path_buf());
        }
        let base = segment.base_filename.to_string_lossy().into_owned();
        self.log.lock().entry(self.spec.serial.clone()).or_default().push((base, seen));
        Ok(())
    }
}

const fn libc_enoent() -> i32 {
    2
}

impl EncoderSink for RecSink {
    fn lane(&self) -> &LaneSpec {
        &self.spec
    }
    fn begin_trial(&mut self) -> Result<(), SinkError> {
        self.pushed = 0;
        self.files.clear();
        Ok(())
    }
    fn push_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
        let (w, h) = (self.spec.width as usize, self.spec.height as usize);
        let code = pixel_code::decode(frame.data, w, h, frame.stride as usize, 1).map(|c| c.frame_id);
        self.note(segment, Seen::Frame(code))
    }
    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        for _ in 0..count {
            self.note(segment, Seen::Zero)?;
        }
        Ok(())
    }
    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
        self.ended.fetch_add(1, Ordering::SeqCst);
        Ok(LaneSummary {
            frames_pushed: self.pushed,
            frames_written: self.pushed,
            files: self.files.clone(),
            truncated: end == TrialEnd::Truncate,
        })
    }
}

/// A memory probe that is slow to answer.
struct SlowMemory(FixedMemory, Option<Duration>);

impl MemoryProbe for SlowMemory {
    fn read(&self) -> std::io::Result<MemorySnapshot> {
        if let Some(delay) = self.1 {
            std::thread::sleep(delay);
        }
        self.0.read()
    }
}

#[derive(Default)]
struct RecSinks {
    /// Opening a lane's sink takes this long (an encoder being set up).
    open_delay: Mutex<Option<Duration>>,
    log: LaneLog,
    fail: Mutex<BTreeSet<String>>,
    stall: Mutex<BTreeMap<String, (u64, Duration)>>,
    delay: Mutex<Option<Duration>>,
    panic_at: Mutex<BTreeMap<String, u64>>,
    opened: AtomicU64,
    ended: Arc<AtomicU64>,
}

impl SinkFactory for RecSinks {
    fn open_lane(&self, spec: &LaneSpec, _a: &LaneAssignment) -> Result<Box<dyn EncoderSink>, SinkError> {
        self.opened.fetch_add(1, Ordering::SeqCst);
        if let Some(delay) = *self.open_delay.lock() {
            std::thread::sleep(delay);
        }
        Ok(Box::new(RecSink {
            spec: spec.clone(),
            log: Arc::clone(&self.log),
            pushed: 0,
            files: Vec::new(),
            fail: self.fail.lock().contains(&spec.serial),
            stall: self.stall.lock().get(&spec.serial).copied(),
            delay: *self.delay.lock(),
            panic_at: self.panic_at.lock().get(&spec.serial).copied(),
            ended: Arc::clone(&self.ended),
        }))
    }
}

/// A system monitor without samples; a replay takes them from the trace.
struct QuietMonitor;

impl TrialMonitor for QuietMonitor {
    fn latest_snapshot(&self) -> Option<SchedValue> {
        None
    }
    fn stop(&self) -> Vec<SchedValue> {
        Vec::new()
    }
}

/// Starts a monitor whenever `present` is set (what the oracle's host did).
struct TestMonitors {
    present: AtomicBool,
}

impl MonitorFactory for TestMonitors {
    fn start(&self, _nic: Option<&str>, _disk: Option<&str>) -> Option<Arc<dyn TrialMonitor>> {
        self.present.load(Ordering::SeqCst).then(|| Arc::new(QuietMonitor) as Arc<dyn TrialMonitor>)
    }
}

/// The oracle harness's host network: `$NETWORK_INTERFACE` from the
/// manifest, `lo` as 127.0.0.0/8.
struct TestNet {
    interface: Option<String>,
}

impl NetEnv for TestNet {
    fn network_interface(&self) -> Option<String> {
        self.interface.clone()
    }
    fn interface_network(&self, interface: &str) -> Option<Ipv4Network> {
        (interface == "lo")
            .then(|| Ipv4Network::new(std::net::Ipv4Addr::LOCALHOST, std::net::Ipv4Addr::new(255, 0, 0, 0)))
    }
}

/// The scenario harness's two grab faults (`MANIFEST.json`, `harness`), and
/// an injected panic for the exit-path tests.
#[derive(Default)]
struct TestFaults {
    put_raise: BTreeMap<String, u64>,
    release_raise: BTreeMap<String, u64>,
    releases: Mutex<BTreeMap<String, Arc<AtomicU64>>>,
    panic_at_release: BTreeMap<String, u64>,
}

struct CamFaults {
    put_raise_at: Option<u64>,
    puts: u64,
    release_raise_at: Option<u64>,
    panic_at_release: Option<u64>,
    releases: Arc<AtomicU64>,
}

impl GrabFaults for CamFaults {
    fn before_meta_send(&mut self, _frame_id: i64) -> Result<(), String> {
        self.puts += 1;
        if self.put_raise_at == Some(self.puts) {
            return Err("injected by the scenario harness: acquisition put failed".to_owned());
        }
        Ok(())
    }
    fn after_release(&mut self, _frame_id: Option<i64>) -> Option<String> {
        let count = self.releases.fetch_add(1, Ordering::Relaxed) + 1;
        assert!(self.panic_at_release != Some(count), "injected grab-thread panic");
        (self.release_raise_at == Some(count))
            .then(|| "injected by the scenario harness: Release failed".to_owned())
    }
}

impl GrabFaultPlan for TestFaults {
    fn faults(&self, _cam: CamIdx, serial: &str) -> Option<Box<dyn GrabFaults>> {
        let releases = Arc::clone(self.releases.lock().entry(serial.to_owned()).or_default());
        Some(Box::new(CamFaults {
            put_raise_at: self.put_raise.get(serial).copied(),
            puts: 0,
            release_raise_at: self.release_raise.get(serial).copied(),
            panic_at_release: self.panic_at_release.get(serial).copied(),
            releases,
        }))
    }
}

fn roomy_host() -> Host {
    Host {
        encoder: EncoderSetting::Cpu,
        codec: Codec::H265,
        nvenc: None,
        vaapi_fps: None,
        cpu: CpuCapacity { h265: 10_000.0, h264: 10_000.0, mp4v: 10_000.0 },
        headroom: 1.3,
    }
}

// ---------------------------------------------------------------------------
// The harness: one engine on one scripted rig
// ---------------------------------------------------------------------------

struct Harness {
    rig: ScriptedRig,
    engine: Engine<ScriptedSpin>,
    bus: Arc<HookBus>,
    console: Arc<TestConsole>,
    clock: Arc<TestClock>,
    sched: Arc<TestSched>,
    sinks: Arc<RecSinks>,
    monitors: Arc<TestMonitors>,
    root: tempfile::TempDir,
}

struct HarnessOptions {
    rig: RigOptions,
    sleep_scale: f64,
    system_info: Option<SystemInfo>,
    network_interface: Option<String>,
    stop_liveness: Duration,
    faults: Option<TestFaults>,
    buffer_mode: BufferMode,
    /// The memory probe takes this long (stands for mapping and pre-faulting
    /// ~0.93 GB per camera on a real rig).
    slow_memory: Option<Duration>,
}

impl HarnessOptions {
    fn replay() -> Self {
        Self {
            rig: RigOptions::unpaced(),
            sleep_scale: 0.0,
            system_info: None,
            network_interface: None,
            stop_liveness: Duration::from_secs(5),
            faults: None,
            buffer_mode: BufferMode::Parity,
            slow_memory: None,
        }
    }

    /// Live: the scenario's own pacing, real sleeps (shortened where only
    /// the order matters), a short stop-liveness window.
    fn live() -> Self {
        Self {
            rig: RigOptions::default(),
            sleep_scale: 0.01,
            stop_liveness: Duration::from_millis(600),
            ..Self::replay()
        }
    }
}

impl Harness {
    fn new(scenario: &Scenario, options: HarnessOptions) -> Self {
        let rig = ScriptedRig::with_options(&scenario.rig, &options.rig).expect("rig");
        rig.oplog().set_phase("construct");
        let bus = Arc::new(HookBus::default());
        let console = Arc::new(TestConsole::default());
        let clock = Arc::new(TestClock::new(options.sleep_scale));
        let sched = Arc::new(TestSched::new(clock.clone()));
        let sinks = Arc::new(RecSinks::default());
        let monitors = Arc::new(TestMonitors { present: AtomicBool::new(true) });
        let factory_rig = rig.clone();
        let deps = EngineDeps {
            spin: Arc::new(move || Ok(factory_rig.system())),
            bus: bus.clone(),
            console: console.clone(),
            clock: clock.clone(),
            sched: sched.clone(),
            sinks: sinks.clone(),
            encoder_host: roomy_host(),
            memory: Arc::new(SlowMemory(FixedMemory::new(64 << 30), options.slow_memory)),
            monitors: monitors.clone(),
            net: Arc::new(TestNet { interface: options.network_interface }),
            policy: Some(Arc::clone(rig.policy())),
            options: EngineOptions {
                buffer_mode: options.buffer_mode,
                stop_liveness: options.stop_liveness,
                grab_timeout: GrabTimeout::After(Duration::from_millis(20)),
                system_info: options.system_info,
                ..EngineOptions::default()
            },
        };
        let engine = Engine::new(deps).expect("engine");
        if let Some(faults) = options.faults {
            engine.set_grab_fault_plan(Some(Arc::new(faults)));
        }
        if let Some(salt) = scenario.document.get("salt").and_then(Value::as_str) {
            engine.set_salt(salt);
        }
        Self {
            rig,
            engine,
            bus,
            console,
            clock,
            sched,
            sinks,
            monitors,
            root: tempfile::tempdir().expect("tempdir"),
        }
    }

    fn root_str(&self) -> String {
        self.root.path().to_string_lossy().into_owned()
    }

    fn configure_request(&self, name: &str, document: &Value, step: &Value) -> ConfigureRequest {
        let mut request = ConfigureRequest::default();
        if let Some(file) = document.get("config_file").and_then(Value::as_str) {
            request.config_file = Some(fixtures().join("scenarios").join(file));
        } else if let Some(num_cams) = document.get("num_cams").and_then(Value::as_u64) {
            request.num_cams = Some(u32::try_from(num_cams).unwrap());
        } else {
            let yaml = fixtures().join("scenarios").join(format!("{name}.yaml"));
            let text = std::fs::read_to_string(&yaml).unwrap_or_else(|e| panic!("{}: {e}", yaml.display()));
            let block = config_block(&text).unwrap_or_else(|| panic!("{name}: no config block"));
            CameraConfig::load_bytes::<&str>(block.as_bytes(), &[]).expect("config block parses");
            let path = self.root.path().join("config.yaml");
            std::fs::write(&path, block).unwrap();
            request.config_file = Some(path);
        }
        if let Some(trigger) = step.get("trigger").and_then(Value::as_bool) {
            request.trigger = trigger;
        }
        request
    }

    fn trial_request(&self, step: &Value, trial: u64) -> TrialRequest {
        let mut request = TrialRequest {
            max_frames: step.get("max_frames").and_then(Value::as_i64).unwrap_or(20),
            ..TrialRequest::default()
        };
        if step.get("record").and_then(Value::as_bool).unwrap_or(true) {
            let dir = step.get("recording_dir").and_then(Value::as_str).unwrap_or("rec");
            let default_name = format!("trial{trial}_20260101_120000");
            let name = step.get("recording_name").and_then(Value::as_str).unwrap_or(&default_name);
            request.recording_path = Some(self.root.path().join(dir).join(name));
        }
        request.nic_interface = match step.get("nic_interface").and_then(Value::as_str) {
            None => Some("lo".to_owned()),
            Some("auto" | "none") => None,
            Some(other) => Some(other.to_owned()),
        };
        if let Some(level) = step.get("diagnostics_level").and_then(Value::as_i64) {
            request.diagnostics_level = level;
        }
        if let Some(recovery) = step.get("frame_skip_recovery").and_then(Value::as_bool) {
            request.frame_skip_recovery = recovery;
        }
        if let Some(threshold) = step.get("timespread_alert_threshold_ms").and_then(Value::as_f64) {
            request.timespread_alert_threshold_ms = threshold;
        }
        if let Some(timeout) = step.get("sync_timeout_s").and_then(Value::as_f64) {
            request.sync_timeout_s = timeout;
        }
        request
    }

    fn statuses(&self) -> Vec<Value> {
        self.bus
            .record
            .events()
            .into_iter()
            .filter_map(|event| match event {
                BusEvent::Status(StatusEvent { status, progress: None }) => {
                    Some(json!({"kind": "status", "status": status}))
                }
                BusEvent::Status(StatusEvent { status, progress: Some(p) }) => {
                    Some(json!({"kind": "progress", "status": status, "progress": p}))
                }
                BusEvent::Diagnostic(_) => None,
            })
            .collect()
    }

    fn diagnostics(&self) -> Vec<DiagnosticEnvelope> {
        self.bus
            .record
            .events()
            .into_iter()
            .filter_map(|event| match event {
                BusEvent::Diagnostic(envelope) => Some(envelope),
                BusEvent::Status(_) => None,
            })
            .collect()
    }
}

/// The `config:` block of a scenario YAML as a standalone document, text for
/// text (the mapping the oracle's harness wrote to the config file).
fn config_block(scenario_yaml: &str) -> Option<String> {
    let mut lines = scenario_yaml.lines().skip_while(|l| l.trim_end() != "config:").skip(1).peekable();
    lines.peek()?;
    let mut out = String::new();
    for line in lines {
        if !line.is_empty() && !line.starts_with(' ') {
            break;
        }
        out.push_str(line.strip_prefix("  ").unwrap_or(line));
        out.push('\n');
    }
    Some(out)
}

/// `datetime.isoformat()`.
fn py_isoformat(t: &NaiveDateTime) -> String {
    let text = t.format("%Y-%m-%dT%H:%M:%S%.6f").to_string();
    text.strip_suffix(".000000").map_or(text.clone(), str::to_owned)
}

fn records_json(records: &[TrialRecord], root: &str) -> Value {
    Value::Array(
        records
            .iter()
            .map(|r| {
                json!({
                    "filename": r.filename.replace(root, FIXTURE_ROOT),
                    "timestamp_spread": r.timestamp_spread,
                    "recording_timestamp": py_isoformat(&r.recording_timestamp),
                    "duration": r.duration,
                    "frame_skip_count": r.frame_skip_count,
                })
            })
            .collect(),
    )
}

fn system_info_of(sidecar: &Value) -> Option<SystemInfo> {
    let info = sidecar.get("system_info")?;
    let field = |key: &str| info.get(key).and_then(Value::as_str).map(str::to_owned);
    Some(SystemInfo {
        system: field("system")?,
        hostname: field("hostname")?,
        release: field("release")?,
        version: field("version")?,
        architecture: field("architecture")?,
        processor: field("processor")?,
    })
}

/// Compare an engine result with a step of `steps.json`.
fn check_step<T>(
    step: &Value,
    result: &Result<T, EngineError>,
    returned: impl FnOnce(&T) -> Value,
) -> Result<(), String> {
    match (result, step.get("raised")) {
        (Ok(value), None) => {
            let got = returned(value);
            let want = step.get("returned").cloned().unwrap_or(Value::Null);
            if got == want {
                Ok(())
            } else {
                Err(format!("returned {got}, the oracle returned {want}"))
            }
        }
        (Err(error), Some(raised)) => {
            if raised["type"] == error.exception_type.as_ref() && raised["message"] == error.message {
                Ok(())
            } else {
                Err(format!(
                    "raised {}({:?}), the oracle raised {raised}",
                    error.exception_type, error.message
                ))
            }
        }
        (Ok(_), Some(raised)) => Err(format!("returned, the oracle raised {raised}")),
        (Err(error), None) => Err(format!("raised {error:?}, the oracle returned")),
    }
}

// ---------------------------------------------------------------------------
// Node-op sub-logs
// ---------------------------------------------------------------------------

fn op_of(label: &str) -> &str {
    label.split('#').next().unwrap_or(label)
}

/// One phase's Rust entries and oracle entries in comparable form.
///
/// * Grab-loop entries are another test's (`replay_grab`).
/// * A successful `GetNodeMap` is dropped on both sides, and so is a
///   successful `GetNode` except in the two flows where Python looks nodes up
///   explicitly (`restore_defaults`, `force_ip`): elsewhere Python reaches
///   the node through a cached or QuickSpin pointer.
/// * `Clear` of a list has no Rust call.
fn comparable(label: &str, rust: &[OpEntry], oracle: &[Value]) -> (Vec<Value>, Vec<Value>) {
    let explicit = matches!(op_of(label), "restore_defaults" | "force_ip");
    let rust = rust
        .iter()
        .filter(|e| e.part != Part::Grab)
        .filter(|e| !(e.is_successful_lookup() && (e.op == "GetNodeMap" || !explicit)))
        .map(OpEntry::to_json)
        .collect();
    let oracle = oracle
        .iter()
        .filter(|e| e["op"] != "Clear")
        .filter(|e| {
            let lookup = e.get("error").is_none()
                && (e["op"] == "GetNodeMap" || (e["op"] == "GetNode" && e["value"] == true));
            !(lookup && (e["op"] == "GetNodeMap" || !explicit))
        })
        .cloned()
        .collect();
    (rust, oracle)
}

/// Compare the node-op sub-logs of one phase, per camera and for the system
/// and interfaces. Returns the number of oracle entries matched.
fn compare_phase(label: &str, rust: &[OpEntry], oracle: &[Value], serials: &[String]) -> Result<usize, String> {
    let mut matched = 0;
    let mut scopes: Vec<Option<String>> = serials.iter().map(|s| Some(format!("cam:{s}"))).collect();
    scopes.push(None);
    for scope in scopes {
        let mine: Vec<OpEntry> = rust
            .iter()
            .filter(|e| match &scope {
                Some(scope) => *e.scope == **scope,
                None => !e.scope.starts_with("cam:"),
            })
            .cloned()
            .collect();
        let theirs: Vec<Value> = oracle
            .iter()
            .filter(|e| {
                let s = e["scope"].as_str().unwrap_or("");
                match &scope {
                    Some(scope) => s == scope,
                    None => !s.starts_with("cam:"),
                }
            })
            .cloned()
            .collect();
        let (mine, theirs) = comparable(label, &mine, &theirs);
        diff_oracle_log(&mine, &theirs)
            .map_err(|e| format!("{label} {}: {e}", scope.as_deref().unwrap_or("system/interface")))?;
        matched += theirs.len();
    }
    Ok(matched)
}

// ---------------------------------------------------------------------------
// Part 1: replay
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct Totals {
    steps: usize,
    trials: usize,
    sidecars: usize,
    lane_items: usize,
    nodeops: usize,
}

fn golden_first_sidecar(dir: &Path) -> Option<Value> {
    let mut trials: Vec<PathBuf> =
        std::fs::read_dir(dir.join("trials")).ok()?.filter_map(Result::ok).map(|e| e.path()).collect();
    trials.sort();
    for trial in trials {
        let mut files: Vec<PathBuf> = std::fs::read_dir(trial.join("sidecars"))
            .ok()?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        files.sort();
        if let Some(first) = files.first() {
            return Some(read_json(first));
        }
    }
    None
}

fn replay_scenario(name: &str) -> Result<Totals, String> {
    replay_scenario_at(&fixtures().join("engine").join(name), name)
}

fn replay_scenario_at(dir: &Path, name: &str) -> Result<Totals, String> {
    let dir = dir.to_path_buf();
    let document = read_json(&dir.join("scenario.json"));
    let scenario = Scenario::from_json(document.clone()).map_err(|e| format!("scenario: {e}"))?;
    let steps = read_json_exact(&dir.join("steps.json"));
    let steps = steps.as_array().ok_or("steps.json is not a list")?;
    let manifest = read_json(&dir.join("MANIFEST.json"));
    let harness_ext = manifest.get("harness").cloned().unwrap_or(Value::Null);
    let global = read_jsonl(&dir.join("nodeops/global.jsonl"));

    let mut options = HarnessOptions::replay();
    options.system_info = golden_first_sidecar(&dir).as_ref().and_then(system_info_of);
    options.network_interface = harness_ext
        .pointer("/env/NETWORK_INTERFACE")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut faults = TestFaults::default();
    for entry in harness_ext.get("acq_put_raise").and_then(Value::as_array).into_iter().flatten() {
        faults.put_raise.insert(entry["serial"].as_str().unwrap().to_owned(), entry["at_put"].as_u64().unwrap());
    }
    for entry in harness_ext.get("release_raise").and_then(Value::as_array).into_iter().flatten() {
        faults
            .release_raise
            .insert(entry["serial"].as_str().unwrap().to_owned(), entry["at_release"].as_u64().unwrap());
    }
    options.faults = Some(faults);
    let h = Harness::new(&scenario, options);
    let root = h.root_str();
    // A stalled image writer of the oracle harness: the lane's consumer
    // pauses once, so the lane holds a backlog as the Python queue did.
    for stall in harness_ext.get("sink_stall").and_then(Value::as_array).into_iter().flatten() {
        if stall["queue"] == "image" {
            h.sinks.stall.lock().insert(
                stall["serial"].as_str().unwrap().to_owned(),
                (stall["after_items"].as_u64().unwrap(), Duration::from_millis(300)),
            );
        }
    }
    for entry in harness_ext.get("precreate").and_then(Value::as_array).into_iter().flatten() {
        // The oracle harness made this camera's video path a directory, so
        // its writer could not open the file: that camera's video fails.
        let path = entry["path"].as_str().unwrap();
        let serial = path.rsplit('.').nth(1).unwrap().to_owned();
        h.sinks.fail.lock().insert(serial);
    }

    let mut totals = Totals::default();
    // capture-system#148: indices of the rollback statuses a failed step
    // publishes after a busy one; the (pre-fix) oracle stranded the busy
    // status instead, so they are removed before the comparison.
    let mut rollbacks: Vec<usize> = Vec::new();
    for (index, scenario_step) in scenario.steps.iter().enumerate() {
        let op = scenario_step["op"].as_str().unwrap_or("");
        let golden = steps.get(index).ok_or_else(|| format!("no golden for step {index} ({op})"))?;
        let label = format!("{op}#{index}");
        let statuses_before = h.statuses().len();
        h.rig.oplog().set_phase(&label);
        let fail = |e: String| format!("step {index} ({op}): {e}");
        let mut compare_log = true;
        match op {
            "configure" => {
                if let Some(list) = scenario_step.get("excluded_serials").and_then(Value::as_array) {
                    let excluded: BTreeSet<String> =
                        list.iter().map(|s| s.as_str().unwrap().to_owned()).collect();
                    h.engine.set_excluded_serials(&excluded);
                }
                let request = h.configure_request(name, &document, scenario_step);
                let result = h.engine.configure(&request);
                check_step(golden, &result, |_| Value::Null).map_err(fail)?;
                // Compared by the configure tests.
                compare_log = false;
            }
            "camera_status" => {
                let result = h.engine.camera_status();
                check_step(golden, &result, |status| {
                    Value::Array(
                        status
                            .iter()
                            .map(|c| {
                                json!({
                                    "SerialNumber": c.serial_number, "Status": c.status,
                                    "PixelFormat": c.pixel_format,
                                    "BinningHorizontal": c.binning_horizontal,
                                    "BinningVertical": c.binning_vertical,
                                    "Width": c.width, "Height": c.height,
                                    "SyncOffset": c.sync_offset as i64,
                                })
                            })
                            .collect(),
                    )
                })
                .map_err(fail)?;
            }
            "start" | "validate_sync" => {
                let trial = golden.get("trial").and_then(Value::as_u64);
                let trial_dir = trial.map(|k| dir.join("trials").join(k.to_string()));
                let trace_file = trial_dir.as_ref().map(|d| d.join("trace.json.gz")).filter(|p| p.is_file());
                if let Some(file) = &trace_file {
                    let text = read_gz(file);
                    let trace = Trace::from_json_str(&text).map_err(|e| fail(format!("trace: {e}")))?;
                    h.monitors.present.store(text.contains("\"monitor_snapshots\""), Ordering::SeqCst);
                    // K28: `line3: SerialOn` without chunk data. The oracle's
                    // grab loop decodes the serial chunk only inside `if
                    // self.chunk_data`, so its items carry no serial fields
                    // although `serial_enabled` is true; the items are
                    // compared on the fields they have (as in `replay_grab`).
                    let mut trace = trace;
                    trace.serial_enabled = trace.serial_enabled && trace.chunk_data;
                    h.sched.recording_expected.store(trace.recording, Ordering::SeqCst);
                    let inner = ReplaySched::new(&trace).map_err(|e| fail(format!("trace: {e}")))?;
                    h.sched
                        .replays
                        .lock()
                        .push_back(Arc::new(GatedReplay { inner, end_put: AtomicBool::new(false) }));
                }
                h.bus.progress.store(0, Ordering::SeqCst);
                h.sinks.log.lock().clear();
                // `during: camera_status` runs on a thread of its own once
                // the given number of rows was reported.
                let polls: Arc<Mutex<Vec<std::thread::JoinHandle<()>>>> = Arc::default();
                let during: Vec<u64> = scenario_step
                    .get("during")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter(|a| a["op"] == "camera_status")
                    .filter_map(|a| a["after_rows"].as_u64())
                    .collect();
                if !during.is_empty() {
                    let engine = h.engine.clone();
                    let polls = Arc::clone(&polls);
                    *h.bus.hook.lock() = Some(Box::new(move |count| {
                        if during.contains(&(count as u64)) {
                            let engine = engine.clone();
                            polls.lock().push(std::thread::spawn(move || {
                                let _ = engine.camera_status();
                            }));
                        }
                    }));
                    // Entries of a concurrent status poll interleave with the
                    // trial's; the phase is checked by its results only.
                    compare_log = false;
                }
                let outcome: Result<TrialOutcome, EngineError>;
                if op == "start" {
                    let request = h.trial_request(scenario_step, trial.unwrap_or(0));
                    if let Some(path) = &request.recording_path {
                        if scenario_step.get("recording_dir").is_none() {
                            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                        }
                    }
                    outcome = h.engine.run_trial(&request, None);
                    let as_records = outcome.clone().and_then(|o| match o.failure {
                        Some(failure) => Err(failure),
                        None => Ok(o.records),
                    });
                    check_step(golden, &as_records, |records| json!({"records": records_json(records, &root)}))
                        .map_err(fail)?;
                } else {
                    let n_frames = scenario_step.get("n_frames").and_then(Value::as_i64).unwrap_or(100);
                    let threshold =
                        scenario_step.get("timespread_threshold_ms").and_then(Value::as_f64).unwrap_or(5.0);
                    let result = h.engine.validate_sync(n_frames, threshold);
                    check_step(golden, &result, |v| {
                        let dict = |items: Vec<(String, Value)>| Value::Object(items.into_iter().collect());
                        json!({
                            "passed": v.passed,
                            "n_frames": v.n_frames,
                            "max_timespread_ms": v.max_timespread_ms,
                            "timespread_alert_count": v.timespread_alert_count,
                            "ptp_offsets": dict(v.ptp_offsets.iter().map(|(s, o)| (s.clone(), json!(o))).collect()),
                            "camera_temperatures": dict(
                                v.camera_temperatures.iter().map(|(s, t)| (s.clone(), json!(t))).collect()),
                        })
                    })
                    .map_err(fail)?;
                    outcome = h.engine.last_trial_outcome().ok_or_else(|| EngineError::runtime("no trial ran"));
                }
                *h.bus.hook.lock() = None;
                for poll in std::mem::take(&mut *polls.lock()) {
                    let _ = poll.join();
                }
                let problems = std::mem::take(&mut *h.sched.problems.lock());
                if !problems.is_empty() {
                    return Err(fail(problems.join("; ")));
                }
                if let (Some(trial_dir), Ok(outcome)) = (&trial_dir, &outcome) {
                    totals.trials += 1;
                    check_trial(&h, trial_dir, outcome, &mut totals).map_err(fail)?;
                }
            }
            "close" => {
                let result = h.engine.close();
                check_step(golden, &result, |()| Value::Null).map_err(fail)?;
            }
            "reset_cameras" => {
                let result = h.engine.reset_cameras();
                check_step(golden, &result, |()| Value::Null).map_err(fail)?;
                if let Some(waits) = golden.get("waits_requested_s").and_then(Value::as_array) {
                    let slept = h.clock.sleeps.lock().clone();
                    for wait in waits.iter().filter_map(Value::as_f64).take(2) {
                        if !slept.iter().any(|s| (s - wait).abs() < 1e-9) {
                            return Err(fail(format!("no sleep of {wait} s; slept {slept:?}")));
                        }
                    }
                }
                // The reconfigure after the reset is configure's sub-log.
                compare_log = false;
                check_reset_log(&h, &label, &global).map_err(fail)?;
            }
            "restore_defaults" => {
                let serial = match &scenario_step["serial"] {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                let result = h.engine.restore_camera_defaults(&serial);
                check_step(golden, &result, |()| Value::Null).map_err(fail)?;
            }
            "force_ip" => {
                let mut request = ForceIpRequest::new(scenario_step["mac"].as_str().unwrap_or(""));
                request.ip = scenario_step.get("ip").and_then(Value::as_str).map(str::to_owned);
                request.mask = scenario_step.get("mask").and_then(Value::as_str).map(str::to_owned);
                if let Some(gateway) = scenario_step.get("gateway").and_then(Value::as_str) {
                    gateway.clone_into(&mut request.gateway);
                }
                request.settle_seconds =
                    scenario_step.get("settle_seconds").and_then(Value::as_f64).unwrap_or(0.05);
                if let Some(octet) = scenario_step.get("start_octet").and_then(Value::as_u64) {
                    request.start_octet = u8::try_from(octet).unwrap();
                }
                let result = h.engine.force_camera_ip(&request);
                check_step(golden, &result, |o| json!({"mac": o.mac, "ip": o.ip})).map_err(fail)?;
            }
            "set_salt" => {
                h.engine.set_salt(scenario_step["salt"].as_str().unwrap_or(""));
                compare_log = false;
            }
            "stop" => {
                h.engine.stop_acquisition();
                compare_log = false;
            }
            "kill_camera" | "remove_camera" | "restore_camera" => {
                h.rig.apply_intervention(scenario_step).map_err(|e| fail(e.to_string()))?;
                compare_log = false;
            }
            "enumerate" => {
                // The harness's own enumeration, not an engine call; made so
                // that the rig sees what the oracle's rig saw.
                let flag = |key: &str| scenario_step.get(key).and_then(Value::as_bool).unwrap_or(true);
                let spin = h.rig.system();
                let discover = Discover {
                    scope: DiscoverScope::System,
                    update_interfaces: flag("update_interfaces"),
                    update_cameras: flag("update_cameras"),
                };
                drop(spin.cameras(discover).map_err(|e| fail(e.to_string()))?);
                spin.release_instance().map_err(|e| fail(e.to_string()))?;
                compare_log = false;
            }
            other => return Err(fail(format!("unknown scenario op {other}"))),
        }
        if compare_log {
            let rust: Vec<OpEntry> =
                h.rig.oplog().snapshot().into_iter().filter(|e| *e.phase == *label).collect();
            let oracle: Vec<Value> = global.iter().filter(|e| e["phase"] == label.as_str()).cloned().collect();
            totals.nodeops += compare_phase(&label, &rust, &oracle, h.rig.serials()).map_err(fail)?;
        }
        if golden.get("raised").is_some() {
            let statuses = h.statuses();
            let plain: Vec<(usize, &str)> = statuses
                .iter()
                .enumerate()
                .skip(statuses_before)
                .filter(|(_, e)| e["kind"] == "status")
                .map(|(i, e)| (i, e["status"].as_str().unwrap()))
                .collect();
            if let [.., (_, before), (at, last)] = plain[..] {
                if is_busy_state(before) && matches!(last, "Idle" | "Uninitialized") {
                    rollbacks.push(at);
                }
            }
            // The fix's invariant: a failed step never leaves a busy status.
            let now = h.engine.status();
            if is_busy_state(&now) {
                return Err(fail(format!("the failure left the busy status {now:?}")));
            }
        }
        totals.steps += 1;
    }

    // The status and progress sequence, and the diagnostics.
    let want = read_json_exact(&dir.join("status.json"));
    let got = Value::Array(
        h.statuses().into_iter().enumerate().filter(|(i, _)| !rollbacks.contains(i)).map(|(_, e)| e).collect(),
    );
    if got != want {
        let (g, w) = (got.as_array().unwrap(), want.as_array().unwrap());
        let at = g.iter().zip(w).position(|(a, b)| a != b).unwrap_or(g.len().min(w.len()));
        return Err(format!(
            "status sequence differs at {at}: got {:?}, the oracle published {:?} ({} vs {} events)",
            g.get(at),
            w.get(at),
            g.len(),
            w.len()
        ));
    }
    let mut got: Vec<(String, String, String, String)> = h
        .diagnostics()
        .into_iter()
        .map(|d| (d.serial, d.code, d.level.as_str().to_owned(), d.message))
        .collect();
    let mut want: Vec<(String, String, String, String)> = read_json(&dir.join("diagnostics.json"))
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            let text = |key: &str| d[key].as_str().unwrap_or("").to_owned();
            let serial = d.pointer("/details/serial").and_then(Value::as_str).unwrap_or("").to_owned();
            (serial, text("code"), text("level"), text("message"))
        })
        .collect();
    got.sort();
    want.sort();
    if got != want {
        return Err(format!("diagnostics {got:?}, the oracle fired {want:?}"));
    }

    drop(h.engine);
    let balance = h.rig.handle_balance();
    if !balance.is_zero() {
        return Err(format!("handles outstanding after the last step: {balance:?}"));
    }
    Ok(totals)
}

/// The `DeviceReset` pass of `reset_cameras`: everything before the system
/// reference the reconfigure runs on.
fn check_reset_log(h: &Harness, label: &str, global: &[Value]) -> Result<(), String> {
    let rust: Vec<OpEntry> = h.rig.oplog().snapshot().into_iter().filter(|e| *e.phase == *label).collect();
    let cut = rust.iter().rev().find(|e| e.op == "GetInstance").map_or(u64::MAX, |e| e.seq);
    let rust: Vec<OpEntry> = rust.into_iter().filter(|e| e.seq < cut).collect();
    let oracle: Vec<&Value> = global.iter().filter(|e| e["phase"] == label).collect();
    let cut = oracle
        .iter()
        .rev()
        .find(|e| e["op"] == "GetInstance")
        .and_then(|e| e["seq"].as_u64())
        .unwrap_or(u64::MAX);
    let oracle: Vec<Value> =
        oracle.into_iter().filter(|e| e["seq"].as_u64().unwrap_or(0) < cut).cloned().collect();
    compare_phase(label, &rust, &oracle, h.rig.serials()).map(|_| ())
}

/// One trial's files and lanes against the oracle's.
fn check_trial(h: &Harness, trial_dir: &Path, outcome: &TrialOutcome, totals: &mut Totals) -> Result<(), String> {
    let info = read_json(&trial_dir.join("trial.json"));
    let serials: Vec<String> =
        info["cam_serials"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect();
    if outcome.cam_serials != serials {
        return Err(format!("cam_serials {:?}, the oracle's {serials:?}", outcome.cam_serials));
    }
    if let Some(alerts) = info.get("timespread_alerts") {
        let got = json!({
            "count": outcome.timespread_alerts.count,
            "first_frame": outcome.timespread_alerts.first_frame,
            "last_frame": outcome.timespread_alerts.last_frame,
            "max_spread_ms": outcome.timespread_alerts.max_spread_ms,
        });
        if got != *alerts {
            return Err(format!("timespread_alerts {got}, the oracle's {alerts}"));
        }
    }
    let recording = info["recording"].as_bool().unwrap_or(false);
    if !recording {
        return Ok(());
    }
    let rec_dir = Path::new(info["recording_path"].as_str().unwrap()).parent().unwrap().to_path_buf();
    let local_dir = h.root.path().join(rec_dir.strip_prefix(FIXTURE_ROOT).unwrap());

    // Sidecars: the same files with the same bytes.
    let mut golden: Vec<String> =
        info["sidecars"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect();
    golden.sort();
    let mut written: Vec<String> = std::fs::read_dir(&local_dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|f| f.ends_with(".json"))
                .collect()
        })
        .unwrap_or_default();
    written.sort();
    if written != golden {
        return Err(format!("sidecars {written:?}, the oracle wrote {golden:?}"));
    }
    for file in &golden {
        let got = std::fs::read(local_dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let want = std::fs::read(trial_dir.join("sidecars").join(file)).map_err(|e| format!("{file}: {e}"))?;
        if got != want {
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            let show = |bytes: &[u8]| {
                String::from_utf8_lossy(&bytes[at.saturating_sub(120)..(at + 120).min(bytes.len())]).into_owned()
            };
            return Err(format!(
                "sidecar {file} differs at byte {at}:\n   rust: ...{}\n oracle: ...{}",
                show(&got),
                show(&want)
            ));
        }
        totals.sidecars += 1;
    }
    for file in &written {
        std::fs::remove_file(local_dir.join(file)).ok();
    }

    // Lanes: the oracle's image-queue put sequence, frame by frame.
    let lanes = h.sinks.log.lock().clone();
    for serial in &serials {
        if h.sinks.fail.lock().contains(serial) {
            continue;
        }
        let file = trial_dir.join(format!("image_queue/{serial}.json"));
        let want: Vec<Value> =
            if file.is_file() { read_json(&file).as_array().unwrap().clone() } else { Vec::new() };
        let seen = lanes.get(serial).cloned().unwrap_or_default();
        if seen.len() != want.len() {
            return Err(format!("{serial}: {} lane items, the oracle put {} images", seen.len(), want.len()));
        }
        for (position, ((_, got), want)) in seen.iter().zip(&want).enumerate() {
            let same = match (got, want.as_u64()) {
                (Seen::Zero, None) => true,
                (Seen::Frame(Some(code)), Some(id)) => u64::from(*code) == id & pixel_code::FRAME_ID_MASK,
                // A frame too small to carry a pixel code.
                (Seen::Frame(None), Some(_)) => true,
                _ => false,
            };
            if !same {
                return Err(format!("{serial}: lane item {position} is {got:?}, the oracle put {want}"));
            }
        }
        totals.lane_items += seen.len();

        // Segment routing: each file holds the frames of its base name.
        let video = trial_dir.join(format!("video/{serial}.json"));
        if video.is_file() {
            for entry in read_json(&video).as_array().unwrap() {
                let file = entry["file"].as_str().unwrap();
                let Some(base) = file.strip_suffix(&format!(".{serial}.mp4")) else { continue };
                let want = entry["frames"].as_u64().unwrap_or(0) as usize;
                let got = seen.iter().filter(|(b, _)| Path::new(b).file_name().is_some_and(|f| f == base)).count();
                if got != want {
                    return Err(format!("{serial}: {got} frames routed to {base}, the oracle's file has {want}"));
                }
            }
        }
    }
    Ok(())
}

fn scenario_names(kind: &[&str]) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(fixtures().join("engine"))
        .expect("fixtures/engine")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().join("scenario.json").exists())
        .filter(|entry| {
            let outcome = read_json(&entry.path().join("outcome.json"));
            kind.contains(&outcome["kind"].as_str().unwrap_or(""))
        })
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Run `f` on a thread of its own; a scenario that does not end is reported
/// instead of hanging the test run.
fn bounded<T: Send + 'static>(what: &str, f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    let name = what.to_owned();
    std::thread::Builder::new()
        .name(format!("scenario-{what}"))
        .spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .unwrap_or_else(|_| Err(format!("{name}: the scenario driver panicked")));
            let _ = tx.send(result);
        })
        .expect("spawn");
    rx.recv_timeout(STUCK_AFTER).unwrap_or_else(|_| Err(format!("stuck for {} s", STUCK_AFTER.as_secs())))
}

fn run_all(names: Vec<String>) -> (BTreeMap<String, Totals>, BTreeMap<String, String>) {
    let queue = Arc::new(Mutex::new(names.into_iter().collect::<VecDeque<_>>()));
    let passed = Arc::new(Mutex::new(BTreeMap::new()));
    let failed = Arc::new(Mutex::new(BTreeMap::new()));
    let workers: Vec<_> = (0..6)
        .map(|_| {
            let (queue, passed, failed) = (Arc::clone(&queue), Arc::clone(&passed), Arc::clone(&failed));
            std::thread::spawn(move || loop {
                let Some(name) = queue.lock().pop_front() else { break };
                let scenario = name.clone();
                match bounded(&name, move || replay_scenario(&scenario)) {
                    Ok(totals) => {
                        passed.lock().insert(name, totals);
                    }
                    Err(error) => {
                        failed.lock().insert(name, error);
                    }
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().expect("worker");
    }
    let passed = std::mem::take(&mut *passed.lock());
    let failed = std::mem::take(&mut *failed.lock());
    (passed, failed)
}

/// Scenarios of the oracle that this replay does not cover, each with the
/// reason. Everything else under `fixtures/engine` with a `return` or `raise`
/// outcome must pass.
const NOT_REPLAYED: &[(&str, &str)] = &[];

#[test]
fn whole_engine_replay_matches_the_oracle() {
    let only = std::env::var("MCT_ENGINE_SCENARIO").ok().filter(|v| !v.is_empty());
    let names: Vec<String> = scenario_names(&["return", "raise"])
        .into_iter()
        .filter(|n| only.as_ref().is_none_or(|o| o.split(',').any(|x| x == n)))
        .filter(|n| !NOT_REPLAYED.iter().any(|(skip, _)| skip == n))
        .collect();
    let count = names.len();
    let (passed, failed) = run_all(names);
    let mut sum = Totals::default();
    for totals in passed.values() {
        sum.steps += totals.steps;
        sum.trials += totals.trials;
        sum.sidecars += totals.sidecars;
        sum.lane_items += totals.lane_items;
        sum.nodeops += totals.nodeops;
    }
    println!(
        "replayed {} of {count} scenarios: {} steps, {} trials, {} sidecars byte-equal, {} lane items, \
         {} oracle node-op entries matched; not replayed: {:?}",
        passed.len(),
        sum.steps,
        sum.trials,
        sum.sidecars,
        sum.lane_items,
        sum.nodeops,
        NOT_REPLAYED
    );
    for (name, error) in &failed {
        println!("FAILED {name}: {error}");
    }
    assert!(failed.is_empty(), "{} of {count} scenarios differ from the oracle", failed.len());
    if only.is_none() {
        assert!(count >= 100, "only {count} scenarios found");
        // The stall scenarios of the acceptance row ran, at full size.
        for name in ["stall-5s", "stall-5s-gap", "stall-5s-over-capacity", "aligner-stall", "aligner-stall-over-capacity"] {
            let totals = passed.get(name).unwrap_or_else(|| panic!("{name} was not replayed"));
            assert!(totals.lane_items >= 12 * 700, "{name}: {totals:?}");
        }
        for name in ["minus1012-max-frame", "minus1002-max-frame"] {
            assert!(passed.contains_key(name), "{name} (T15) was not replayed");
        }
    }
}

/// The replay is sensitive to every artifact it compares: a fixture changed
/// in one place no longer replays.
#[test]
fn a_changed_golden_is_detected() {
    let source = fixtures().join("engine/clean-2cam");
    let tamper = |what: &str, expect: &str, change: &dyn Fn(&Path)| {
        let tmp = tempfile::tempdir().unwrap();
        let copy = tmp.path().join("clean-2cam");
        let status = Command::new("cp").arg("-r").arg(&source).arg(&copy).status().unwrap();
        assert!(status.success());
        change(&copy);
        let error = replay_scenario_at(&copy, "clean-2cam").expect_err(what);
        assert!(error.contains(expect), "{what}: unexpected error: {error}");
    };
    let edit = |path: PathBuf, from: &str, to: &str| {
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains(from), "{}: no {from}", path.display());
        std::fs::write(&path, text.replacen(from, to, 1)).unwrap();
    };
    replay_scenario_at(&source, "clean-2cam").expect("the unchanged fixture replays");
    tamper("a sidecar byte", "sidecar", &|dir| {
        edit(dir.join("trials/0/sidecars/trial0_20260101_120000.json"), "\"diagnostics_version\": ", "\"diagnostics_version\":  ");
    });
    tamper("a lane item", "lane item", &|dir| {
        edit(dir.join("trials/0/image_queue/24000002.json"), "5,", "55,");
    });
    tamper("the records", "returned", &|dir| {
        edit(dir.join("steps.json"), "\"frame_skip_count\": 0", "\"frame_skip_count\": 1");
    });
    tamper("the status sequence", "status sequence", &|dir| {
        edit(dir.join("status.json"), "\"Idle\"", "\"Idling\"");
    });
    tamper("a teardown node read", "start#2", &|dir| {
        // Drop the last camera entry of the trial's phase (teardown).
        let path = dir.join("nodeops/global.jsonl");
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let last = lines
            .iter()
            .rposition(|l| l.contains("\"phase\":\"start#2\"") && l.contains("\"scope\":\"cam:"))
            .or_else(|| lines.iter().rposition(|l| l.contains("start#2") && l.contains("cam:")))
            .expect("a camera entry in the start phase");
        let kept: Vec<&str> = lines.iter().enumerate().filter(|(i, _)| *i != last).map(|(_, l)| *l).collect();
        std::fs::write(&path, kept.join("\n") + "\n").unwrap();
    });
    tamper("a start node write", "start#2", &|dir| {
        let path = dir.join("nodeops/global.jsonl");
        let text = std::fs::read_to_string(&path).unwrap();
        let mut done = false;
        let lines: Vec<String> = text
            .lines()
            .map(|l| {
                if !done && l.contains("start#2") && l.contains("\"GevActionGroupKey\"") {
                    done = true;
                    l.replace("\"GevActionGroupKey\"", "\"GevActionGroupMask\"")
                } else {
                    l.to_owned()
                }
            })
            .collect();
        assert!(done, "no GevActionGroupKey entry in the start phase");
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    });
}

// ---------------------------------------------------------------------------
// Part 2: live runs
// ---------------------------------------------------------------------------

struct LivePlan {
    options: HarnessOptions,
    /// When the stop is requested, from the trial start.
    stop_after: Option<Duration>,
    /// Stop when this many rows were reported.
    stop_after_rows: Option<usize>,
    /// Create the recording directory.
    make_dir: bool,
    /// `sync_timeout_s` of the trial, if not the default.
    sync_timeout_s: Option<f64>,
    /// Called with the harness before the trial.
    prepare: Option<Box<dyn FnOnce(&Harness)>>,
}

struct Live {
    h: Harness,
    outcome: Result<TrialOutcome, EngineError>,
    /// From the stop request to the return of the trial.
    after_stop: Option<Duration>,
    /// The sidecars written, by file name.
    sidecars: Vec<(String, Value)>,
    lanes: BTreeMap<String, Vec<(String, Seen)>>,
    recording_base: String,
}

impl Live {
    fn outcome(&self) -> &TrialOutcome {
        self.outcome.as_ref().unwrap_or_else(|e| panic!("the trial raised {e:?}"))
    }

    fn frames(&self, serial: &str) -> usize {
        self.lanes.get(serial).map_or(0, Vec::len)
    }

    fn rows(&self) -> usize {
        self.sidecars.iter().map(|(_, s)| s["real_times"].as_array().map_or(0, Vec::len)).sum()
    }

    fn total_acquired(&self, serial: &str) -> u64 {
        let (_, last) = self.sidecars.last().expect("a sidecar");
        last["camera_error_summary"][serial]["total_acquired"]
            .as_u64()
            .unwrap_or_else(|| panic!("no total_acquired of {serial} in {}", last["camera_error_summary"]))
    }

    /// The common end of every `rust_expect.json`: `Idle`, the engine
    /// closes, and no handle is left.
    fn finish(self) {
        assert_eq!(self.h.engine.status(), "Idle");
        self.h.rig.oplog().set_phase("close");
        self.h.engine.close().expect("close");
        drop(self.h.engine);
        let balance = self.h.rig.handle_balance();
        assert!(balance.is_zero(), "handles outstanding: {balance:?}");
    }
}

/// The index of a camera in the trial's `cam_serials`.
fn cam(outcome: &TrialOutcome, serial: &str) -> usize {
    outcome.cam_serials.iter().position(|s| s == serial).unwrap_or_else(|| panic!("no camera {serial}"))
}

fn rust_expect(name: &str) -> Value {
    let expect = read_json(&fixtures().join("engine").join(name).join("rust_expect.json"));
    assert_eq!(expect["rust"]["hang"], false, "{name}");
    expect
}

fn live_trial(name: &str, adjust: impl FnOnce(&mut LivePlan)) -> Live {
    let dir = fixtures().join("engine").join(name);
    let document = read_json(&dir.join("scenario.json"));
    let scenario = Scenario::from_json(document.clone()).expect("scenario");
    let (index, step) = scenario
        .steps
        .iter()
        .enumerate()
        .find(|(_, step)| step["op"] == "start")
        .map(|(index, step)| (index, step.clone()))
        .expect("a start step");
    let mut plan = LivePlan {
        options: HarnessOptions::live(),
        stop_after: step.get("stop_after_s").and_then(Value::as_f64).map(Duration::from_secs_f64),
        stop_after_rows: step.get("stop_after_rows").and_then(Value::as_u64).map(|rows| rows as usize),
        make_dir: step.get("recording_dir").is_none(),
        sync_timeout_s: None,
        prepare: None,
    };
    adjust(&mut plan);
    let h = Harness::new(&scenario, plan.options);
    h.rig.oplog().set_phase("configure#0");
    h.engine.configure(&h.configure_request(name, &document, &scenario.steps[0])).expect("configure");
    let mut request = h.trial_request(&step, 0);
    if let Some(timeout) = plan.sync_timeout_s {
        request.sync_timeout_s = timeout;
    }
    let base = request.recording_path.clone().expect("a recording trial");
    if plan.make_dir {
        std::fs::create_dir_all(base.parent().unwrap()).unwrap();
    }
    if let Some(prepare) = plan.prepare.take() {
        prepare(&h);
    }
    h.rig.oplog().set_phase(&format!("start#{index}"));

    let stopped_at: Arc<Mutex<Option<Instant>>> = Arc::default();
    if let Some(rows) = plan.stop_after_rows {
        let (engine, stopped_at) = (h.engine.clone(), Arc::clone(&stopped_at));
        *h.bus.hook.lock() = Some(Box::new(move |count| {
            if count == rows {
                *stopped_at.lock() = Some(Instant::now());
                engine.stop_acquisition();
            }
        }));
    }
    let stopper = plan.stop_after.map(|after| {
        let (engine, stopped_at) = (h.engine.clone(), Arc::clone(&stopped_at));
        std::thread::spawn(move || {
            std::thread::sleep(after);
            *stopped_at.lock() = Some(Instant::now());
            engine.stop_acquisition();
        })
    });
    let outcome = h.engine.run_trial(&request, None);
    let returned = Instant::now();
    if let Some(stopper) = stopper {
        stopper.join().unwrap();
    }
    *h.bus.hook.lock() = None;
    let after_stop = stopped_at.lock().map(|at| returned.saturating_duration_since(at));

    let mut sidecars: Vec<(String, Value)> = std::fs::read_dir(base.parent().unwrap())
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
                // (The ENOSPC case links the sidecar path to /dev/full.)
                .filter(|e| e.file_type().is_ok_and(|kind| kind.is_file()))
                .map(|e| (e.file_name().to_string_lossy().into_owned(), read_json(&e.path())))
                .collect()
        })
        .unwrap_or_default();
    sidecars.sort_by(|a, b| a.0.cmp(&b.0));
    let lanes = h.sinks.log.lock().clone();
    Live { recording_base: base.to_string_lossy().into_owned(), h, outcome, after_stop, sidecars, lanes }
}

/// DV1: zero synced rows give no sidecar, `records = []` and `Idle`.
#[test]
fn dv1_zero_rows_return_without_sidecar() {
    for name in ["zero-rows", "zero-frame-camera-zero-rows", "k28-serial-on-without-chunk-recording"] {
        let expect = rust_expect(name);
        assert_eq!(expect["deviation"], "DV1");
        assert_eq!(expect["rust"]["sidecars"], "none");
        let live = live_trial(name, |_| {});
        let outcome = live.outcome();
        assert!(outcome.failure.is_none(), "{name}: {:?}", outcome.failure);
        assert!(outcome.records.is_empty(), "{name}: {:?}", outcome.records);
        assert!(live.sidecars.is_empty(), "{name}: sidecars {:?}", live.sidecars.iter().map(|s| &s.0).collect::<Vec<_>>());
        match name {
            // No camera delivered a frame.
            "zero-rows" => assert!(live.lanes.values().all(Vec::is_empty), "{name}"),
            // The healthy camera's video holds what it acquired.
            "zero-frame-camera-zero-rows" => {
                assert_eq!(live.frames("24000001"), 8, "{name}");
                assert_eq!(live.frames("24000002"), 0, "{name}");
            }
            // K28: the aligner dies on its first row; the videos are whole.
            _ => {
                assert_eq!(live.frames("24000001"), 8, "{name}");
                assert_eq!(live.frames("24000002"), 8, "{name}");
                assert!(matches!(outcome.aligner_end, Some(AlignerEnd::Died(_))), "{name}: {:?}", outcome.aligner_end);
            }
        }
        live.finish();
    }
}

/// DV2: a stop that arrives after the aligner died in continuous mode sets
/// the stop frame itself, from the aligner's final `frame_counter`.
#[test]
fn dv2_stop_after_the_aligner_exited_sets_the_stop_frame() {
    let name = "continuous-disconnect-stop";
    let expect = rust_expect(name);
    assert_eq!(expect["deviation"], "DV2");
    let live = live_trial(name, |plan| plan.stop_after = Some(Duration::from_millis(600)));
    let outcome = live.outcome();
    assert!(outcome.failure.is_none());
    // "stop_frame = 18": the aligner's final frame_counter (8) + 10.
    let console = live.h.console.capture.lines();
    assert!(console.iter().any(|l| l == "stop_frame 18"), "no `stop_frame 18` line");
    assert_eq!(console.iter().filter(|l| l.starts_with("stop_frame ")).count(), 1);
    // "sidecars written (8 rows)", "records normal".
    assert_eq!(live.rows(), 8);
    assert_eq!(outcome.records.len(), 1);
    assert_eq!(live.sidecars.len(), 1);
    // The healthy grab thread stopped at its own stop frame (K5), with its
    // video whole; the aligner's death never stopped it early.
    assert_eq!(outcome.grab_exits[cam(outcome, "24000001")], Some(GrabExit::Stop), "{:?}", outcome.grab_exits);
    assert_eq!(live.frames("24000001") as u64, live.total_acquired("24000001"));
    assert!(live.frames("24000001") >= 18, "{} frames", live.frames("24000001"));
    assert!(outcome.aborted_cameras.is_empty());
    assert!(live.after_stop.unwrap() < Duration::from_secs(2), "{:?}", live.after_stop);
    live.finish();
}

/// DV25 (T4b): a stop with one silent camera ends through the stop-liveness
/// window; only the silent camera is aborted and the healthy video is whole.
#[test]
fn dv25_stop_with_a_silent_camera_returns() {
    for name in [
        "stop-silent-camera",
        "stop-silent-camera-continuous",
        "stop-silent-camera-level0",
        "stop-silent-camera-grab-crash",
        "stop-silent-after-others-finished",
        "continuous-silent-camera-60s",
    ] {
        let expect = rust_expect(name);
        assert_eq!(expect["deviation"], "DV25");
        let silent: Vec<String> =
            expect["rust"]["aborted_cameras"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect();
        let liveness = Duration::from_millis(600);
        let live = live_trial(name, |plan| {
            // The scenario's stop time only has to be past the frames the
            // cameras deliver; the 60 s of the last scenario are for the
            // oracle's queue growth (DV26), which a live Rust run does not
            // need to wait for.
            plan.stop_after = Some(Duration::from_millis(if name.ends_with("60s") { 1500 } else { 700 }));
            plan.options.stop_liveness = liveness;
            // The stop-liveness window is shortened for the test, and the
            // sync-timeout window with it (both are 5 s in production).
            plan.sync_timeout_s = Some(0.2);
            if name == "stop-silent-camera-grab-crash" {
                // "Rust has no Release() that can raise; the Rust half
                // injects a grab-thread panic (T4)."
                let mut faults = TestFaults::default();
                faults.panic_at_release.insert("24000002".to_owned(), 5);
                plan.options.faults = Some(faults);
            }
        });
        let outcome = live.outcome();
        assert!(outcome.failure.is_none(), "{name}: {:?}", outcome.failure);
        assert_eq!(outcome.aborted_cameras, silent, "{name}");
        assert_eq!(outcome.aligner_end, Some(AlignerEnd::StopLiveness), "{name}");
        // T4b: the aligner exits within stop_liveness + 1.1 s of the stop
        // and every thread joins within 1 s after that.
        let after_stop = live.after_stop.expect("a stop");
        assert!(after_stop <= liveness + Duration::from_millis(2100), "{name}: returned {after_stop:?} after the stop");
        assert!(!live.h.engine.needs_restart(), "{name}: {:?}", live.h.engine.needs_restart_reason());
        // "records normal", sidecars written.
        assert_eq!(outcome.records.len(), 1, "{name}");
        assert_eq!(live.sidecars.len(), 1, "{name}");
        assert!(live.rows() >= 4, "{name}: {} rows", live.rows());
        // Healthy lanes decode their total_acquired: no backlog is discarded.
        for serial in &outcome.cam_serials {
            if !silent.contains(serial) {
                assert_eq!(live.frames(serial) as u64, live.total_acquired(serial), "{name}: lane of {serial}");
            }
        }
        // Timeout events name the silent camera, and exist only at level >= 1.
        let events = &live.sidecars[0].1["sync_timeout_events"];
        if name == "stop-silent-camera-level0" {
            assert!(events.is_null(), "{name}: {events}");
        } else {
            let events = events.as_array().unwrap_or_else(|| panic!("{name}: no sync_timeout_events"));
            assert!(!events.is_empty(), "{name}");
            assert!(events.iter().all(|e| e.to_string().contains(&silent[0])), "{name}: {events:?}");
        }
        if name == "stop-silent-after-others-finished" {
            assert_eq!(live.frames("24000001"), 12);
            assert_eq!(live.frames("24000002"), 7);
        }
        live.finish();
    }
}

/// DV14b (D12 provisional, as `rust_expect.json` encodes it): teardown on a
/// camera that died mid-trial is guarded per camera.
#[test]
fn dv14b_teardown_with_a_dead_camera_returns() {
    let name = "teardown-dead-camera";
    let expect = rust_expect(name);
    assert_eq!(expect["deviation"], "DV14b");
    assert!(expect["rust"]["trial_failed"].is_null());
    let live = live_trial(name, |_| {});
    let outcome = live.outcome();
    assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
    assert_eq!(outcome.records.len(), 1);
    assert_eq!(live.rows(), 5);
    assert_eq!(live.frames("24000001"), 20);
    assert_eq!(live.frames("24000002"), 5);
    // "the dead camera's stop() is skipped".
    assert_eq!(outcome.stop_failures.len(), 1, "{:?}", outcome.stop_failures);
    assert_eq!(outcome.stop_failures[0].0, "24000002");
    let ends: Vec<OpEntry> = live.h.rig.oplog().snapshot().into_iter().filter(|e| e.op == "EndAcquisition").collect();
    assert_eq!(ends.len(), 1, "{ends:?}");
    assert_eq!(&*ends[0].scope, "cam:24000001");
    // The later steps of the scenario still work.
    live.h.engine.camera_status().expect("camera_status");
    live.finish();
}

/// DV19 (D16 provisional): a sidecar I/O error ends the JSON writer; the
/// trial tears down, reaches `Idle` and reports the error as its failure.
#[test]
fn dv19_sidecar_io_failure_fails_the_trial_without_hanging() {
    for name in ["sidecar-io-failure-enoent", "video-io-failure-enoent-dir", "sidecar-io-failure-enospc"] {
        let expect = rust_expect(name);
        assert_eq!(expect["deviation"], "DV19");
        let enospc = name.ends_with("enospc");
        let live = live_trial(name, |plan| {
            if enospc {
                // The sidecar path is a link to /dev/full: the file opens and
                // every write fails with ENOSPC.
                plan.prepare = Some(Box::new(|h: &Harness| {
                    let path = h.root.path().join("rec/trial0_20260101_120000.json");
                    std::os::unix::fs::symlink("/dev/full", path).unwrap();
                }));
            } else {
                // The recording directory does not exist: the open fails
                // with ENOENT (the oracle harness injected the same errno
                // into `open` of the `.json` path).
                plan.make_dir = false;
            }
        });
        let outcome = live.outcome();
        let failure = outcome.failure.as_ref().unwrap_or_else(|| panic!("{name}: no trial failure"));
        let want = &expect["rust"]["trial_failed"];
        assert_eq!(want["exception_type"], failure.exception_type.as_ref(), "{name}: {failure:?}");
        let message = want["message"].as_str().unwrap().replace("<recording base>", &live.recording_base);
        let got = format!("Recording failed: {}", failure.message);
        if enospc {
            // The oracle harness raised ENOSPC from `open`, whose OSError
            // names the file. Without a fault seam in the sidecar writer the
            // error is produced here by a real write to a full device, and a
            // write error names no file (in Python as in Rust): the errno
            // text is compared, the file-name suffix is not.
            assert_eq!(got, "Recording failed: [Errno 28] No space left on device", "{name}");
            assert!(message.starts_with(&got), "{name}: {message}");
        } else {
            assert_eq!(got, message, "{name}");
        }
        assert!(outcome.records.is_empty(), "{name}");
        // The trait call reports the failure; the videos are whole.
        for serial in &outcome.cam_serials {
            if name != "video-io-failure-enoent-dir" {
                assert_eq!(live.frames(serial), 8, "{name}: lane of {serial}");
            }
        }
        assert_eq!(outcome.grab_exits, vec![Some(GrabExit::MaxFrames); 2], "{name}");
        if enospc {
            std::fs::remove_file(format!("{}.json", live.recording_base)).unwrap();
        }
        live.finish();
    }
}

/// DV23 (T13): `records` is unbounded. Continuous, `video_segment_len = 2`,
/// 1100 segments, then a stop: a sidecar and a record for every segment.
#[test]
fn dv23_k41_eleven_hundred_segments_complete() {
    let expect = rust_expect("k41-records");
    assert_eq!(expect["deviation"], "DV23");
    let live = live_trial("k41-records", |plan| {
        plan.options.rig = RigOptions::unpaced();
        plan.stop_after_rows = Some(2200);
    });
    let outcome = live.outcome();
    assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
    assert!(outcome.records.len() >= 1100, "{} records", outcome.records.len());
    assert_eq!(outcome.records.len(), live.sidecars.len());
    let names: BTreeSet<&str> = outcome.records.iter().map(|r| r.filename.as_str()).collect();
    assert_eq!(names.len(), outcome.records.len(), "record names repeat");
    // Every complete segment has two rows and two frames under its name.
    let per_file: BTreeMap<String, usize> = live.lanes["24000001"].iter().fold(BTreeMap::new(), |mut map, (base, _)| {
        *map.entry(base.clone()).or_default() += 1;
        map
    });
    let full = live.sidecars.iter().filter(|(_, s)| s["real_times"].as_array().unwrap().len() == 2).count();
    assert!(full >= 1100, "{full} two-row sidecars");
    assert!(per_file.values().filter(|frames| **frames == 2).count() >= 1100);
    assert_eq!(live.frames("24000001") as u64, live.total_acquired("24000001"));
    live.finish();
}

/// DV23: more segments than `video_segment_len` complete; one record and one
/// sidecar per segment, each video segment holding the frames of its name.
#[test]
fn dv23_short_segment_rollover_runs_to_the_stop() {
    for (name, segment_len) in [("rollover-short-segments-2", 2), ("rollover-short-segments-3", 3)] {
        let expect = rust_expect(name);
        assert_eq!(expect["deviation"], "DV23");
        let live = live_trial(name, |plan| plan.options.rig = RigOptions::unpaced());
        let outcome = live.outcome();
        assert!(outcome.failure.is_none(), "{name}: {:?}", outcome.failure);
        assert!(outcome.records.len() > segment_len, "{name}: {} records", outcome.records.len());
        assert_eq!(outcome.records.len(), live.sidecars.len(), "{name}");
        for serial in &outcome.cam_serials {
            assert_eq!(live.frames(serial) as u64, live.total_acquired(serial), "{name}: lane of {serial}");
            let mut per_file: BTreeMap<&str, usize> = BTreeMap::new();
            for (base, _) in &live.lanes[serial] {
                *per_file.entry(base.as_str()).or_default() += 1;
            }
            // Each sidecar's rows are the frames of the segment of its name.
            for (file, sidecar) in &live.sidecars {
                let base = format!("{}/{}", live.h.root.path().join("rec").display(), file.trim_end_matches(".json"));
                let rows = sidecar["real_times"].as_array().unwrap().len();
                assert!(rows <= segment_len, "{name}: {file} has {rows} rows");
                let frames = per_file.get(base.as_str()).copied().unwrap_or(0);
                assert!(frames >= rows, "{name}: {file}: {rows} rows, {frames} frames of {serial}");
            }
        }
        live.finish();
    }
}

// ---------------------------------------------------------------------------
// Part 3: exit paths, shutdown and epochs
// ---------------------------------------------------------------------------

fn clean_request(h: &Harness, trial: u64, max_frames: i64) -> TrialRequest {
    let request = h.trial_request(&json!({"op": "start", "max_frames": max_frames}), trial);
    std::fs::create_dir_all(request.recording_path.as_ref().unwrap().parent().unwrap()).unwrap();
    request
}

fn configured(name: &str, options: HarnessOptions) -> Harness {
    let dir = fixtures().join("engine").join(name);
    let document = read_json(&dir.join("scenario.json"));
    let scenario = Scenario::from_json(document.clone()).expect("scenario");
    let h = Harness::new(&scenario, options);
    h.rig.oplog().set_phase("configure#0");
    h.engine.configure(&h.configure_request(name, &document, &scenario.steps[0])).expect("configure");
    h.rig.oplog().set_phase("trials");
    h
}

/// A clean trial on `h`: one record, twelve frames per lane.
fn assert_clean_trial(h: &Harness, trial: u64) {
    h.sinks.log.lock().clear();
    let outcome = h.engine.run_trial(&clean_request(h, trial, 12), None).expect("a clean trial");
    assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
    assert_eq!(outcome.records.len(), 1);
    assert_eq!(outcome.aligner_end, Some(AlignerEnd::MaxFrames));
    assert!(outcome.aborted_cameras.is_empty());
    assert_eq!(outcome.grab_exits, vec![Some(GrabExit::MaxFrames); outcome.cam_serials.len()]);
    let lanes = h.sinks.log.lock().clone();
    for serial in &outcome.cam_serials {
        assert_eq!(lanes.get(serial).map_or(0, Vec::len), 12, "lane of {serial}");
    }
    assert_eq!(h.engine.status(), "Idle");
}

fn close_and_check(h: Harness) {
    h.engine.close().expect("close");
    drop(h.engine);
    let balance = h.rig.handle_balance();
    assert!(balance.is_zero(), "handles outstanding: {balance:?}");
}

/// T4: a panic in any thread of a trial (grab, encoder lane, aligner, JSON
/// writer) ends in a torn-down trial at `Idle`, every lane at end of stream,
/// and an engine that runs the next trial normally.
#[test]
fn t4_a_panic_in_any_trial_thread_does_not_hang() {
    // Grab thread.
    {
        let mut options = HarnessOptions::live();
        let mut faults = TestFaults::default();
        faults.panic_at_release.insert("24000002".to_owned(), 5);
        options.faults = Some(faults);
        let h = configured("clean-2cam", options);
        let begun = h.sinks.ended.load(Ordering::SeqCst);
        // Max-frame mode: the aligner waits for the dead camera until a stop.
        let stopper = {
            let engine = h.engine.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(400));
                engine.stop_acquisition();
            })
        };
        let outcome = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect("the trial returns");
        stopper.join().unwrap();
        let (dead, healthy) = (cam(&outcome, "24000002"), cam(&outcome, "24000001"));
        assert!(matches!(outcome.grab_exits[dead], Some(GrabExit::Panicked(_))), "{:?}", outcome.grab_exits);
        assert_eq!(outcome.grab_exits[healthy], Some(GrabExit::MaxFrames));
        assert_eq!(outcome.aborted_cameras, vec!["24000002".to_owned()]);
        assert_eq!(outcome.records.len(), 1);
        assert_eq!(h.sinks.ended.load(Ordering::SeqCst) - begun, 2, "both lanes reached end of stream");
        assert_eq!(h.sinks.log.lock()["24000001"].len(), 12);
        assert_eq!(h.engine.status(), "Idle");
        assert!(!h.engine.needs_restart());
        assert_clean_trial(&h, 1);
        close_and_check(h);
    }
    // Encoder lane.
    {
        let h = configured("clean-2cam", HarnessOptions::live());
        h.sinks.panic_at.lock().insert("24000002".to_owned(), 4);
        let outcome = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect("the trial returns");
        assert!(outcome.failure.is_none());
        assert_eq!(outcome.records.len(), 1, "the rows do not depend on the lane");
        assert_eq!(outcome.grab_exits, vec![Some(GrabExit::MaxFrames); 2]);
        assert!(outcome.lanes[cam(&outcome, "24000002")].is_none(), "the panicked lane has no summary");
        assert_eq!(outcome.lanes[cam(&outcome, "24000001")].as_ref().map(|l| l.frames_written), Some(12));
        assert_eq!(h.engine.status(), "Idle");
        h.sinks.panic_at.lock().clear();
        assert_clean_trial(&h, 1);
        close_and_check(h);
    }
    // Aligner.
    {
        let h = configured("clean-2cam", HarnessOptions::live());
        *h.bus.hook.lock() = Some(Box::new(|count| assert!(count != 3, "injected aligner panic")));
        let outcome = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect("the trial returns");
        *h.bus.hook.lock() = None;
        assert_eq!(outcome.aligner_end, Some(AlignerEnd::Panic));
        // A panic in the aligner aborts every camera (QA §4.11): the grab
        // threads end at once and each lane is finalized with what it got.
        assert_eq!(outcome.grab_exits, vec![Some(GrabExit::Aborted); 2]);
        assert_eq!(outcome.aborted_cameras.len(), 0, "the report of a panicked aligner is lost");
        let lanes = h.sinks.log.lock().clone();
        for (index, serial) in outcome.cam_serials.iter().enumerate() {
            let lane = outcome.lanes[index].as_ref().unwrap_or_else(|| panic!("lane of {serial} has no summary"));
            assert!(!lane.truncated);
            assert_eq!(lane.frames_written as usize, lanes[serial].len());
            assert!((2..=12).contains(&lanes[serial].len()), "{} frames", lanes[serial].len());
        }
        assert_eq!(h.engine.status(), "Idle");
        assert_clean_trial(&h, 1);
        close_and_check(h);
    }
    // JSON writer.
    {
        let h = configured("clean-2cam", HarnessOptions::live());
        *h.console.panic_on_thread.lock() = Some("json-writer".to_owned());
        let outcome = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect("the trial returns");
        *h.console.panic_on_thread.lock() = None;
        let failure = outcome.failure.expect("the writer's panic is the trial's failure");
        assert!(failure.message.contains("JSON writer"), "{failure:?}");
        assert!(outcome.records.is_empty());
        assert_eq!(outcome.lanes.iter().map(|l| l.as_ref().map(|l| l.frames_written)).collect::<Vec<_>>(), vec![Some(12); 2]);
        assert_eq!(h.engine.status(), "Idle");
        assert_clean_trial(&h, 1);
        close_and_check(h);
    }
}

/// T5: teardown under an encoder backlog. Every lane is finalized exactly
/// once with every frame it was given, within the lane bound; truncation
/// happens only when the bound fires, and is then tagged.
#[test]
fn t5_teardown_under_lane_backlog() {
    // A slow encoder: the lanes hold a backlog when the grab threads end.
    for delay_ms in [1, 4, 9] {
        let mut options = HarnessOptions::live();
        options.rig = RigOptions::unpaced();
        let h = configured("clean-4cam", options);
        *h.sinks.delay.lock() = Some(Duration::from_millis(delay_ms));
        let ended = h.sinks.ended.load(Ordering::SeqCst);
        let begun = Instant::now();
        let outcome = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect("trial");
        let took = begun.elapsed();
        assert_eq!(h.sinks.ended.load(Ordering::SeqCst) - ended, 4, "each lane finalized once");
        for (index, lane) in outcome.lanes.iter().enumerate() {
            let lane = lane.as_ref().unwrap_or_else(|| panic!("lane {index} has no summary"));
            assert_eq!(lane.frames_written, 12, "lane {index}");
            assert!(!lane.truncated, "lane {index} was truncated without the bound firing");
        }
        assert_eq!(outcome.sink_dropped, vec![0; 4]);
        assert!(took < Duration::from_secs(5), "{took:?}");
        assert!(!h.engine.needs_restart());
        close_and_check(h);
    }
    // An encoder stuck past the lane bound (5 s without backlog): that lane
    // is asked to truncate and its summary says so; the other lane is not.
    {
        let h = configured("clean-2cam", HarnessOptions::live());
        h.sinks.stall.lock().insert("24000002".to_owned(), (11, Duration::from_millis(5600)));
        let begun = Instant::now();
        let outcome = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect("trial");
        let took = begun.elapsed();
        assert!(took >= Duration::from_secs(5) && took < Duration::from_millis(7500), "{took:?}");
        assert_eq!(outcome.records.len(), 1, "the sidecar does not wait for the lane");
        let stuck = outcome.lanes[cam(&outcome, "24000002")].as_ref().expect("the stuck lane finalized");
        assert!(stuck.truncated, "the lane bound fired: the lane is tagged truncated");
        let healthy = outcome.lanes[cam(&outcome, "24000001")].as_ref().expect("the healthy lane");
        assert!(!healthy.truncated);
        assert_eq!(healthy.frames_written, 12);
        assert!(!h.engine.needs_restart(), "{:?}", h.engine.needs_restart_reason());
        assert_eq!(h.engine.status(), "Idle");
        close_and_check(h);
    }
}

/// T16: `trial_epoch` increments at every trial start, and a camera abort of
/// trial N (DV25) is not seen by trial N + 1.
#[test]
fn t16_an_abort_of_one_trial_does_not_reach_the_next() {
    let mut options = HarnessOptions::live();
    let mut faults = TestFaults::default();
    // The scenario harness's fault: the fifth `Release()` of this camera
    // raises, once in the life of the rig.
    faults.release_raise.insert("24000002".to_owned(), 5);
    options.faults = Some(faults);
    let h = configured("stop-silent-camera-grab-crash", options);
    let epoch = h.engine.trial_epoch();
    let stopper = {
        let engine = h.engine.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            engine.stop_acquisition();
        })
    };
    let first = h.engine.run_trial(&clean_request(&h, 0, 400), None).expect("trial N");
    stopper.join().unwrap();
    assert_eq!(first.aborted_cameras, vec!["24000002".to_owned()]);
    assert_eq!(first.aligner_end, Some(AlignerEnd::StopLiveness));
    assert_eq!(h.engine.trial_epoch(), epoch + 1);
    for trial in 1..4 {
        assert_clean_trial(&h, trial);
        assert_eq!(h.engine.trial_epoch(), epoch + 1 + trial);
    }
    // A stop without a trial (K31 fix) does not end the next trial early.
    h.engine.stop_acquisition();
    assert_clean_trial(&h, 4);
    close_and_check(h);
}

/// T16 / R13: a shutdown racing a trial start never lets a trial run on.
#[test]
fn t16_shutdown_racing_a_trial_start() {
    for delay_us in [0_u64, 200, 1_000, 3_000, 10_000, 30_000, 100_000] {
        let h = configured("clean-2cam", HarnessOptions::live());
        // 100 000 frames at the rig's 100 Hz: the trial ends only if stopped.
        let request = clean_request(&h, 0, 100_000);
        let runner = {
            let engine = h.engine.clone();
            std::thread::spawn(move || engine.run_trial(&request, None))
        };
        std::thread::sleep(Duration::from_micros(delay_us));
        let begun = Instant::now();
        assert!(h.engine.shutdown(Duration::from_secs(3)), "delay {delay_us} us: a trial is still running");
        let took = begun.elapsed();
        match runner.join().unwrap() {
            // Refused: the shutdown came first.
            Err(error) => assert!(error.message.contains("shutting down"), "{error:?}"),
            // Started: stopped by the shutdown, long before its frame count.
            Ok(outcome) => {
                assert!(outcome.records.len() <= 1);
                let lanes = h.sinks.log.lock().clone();
                assert!(lanes.values().all(|lane| lane.len() < 1_000), "delay {delay_us} us: the trial ran on");
            }
        }
        assert!(took < Duration::from_secs(3), "delay {delay_us} us: shutdown took {took:?}");
        assert!(!h.engine.hard_abort().is_set(), "delay {delay_us} us: the graceful stop was enough");
        // No trial starts after a shutdown.
        let error = h.engine.run_trial(&clean_request(&h, 1, 12), None).expect_err("a trial after shutdown");
        assert!(error.message.contains("shutting down"), "{error:?}");
        let status = h.engine.status();
        assert!(status == "Idle", "delay {delay_us} us: status {status}");
        close_and_check(h);
    }
}

/// `trial_epoch`, lane reuse and the status calls around trials.
#[test]
fn trials_reuse_lanes_and_count_epochs() {
    let h = configured("clean-2cam", HarnessOptions::live());
    assert_eq!(h.engine.trial_epoch(), 0);
    assert_clean_trial(&h, 0);
    assert_clean_trial(&h, 1);
    assert_eq!(h.engine.trial_epoch(), 2);
    // One sink per camera, opened once and reused while the lane is unchanged.
    assert_eq!(h.sinks.opened.load(Ordering::SeqCst), 2);
    // A second close is Python's AttributeError on `self.system`.
    h.engine.close().expect("close");
    let error = h.engine.close().expect_err("second close");
    assert_eq!(error.exception_type.as_ref(), "AttributeError");
    drop(h.engine);
    assert!(h.rig.handle_balance().is_zero());
}

/// `buffers.mode = production`: fixed arenas sized from the memory budget,
/// bounded lanes; trials on the same engine reuse the arenas.
#[test]
fn production_buffers_run_clean_trials() {
    let mut options = HarnessOptions::live();
    options.buffer_mode = BufferMode::Production;
    let h = configured("clean-4cam", options);
    for trial in 0..3 {
        assert_clean_trial(&h, trial);
    }
    assert!(!h.engine.needs_restart(), "{:?}", h.engine.needs_restart_reason());
    close_and_check(h);
}

/// Regression (hardware, 4 cameras, 2026-12-09): the production arenas were
/// mapped and pre-faulted, and the encoder sinks opened, after the scheduled
/// action command. With four cameras that took ~0.7 s; the cameras' ten
/// stream buffers cover 0.25 s + 10 frame periods, so every camera lost the
/// same 4-7 frames at row 10. Everything slow now runs before
/// `BeginAcquisition`: between the action command and the running grab
/// threads there is no stall, however slow the arenas and the sinks are.
#[test]
fn nothing_slow_runs_between_the_action_command_and_the_grab_threads() {
    const ARENAS: Duration = Duration::from_millis(300);
    const SINK_OPEN: Duration = Duration::from_millis(60);
    const STALL_LIMIT: Duration = Duration::from_millis(100);
    let mut options = HarnessOptions::live();
    options.buffer_mode = BufferMode::Production;
    options.slow_memory = Some(ARENAS);
    let configure_started = Instant::now();
    let h = configured("clean-4cam", options);
    // The arenas are mapped at configure (R9), where Python has no deadline.
    assert!(configure_started.elapsed() >= ARENAS, "{:?}", configure_started.elapsed());
    *h.sinks.open_delay.lock() = Some(SINK_OPEN);
    for trial in 0..2 {
        assert_clean_trial(&h, trial);
        let timeline = h.engine.last_start_timeline();
        let stage = |name: &str| {
            timeline.iter().find(|(stage, _)| *stage == name).unwrap_or_else(|| panic!("{name}: {timeline:?}")).1
        };
        let stall: Duration = STAGES_AFTER_ACTION.iter().map(|name| stage(name)).sum();
        assert!(stall < STALL_LIMIT, "trial {trial}: the grab path stalled {stall:?} after the action command: {timeline:?}");
        assert_eq!(stage("arenas_late"), stage("arenas_late").min(Duration::from_millis(5)), "{timeline:?}");
        if trial == 0 {
            // The slow work did happen, before the cameras streamed.
            assert!(stage("lane_sinks") >= SINK_OPEN * 4, "{timeline:?}");
        }
        // Hardware, 10 cameras, 2026-12-09 (H4 c10, live rule
        // `real_times_filename`): the arenas were built at trial start, so
        // the first row came 6.8 s after the caller had named the trial.
        // No trial maps them any more, not even the first.
        assert!(stage("arenas") < ARENAS / 2, "trial {trial}: {timeline:?}");
        let order: Vec<&str> = timeline.iter().map(|(stage, _)| *stage).collect();
        let at = |name: &str| order.iter().position(|stage| *stage == name).unwrap();
        assert!(at("arenas") < at("begin_acquisition") && at("lane_sinks") < at("begin_acquisition"), "{order:?}");
    }
    assert!(!h.engine.needs_restart(), "{:?}", h.engine.needs_restart_reason());
    close_and_check(h);
}

/// Each camera's own call sequence (scope, map, op, node, value, args,
/// phase), configure and trials, without the cross-thread interleaving.
fn per_camera_calls(h: &Harness) -> BTreeMap<String, Vec<String>> {
    let mut calls: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in h.rig.oplog().snapshot() {
        calls.entry(entry.scope.to_string()).or_default().push(format!(
            "{:?} {} {:?} {:?} {:?} {}",
            entry.map, entry.op, entry.node, entry.value, entry.args, entry.phase
        ));
    }
    calls
}

/// Regression (hardware, 2026-12-09, H4 2..10 cameras, live rule
/// `real_times_filename`): in production buffer mode the first trial after
/// configure built the pixel arenas (~0.93 GB per camera, pre-faulted)
/// between the caller naming the trial and the first grab. That cost grew
/// with the camera count: the first `real_times` row came 1.7 s after the
/// file-name time with 2 cameras and 6.8 s with 10 (Python: 0.5-1.0 s).
///
/// The slow memory probe stands for that pre-fault, scaled with the camera
/// count. The trial start (the start timeline, up to the running grab
/// threads) must stay far below one camera's share for every rig size and
/// every trial, the first included; configure pays it instead. Sink opens
/// are left instant here: they are the one per-camera cost that stays at
/// trial start (~15-20 ms per camera on hardware, opened once per lane).
///
/// The cameras see exactly the calls of a parity-mode engine: building the
/// arenas at configure makes no camera call.
#[test]
fn production_trial_start_does_not_scale_with_camera_count() {
    const PER_CAMERA: Duration = Duration::from_millis(150);
    let mut first_starts = Vec::new();
    for name in ["clean-2cam", "clean-4cam"] {
        let cameras = {
            let probe = configured(name, HarnessOptions::live());
            let count = probe.engine.camera_serials().len();
            close_and_check(probe);
            count
        };
        let arenas = PER_CAMERA * u32::try_from(cameras).unwrap();
        let mut options = HarnessOptions::live();
        options.buffer_mode = BufferMode::Production;
        options.slow_memory = Some(arenas);
        let configure_started = Instant::now();
        let h = configured(name, options);
        assert!(configure_started.elapsed() >= arenas, "{name}: configure {:?}", configure_started.elapsed());
        for trial in 0..3 {
            assert_clean_trial(&h, trial);
            let timeline = h.engine.last_start_timeline();
            let start: Duration = timeline.iter().map(|(_, took)| *took).sum();
            assert!(
                start < PER_CAMERA / 2,
                "{name} ({cameras} cameras), trial {trial}: the trial start took {start:?}: {timeline:?}"
            );
            if trial == 0 {
                first_starts.push((cameras, start));
            }
        }
        assert!(!h.engine.needs_restart(), "{:?}", h.engine.needs_restart_reason());
        let production = per_camera_calls(&h);
        close_and_check(h);

        // The same configure and trials in parity mode: identical camera calls.
        let p = configured(name, HarnessOptions::live());
        for trial in 0..3 {
            assert_clean_trial(&p, trial);
        }
        let parity = per_camera_calls(&p);
        close_and_check(p);
        assert_eq!(production.keys().collect::<Vec<_>>(), parity.keys().collect::<Vec<_>>(), "{name}");
        for (scope, calls) in &production {
            assert_eq!(calls, &parity[scope], "{name}: the calls of {scope} differ between buffer modes");
        }
    }
    let (few, few_start) = first_starts[0];
    let (many, many_start) = first_starts[1];
    assert!(many > few, "{first_starts:?}");
    assert!(
        many_start.saturating_sub(few_start) < PER_CAMERA / 2,
        "the first trial start grew with the camera count: {first_starts:?}"
    );
}

// ---------------------------------------------------------------------------
// DV28: the Line2 tally light after a failed trial start
// ---------------------------------------------------------------------------

/// A point of the trial start's step 7, from its console lines.
#[derive(Debug, Clone, PartialEq)]
enum Step7 {
    /// `{serial}: {rates}`: the camera's reads have begun, its Line2 writes
    /// have not.
    Rates(String),
    /// The `k`-th serial-queue count of that camera (`line3: SerialOn`):
    /// after its Line2 writes.
    SerialCount(String, usize),
}

/// Call `action` at every [`Step7`] point of the next trial starts.
fn on_step7(h: &Harness, action: impl Fn(&Step7) + Send + Sync + 'static) {
    let serials = h.engine.camera_serials();
    let state: Mutex<(bool, Option<String>, usize)> = Mutex::new((false, None, 0));
    let hook: LineHook = Arc::new(move |text: &str| {
        let event = {
            let mut state = state.lock();
            if text == "Acquisition, Resulting, Exposure, DeviceLinkThroughputLimit:" {
                *state = (true, None, 0);
                None
            } else if !state.0 {
                None
            } else if let Some(serial) = serials.iter().find(|s| text.starts_with(&format!("{s}: "))) {
                *state = (true, Some(serial.clone()), 0);
                Some(Step7::Rates(serial.clone()))
            } else if let (Some(serial), true) = (state.1.clone(), text.parse::<i64>().is_ok()) {
                state.2 += 1;
                Some(Step7::SerialCount(serial, state.2))
            } else {
                None
            }
        };
        if let Some(event) = event {
            action(&event);
        }
    });
    *h.console.on_line.lock() = Some(hook);
}

const LINE2_NODES: [&str; 3] = ["LineSelector", "LineMode", "V3_3Enable"];

/// Each camera's successful Line2 writes (`node=value`) and
/// `EndAcquisition` calls in the node-op log from `from` on.
fn line2_calls(h: &Harness, from: usize) -> BTreeMap<String, Vec<String>> {
    let mut calls: BTreeMap<String, Vec<String>> =
        h.engine.camera_serials().into_iter().map(|serial| (serial, Vec::new())).collect();
    for entry in h.rig.oplog().since(from) {
        if entry.error.is_some() {
            continue;
        }
        let Some(serial) = entry.scope.strip_prefix("cam:") else { continue };
        let call = match (entry.op, entry.node.as_deref()) {
            ("write", Some(node)) if LINE2_NODES.contains(&node) => {
                format!("{node}={}", entry.value.as_ref().map_or(Value::Null, |v| v.to_json()))
            }
            ("EndAcquisition", _) => "EndAcquisition".to_owned(),
            _ => continue,
        };
        calls.entry(serial.to_owned()).or_default().push(call);
    }
    calls
}

fn lights_on() -> Vec<String> {
    vec!["LineSelector=\"Line2\"".into(), "LineMode=\"Input\"".into(), "V3_3Enable=true".into()]
}

/// Python's stop order (`fra:2214`), then `c.stop()`.
fn lights_off() -> Vec<String> {
    vec![
        "LineSelector=\"Line2\"".into(),
        "V3_3Enable=false".into(),
        "LineMode=\"Output\"".into(),
        "EndAcquisition".into(),
    ]
}

fn on_then_off() -> Vec<String> {
    let mut calls = lights_on();
    calls.extend(lights_off());
    calls
}

/// `configure-matrix-01`: three cameras, `line2: 3V3_Enable`,
/// `line3: SerialOn`.
fn lit_rig() -> Harness {
    configured("configure-matrix-01", HarnessOptions::live())
}

/// A trial of [`lit_rig`] that ran to its teardown: every grab thread
/// reached `max_frames`. (`SerialOn` without `SerialData` chunks ends the
/// aligner at its first row, as in Python, so there are no records.)
fn assert_ran_to_teardown(outcome: &TrialOutcome) {
    assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
    assert_eq!(outcome.grab_exits, vec![Some(GrabExit::MaxFrames); 3]);
    assert!(outcome.stop_failures.is_empty(), "{:?}", outcome.stop_failures);
}

/// DV28 (c): a trial that reaches teardown makes Python's Line2 calls only,
/// once each: on in step 7, off in teardown step 4, then `EndAcquisition`.
#[test]
fn dv28_a_normal_trial_keeps_pythons_line2_sequence() {
    let h = lit_rig();
    for trial in 0..2 {
        let from = h.rig.oplog().len();
        let outcome = h.engine.run_trial(&clean_request(&h, trial, 12), None).expect("a clean trial");
        assert_ran_to_teardown(&outcome);
        let calls = line2_calls(&h, from);
        assert_eq!(calls.len(), 3);
        for (serial, calls) in &calls {
            assert_eq!(calls, &on_then_off(), "trial {trial}, camera {serial}");
        }
    }
    close_and_check(h);
}

/// DV28 (a): an error in step 7 on the second camera, before its Line2
/// writes. The first camera was lit: it is turned off and stopped. The third
/// was never lit and is not touched.
#[test]
fn dv28_an_error_after_light_on_turns_the_lit_cameras_off() {
    let h = lit_rig();
    let serials = h.engine.camera_serials();
    let (first, second, third) = (serials[0].clone(), serials[1].clone(), serials[2].clone());
    let rig = h.rig.clone();
    let target = second.clone();
    on_step7(&h, move |event| {
        if *event == Step7::Rates(target.clone()) {
            // Its `Frame Size` reads fail from here on.
            rig.camera(&target).unwrap().kill();
        }
    });
    let from = h.rig.oplog().len();
    let error = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect_err("the start fails");
    *h.console.on_line.lock() = None;
    assert!(!error.message.is_empty(), "{error:?}");
    let calls = line2_calls(&h, from);
    assert_eq!(calls[&first], on_then_off(), "{calls:?}");
    assert!(calls[&second].is_empty(), "{calls:?}");
    assert!(calls[&third].is_empty(), "the unlit camera is not touched: {calls:?}");
    let stats = h.rig.stats();
    assert!(!stats[&first].streaming, "the lit camera is stopped");
    h.engine.close().expect("close");
}

/// DV28 (a): the timestamp latch on the first camera fails after every
/// camera was lit. The first camera is dead, so its recovery fails; the
/// other two still get the full off sequence and `EndAcquisition`.
#[test]
fn dv28_a_failed_timestamp_latch_turns_every_lit_camera_off() {
    let h = lit_rig();
    let serials = h.engine.camera_serials();
    let rig = h.rig.clone();
    let (first, second) = (serials[0].clone(), serials[1].clone());
    on_step7(&h, move |event| {
        if *event == Step7::SerialCount(second.clone(), 1) {
            // After the second camera's Line2 writes; the first camera's
            // next call is `TimestampLatch`.
            rig.camera(&first).unwrap().kill();
        }
    });
    let from = h.rig.oplog().len();
    let error = h.engine.run_trial(&clean_request(&h, 0, 12), None).expect_err("the start fails");
    *h.console.on_line.lock() = None;
    assert!(!error.message.is_empty(), "{error:?}");
    let latch: Vec<OpEntry> =
        h.rig.oplog().since(from).into_iter().filter(|e| e.node.as_deref() == Some("TimestampLatch")).collect();
    assert!(!latch.is_empty() && latch.iter().all(|e| e.error.is_some()), "{latch:?}");    let calls = line2_calls(&h, from);
    // The dead camera: lit, then nothing more succeeds.
    assert_eq!(calls[&serials[0]], lights_on(), "{calls:?}");
    for serial in &serials[1..] {
        assert_eq!(calls[serial], on_then_off(), "camera {serial}: {calls:?}");
        assert!(!h.rig.stats()[serial].streaming, "camera {serial} is stopped");
    }
    h.engine.close().expect("close");
}

/// DV28 (b): a panic after the first two cameras were lit. Both are turned
/// off and stopped, the third is not touched, the panic reaches the caller,
/// and the engine runs the next trial normally.
#[test]
fn dv28_a_panic_after_light_on_turns_the_lit_cameras_off_and_propagates() {
    let h = lit_rig();
    let serials = h.engine.camera_serials();
    let target = serials[1].clone();
    on_step7(&h, move |event| {
        assert!(*event != Step7::SerialCount(target.clone(), 1), "injected step-7 panic");
    });
    let from = h.rig.oplog().len();
    let request = clean_request(&h, 0, 12);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| h.engine.run_trial(&request, None)));
    *h.console.on_line.lock() = None;
    let payload = result.expect_err("the panic propagates");
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default();
    assert!(message.contains("injected step-7 panic"), "{message}");
    let calls = line2_calls(&h, from);
    for serial in &serials[..2] {
        assert_eq!(calls[serial], on_then_off(), "camera {serial}: {calls:?}");
        assert!(!h.rig.stats()[serial].streaming, "camera {serial} is stopped");
    }
    assert!(calls[&serials[2]].is_empty(), "the unlit camera is not touched: {calls:?}");

    // The trial gate was released and the rig lock is free.
    let from = h.rig.oplog().len();
    let outcome = h.engine.run_trial(&clean_request(&h, 1, 12), None).expect("the next trial");
    assert_ran_to_teardown(&outcome);
    for (serial, calls) in &line2_calls(&h, from) {
        assert_eq!(calls, &on_then_off(), "camera {serial}");
    }
    close_and_check(h);
}

/// DV28: a start refused before any camera call (a trial already running)
/// never touches the rig.
#[test]
fn dv28_a_refused_start_touches_no_camera() {
    let h = lit_rig();
    let hold = Arc::new(AtomicBool::new(true));
    let entered = Arc::new(AtomicBool::new(false));
    {
        let (hold, entered) = (Arc::clone(&hold), Arc::clone(&entered));
        on_step7(&h, move |event| {
            if matches!(event, Step7::SerialCount(_, 1)) && !entered.swap(true, Ordering::SeqCst) {
                while hold.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        });
    }
    let running = {
        let engine = h.engine.clone();
        let request = clean_request(&h, 0, 12);
        std::thread::spawn(move || engine.run_trial(&request, None))
    };
    while !entered.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // The first trial holds the gate with its first camera lit.
    let from = h.rig.oplog().len();
    let error = h.engine.run_trial(&clean_request(&h, 1, 12), None).expect_err("refused");
    assert!(error.message.contains("already running"), "{error:?}");
    assert_eq!(h.rig.oplog().len(), from, "the refused start made a camera call");
    hold.store(false, Ordering::SeqCst);
    assert_ran_to_teardown(&running.join().unwrap().expect("the first trial"));
    *h.console.on_line.lock() = None;
    close_and_check(h);
}

// ---------------------------------------------------------------------------
// capture-system#148: no operation strands a busy status
// ---------------------------------------------------------------------------

/// A trial start that fails after `Recording` (here: a camera dies during
/// step 7) leaves `Idle`, not `Recording` (the RecordingStatusGuard).
#[test]
fn issue148_a_failed_start_rolls_back_to_idle() {
    let h = lit_rig();
    let serials = h.engine.camera_serials();
    let rig = h.rig.clone();
    let target = serials[1].clone();
    on_step7(&h, move |event| {
        if *event == Step7::Rates(target.clone()) {
            rig.camera(&target).unwrap().kill();
        }
    });
    h.engine.run_trial(&clean_request(&h, 0, 12), None).expect_err("the start fails");
    *h.console.on_line.lock() = None;
    assert_eq!(h.engine.status(), "Idle");
    let statuses: Vec<String> = h.bus.record.events().into_iter().filter_map(|e| match e {
        BusEvent::Status(StatusEvent { status, progress: None }) => Some(status),
        _ => None,
    }).collect();
    assert_eq!(&statuses[statuses.len() - 2..], ["Recording", "Idle"], "{statuses:?}");
    h.engine.close().expect("close");
}

/// The same after a panic inside the start: the status is `Idle` while the
/// panic propagates, and the next trial runs.
#[test]
fn issue148_a_panicking_start_rolls_back_to_idle() {
    let h = lit_rig();
    let serials = h.engine.camera_serials();
    let target = serials[0].clone();
    on_step7(&h, move |event| {
        assert!(*event != Step7::SerialCount(target.clone(), 1), "injected step-7 panic");
    });
    let request = clean_request(&h, 0, 12);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| h.engine.run_trial(&request, None)));
    *h.console.on_line.lock() = None;
    assert!(result.is_err());
    assert_eq!(h.engine.status(), "Idle");
    let outcome = h.engine.run_trial(&clean_request(&h, 1, 12), None).expect("the next trial");
    assert_ran_to_teardown(&outcome);
    assert_eq!(h.engine.status(), "Idle");
    close_and_check(h);
}

/// A stop that arrives after the start cleared the latch but before the
/// trial is published (here: during step 7) still ends the trial, and the
/// status comes back to `Idle` (Bug #4: the stop is carried into the trial).
#[test]
fn issue148_a_stop_during_the_start_reaches_the_trial() {
    let h = lit_rig();
    let serials = h.engine.camera_serials();
    let target = serials[0].clone();
    let engine = h.engine.clone();
    let sent = Arc::new(AtomicBool::new(false));
    {
        let sent = Arc::clone(&sent);
        on_step7(&h, move |event| {
            if *event == Step7::Rates(target.clone()) && !sent.swap(true, Ordering::SeqCst) {
                engine.stop_acquisition();
            }
        });
    }
    // Far more frames than the rig would deliver before a timeout.
    let started = std::time::Instant::now();
    let outcome = h.engine.run_trial(&clean_request(&h, 0, 1_000_000), None).expect("the trial ends");
    *h.console.on_line.lock() = None;
    assert!(sent.load(Ordering::SeqCst), "the stop was sent during the start");
    assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
    assert!(started.elapsed() < Duration::from_secs(60));
    assert_eq!(h.engine.status(), "Idle");
    close_and_check(h);
}

/// `reset()` releases every handle and says so: `Uninitialized`.
#[test]
fn issue148_reset_sets_uninitialized() {
    let h = lit_rig();
    assert_eq!(h.engine.status(), "Idle");
    h.engine.reset().expect("reset");
    assert_eq!(h.engine.status(), "Uninitialized");
    assert!(h.engine.camera_serials().is_empty());
    close_and_check(h);
}

/// `reset_cameras` with no config to reconfigure from ends `Uninitialized`,
/// not on the busy "Reset complete. Waiting to reconfigure." that locked
/// the guarded routes (the `None =>` arm).
#[test]
fn issue148_reset_cameras_without_a_config_ends_uninitialized() {
    let h = lit_rig();
    h.engine.reset().expect("reset clears config_file");
    h.engine.reset_cameras().expect("reset_cameras");
    assert_eq!(h.engine.status(), "Uninitialized");
    close_and_check(h);
}

/// A `reset_cameras` that fails part-way (every camera dead) leaves a
/// non-busy status whatever it returns.
#[test]
fn issue148_a_failing_reset_cameras_leaves_no_busy_status() {
    let h = lit_rig();
    for serial in h.engine.camera_serials() {
        h.rig.camera(&serial).unwrap().kill();
    }
    let result = h.engine.reset_cameras();
    let status = h.engine.status();
    assert!(!is_busy_state(&status), "{status:?} after {result:?}");
    if result.is_err() {
        assert_eq!(status, "Uninitialized");
    }
    let _ = h.engine.close();
}
