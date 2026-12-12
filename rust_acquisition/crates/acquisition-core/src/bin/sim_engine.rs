//! `sim_engine`: the Rust half of the simulated differential harness (WP25,
//! plan §8 L-C). It runs one engine scenario of `fixtures/engine/<name>` on
//! the real [`Engine`] over `ScriptedSpin` and writes a run directory in the
//! oracle fixture layout (`fixtures/engine/README.md`), so that
//! `harness/sim_diff.py` can compare it with the Python oracle's.
//!
//! ```text
//! sim_engine --fixture DIR --out DIR --mode free|replay
//!            [--record] [--traces DIR] [--buffer-mode parity|production]
//!            [--stop-unstopped-after-rows N]
//!            [--strip-drops] [--sink-stall SERIAL:AFTER_ITEMS:SECONDS]...
//!            [--buffer-params KEY=VALUE[,KEY=VALUE]...] [--memory-bytes N]
//!            [--expand-zero-runs]
//! ```
//!
//! * `--mode free`: real channels and real time (`LiveSched`), the scenario's
//!   own pacing. With `--record` every trial's `Sched` trace is written to
//!   `trials/<k>/trace.json` (the input of a self-replay).
//! * `--mode replay`: every trial consumes a recorded trace through
//!   `ReplaySched`: the oracle's (`<fixture>/trials/<k>/trace.json.gz`) or,
//!   with `--traces DIR`, a Rust one (`DIR/trials/<k>/trace.json`).
//!
//! * `--strip-drops`, `--sink-stall`, `--buffer-params`: the Rust half of the
//!   drop-log transplant (QA T7). The scripted camera drops are removed, so
//!   every frame is delivered; an encoder sink is stalled and the production
//!   arena made small (`slack_seconds`, `min_slack_seconds`, `spare_slabs`,
//!   `hysteresis_s`, `lag_max_s`, `pixel_fraction`, `headroom_bytes`; the
//!   memory probe reports `--memory-bytes`, 64 GiB by default), so the lane
//!   reaches L3 and the recorder
//!   refuses frames (DV22). What was refused is written to
//!   `trials/<k>/drop_log.json` as `{serial: [frame ids]}`.
//!
//! * `--expand-zero-runs` (with `--mode replay --buffer-mode production`):
//!   the production engine consumes a trace recorded in parity mode (QA
//!   T1(b)); see `ZeroRunExpander`. The harness also gives that run an arena
//!   bounded by memory instead of seconds, so that it cannot bind (the T1
//!   precondition: neither mode reaches L3).
//!
//! Every trial also gets `trials/<k>/grab_audit.json`, taken by a tap on the
//! `Sched` seam and the scripted rig's op log (inputs of the invariants I4
//! and I6 of QA §6.1):
//!
//! * per camera, the frame ids delivered, admitted, refused and bypassed, and
//!   the metadata items the grab thread published, in order;
//! * per camera, the heap allocations the grab thread made per loop
//!   iteration, counted by this binary's global allocator. Allocations inside
//!   the scripted backend, the harness seams (clock, console capture, fault
//!   plan) and this tap are not the engine's and are left out; iterations in
//!   which something happened that allocates by design (a console line, a
//!   gap, a throttled error, a diagnostic, a new segment) or in which the
//!   thread read camera nodes are counted separately. So are the one-time
//!   allocations of the blocking path (`LAZY_BLOCKING`), which are recognized
//!   by their backtrace; the backtraces of the allocations left unexplained
//!   are written with the count.
//!
//! Nothing is compared with the goldens here except the node-op sub-logs
//! (`nodeops/verdict.json`): the Rust log differs structurally from
//! `fake_pyspin`'s (one `access` entry per check run, explicit lookups), and
//! the only definition of "equal" for it is `scripted::diff_oracle_log`.
//! Every other output is written as produced and judged by `sim_diff.py`.
//!
//! Hardware-free: the cameras are a `ScriptedRig`, the encoder a recording
//! sink that decodes the pixel code of each frame. No port is bound.

use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::NaiveDateTime;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use acquisition_core::buffers::{BufferParams, FixedMemory};
use acquisition_core::config_meta::SystemInfo;
use acquisition_core::console::{CaptureConsole, Console};
use acquisition_core::engine::{
    Engine, EngineDeps, EngineOptions, GrabFaultPlan, LiveSchedSource, MonitorFactory, SchedSource,
    TrialMonitor, TrialOutcome,
};
use acquisition_core::engine_handle::{
    BusEvent, DiagValue, DiagnosticEnvelope, EngineError, RecordingStatusBus, StatusBus, StatusEvent,
};
use acquisition_core::grab::GrabFaults;
use acquisition_core::maintenance::{Ipv4Network, NetEnv};
use acquisition_core::sched::{
    Admission, AlignerExit, CamIdx, JsonItem, LiveConfig, MetaPutOutcome, MonoSite, RecordCounts,
    RecordOptions, ReplaySched, Role, RowTimes, Sched, SchedValue, StopClearSite, Trace, TrialSetup,
};
use acquisition_core::scripted::{
    diff_oracle_log, pixel_code, OpEntry, OpLog, OpValue, Part, RigOptions, Scenario, ScriptedRig,
    ScriptedSpin,
};
use acquisition_core::types::{MetaItem, SegTag};
use acquisition_core::{
    BufferMode, Clock, ConfigureRequest, EngineHandle, ForceIpRequest, TrialRecord, TrialRequest,
};
use encoder::capacity::{CpuCapacity, Host, LaneAssignment};
use encoder::sink::{
    Codec, EncoderSetting, EncoderSink, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkError,
    SinkFactory, TrialEnd,
};
use spin_api::{
    Discover, DiscoverScope, GrabTimeout, ImageOps, ImageStatus, InterfaceOps, LibraryVersion,
    NodeMapKind, RawCamera, SpinApi, SpinError, SpinResult, StreamOps,
};

/// The root the oracle's artifacts use in place of its run directory.
const FIXTURE_ROOT: &str = "/mct-fixture";
/// How long a gated writer waits for the end marker before going on anyway.
const STUCK_AFTER: Duration = Duration::from_secs(240);

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_jsonl(path: &Path) -> Result<Vec<Value>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", path.display())))
        .collect()
}

fn read_gz(path: &Path) -> Result<String, String> {
    let output = Command::new("gzip").arg("-dc").arg(path).output().map_err(|e| format!("gzip: {e}"))?;
    if !output.status.success() {
        return Err(format!("gzip -dc {} failed", path.display()));
    }
    String::from_utf8(output.stdout).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_text(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    write_text(path, &(text + "\n"))
}

// ---------------------------------------------------------------------------
// I6: the counting allocator
// ---------------------------------------------------------------------------

thread_local! {
    /// This thread is a grab thread inside its loop.
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    /// Depth of [`Outside`] scopes: code that is not the engine's.
    static OUTSIDE: Cell<u32> = const { Cell::new(0) };
    /// Allocation calls of the current loop iteration.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    /// Something that allocates by design happened in this iteration.
    static ITER_EVENT: Cell<bool> = const { Cell::new(false) };
    /// The thread asked a camera for a nodemap in this iteration.
    static ITER_NODES: Cell<bool> = const { Cell::new(false) };
    /// Loop iterations this thread has begun.
    static ITERATIONS: Cell<u64> = const { Cell::new(0) };
    /// Where the allocations of the current iteration were made (the first
    /// [`CAPTURES_PER_ITERATION`] of them, after the warm-up).
    static CAPTURES: RefCell<Vec<Backtrace>> = const { RefCell::new(Vec::new()) };
}

/// Are allocations located at all? Only in a run whose I6 is judged (live,
/// neither recording nor replaying): a recording or replaying `Sched`
/// allocates in every iteration, and a backtrace per allocation would slow
/// those runs down enough to change what the scripted cameras deliver.
static LOCATE_ALLOCATIONS: AtomicBool = AtomicBool::new(false);

/// Backtraces kept per loop iteration: more allocations than this in one
/// iteration are not classified (they count as the engine's).
const CAPTURES_PER_ITERATION: usize = 8;
/// Backtraces of unexplained allocations written per grab thread.
const OFFENDER_TRACES_KEPT: usize = 4;

/// One-time allocations of the blocking path of the engine's channels and
/// locks, recognized by a frame of their backtrace (written without `<` and `>`). Each happens at most once
/// per thread or per channel, at a moment the scheduler picks (the first full
/// channel, the first contended lock), so the warm-up cannot cover them: they
/// are counted apart and judged against a bound instead of zero.
const LAZY_BLOCKING: [&str; 3] = [
    // The context a thread blocks with: one per thread and message type.
    "crossbeam_channel::context::Context::new",
    // A channel's list of waiting senders: grows once per channel.
    "crossbeam_channel::waker::Waker::register",
    // A thread's parking data, and the growth of the global table with it.
    "parking_lot_core::parking_lot::ThreadData::new",
];

/// Counts the allocation calls a grab thread makes in engine code.
struct Counting;

impl Counting {
    fn note() {
        // `try_with`: the allocator also runs while a thread is torn down.
        let counting = COUNTING.try_with(Cell::get).unwrap_or(false);
        if counting && OUTSIDE.try_with(Cell::get).unwrap_or(1) == 0 {
            let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
            // Not in an iteration already known to be reported only.
            if LOCATE_ALLOCATIONS.load(Ordering::Relaxed)
                && ITERATIONS.try_with(Cell::get).unwrap_or(0) > ALLOC_WARMUP_ITERATIONS
                && !ITER_EVENT.try_with(Cell::get).unwrap_or(true)
            {
                Self::capture();
            }
        }
    }

    /// Remember where this allocation was made. The frames are resolved only
    /// if the iteration turns out to be a judged one.
    #[cold]
    fn capture() {
        // Capturing allocates: not the engine's.
        let _outside = Outside::enter();
        let _ = CAPTURES.try_with(|captures| {
            if let Ok(mut captures) = captures.try_borrow_mut() {
                if captures.len() < CAPTURES_PER_ITERATION {
                    captures.push(Backtrace::force_capture());
                }
            }
        });
    }
}

// SAFETY: every call is forwarded unchanged to the system allocator. The
// bookkeeping touches const-initialized thread-local `Cell`s, which neither
// allocate nor have destructors, and `CAPTURES`, which is only touched inside
// an `Outside` scope (so the allocations it makes are not re-entered) and
// through `try_with` / `try_borrow_mut` (so a torn-down or busy cell is
// skipped).
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::note();
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::note();
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::note();
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// While it lives, this thread's allocations are not the engine's: the
/// scripted backend, a harness seam or the tap is running.
struct Outside;

impl Outside {
    fn enter() -> Self {
        let _ = OUTSIDE.try_with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for Outside {
    fn drop(&mut self) {
        let _ = OUTSIDE.try_with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// Mark the current grab-loop iteration as one in which something happened
/// that allocates by design.
fn note_event() {
    let _ = ITER_EVENT.try_with(|flag| flag.set(true));
}

/// A `SpinApi` layer that forwards everything and marks the time a grab
/// thread spends inside the backend's stream and image calls as [`Outside`]
/// (the scripted rig logs every call, which allocates). Nodemap handles are
/// the backend's own; asking a camera for one is noted instead.
struct Counted<T>(T);

impl<S: SpinApi> SpinApi for Counted<S> {
    type Camera = Counted<S::Camera>;
    type Interface = Counted<S::Interface>;
    type NodeMap<'a>
        = S::NodeMap<'a>
    where
        Self: 'a;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        self.0.library_version()
    }
    fn interfaces(&self) -> SpinResult<Vec<Self::Interface>> {
        Ok(self.0.interfaces()?.into_iter().map(Counted).collect())
    }
    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>> {
        Ok(self.0.cameras(discover)?.into_iter().map(Counted).collect())
    }
    fn camera_by_serial(&self, discover: Discover, serial: &str) -> SpinResult<Option<Self::Camera>> {
        Ok(self.0.camera_by_serial(discover, serial)?.map(Counted))
    }
    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<Self::Camera>> {
        Ok(self.0.camera_by_index(discover, index)?.map(Counted))
    }
    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>> {
        self.0.tl_node_map()
    }
    fn release_instance(&self) -> SpinResult<()> {
        self.0.release_instance()
    }
}

impl<I: InterfaceOps> InterfaceOps for Counted<I> {
    type Camera = Counted<I::Camera>;
    type NodeMap<'a>
        = I::NodeMap<'a>
    where
        Self: 'a;

    fn update_cameras(&mut self) -> SpinResult<bool> {
        self.0.update_cameras()
    }
    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>> {
        Ok(self.0.cameras(discover)?.into_iter().map(Counted).collect())
    }
    fn is_in_use(&self) -> SpinResult<bool> {
        self.0.is_in_use()
    }
    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>> {
        self.0.tl_node_map()
    }
}

impl<C: RawCamera> RawCamera for Counted<C> {
    type NodeMap<'a>
        = C::NodeMap<'a>
    where
        Self: 'a;
    type Stream = Counted<C::Stream>;

    fn is_valid(&self) -> bool {
        self.0.is_valid()
    }
    fn is_initialized(&self) -> SpinResult<bool> {
        self.0.is_initialized()
    }
    fn is_streaming(&self) -> SpinResult<bool> {
        self.0.is_streaming()
    }
    fn init(&mut self) -> SpinResult<()> {
        self.0.init()
    }
    fn deinit(&mut self) -> SpinResult<()> {
        self.0.deinit()
    }
    fn begin_acquisition(&mut self) -> SpinResult<()> {
        self.0.begin_acquisition()
    }
    fn end_acquisition(&mut self) -> SpinResult<()> {
        self.0.end_acquisition()
    }
    fn node_map(&self, kind: NodeMapKind) -> SpinResult<Self::NodeMap<'_>> {
        let _ = ITER_NODES.try_with(|flag| flag.set(true));
        self.0.node_map(kind)
    }
    fn stream(&self) -> SpinResult<Self::Stream> {
        Ok(Counted(self.0.stream()?))
    }
}

impl<T: StreamOps> StreamOps for Counted<T> {
    type Image<'a>
        = CountedImage<T::Image<'a>>
    where
        Self: 'a;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<Self::Image<'_>> {
        let _outside = Outside::enter();
        self.0.next_image(timeout).map(|image| CountedImage(Some(image)))
    }
}

/// An image of a [`Counted`] stream; `None` once released.
struct CountedImage<I: ImageOps>(Option<I>);

impl<I: ImageOps> CountedImage<I> {
    fn with<R>(&self, call: impl FnOnce(&I) -> SpinResult<R>) -> SpinResult<R> {
        let _outside = Outside::enter();
        match &self.0 {
            Some(image) => call(image),
            None => Err(SpinError::Camera("the image was released".to_owned())),
        }
    }
}

impl<I: ImageOps> Drop for CountedImage<I> {
    fn drop(&mut self) {
        // Dropping an unreleased image returns its buffer, which the rig logs.
        let _outside = Outside::enter();
        self.0 = None;
    }
}

impl<I: ImageOps> ImageOps for CountedImage<I> {
    fn is_incomplete(&self) -> SpinResult<bool> {
        self.with(I::is_incomplete)
    }
    fn status(&self) -> SpinResult<ImageStatus> {
        self.with(I::status)
    }
    fn status_description(&self, status: ImageStatus) -> String {
        let _outside = Outside::enter();
        self.0.as_ref().map(|image| image.status_description(status)).unwrap_or_default()
    }
    fn timestamp(&self) -> SpinResult<u64> {
        self.with(I::timestamp)
    }
    fn frame_id(&self) -> SpinResult<u64> {
        self.with(I::frame_id)
    }
    fn chunk_frame_id(&self) -> SpinResult<i64> {
        self.with(I::chunk_frame_id)
    }
    fn width(&self) -> SpinResult<u32> {
        self.with(I::width)
    }
    fn height(&self) -> SpinResult<u32> {
        self.with(I::height)
    }
    fn stride(&self) -> SpinResult<u32> {
        self.with(I::stride)
    }
    fn data(&self) -> SpinResult<&[u8]> {
        let _outside = Outside::enter();
        match &self.0 {
            Some(image) => image.data(),
            None => Err(SpinError::Camera("the image was released".to_owned())),
        }
    }
    fn release(mut self) -> SpinResult<()> {
        let _outside = Outside::enter();
        self.0.take().map_or(Ok(()), I::release)
    }
}

// ---------------------------------------------------------------------------
// The engine's seams
// ---------------------------------------------------------------------------

/// Real time; sleeps are shortened by `scale` (the oracle harness shortens
/// the same pure waits: the 10 s PTP wait and the 15 s reset settle).
struct SimClock {
    start: Instant,
    scale: f64,
    sleeps: Mutex<Vec<f64>>,
}

impl Clock for SimClock {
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
        {
            let _outside = Outside::enter();
            self.sleeps.lock().push(duration.as_secs_f64());
        }
        let scaled = duration.mul_f64(self.scale);
        if scaled.is_zero() {
            std::thread::yield_now();
        } else {
            std::thread::sleep(scaled);
        }
    }
}

struct QuietConsole(CaptureConsole);

impl Console for QuietConsole {
    fn line(&self, text: &str) {
        // Python prints here too: the text is built by design.
        note_event();
        let _outside = Outside::enter();
        self.0.line(text);
    }
}

type ProgressHook = Box<dyn Fn(usize) + Send + Sync>;

/// Records every publication; calls a hook with the number of progress
/// events of the current trial (the oracle harness's `during` and
/// `stop_after_rows` fire on its status callback the same way).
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

/// A replay whose JSON writer starts once teardown has put the end marker,
/// so that it finds at least the state the recorded writer saw at each file;
/// the trace's recorded progress point cuts it back to exactly that state
/// (the same arrangement as the WP24 whole-engine replay test).
struct GatedReplay {
    inner: ReplaySched,
    end_put: AtomicBool,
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

// ---------------------------------------------------------------------------
// The tap on the `Sched` seam
// ---------------------------------------------------------------------------

/// Loop iterations at the start of a grab thread that I6 does not judge: the
/// first frame of a trial sets up what later frames reuse.
const ALLOC_WARMUP_ITERATIONS: u64 = 4;
/// Per-iteration counts kept for the report.
const ALLOC_HEAD: usize = 24;
/// Tap entries kept per camera and trial; later ones are counted as
/// overflow, because the tap never allocates on a grab thread.
const TAP_EVENTS_PER_CAMERA: usize = 1 << 17;

/// What the tap saw one grab thread do.
#[derive(Debug, Clone, Copy)]
enum TapEvent {
    /// The admission decision for the image grabbed last, and the length of
    /// the rig's op log at that moment (the image's `GetNextImage` entry is
    /// the camera's last one before it).
    Admission { outcome: Admission, oplog_len: usize },
    /// A metadata item reached the channel.
    Meta { frame_id: i64, placeholder: bool },
    /// The end marker reached the channel.
    MetaEnd,
    /// The metadata channel was found closed (K46: the aligner is gone);
    /// the thread publishes nothing from here on.
    MetaClosed,
    /// An item reached the lane.
    LanePut { placeholder: bool },
}

/// The allocations of one grab thread, per kind of loop iteration.
#[derive(Debug, Clone, Copy, Default)]
struct AllocStats {
    /// Iterations completed.
    iterations: u64,
    warmup_allocations: u64,
    /// Judged iterations: after the warm-up, no event, no node read.
    plain_iterations: u64,
    plain_allocations: u64,
    /// The first judged iteration that allocated, and how often.
    first_offender: Option<(u64, u64)>,
    event_iterations: u64,
    event_allocations: u64,
    node_iterations: u64,
    node_allocations: u64,
    /// Allocation calls of judged iterations that are a one-time cost of
    /// the blocking path ([`LAZY_BLOCKING`]): bounded per thread and trial,
    /// and judged against that bound instead of zero.
    lazy_blocking_allocations: u64,
    head: [u64; ALLOC_HEAD],
    last_seg: Option<SegTag>,
}

struct TapCam {
    events: Mutex<Vec<TapEvent>>,
    overflow: AtomicBool,
    allocations: Mutex<AllocStats>,
    /// Backtraces of the unexplained allocations of judged iterations.
    offenders: Mutex<Vec<String>>,
}

/// Forwards every `Sched` call and notes what the grab threads do.
struct Tap {
    inner: Arc<dyn Sched>,
    oplog: OpLog,
    serials: Vec<String>,
    cams: Vec<TapCam>,
}

impl Tap {
    fn new(inner: Arc<dyn Sched>, oplog: OpLog, serials: Vec<String>) -> Self {
        let cams = serials
            .iter()
            .map(|_| TapCam {
                events: Mutex::new(Vec::with_capacity(TAP_EVENTS_PER_CAMERA)),
                overflow: AtomicBool::new(false),
                allocations: Mutex::new(AllocStats::default()),
                offenders: Mutex::new(Vec::new()),
            })
            .collect();
        Self { inner, oplog, serials, cams }
    }

    fn note(&self, cam: CamIdx, event: TapEvent) {
        // The tap's own locks are not the engine's (a first contended
        // `parking_lot` lock on a thread allocates its parking data).
        let _outside = Outside::enter();
        let Some(slot) = self.cams.get(cam.index()) else { return };
        let mut events = slot.events.lock();
        if events.len() < events.capacity() {
            events.push(event);
        } else {
            slot.overflow.store(true, Ordering::Relaxed);
        }
    }

    /// The top of a grab-loop iteration: close the previous one.
    fn iteration(&self, cam: CamIdx) {
        let _outside = Outside::enter();
        let begun = ITERATIONS.with(|n| n.replace(n.get() + 1));
        let allocations = ALLOCATIONS.with(|n| n.replace(0));
        let event = ITER_EVENT.with(|flag| flag.replace(false));
        let nodes = ITER_NODES.with(|flag| flag.replace(false));
        COUNTING.with(|on| on.set(true));
        let captures: Vec<Backtrace> = CAPTURES.with(|captures| captures.borrow_mut().drain(..).collect());
        let (Some(finished), Some(slot)) = (begun.checked_sub(1), self.cams.get(cam.index())) else {
            return;
        };
        let mut stats = slot.allocations.lock();
        stats.iterations += 1;
        if let Some(head) = usize::try_from(finished).ok().and_then(|i| stats.head.get_mut(i)) {
            *head = allocations;
        }
        if finished < ALLOC_WARMUP_ITERATIONS {
            stats.warmup_allocations += allocations;
        } else if event {
            stats.event_iterations += 1;
            stats.event_allocations += allocations;
        } else if nodes {
            stats.node_iterations += 1;
            stats.node_allocations += allocations;
        } else {
            stats.plain_iterations += 1;
            // Resolving a backtrace is slow: only here, where an allocation
            // is either a known one-time cost or a finding.
            let mut lazy = 0;
            for capture in &captures {
                let text = capture.to_string();
                // `<Type>::method` or `Type::method`, by the mangling scheme.
                let plain = text.replace(['<', '>'], "");
                if LAZY_BLOCKING.iter().any(|frame| plain.contains(frame)) {
                    lazy += 1;
                } else {
                    let mut traces = slot.offenders.lock();
                    if traces.len() < OFFENDER_TRACES_KEPT {
                        traces.push(format!("iteration {finished}\n{text}"));
                    }
                }
            }
            let unexplained = allocations.saturating_sub(lazy);
            stats.lazy_blocking_allocations += lazy;
            stats.plain_allocations += unexplained;
            if unexplained > 0 && stats.first_offender.is_none() {
                stats.first_offender = Some((finished, unexplained));
            }
        }
    }
}

impl Sched for Tap {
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
        fn grab_stop_frame(&self, cam: CamIdx) -> u64;
        fn grab_cam_abort(&self, cam: CamIdx, live: bool) -> bool;
        fn grab_timeout(&self, cam: CamIdx, wait: &mut dyn FnMut() -> bool) -> bool;
        fn json_put(&self, item: JsonItem, timeout: Duration) -> Result<(), JsonItem>;
        fn json_get(&self, timeout: Duration) -> Option<JsonItem>;
        fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig;
        fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts;
        fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue>;
    }

    fn grab_stop_frame_set(&self, cam: CamIdx, frame_idx: u64) -> bool {
        self.iteration(cam);
        self.inner.grab_stop_frame_set(cam, frame_idx)
    }

    fn admission(&self, cam: CamIdx, live: Admission) -> Admission {
        let outcome = self.inner.admission(cam, live);
        let oplog_len = {
            let _outside = Outside::enter();
            self.oplog.len()
        };
        self.note(cam, TapEvent::Admission { outcome, oplog_len });
        outcome
    }

    fn throttle_monotonic(&self, cam: CamIdx) -> f64 {
        // An error path: its message is built when it is printed.
        note_event();
        self.inner.throttle_monotonic(cam)
    }

    fn skip_event(&self, cam: CamIdx) -> u64 {
        // A gap: an entry of `frame_skip_events`.
        note_event();
        self.inner.skip_event(cam)
    }

    fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag) {
        if let Some(slot) = self.cams.get(cam.index()) {
            let _outside = Outside::enter();
            // A new segment registers its file name.
            if slot.allocations.lock().last_seg.replace(seg) != Some(seg) {
                note_event();
            }
        }
        self.note(cam, TapEvent::LanePut { placeholder });
        self.inner.lane_put(cam, placeholder, seg);
    }

    fn meta_put(&self, cam: CamIdx, item: MetaItem, timeout: Duration) -> MetaPutOutcome {
        let outcome = self.inner.meta_put(cam, item, timeout);
        match (outcome, item) {
            (MetaPutOutcome::Sent, MetaItem::Frame(meta)) => {
                self.note(cam, TapEvent::Meta { frame_id: meta.frame_id, placeholder: meta.skipped });
            }
            (MetaPutOutcome::Sent, MetaItem::End) => self.note(cam, TapEvent::MetaEnd),
            (MetaPutOutcome::Closed, _) => self.note(cam, TapEvent::MetaClosed),
            (MetaPutOutcome::TimedOut, _) => {}
        }
        outcome
    }

    fn diagnostic_fired(&self, serial: &str, code: &str) -> u64 {
        note_event();
        self.inner.diagnostic_fired(serial, code)
    }
}

/// Lets a production-mode engine consume a parity-mode trace (QA T1(b): both
/// buffer modes replay one shared `Sched` trace).
///
/// The two modes differ in one `Sched` call: a run of k placeholders goes to
/// the lane as one `Zero{k}` item in production (one `lane_put`, then k
/// metadata items) and as k `Zero{1}` items in parity (a `lane_put` before
/// each metadata item). The lane holds the same frames either way (QA §6.1:
/// lane sequences are equal "after expanding `Zero` runs"), so the run is
/// expanded here: the `lane_put` of the second and later placeholders of a
/// run is made when their metadata item is put. A parity-mode engine passes
/// through unchanged.
struct ZeroRunExpander {
    inner: Arc<dyn Sched>,
    /// Per camera: a placeholder run is open, and the placeholder whose
    /// metadata item comes next already has its `lane_put`.
    runs: Vec<Mutex<(bool, bool)>>,
}

impl ZeroRunExpander {
    fn new(inner: Arc<dyn Sched>, cameras: usize) -> Self {
        Self { inner, runs: (0..cameras).map(|_| Mutex::new((false, false))).collect() }
    }
}

impl Sched for ZeroRunExpander {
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
        fn diagnostic_fired(&self, serial: &str, code: &str) -> u64;
        fn json_put(&self, item: JsonItem, timeout: Duration) -> Result<(), JsonItem>;
        fn json_get(&self, timeout: Duration) -> Option<JsonItem>;
        fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig;
        fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts;
        fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue>;
    }

    fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag) {
        if let Some(run) = self.runs.get(cam.index()) {
            *run.lock() = (placeholder, placeholder);
        }
        self.inner.lane_put(cam, placeholder, seg);
    }

    fn meta_put(&self, cam: CamIdx, item: MetaItem, timeout: Duration) -> MetaPutOutcome {
        let placeholder = match item {
            MetaItem::Frame(meta) if meta.skipped => Some(meta.seg_tag),
            _ => None,
        };
        let run = self.runs.get(cam.index());
        if let (Some(seg), Some(run)) = (placeholder, run) {
            let mut run = run.lock();
            if run.0 && !run.1 {
                self.inner.lane_put(cam, true, seg);
                run.1 = true;
            }
        }
        let outcome = self.inner.meta_put(cam, item, timeout);
        if let Some(run) = run {
            let mut run = run.lock();
            if placeholder.is_none() {
                run.0 = false;
            } else if outcome != MetaPutOutcome::TimedOut {
                // The next placeholder of the run needs its own `lane_put`.
                run.1 = false;
            }
        }
        outcome
    }
}

/// `trials/<k>/grab_audit.json` and `drop_log.json` of one trial: the tap's
/// entries joined with the rig's op log. `log` is the whole log (admission
/// entries hold positions in it); `label` is the trial's phase.
fn grab_audit(tap: &Tap, log: &[OpEntry], label: &str, judged: Result<(), &str>) -> (Value, Value) {
    let mut cameras = Map::new();
    let mut drop_log = Map::new();
    for (serial, slot) in tap.serials.iter().zip(&tap.cams) {
        let scope = format!("cam:{serial}");
        // (position in the log, frame id) of every image the camera delivered.
        let delivered: Vec<(usize, i64)> = log
            .iter()
            .enumerate()
            .filter(|(_, e)| *e.scope == *scope && *e.phase == *label && e.op == "GetNextImage" && e.error.is_none())
            .filter_map(|(at, e)| match e.value {
                Some(OpValue::Int(frame_id)) => Some((at, frame_id)),
                _ => None,
            })
            .collect();
        let (mut admissions, mut refused, mut meta) = (Vec::new(), Vec::new(), Vec::new());
        let (mut meta_end, mut lane_frames, mut lane_placeholders, mut unmapped) = (false, 0u64, 0u64, 0u64);
        // Metadata items published before the channel was found closed.
        let mut meta_closed_after: Option<usize> = None;
        for event in slot.events.lock().iter() {
            match *event {
                TapEvent::Admission { outcome, oplog_len } => {
                    let before = delivered.partition_point(|(at, _)| *at < oplog_len);
                    let Some((_, frame_id)) = before.checked_sub(1).and_then(|i| delivered.get(i)) else {
                        unmapped += 1;
                        continue;
                    };
                    let word = match outcome {
                        Admission::Admitted => "admitted",
                        Admission::Refused => {
                            refused.push(*frame_id);
                            "refused"
                        }
                        Admission::Bypass => "bypass",
                    };
                    admissions.push(json!([frame_id, word]));
                }
                TapEvent::Meta { frame_id, placeholder } => meta.push(json!([frame_id, u8::from(placeholder)])),
                TapEvent::MetaEnd => meta_end = true,
                TapEvent::MetaClosed => meta_closed_after = meta_closed_after.or(Some(meta.len())),
                TapEvent::LanePut { placeholder: true } => lane_placeholders += 1,
                TapEvent::LanePut { placeholder: false } => lane_frames += 1,
            }
        }
        if !refused.is_empty() {
            drop_log.insert(serial.clone(), json!(refused));
        }
        let stats = *slot.allocations.lock();
        let head = usize::try_from(stats.iterations).map_or(ALLOC_HEAD, |n| n.min(ALLOC_HEAD));
        cameras.insert(
            serial.clone(),
            json!({
                "delivered": delivered.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
                "admissions": admissions,
                "refused": refused,
                "admissions_unmapped": unmapped,
                "meta": meta,
                "meta_end": meta_end,
                "meta_closed_after": meta_closed_after,
                "lane_puts": {"frames": lane_frames, "placeholder_items": lane_placeholders},
                "tap_overflow": slot.overflow.load(Ordering::Relaxed),
                "allocations": {
                    "iterations": stats.iterations,
                    "warmup_iterations": ALLOC_WARMUP_ITERATIONS.min(stats.iterations),
                    "warmup_allocations": stats.warmup_allocations,
                    "plain_iterations": stats.plain_iterations,
                    "plain_allocations": stats.plain_allocations,
                    "first_offender": stats.first_offender.map(|(iteration, count)| json!({"iteration": iteration, "allocations": count})),
                    "event_iterations": stats.event_iterations,
                    "event_allocations": stats.event_allocations,
                    "node_iterations": stats.node_iterations,
                    "node_allocations": stats.node_allocations,
                    "lazy_blocking_allocations": stats.lazy_blocking_allocations,
                    "offender_traces": *slot.offenders.lock(),
                    "head": stats.head[..head],
                },
            }),
        );
    }
    let audit = json!({
        "i6_judged": judged.is_ok(),
        "i6_not_judged_because": judged.err(),
        "cameras": cameras,
    });
    (audit, Value::Object(drop_log))
}

/// Replays queued traces, one per trial; live (and optionally recording)
/// when the queue is empty.
struct SimSched {
    replays: Mutex<VecDeque<Arc<GatedReplay>>>,
    current: Mutex<Option<Arc<GatedReplay>>>,
    problems: Mutex<Vec<String>>,
    live: LiveSchedSource,
    oplog: OpLog,
    /// The tap of the trial that began last.
    tap: Mutex<Option<Arc<Tap>>>,
    /// Replays go through a [`ZeroRunExpander`].
    expand_zero_runs: bool,
}

impl SchedSource for SimSched {
    fn stop_clear(&self, site: StopClearSite) {
        self.live.stop_clear(site);
    }
    fn stop_request(&self) {
        self.live.stop_request();
    }
    fn begin_trial(&self, setup: TrialSetup) -> Arc<dyn Sched> {
        let serials = setup.cam_serials.clone();
        let replay = self.replays.lock().pop_front();
        let replayed = replay.is_some();
        let inner: Arc<dyn Sched> = match replay {
            Some(replay) => {
                *self.current.lock() = Some(Arc::clone(&replay));
                replay
            }
            None => self.live.begin_trial(setup),
        };
        let cameras = serials.len();
        let tap = Arc::new(Tap::new(inner, self.oplog.clone(), serials));
        *self.tap.lock() = Some(Arc::clone(&tap));
        if replayed && self.expand_zero_runs {
            return Arc::new(ZeroRunExpander::new(tap, cameras));
        }
        tap
    }
    fn end_trial(&self) {
        match self.current.lock().take() {
            Some(replay) => {
                if let Err(divergence) = replay.inner.finish(&[Role::Aligner, Role::Grab, Role::Writer]) {
                    self.problems.lock().push(format!("trace not consumed: {divergence}"));
                }
            }
            None => self.live.end_trial(),
        }
    }
}

type LaneLog = Arc<Mutex<BTreeMap<String, Vec<(String, Option<u32>, bool)>>>>;

/// An `EncoderSink` that records, per camera, each item's segment base name,
/// decoded pixel-code frame id and whether it is a placeholder.
struct RecSink {
    spec: LaneSpec,
    log: LaneLog,
    pushed: u64,
    files: Vec<PathBuf>,
    fail: bool,
    stall: Option<(u64, Duration)>,
}

impl RecSink {
    fn note(&mut self, segment: SegmentRef<'_>, code: Option<u32>, placeholder: bool) -> Result<(), SinkError> {
        if self.fail {
            return Err(SinkError::Io {
                serial: self.spec.serial.clone(),
                path: segment.base_filename.to_path_buf(),
                source: std::io::Error::from_raw_os_error(2),
            });
        }
        if let Some((after, pause)) = self.stall {
            if self.pushed == after {
                std::thread::sleep(pause);
            }
        }
        self.pushed += 1;
        if !self.files.iter().any(|f| f == segment.base_filename) {
            self.files.push(segment.base_filename.to_path_buf());
        }
        let base = segment.base_filename.to_string_lossy().into_owned();
        self.log.lock().entry(self.spec.serial.clone()).or_default().push((base, code, placeholder));
        Ok(())
    }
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
        self.note(segment, code, false)
    }
    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        for _ in 0..count {
            self.note(segment, None, true)?;
        }
        Ok(())
    }
    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
        Ok(LaneSummary {
            frames_pushed: self.pushed,
            frames_written: self.pushed,
            files: self.files.clone(),
            truncated: end == TrialEnd::Truncate,
        })
    }
}

#[derive(Default)]
struct RecSinks {
    log: LaneLog,
    fail: Mutex<BTreeSet<String>>,
    stall: Mutex<BTreeMap<String, (u64, Duration)>>,
}

impl SinkFactory for RecSinks {
    fn open_lane(&self, spec: &LaneSpec, _a: &LaneAssignment) -> Result<Box<dyn EncoderSink>, SinkError> {
        Ok(Box::new(RecSink {
            spec: spec.clone(),
            log: Arc::clone(&self.log),
            pushed: 0,
            files: Vec::new(),
            fail: self.fail.lock().contains(&spec.serial),
            stall: self.stall.lock().get(&spec.serial).copied(),
        }))
    }
}

/// A system monitor without samples (a replay takes them from the trace).
struct QuietMonitor;

impl TrialMonitor for QuietMonitor {
    fn latest_snapshot(&self) -> Option<SchedValue> {
        None
    }
    fn stop(&self) -> Vec<SchedValue> {
        Vec::new()
    }
}

struct SimMonitors {
    present: AtomicBool,
}

impl MonitorFactory for SimMonitors {
    fn start(&self, _nic: Option<&str>, _disk: Option<&str>) -> Option<Arc<dyn TrialMonitor>> {
        self.present.load(Ordering::SeqCst).then(|| Arc::new(QuietMonitor) as Arc<dyn TrialMonitor>)
    }
}

/// The oracle harness's host network: `$NETWORK_INTERFACE` of the manifest,
/// `lo` as 127.0.0.0/8.
struct SimNet {
    interface: Option<String>,
}

impl NetEnv for SimNet {
    fn network_interface(&self) -> Option<String> {
        self.interface.clone()
    }
    fn interface_network(&self, interface: &str) -> Option<Ipv4Network> {
        (interface == "lo")
            .then(|| Ipv4Network::new(std::net::Ipv4Addr::LOCALHOST, std::net::Ipv4Addr::new(255, 0, 0, 0)))
    }
}

/// The scenario harness's two grab faults (`MANIFEST.json`, `harness`).
#[derive(Default)]
struct SimFaults {
    put_raise: BTreeMap<String, u64>,
    release_raise: BTreeMap<String, u64>,
    releases: Mutex<BTreeMap<String, Arc<AtomicU64>>>,
}

struct CamFaults {
    put_raise_at: Option<u64>,
    puts: u64,
    release_raise_at: Option<u64>,
    releases: Arc<AtomicU64>,
}

impl GrabFaults for CamFaults {
    fn before_meta_send(&mut self, _frame_id: i64) -> Result<(), String> {
        self.puts += 1;
        if self.put_raise_at == Some(self.puts) {
            note_event();
            let _outside = Outside::enter();
            return Err("injected by the scenario harness: acquisition put failed".to_owned());
        }
        Ok(())
    }
    fn after_release(&mut self, _frame_id: Option<i64>) -> Option<String> {
        let count = self.releases.fetch_add(1, Ordering::Relaxed) + 1;
        (self.release_raise_at == Some(count)).then(|| {
            note_event();
            let _outside = Outside::enter();
            "injected by the scenario harness: Release failed".to_owned()
        })
    }
}

impl GrabFaultPlan for SimFaults {
    fn faults(&self, _cam: CamIdx, serial: &str) -> Option<Box<dyn GrabFaults>> {
        let releases = Arc::clone(self.releases.lock().entry(serial.to_owned()).or_default());
        Some(Box::new(CamFaults {
            put_raise_at: self.put_raise.get(serial).copied(),
            puts: 0,
            release_raise_at: self.release_raise.get(serial).copied(),
            releases,
        }))
    }
}

// ---------------------------------------------------------------------------
// Output helpers
// ---------------------------------------------------------------------------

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

fn diag_value(value: &DiagValue) -> Value {
    match value {
        DiagValue::Null => Value::Null,
        DiagValue::Bool(v) => json!(v),
        DiagValue::Int(v) => json!(v),
        DiagValue::Float(v) => json!(v),
        DiagValue::Str(v) => json!(v),
        DiagValue::List(items) => Value::Array(items.iter().map(diag_value).collect()),
        DiagValue::Dict(items) => Value::Object(items.iter().map(|(k, v)| (k.clone(), diag_value(v))).collect()),
    }
}

/// The wire envelope (Appendix C.1) without `ts`.
fn envelope_json(envelope: &DiagnosticEnvelope, root: &str) -> Value {
    let mut details = Map::new();
    details.insert("serial".to_owned(), json!(envelope.serial));
    for (key, value) in &envelope.details {
        details.insert(key.clone(), diag_value(value));
    }
    let mut out = Map::new();
    out.insert("level".to_owned(), json!(envelope.level.as_str()));
    out.insert("code".to_owned(), json!(envelope.code));
    out.insert("message".to_owned(), json!(envelope.message.replace(root, FIXTURE_ROOT)));
    out.insert("details".to_owned(), Value::Object(details));
    if !envelope.remediation.is_empty() {
        out.insert("remediation".to_owned(), json!(envelope.remediation));
    }
    Value::Object(out)
}

fn step_result<T>(result: &Result<T, EngineError>, returned: impl FnOnce(&T) -> Value, root: &str) -> Value {
    match result {
        Ok(value) => json!({"returned": returned(value)}),
        Err(error) => json!({"raised": {
            "type": error.exception_type.as_ref(),
            "message": error.message.replace(root, FIXTURE_ROOT),
        }}),
    }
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

fn golden_first_sidecar(dir: &Path) -> Option<Value> {
    let mut trials: Vec<PathBuf> =
        std::fs::read_dir(dir.join("trials")).ok()?.filter_map(Result::ok).map(|e| e.path()).collect();
    trials.sort();
    for trial in trials {
        let Ok(entries) = std::fs::read_dir(trial.join("sidecars")) else { continue };
        let mut files: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
        files.sort();
        if let Some(first) = files.first() {
            return read_json(first).ok();
        }
    }
    None
}

/// The `config:` block of a scenario YAML as a standalone document, text for
/// text (what the oracle's harness wrote to the config file).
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

fn op_of(label: &str) -> &str {
    label.split('#').next().unwrap_or(label)
}

/// One phase's Rust and oracle entries in comparable form: the rule of the
/// WP24 whole-engine replay (`tests/replay_engine.rs`, `comparable`).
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

/// Compare one phase per camera and for the system/interfaces; the number of
/// oracle entries matched, or the first difference.
fn compare_phase(label: &str, rust: &[OpEntry], oracle: &[Value], serials: &[String]) -> Result<usize, String> {
    let mut matched = 0;
    let mut scopes: Vec<Option<String>> = serials.iter().map(|s| Some(format!("cam:{s}"))).collect();
    scopes.push(None);
    for scope in scopes {
        let in_scope = |s: &str| match &scope {
            Some(scope) => s == scope,
            None => !s.starts_with("cam:"),
        };
        let mine: Vec<OpEntry> = rust.iter().filter(|e| in_scope(&e.scope)).cloned().collect();
        let theirs: Vec<Value> =
            oracle.iter().filter(|e| in_scope(e["scope"].as_str().unwrap_or(""))).cloned().collect();
        let (mine, theirs) = comparable(label, &mine, &theirs);
        diff_oracle_log(&mine, &theirs)
            .map_err(|e| format!("{label} {}: {e}", scope.as_deref().unwrap_or("system/interface")))?;
        matched += theirs.len();
    }
    Ok(matched)
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Free,
    Replay,
}

struct Args {
    fixture: PathBuf,
    out: PathBuf,
    mode: Mode,
    record: bool,
    traces: Option<PathBuf>,
    buffer_mode: BufferMode,
    /// Stop a trial that the scenario never stops after this many rows
    /// (hang-class continuous scenarios: `rust_expect.json` says "then stop").
    stop_unstopped_after_rows: Option<u64>,
    /// Remove the scripted camera drops (T7: the recorder drops instead).
    strip_drops: bool,
    /// Extra sink stalls: serial, items before the pause, the pause.
    sink_stalls: Vec<(String, u64, Duration)>,
    /// The arena sizing and refusal-run parameters.
    buffer_params: BufferParams,
    /// Replay a parity trace on a production engine (T1(b)).
    expand_zero_runs: bool,
    /// What the memory probe reports as available.
    memory_bytes: u64,
}

fn parse_sink_stall(text: &str) -> Result<(String, u64, Duration), String> {
    let bad = || format!("--sink-stall {text}: expected SERIAL:AFTER_ITEMS:SECONDS");
    let mut parts = text.split(':');
    let (Some(serial), Some(after), Some(seconds), None) = (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(bad());
    };
    let after = after.parse::<u64>().map_err(|_| bad())?;
    let seconds = seconds.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= 0.0).ok_or_else(bad)?;
    Ok((serial.to_owned(), after, Duration::from_secs_f64(seconds)))
}

fn parse_buffer_params(text: &str, params: &mut BufferParams) -> Result<(), String> {
    for pair in text.split(',').filter(|p| !p.is_empty()) {
        let (key, value) = pair.split_once('=').ok_or_else(|| format!("--buffer-params {pair}: expected KEY=VALUE"))?;
        let number = value.parse::<f64>().map_err(|e| format!("--buffer-params {pair}: {e}"))?;
        match key {
            "slack_seconds" => params.slack_seconds = number,
            "min_slack_seconds" => params.min_slack_seconds = number,
            "hysteresis_s" => params.hysteresis_s = number,
            "lag_max_s" => params.lag_max_s = number,
            "pixel_fraction" => params.pixel_fraction = number,
            "headroom_bytes" => {
                params.headroom_bytes = value.parse::<u64>().map_err(|e| format!("--buffer-params {pair}: {e}"))?;
            }
            "spare_slabs" => {
                params.spare_slabs = value.parse::<u32>().map_err(|e| format!("--buffer-params {pair}: {e}"))?;
            }
            other => return Err(format!("--buffer-params: unknown key {other}")),
        }
    }
    Ok(())
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut out = None;
    let mut mode = None;
    let mut record = false;
    let mut traces = None;
    let mut buffer_mode = BufferMode::Parity;
    let mut stop_unstopped_after_rows = None;
    let mut strip_drops = false;
    let mut expand_zero_runs = false;
    let mut memory_bytes = 64 << 30;
    let mut sink_stalls = Vec::new();
    let mut buffer_params = BufferParams::default();
    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        let mut value = |name: &str| argv.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--fixture" => fixture = Some(PathBuf::from(value("--fixture")?)),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--traces" => traces = Some(PathBuf::from(value("--traces")?)),
            "--record" => record = true,
            "--strip-drops" => strip_drops = true,
            "--expand-zero-runs" => expand_zero_runs = true,
            "--memory-bytes" => {
                let text = value("--memory-bytes")?;
                memory_bytes = text.parse::<u64>().map_err(|e| format!("--memory-bytes {text}: {e}"))?;
            }
            "--sink-stall" => sink_stalls.push(parse_sink_stall(&value("--sink-stall")?)?),
            "--buffer-params" => parse_buffer_params(&value("--buffer-params")?, &mut buffer_params)?,
            "--stop-unstopped-after-rows" => {
                let text = value("--stop-unstopped-after-rows")?;
                stop_unstopped_after_rows = Some(text.parse::<u64>().map_err(|e| format!("{text}: {e}"))?);
            }
            "--mode" => {
                mode = Some(match value("--mode")?.as_str() {
                    "free" => Mode::Free,
                    "replay" => Mode::Replay,
                    other => return Err(format!("unknown mode {other}")),
                });
            }
            "--buffer-mode" => {
                buffer_mode = match value("--buffer-mode")?.as_str() {
                    "parity" => BufferMode::Parity,
                    "production" => BufferMode::Production,
                    other => return Err(format!("unknown buffer mode {other}")),
                };
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        fixture: fixture.ok_or("--fixture is required")?,
        out: out.ok_or("--out is required")?,
        mode: mode.ok_or("--mode is required")?,
        record,
        traces,
        buffer_mode,
        stop_unstopped_after_rows,
        strip_drops,
        sink_stalls,
        buffer_params,
        expand_zero_runs,
        memory_bytes,
    })
}

#[allow(clippy::too_many_lines)]
fn run(args: &Args) -> Result<Value, String> {
    let dir = &args.fixture;
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut document = read_json(&dir.join("scenario.json"))?;
    if args.strip_drops {
        let cameras = document.pointer_mut("/rig/cameras").and_then(Value::as_array_mut);
        for camera in cameras.into_iter().flatten() {
            if let Some(events) = camera.get_mut("events").and_then(Value::as_array_mut) {
                events.retain(|event| event["kind"] != "drop");
            }
        }
    }
    let scenario = Scenario::from_json(document.clone()).map_err(|e| format!("scenario: {e}"))?;
    let golden_steps = read_json(&dir.join("steps.json")).unwrap_or(json!([]));
    let manifest = read_json(&dir.join("MANIFEST.json"))?;
    let harness_ext = manifest.get("harness").cloned().unwrap_or(Value::Null);
    let global = read_jsonl(&dir.join("nodeops/global.jsonl")).unwrap_or_default();
    let scenarios_dir = dir.join("../../scenarios");
    let sidecar_fault: Option<String> = document
        .get("faults")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|fault| fault["path_suffix"] == ".json")
        .and_then(|fault| fault["errno"].as_str())
        .map(str::to_owned);
    let replay = args.mode == Mode::Replay;

    std::fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let work = args.out.join("work");
    std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    let root = work.to_string_lossy().into_owned();

    let rig_options = if replay { RigOptions::unpaced() } else { RigOptions::default() };
    let rig = ScriptedRig::with_options(&scenario.rig, &rig_options).map_err(|e| format!("rig: {e}"))?;
    rig.oplog().set_phase("construct");
    let bus = Arc::new(HookBus::default());
    let clock = Arc::new(SimClock {
        start: Instant::now(),
        scale: if replay { 0.0 } else { 0.01 },
        sleeps: Mutex::new(Vec::new()),
    });
    let sched = Arc::new(SimSched {
        replays: Mutex::new(VecDeque::new()),
        current: Mutex::new(None),
        problems: Mutex::new(Vec::new()),
        live: LiveSchedSource::new(clock.clone()),
        oplog: rig.oplog(),
        tap: Mutex::new(None),
        expand_zero_runs: args.expand_zero_runs,
    });
    if args.record {
        sched.live.set_recording(Some(RecordOptions { scenario: Some(name.clone()), ..RecordOptions::default() }));
    }
    let sinks = Arc::new(RecSinks::default());
    let monitors = Arc::new(SimMonitors { present: AtomicBool::new(true) });
    let mut faults = SimFaults::default();
    for entry in harness_ext.get("acq_put_raise").and_then(Value::as_array).into_iter().flatten() {
        if let (Some(serial), Some(at)) = (entry["serial"].as_str(), entry["at_put"].as_u64()) {
            faults.put_raise.insert(serial.to_owned(), at);
        }
    }
    for entry in harness_ext.get("release_raise").and_then(Value::as_array).into_iter().flatten() {
        if let (Some(serial), Some(at)) = (entry["serial"].as_str(), entry["at_release"].as_u64()) {
            faults.release_raise.insert(serial.to_owned(), at);
        }
    }
    for stall in harness_ext.get("sink_stall").and_then(Value::as_array).into_iter().flatten() {
        if stall["queue"] == "image" {
            // Under replay the pause only has to create the backlog; live it
            // is the scenario's own duration.
            let seconds = if replay { 0.3 } else { stall["seconds"].as_f64().unwrap_or(0.3) };
            if let (Some(serial), Some(after)) = (stall["serial"].as_str(), stall["after_items"].as_u64()) {
                sinks.stall.lock().insert(serial.to_owned(), (after, Duration::from_secs_f64(seconds)));
            }
        }
    }
    for (serial, after, pause) in &args.sink_stalls {
        sinks.stall.lock().insert(serial.clone(), (*after, *pause));
    }
    for entry in harness_ext.get("precreate").and_then(Value::as_array).into_iter().flatten() {
        // The oracle harness made this camera's video path a directory.
        if let Some(serial) = entry["path"].as_str().and_then(|p| p.rsplit('.').nth(1)) {
            sinks.fail.lock().insert(serial.to_owned());
        }
    }
    let factory_rig = rig.clone();
    let deps = EngineDeps {
        spin: Arc::new(move || Ok(Counted(factory_rig.system()))),
        bus: bus.clone(),
        console: Arc::new(QuietConsole(CaptureConsole::new())),
        clock: clock.clone(),
        sched: sched.clone(),
        sinks: sinks.clone(),
        encoder_host: Host {
            encoder: EncoderSetting::Cpu,
            codec: Codec::H265,
            nvenc: None,
            vaapi_fps: None,
            cpu: CpuCapacity { h265: 10_000.0, h264: 10_000.0, mp4v: 10_000.0 },
            headroom: 1.3,
        },
        memory: Arc::new(FixedMemory::new(args.memory_bytes)),
        monitors: monitors.clone(),
        net: Arc::new(SimNet {
            interface: harness_ext.pointer("/env/NETWORK_INTERFACE").and_then(Value::as_str).map(str::to_owned),
        }),
        policy: Some(Arc::clone(rig.policy())),
        options: EngineOptions {
            buffer_mode: args.buffer_mode,
            buffer_params: args.buffer_params,
            grab_timeout: GrabTimeout::After(Duration::from_millis(20)),
            system_info: golden_first_sidecar(dir).as_ref().and_then(system_info_of),
            ..EngineOptions::default()
        },
    };
    let engine: Engine<Counted<ScriptedSpin>> = Engine::new(deps).map_err(|e| format!("engine: {e:?}"))?;
    engine.set_grab_fault_plan(Some(Arc::new(faults)));
    if let Some(salt) = document.get("salt").and_then(Value::as_str) {
        engine.set_salt(salt);
    }

    let mut steps_out = Vec::new();
    let mut verdict = Map::new();
    let mut trial_counter = 0u64;
    let mut problems: Vec<String> = Vec::new();
    for (index, step) in scenario.steps.iter().enumerate() {
        let op = step["op"].as_str().unwrap_or("");
        let golden = golden_steps.get(index).cloned().unwrap_or(Value::Null);
        let label = format!("{op}#{index}");
        rig.oplog().set_phase(&label);
        let mut compare_log = true;
        let mut entry = json!({"step": index, "op": op});
        let merge = |entry: &mut Value, more: Value| {
            if let (Some(a), Some(b)) = (entry.as_object_mut(), more.as_object()) {
                a.extend(b.clone());
            }
        };
        match op {
            "configure" => {
                if let Some(list) = step.get("excluded_serials").and_then(Value::as_array) {
                    let excluded: BTreeSet<String> =
                        list.iter().filter_map(Value::as_str).map(str::to_owned).collect();
                    engine.set_excluded_serials(&excluded);
                }
                let mut request = ConfigureRequest::default();
                if let Some(file) = document.get("config_file").and_then(Value::as_str) {
                    request.config_file = Some(scenarios_dir.join(file));
                } else if let Some(num_cams) = document.get("num_cams").and_then(Value::as_u64) {
                    request.num_cams = u32::try_from(num_cams).ok();
                } else {
                    let yaml = scenarios_dir.join(format!("{name}.yaml"));
                    let text = std::fs::read_to_string(&yaml).map_err(|e| format!("{}: {e}", yaml.display()))?;
                    let block = config_block(&text).ok_or_else(|| format!("{name}: no config block"))?;
                    let path = work.join("config.yaml");
                    write_text(&path, &block)?;
                    request.config_file = Some(path);
                }
                if let Some(trigger) = step.get("trigger").and_then(Value::as_bool) {
                    request.trigger = trigger;
                }
                let result = engine.configure(&request);
                merge(&mut entry, step_result(&result, |_| Value::Null, &root));
                // Compared by the configure tests (WP21), whose log rules are
                // private to that module.
                compare_log = false;
            }
            "camera_status" => {
                let result = engine.camera_status();
                merge(
                    &mut entry,
                    step_result(
                        &result,
                        |status| {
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
                        },
                        &root,
                    ),
                );
            }
            "start" | "validate_sync" => {
                let trial = golden.get("trial").and_then(Value::as_u64).unwrap_or(trial_counter);
                trial_counter = trial + 1;
                let trial_out = args.out.join("trials").join(trial.to_string());
                if replay {
                    let text = match &args.traces {
                        Some(traces) => {
                            let file = traces.join("trials").join(trial.to_string()).join("trace.json");
                            file.is_file().then(|| std::fs::read_to_string(&file)).transpose().map_err(|e| e.to_string())?
                        }
                        None => {
                            let file = dir.join("trials").join(trial.to_string()).join("trace.json.gz");
                            file.is_file().then(|| read_gz(&file)).transpose()?
                        }
                    };
                    if let Some(text) = text {
                        let mut trace = Trace::from_json_str(&text).map_err(|e| format!("trace: {e}"))?;
                        monitors.present.store(text.contains("\"monitor_snapshots\""), Ordering::SeqCst);
                        // K28: `line3: SerialOn` without chunk data (see the
                        // WP24 replay test): items carry no serial fields.
                        trace.serial_enabled = trace.serial_enabled && trace.chunk_data;
                        let inner = ReplaySched::new(&trace).map_err(|e| format!("trace: {e}"))?;
                        sched.replays.lock().push_back(Arc::new(GatedReplay { inner, end_put: AtomicBool::new(false) }));
                    }
                }
                bus.progress.store(0, Ordering::SeqCst);
                sinks.log.lock().clear();
                *sched.tap.lock() = None;
                // Interventions: `during` actions and `stop_after_rows` fire
                // on the progress callback, `stop_after_s` on a timer. Under
                // replay the stop comes from the trace; only the status polls
                // (which make node-op entries) are run.
                let mut during: Vec<Value> = step.get("during").and_then(Value::as_array).cloned().unwrap_or_default();
                if let Some(extra) = harness_ext.pointer(&format!("/during/{index}")).and_then(Value::as_array) {
                    during.extend(extra.iter().cloned());
                }
                if let Some(rows) = step.get("stop_after_rows").and_then(Value::as_u64) {
                    during.push(json!({"op": "stop", "after_rows": rows}));
                }
                let unstopped = step.get("stop_after_s").is_none() && !during.iter().any(|a| a["op"] == "stop");
                if let Some(rows) = args.stop_unstopped_after_rows.filter(|_| unstopped && op == "start") {
                    during.push(json!({"op": "stop", "after_rows": rows}));
                }
                if replay && args.traces.is_none() {
                    // An oracle trace carries the stop itself (Python's
                    // aligner sets the stop frame).
                    during.retain(|a| a["op"] == "camera_status");
                } else if let Some(traces) = args.traces.as_ref().filter(|_| replay) {
                    // Self-replay: the Rust stop handler (DV2) reads the stop
                    // latch outside `Sched`, so the stop request is made
                    // again; a timed stop is made at the live run's last row.
                    during.retain(|a| a["op"] == "camera_status" || a["op"] == "stop");
                    if step.get("stop_after_s").is_some() {
                        let live = read_json(&traces.join("trials").join(trial.to_string()).join("trial.json"))?;
                        during.push(json!({"op": "stop", "after_rows": live["rows"].as_u64().unwrap_or(0)}));
                    }
                }
                let workers: Arc<Mutex<Vec<std::thread::JoinHandle<()>>>> = Arc::default();
                if !during.is_empty() {
                    if during.iter().any(|a| a["op"] == "camera_status") {
                        compare_log = false;
                    }
                    let (hook_engine, hook_rig, hook_workers) = (engine.clone(), rig.clone(), Arc::clone(&workers));
                    *bus.hook.lock() = Some(Box::new(move |count| {
                        for action in during.iter().filter(|a| a["after_rows"].as_u64() == Some(count as u64)) {
                            match action["op"].as_str() {
                                Some("stop") => hook_engine.stop_acquisition(),
                                Some("camera_status") => {
                                    let engine = hook_engine.clone();
                                    hook_workers.lock().push(std::thread::spawn(move || {
                                        let _ = engine.camera_status();
                                    }));
                                }
                                _ => {
                                    let _ = hook_rig.apply_intervention(action);
                                }
                            }
                        }
                    }));
                }
                let done = Arc::new(AtomicBool::new(false));
                let stopper = step.get("stop_after_s").and_then(Value::as_f64).filter(|_| !replay).map(|after| {
                    let (engine, done) = (engine.clone(), Arc::clone(&done));
                    std::thread::spawn(move || {
                        let deadline = Instant::now() + Duration::from_secs_f64(after);
                        while Instant::now() < deadline && !done.load(Ordering::SeqCst) {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        if !done.load(Ordering::SeqCst) {
                            engine.stop_acquisition();
                        }
                    })
                });
                let mut rec_dir: Option<PathBuf> = None;
                let mut full_link: Option<PathBuf> = None;
                let outcome: Result<TrialOutcome, EngineError> = if op == "start" {
                    let mut request = TrialRequest {
                        max_frames: step.get("max_frames").and_then(Value::as_i64).unwrap_or(20),
                        ..TrialRequest::default()
                    };
                    if step.get("record").and_then(Value::as_bool).unwrap_or(true) {
                        let sub = step.get("recording_dir").and_then(Value::as_str).unwrap_or("rec");
                        let default_name = format!("trial{trial}_20260101_120000");
                        let rec_name = step.get("recording_name").and_then(Value::as_str).unwrap_or(&default_name);
                        let path = work.join(sub).join(rec_name);
                        // The scenario's injected sidecar fault (`faults`, DV19),
                        // as the WP24 engine test produces it: ENOENT by a
                        // recording directory that does not exist, ENOSPC by
                        // a sidecar path that is a link to /dev/full.
                        match sidecar_fault.as_deref() {
                            None => {
                                if step.get("recording_dir").is_none() {
                                    std::fs::create_dir_all(work.join(sub)).map_err(|e| e.to_string())?;
                                }
                            }
                            Some("ENOENT") => {}
                            Some("ENOSPC") => {
                                std::fs::create_dir_all(work.join(sub)).map_err(|e| e.to_string())?;
                                let link = work.join(sub).join(format!("{rec_name}.json"));
                                std::os::unix::fs::symlink("/dev/full", &link).map_err(|e| e.to_string())?;
                                full_link = Some(link);
                            }
                            Some(other) => return Err(format!("step {index}: unsupported sidecar fault {other}")),
                        }
                        rec_dir = Some(work.join(sub));
                        request.recording_path = Some(path);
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
                    let outcome = engine.run_trial(&request, None);
                    let as_records = outcome.clone().and_then(|o| match o.failure {
                        Some(failure) => Err(failure),
                        None => Ok(o.records),
                    });
                    merge(&mut entry, step_result(&as_records, |r| json!({"records": records_json(r, &root)}), &root));
                    outcome
                } else {
                    let n_frames = step.get("n_frames").and_then(Value::as_i64).unwrap_or(100);
                    let threshold = step.get("timespread_threshold_ms").and_then(Value::as_f64).unwrap_or(5.0);
                    let result = engine.validate_sync(n_frames, threshold);
                    let dict = |items: Vec<(String, Value)>| Value::Object(items.into_iter().collect());
                    merge(
                        &mut entry,
                        step_result(
                            &result,
                            |v| {
                                json!({
                                    "passed": v.passed,
                                    "n_frames": v.n_frames,
                                    "max_timespread_ms": v.max_timespread_ms,
                                    "timespread_alert_count": v.timespread_alert_count,
                                    "ptp_offsets": dict(v.ptp_offsets.iter().map(|(s, o)| (s.clone(), json!(o))).collect()),
                                    "camera_temperatures": dict(
                                        v.camera_temperatures.iter().map(|(s, t)| (s.clone(), json!(t))).collect()),
                                })
                            },
                            &root,
                        ),
                    );
                    engine.last_trial_outcome().ok_or_else(|| EngineError::runtime("no trial ran"))
                };
                if let Some(link) = full_link {
                    // Never read: it is /dev/full.
                    std::fs::remove_file(&link).map_err(|e| format!("{}: {e}", link.display()))?;
                }
                done.store(true, Ordering::SeqCst);
                if let Some(stopper) = stopper {
                    let _ = stopper.join();
                }
                *bus.hook.lock() = None;
                for worker in std::mem::take(&mut *workers.lock()) {
                    let _ = worker.join();
                }
                problems.extend(std::mem::take(&mut *sched.problems.lock()).into_iter().map(|p| format!("{label}: {p}")));
                merge(&mut entry, json!({"trial": trial}));

                // The trial directory.
                let mut sidecars = Vec::new();
                if let Some(rec_dir) = &rec_dir {
                    let mut files: Vec<String> = std::fs::read_dir(rec_dir)
                        .map(|entries| {
                            entries
                                .filter_map(Result::ok)
                                .map(|e| e.file_name().to_string_lossy().into_owned())
                                .filter(|f| f.ends_with(".json"))
                                .collect()
                        })
                        .unwrap_or_default();
                    files.sort();
                    for file in files {
                        let from = rec_dir.join(&file);
                        let bytes = std::fs::read(&from).map_err(|e| format!("{file}: {e}"))?;
                        let to = trial_out.join("sidecars").join(&file);
                        std::fs::create_dir_all(trial_out.join("sidecars")).map_err(|e| e.to_string())?;
                        std::fs::write(&to, bytes).map_err(|e| format!("{}: {e}", to.display()))?;
                        std::fs::remove_file(&from).ok();
                        sidecars.push(file);
                    }
                }
                let lanes = sinks.log.lock().clone();
                let mut trial_doc = json!({
                    "trial": trial, "step": index, "op": op, "recording": rec_dir.is_some(),
                    "sidecars": sidecars, "rows": bus.progress.load(Ordering::SeqCst),
                    "buffer_mode": if args.buffer_mode == BufferMode::Parity { "parity" } else { "production" },
                });
                if let Ok(outcome) = &outcome {
                    if outcome.failure.is_none() && op == "start" {
                        write_json(&trial_out.join("records.json"), &records_json(&outcome.records, &root))?;
                    }
                    for serial in &outcome.cam_serials {
                        let items = lanes.get(serial).cloned().unwrap_or_default();
                        if rec_dir.is_some() {
                            let queue: Vec<Value> = items
                                .iter()
                                .map(|(_, code, zero)| match (zero, code) {
                                    (true, _) => Value::Null,
                                    (false, Some(code)) => json!(code),
                                    (false, None) => json!("undecodable"),
                                })
                                .collect();
                            write_text(
                                &trial_out.join(format!("image_queue/{serial}.json")),
                                &(serde_json::to_string(&queue).map_err(|e| e.to_string())? + "\n"),
                            )?;
                        }
                    }
                    let per_cam = |f: &dyn Fn(usize) -> Value| -> Value {
                        Value::Object(outcome.cam_serials.iter().enumerate().map(|(i, s)| (s.clone(), f(i))).collect())
                    };
                    merge(
                        &mut trial_doc,
                        json!({
                            "cam_serials": outcome.cam_serials,
                            "aborted_cameras": outcome.aborted_cameras,
                            "timespread_alerts": {
                                "count": outcome.timespread_alerts.count,
                                "first_frame": outcome.timespread_alerts.first_frame,
                                "last_frame": outcome.timespread_alerts.last_frame,
                                "max_spread_ms": outcome.timespread_alerts.max_spread_ms,
                            },
                            // I3/I7 inputs: what each lane received and wrote.
                            "lane_items": per_cam(&|i| json!(lanes.get(&outcome.cam_serials[i]).map_or(0, Vec::len))),
                            "lane_frames_pushed": per_cam(&|i| json!(outcome.lanes.get(i).and_then(|l| l.as_ref()).map(|l| l.frames_pushed))),
                            "lane_frames_written": per_cam(&|i| json!(outcome.lanes.get(i).and_then(|l| l.as_ref()).map(|l| l.frames_written))),
                            "lane_truncated": per_cam(&|i| json!(outcome.lanes.get(i).and_then(|l| l.as_ref()).map(|l| l.truncated))),
                            "sink_dropped": per_cam(&|i| json!(outcome.sink_dropped.get(i))),
                            "grab_exits": per_cam(&|i| json!(outcome.grab_exits.get(i).map(|e| format!("{e:?}")))),
                            "aligner_end": format!("{:?}", outcome.aligner_end),
                            "stop_failures": outcome.stop_failures,
                        }),
                    );
                }
                if let Some(tap) = sched.tap.lock().take() {
                    // I6 judges engine code only: a recording or replaying
                    // `Sched` allocates on the grab threads by design.
                    let judged = if replay {
                        Err("the trial replayed a trace")
                    } else if args.record {
                        Err("the trial recorded its trace")
                    } else {
                        Ok(())
                    };
                    let (audit, drop_log) = grab_audit(&tap, &rig.oplog().snapshot(), &label, judged);
                    write_text(
                        &trial_out.join("grab_audit.json"),
                        &(serde_json::to_string(&audit).map_err(|e| e.to_string())? + "\n"),
                    )?;
                    write_json(&trial_out.join("drop_log.json"), &drop_log)?;
                }
                if args.record {
                    if let Some(trace) = sched.live.take_trace() {
                        write_text(&trial_out.join("trace.json"), &trace.to_json_string())?;
                        merge(&mut trial_doc, json!({"trace_events": trace.events.len()}));
                    }
                }
                write_json(&trial_out.join("trial.json"), &trial_doc)?;
            }
            "close" => merge(&mut entry, step_result(&engine.close(), |()| Value::Null, &root)),
            "reset_cameras" => {
                merge(&mut entry, step_result(&engine.reset_cameras(), |()| Value::Null, &root));
                compare_log = false;
            }
            "restore_defaults" => {
                let serial = match &step["serial"] {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                merge(&mut entry, step_result(&engine.restore_camera_defaults(&serial), |()| Value::Null, &root));
            }
            "force_ip" => {
                let mut request = ForceIpRequest::new(step["mac"].as_str().unwrap_or(""));
                request.ip = step.get("ip").and_then(Value::as_str).map(str::to_owned);
                request.mask = step.get("mask").and_then(Value::as_str).map(str::to_owned);
                if let Some(gateway) = step.get("gateway").and_then(Value::as_str) {
                    gateway.clone_into(&mut request.gateway);
                }
                request.settle_seconds = step.get("settle_seconds").and_then(Value::as_f64).unwrap_or(0.05);
                if let Some(octet) = step.get("start_octet").and_then(Value::as_u64) {
                    request.start_octet = u8::try_from(octet).map_err(|e| e.to_string())?;
                }
                let result = engine.force_camera_ip(&request);
                merge(&mut entry, step_result(&result, |o| json!({"mac": o.mac, "ip": o.ip}), &root));
            }
            "set_salt" => {
                engine.set_salt(step["salt"].as_str().unwrap_or(""));
                compare_log = false;
            }
            "stop" => {
                engine.stop_acquisition();
                compare_log = false;
            }
            "kill_camera" | "remove_camera" | "restore_camera" => {
                rig.apply_intervention(step).map_err(|e| format!("step {index} ({op}): {e}"))?;
                compare_log = false;
            }
            "enumerate" => {
                let flag = |key: &str| step.get(key).and_then(Value::as_bool).unwrap_or(true);
                let spin = rig.system();
                let discover = Discover {
                    scope: DiscoverScope::System,
                    update_interfaces: flag("update_interfaces"),
                    update_cameras: flag("update_cameras"),
                };
                drop(spin.cameras(discover).map_err(|e| e.to_string())?);
                spin.release_instance().map_err(|e| e.to_string())?;
                compare_log = false;
            }
            other => return Err(format!("step {index}: unknown scenario op {other}")),
        }
        if compare_log {
            let rust: Vec<OpEntry> = rig.oplog().snapshot().into_iter().filter(|e| *e.phase == *label).collect();
            let oracle: Vec<Value> = global.iter().filter(|e| e["phase"] == label.as_str()).cloned().collect();
            let result = match compare_phase(&label, &rust, &oracle, rig.serials()) {
                Ok(matched) => json!({"equal": true, "oracle_entries": matched}),
                Err(difference) => json!({"equal": false, "difference": difference}),
            };
            verdict.insert(label.clone(), result);
        } else {
            verdict.insert(label.clone(), json!({"equal": null, "skipped": "not compared in this harness"}));
        }
        steps_out.push(entry);
    }

    // Run-level artifacts.
    write_json(&args.out.join("steps.json"), &Value::Array(steps_out))?;
    let mut status = Vec::new();
    let mut diagnostics = Vec::new();
    for event in bus.record.events() {
        match event {
            BusEvent::Status(StatusEvent { status: s, progress: None }) => status.push(json!({"kind": "status", "status": s})),
            BusEvent::Status(StatusEvent { status: s, progress: Some(p) }) => {
                status.push(json!({"kind": "progress", "status": s, "progress": p}));
            }
            BusEvent::Diagnostic(envelope) => diagnostics.push(envelope_json(&envelope, &root)),
        }
    }
    write_text(&args.out.join("status.json"), &(serde_json::to_string(&status).map_err(|e| e.to_string())? + "\n"))?;
    write_json(&args.out.join("diagnostics.json"), &Value::Array(diagnostics))?;

    // Node-op sub-logs: the Rust log as recorded (seq and thread dropped),
    // and per-camera grab-loop call counts (E1-R under replay).
    let log = rig.oplog().snapshot();
    let mut grab_counts = Map::new();
    let mut grab_ok_counts = Map::new();
    for serial in rig.serials() {
        let scope = format!("cam:{serial}");
        let mut cst = String::new();
        let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
        // Calls that returned: a live run also makes grab calls that time
        // out (DV3), whose number depends on pacing, not on `Sched`.
        let mut ok_counts: BTreeMap<&str, u64> = BTreeMap::new();
        for entry in log.iter().filter(|e| *e.scope == *scope) {
            if entry.part == Part::Grab {
                *counts.entry(entry.op).or_default() += 1;
                if entry.error.is_none() {
                    *ok_counts.entry(entry.op).or_default() += 1;
                }
            } else {
                let mut value = entry.to_json();
                if let Some(map) = value.as_object_mut() {
                    map.remove("seq");
                    map.remove("thread");
                }
                cst.push_str(&serde_json::to_string(&value).map_err(|e| e.to_string())?);
                cst.push('\n');
            }
        }
        write_text(&args.out.join(format!("nodeops/{serial}.cst.rust.jsonl")), &cst)?;
        grab_counts.insert(serial.clone(), json!(counts));
        grab_ok_counts.insert(serial.clone(), json!(ok_counts));
    }
    write_json(&args.out.join("nodeops/grab_counts.json"), &Value::Object(grab_counts))?;
    write_json(&args.out.join("nodeops/grab_ok_counts.json"), &Value::Object(grab_ok_counts))?;
    write_json(&args.out.join("nodeops/verdict.json"), &Value::Object(verdict))?;

    let status_now = engine.status();
    drop(engine);
    let balance = rig.handle_balance();
    std::fs::remove_dir_all(&work).ok();
    Ok(json!({
        "scenario": name,
        "mode": if replay { "replay" } else { "free" },
        "recorded": args.record,
        "final_status": status_now,
        "handle_balance_zero": balance.is_zero(),
        "handle_balance": format!("{balance:?}"),
        "problems": problems,
        "sleeps_requested_s": clock.sleeps.lock().clone(),
    }))
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("sim_engine: {error}");
            eprintln!(
                "usage: sim_engine --fixture DIR --out DIR --mode free|replay [--record] [--traces DIR] \
                 [--buffer-mode parity|production] [--stop-unstopped-after-rows N] [--strip-drops] \
                 [--sink-stall SERIAL:AFTER_ITEMS:SECONDS]... [--buffer-params KEY=VALUE[,KEY=VALUE]...] \
                 [--memory-bytes N] [--expand-zero-runs]"
            );
            std::process::exit(2);
        }
    };
    LOCATE_ALLOCATIONS.store(args.mode != Mode::Replay && !args.record, Ordering::Relaxed);
    let outcome = match run(&args) {
        Ok(summary) => json!({"kind": "completed", "summary": summary}),
        Err(error) => json!({"kind": "harness_error", "error": error}),
    };
    let failed = outcome["kind"] != "completed";
    if let Err(error) = write_json(&args.out.join("outcome.json"), &outcome) {
        eprintln!("sim_engine: {error}");
        std::process::exit(2);
    }
    println!("{outcome}");
    std::process::exit(i32::from(failed));
}
