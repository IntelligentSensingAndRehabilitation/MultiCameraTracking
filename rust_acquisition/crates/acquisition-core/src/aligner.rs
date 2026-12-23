//! The aligner: the port of `process_synchronized_metadata` (`fra:1990-2150`,
//! plan Appendix D.5, B-37 ... B-48). Work package WP23.
//!
//! One aligner thread runs per trial. It takes one metadata item from every
//! camera's channel, forms a synchronized row, and hands the row to the JSON
//! writer and the preview:
//!
//! ```text
//!  grab-{serial} ──MetaItem──► metadata channel ─┐
//!  grab-{serial} ──MetaItem──► metadata channel ─┼─► aligner ──JsonItem::Row──► json-writer
//!  ...                                           ┘      ├──► progress (status bus)
//!                                                       └──► preview row
//! ```
//!
//! # Equivalence with Python
//!
//! Everything in a row that depends on how the threads interleaved
//! (`queue_depths`, `sync_wait_cycles`, `sync_bottleneck_cameras`, the row a
//! stop lands on, plan Appendix A.4 "E1-R") is read through [`Sched`], one
//! call per observation Python makes, in Python's order. Replaying a trace of
//! the Python oracle through this module and [`crate::sidecar::Writer`]
//! therefore gives the oracle's sidecar bytes and records
//! (`tests/replay_aligner.rs`). The statement-by-statement mapping is
//! `rust_acquisition/docs/TRACE.md` §4.2.
//!
//! Quirks kept on purpose:
//!
//! * **K30:** the aligner polls every 100 ms ([`ALIGNER_POLL`]) while any
//!   channel is empty, and `sync_wait_cycles` counts those polls.
//! * **Two `empty()` scans:** the first decides whether the iteration waits;
//!   the second, an independent read, is what becomes
//!   `sync_bottleneck_cameras` and a timeout event's `empty_cameras`.
//! * **K6:** in continuous mode `frame_idx` restarts every segment while
//!   `stop_frame` is global, so after the first segment a stop ends the
//!   aligner only when a grab thread's end marker reaches it
//!   ([`AlignerEnd::EndItem`]).
//! * **K7:** `frame_idx` in PTP-jump events, timeout events and timespread
//!   alerts is segment-relative.
//! * **K2:** the row constants (`exposure_times` etc.) are added by the
//!   sidecar writer, not here.
//! * **K28:** `serial_enabled` without `chunk_data` kills Python's aligner on
//!   the first row (`KeyError: 'frame_count'`); see [`AlignerDeath`].
//! * **K34:** a row in which every camera is a placeholder gives an empty
//!   preview tuple; [`SlotPreview`] turns it into a no-op.
//!
//! # What Rust adds (queue pass, QA §4.10; none changes normal-operation bytes)
//!
//! * **Exit protocol.** On every exit (natural end, stop, K6, stop liveness,
//!   panic) the aligner publishes [`AlignerState::has_exited`] with its final
//!   `frame_counter`, drops the metadata receivers through
//!   [`Sched::aligner_exit`] (blocked grab threads then see
//!   `MetaPutOutcome::Closed` and keep recording, K46), and clears every
//!   preview slot.
//! * **DV25 stop liveness.** Once the stop frame is set, the aligner keeps its
//!   own timer, independent of `diagnostics_level`. When it has waited
//!   [`AlignerConfig::stop_liveness`] and every camera whose channel is empty
//!   has had no completed grab for that long, it sets the epoch-tagged
//!   [`CamAbort`] of **those cameras only** and exits. Python hangs here
//!   (K45). Python's `sync_timeout_events` entry is still written only at
//!   `diagnostics_level >= 1`.
//! * **Timed JSON send.** The send to the JSON channel is a 100 ms loop that
//!   gives up only on the process-level [`HardAbort`].
//!
//! # Deferred (plan §14)
//!
//! DV25b (a silent camera after the aligner has died) and DV2 (the stop
//! handler setting the stop frame for a dead aligner) belong to the watchdog
//! and the engine. They read [`AlignerState::has_exited`] and
//! [`AlignerState::exit`]; nothing else is needed from this module.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use pycompat::pyjson::{PyInt, PyValue};
use pycompat::pyround::round_ndigits;

use crate::clock::Clock;
use crate::console::{line, Console};
use crate::engine_handle::{PreviewFrame, PreviewSink, StatusBus, StatusEvent};
use crate::sched::{AlignerExit, CamIdx, JsonItem, LateKey, MonoSite, Sched, SchedValue};
use crate::sidecar::{JumpDirection, PtpJumpEvent};
use crate::types::{CamAbort, FrameMeta, HardAbort, MetaItem, SegTag, SerialMsg, SyncedRow};

/// K30: how long the aligner sleeps when a metadata channel is empty
/// (`time.sleep(0.1)`, `fra:2040`). `sync_wait_cycles` counts these sleeps.
pub const ALIGNER_POLL: Duration = Duration::from_millis(100);

/// How long one attempt to put a row on the JSON channel may block before the
/// aligner looks at the hard-abort latch and tries again.
pub const JSON_SEND_POLL: Duration = Duration::from_millis(100);

/// `cleanup_frames` (`fra:1993`): a stop lets this many more rows through.
pub const CLEANUP_FRAMES: u64 = 10;

/// Default of [`AlignerConfig::stop_liveness`] (QA §4.14, `stop_liveness_s`).
pub const DEFAULT_STOP_LIVENESS: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// What is fixed for one trial before the aligner starts.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignerConfig {
    /// Number of cameras: the length of `cam_serials`, the aligner's column
    /// order.
    pub cam_count: usize,
    /// Python's local `max_frames` after `max_frames = self.video_segment_len`
    /// (`fra:1597`): the trial length in max-frame mode, the segment length in
    /// continuous mode.
    pub max_frames: i64,
    /// `acquisition_type == "continuous"`.
    pub continuous: bool,
    /// `video_base_file is not None`: rows go to the JSON channel.
    pub recording: bool,
    /// `self.chunk_data` is truthy: rows carry `frame_id_abs`.
    pub chunk_data: bool,
    /// `self.serial_enabled`: rows carry `chunk_serial_data` and `serial_msg`.
    pub serial_enabled: bool,
    /// `diagnostics_level`: timeout events and timespread alerts exist only
    /// at level 1 and above.
    pub diagnostics_level: i64,
    /// `sync_timeout_s`: a wait longer than this appends a timeout event.
    pub sync_timeout_s: f64,
    /// `timespread_alert_threshold_ms`.
    pub timespread_alert_threshold_ms: f64,
    /// `self.acquisition_frame_rate`: the last camera's
    /// `AcquisitionFrameRate` (K10), the expected period of the PTP-jump rule.
    pub acquisition_frame_rate: f64,
    /// DV25: how long a stop waits for a camera that completes no grab before
    /// that camera is aborted. Not a Python setting.
    pub stop_liveness: Duration,
}

/// Why an [`Aligner`] could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlignerSetupError {
    /// A trial needs at least one camera (Python raises before the aligner
    /// exists, `fra:1543`).
    NoCameras,
    /// More cameras than a camera index can address.
    TooManyCameras(usize),
    /// [`AlignerDeps::cam_abort`] must hold one latch per camera.
    CamAbortCount { cameras: usize, latches: usize },
}

impl fmt::Display for AlignerSetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCameras => write!(f, "the aligner needs at least one camera"),
            Self::TooManyCameras(n) => write!(f, "{n} cameras exceed the camera index range"),
            Self::CamAbortCount { cameras, latches } => {
                write!(f, "{latches} camera-abort latches were given for {cameras} cameras")
            }
        }
    }
}

impl std::error::Error for AlignerSetupError {}

// ---------------------------------------------------------------------------
// Seams to the rest of the engine
// ---------------------------------------------------------------------------

/// `set_progress(progress)` (`fra:1033-1035`): the progress half of the status
/// callback. Called once per row, before the row is formed (B-42).
pub trait ProgressSink: Send + Sync {
    /// Publish `progress` (`frame_idx / max_frames`) with the current status.
    fn set_progress(&self, progress: f64);
}

/// `status_callback is None`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoProgress;

impl ProgressSink for NoProgress {
    fn set_progress(&self, _progress: f64) {}
}

/// A [`ProgressSink`] that publishes `(status, progress)` on a [`StatusBus`]
/// with a fixed status string. The status does not change while an aligner
/// runs (`start_acquisition` sets `Recording` before and `Idle` after).
pub struct BusProgress {
    bus: Arc<dyn StatusBus>,
    status: String,
}

impl BusProgress {
    /// Progress events for the given status (normally `"Recording"`).
    pub fn new(bus: Arc<dyn StatusBus>, status: impl Into<String>) -> Self {
        Self { bus, status: status.into() }
    }
}

impl fmt::Debug for BusProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BusProgress").field("status", &self.status).finish_non_exhaustive()
    }
}

impl ProgressSink for BusProgress {
    fn set_progress(&self, progress: f64) {
        self.bus.publish_status(StatusEvent { status: self.status.clone(), progress: Some(progress) });
    }
}

/// The running `SystemMonitor`, as the aligner uses it
/// (`get_latest_snapshot()`, `fra:2034`).
pub trait SnapshotSource: Send + Sync {
    /// The most recent snapshot, or `None` if the monitor has none yet.
    fn latest_snapshot(&self) -> Option<SchedValue>;
}

/// The per-camera latest-frame slots the grab threads fill while a preview is
/// active (plan §4.4 "Preview", DV13).
pub trait PreviewSlots: Send + Sync {
    /// The camera's most recent frame, if its slot holds one. Cloning the
    /// frame shares the slab; it does not copy pixels.
    fn latest(&self, cam: CamIdx) -> Option<PreviewFrame>;

    /// Empty every slot, releasing the slabs they lease. The aligner calls
    /// this on every exit, whether or not a preview client is connected, so a
    /// trial normally ends with no slab in use (QA §4.12).
    fn clear_all(&self);
}

/// No preview slots exist (a trial that can never have a preview).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoPreviewSlots;

impl PreviewSlots for NoPreviewSlots {
    fn latest(&self, _cam: CamIdx) -> Option<PreviewFrame> {
        None
    }

    fn clear_all(&self) {}
}

/// Python's `real_time_images` of one row, without the pixels: the cameras
/// that contributed a real frame, in `cam_serials` order (`fra:2088-2097`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewRow<'a> {
    /// The non-placeholder cameras of the row. Empty when every camera
    /// contributed a placeholder (K34).
    pub cams: &'a [CamIdx],
    /// The frame id of each camera in `cams`.
    pub frame_ids: &'a [i64],
}

/// Python's `preview_callback(real_time_images)` (`fra:2147-2148`): called
/// once per row, after the row went to the JSON channel, also with an empty
/// row (K34). `preview_callback(None)` at teardown is the engine's call.
pub trait PreviewTap: Send + Sync {
    /// A synchronized row was formed.
    fn on_row(&self, row: &PreviewRow<'_>);
}

/// The production [`PreviewTap`]: collects the row's cameras from the
/// [`PreviewSlots`] and hands them to the server's [`PreviewSink`].
///
/// * An empty row is a silent no-op (K34: Python's renderer dies on it with a
///   swallowed `ZeroDivisionError` and shows nothing).
/// * A camera whose slot is empty is left out; if no slot holds a frame the
///   sink is not called.
/// * The frames are the slots' latest, which may be newer than the row
///   (DV13).
pub struct SlotPreview {
    slots: Arc<dyn PreviewSlots>,
    sink: Arc<dyn PreviewSink>,
    /// Reused between rows, so a row allocates nothing once warmed up.
    scratch: Mutex<Vec<PreviewFrame>>,
}

impl SlotPreview {
    /// A tap that feeds `sink` from `slots`.
    pub fn new(slots: Arc<dyn PreviewSlots>, sink: Arc<dyn PreviewSink>) -> Self {
        Self { slots, sink, scratch: Mutex::new(Vec::new()) }
    }
}

impl fmt::Debug for SlotPreview {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlotPreview").finish_non_exhaustive()
    }
}

impl PreviewTap for SlotPreview {
    fn on_row(&self, row: &PreviewRow<'_>) {
        if row.cams.is_empty() {
            tracing::debug!("preview: every camera of the row is a placeholder; nothing shown (K34)");
            return;
        }
        let mut frames = self.scratch.lock();
        frames.clear();
        frames.extend(row.cams.iter().filter_map(|cam| self.slots.latest(*cam)));
        if !frames.is_empty() {
            self.sink.on_row(&frames);
        }
        // Give the slab leases back now, not at the next row.
        frames.clear();
    }
}

// ---------------------------------------------------------------------------
// Aligner-owned trial state
// ---------------------------------------------------------------------------

/// `self._timespread_alerts` (`fra:1556-1561`, updated at `fra:2129-2141`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimespreadAlerts {
    /// Rows whose spread exceeded the threshold.
    pub count: u64,
    /// `frame_idx` of the first such row, `-1` if none (segment-relative, K7).
    pub first_frame: i64,
    /// `frame_idx` of the latest such row, `-1` if none.
    pub last_frame: i64,
    /// The largest spread, stored as `round(spread_ms, 3)`. A new spread
    /// replaces it when the **unrounded** value exceeds the stored rounded
    /// one.
    pub max_spread_ms: f64,
}

impl Default for TimespreadAlerts {
    fn default() -> Self {
        Self { count: 0, first_frame: -1, last_frame: -1, max_spread_ms: 0.0 }
    }
}

impl TimespreadAlerts {
    /// One row whose spread exceeded the threshold.
    fn record(&mut self, frame_idx: i64, spread_ms: f64) {
        self.count += 1;
        if self.first_frame == -1 {
            self.first_frame = frame_idx;
        }
        self.last_frame = frame_idx;
        if spread_ms > self.max_spread_ms {
            self.max_spread_ms = py_round(spread_ms, 3);
        }
    }

    /// The sidecar value (Appendix A.1 row 27):
    /// `{count, first_frame, last_frame, max_spread_ms}`.
    pub fn to_py(&self) -> PyValue {
        PyValue::Dict(vec![
            (PyValue::str("count"), py_int(self.count)),
            (PyValue::str("first_frame"), py_int(self.first_frame)),
            (PyValue::str("last_frame"), py_int(self.last_frame)),
            (PyValue::str("max_spread_ms"), PyValue::Float(self.max_spread_ms)),
        ])
    }
}

/// One entry of `self._sync_timeout_events` (`fra:2024-2037`).
#[derive(Debug, Clone, PartialEq)]
pub struct SyncTimeoutEvent {
    /// The aligner's `frame_idx` while it waited (segment-relative, K7).
    pub frame_idx: i64,
    /// `round(elapsed, 2)`.
    pub elapsed_s: f64,
    /// The cameras the second scan found empty.
    pub empty_cameras: Vec<CamIdx>,
    /// `qsize()` of every camera's channel, in `cam_serials` order.
    pub queue_depths: Vec<u64>,
    /// The monitor's latest snapshot; `None` without a monitor or before its
    /// first snapshot (the key is then absent).
    pub system_snapshot: Option<SchedValue>,
}

impl SyncTimeoutEvent {
    /// The sidecar value (Appendix A.1 row 28):
    /// `{frame_idx, elapsed_s, empty_cameras, queue_depths, system_snapshot?}`.
    ///
    /// # Panics
    /// If `cam_serials` has fewer entries than the trial had cameras.
    pub fn to_py(&self, cam_serials: &[String]) -> PyValue {
        let serial = |cam: usize| PyValue::str(cam_serials[cam].as_str());
        let mut entries = vec![
            (PyValue::str("frame_idx"), py_int(self.frame_idx)),
            (PyValue::str("elapsed_s"), PyValue::Float(self.elapsed_s)),
            (
                PyValue::str("empty_cameras"),
                PyValue::List(self.empty_cameras.iter().map(|cam| serial(cam.index())).collect()),
            ),
            (
                PyValue::str("queue_depths"),
                PyValue::Dict(
                    self.queue_depths
                        .iter()
                        .enumerate()
                        .map(|(cam, depth)| (serial(cam), py_int(*depth)))
                        .collect(),
                ),
            ),
        ];
        if let Some(snapshot) = &self.system_snapshot {
            entries.push((PyValue::str("system_snapshot"), sched_value_to_py(snapshot)));
        }
        PyValue::Dict(entries)
    }
}

/// How the aligner ended, as [`AlignerState::exit`] reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignerExitInfo {
    /// Why the loop was left.
    pub end: AlignerEnd,
    /// `frame_counter` at the exit: the number of rows formed. DV2's stop
    /// handler computes `stop_frame` from it when the aligner is dead.
    pub frame_counter: u64,
}

/// The state of one trial that the aligner writes and other threads read:
/// Python's `frame_counter`, `_ptp_jump_events`, `_timespread_alerts` and
/// `_sync_timeout_events`, plus the Rust-only exit flag.
///
/// Create one per trial and share it (`Arc`) between the aligner, the JSON
/// writer's `LiveState` (which forwards
/// [`AlignerState::ptp_jump_events_since`]), teardown
/// ([`AlignerState::late_value`]) and the stop handler.
///
/// The event lists are append-only `Mutex<Vec>` logs in v1 (plan §14, X7).
#[derive(Debug, Default)]
pub struct AlignerState {
    frame_counter: AtomicU64,
    exited: AtomicBool,
    exit: Mutex<Option<AlignerExitInfo>>,
    ptp_jump_events: Mutex<Vec<PtpJumpEvent>>,
    timespread_alerts: Mutex<TimespreadAlerts>,
    sync_timeout_events: Mutex<Vec<SyncTimeoutEvent>>,
}

impl AlignerState {
    /// The state of a trial whose aligner has not started.
    pub fn new() -> Self {
        Self::default()
    }

    /// `get_frame_count()` (`fra:1500-1502`): rows formed so far.
    pub fn frame_counter(&self) -> u64 {
        self.frame_counter.load(Ordering::Acquire)
    }

    /// `aligner_exited`: the aligner has left its loop. From then on
    /// [`AlignerState::frame_counter`] is final and nobody reads
    /// `stop_recording` any more (DV2, DV25b).
    pub fn has_exited(&self) -> bool {
        self.exited.load(Ordering::Acquire)
    }

    /// Why the aligner ended and its final `frame_counter`; `None` while it
    /// runs.
    pub fn exit(&self) -> Option<AlignerExitInfo> {
        *self.exit.lock()
    }

    /// Append to `out` the entries of `ptp_jump_events` from index `start`
    /// (the contract of `sidecar::LiveState::ptp_jump_events_since`).
    pub fn ptp_jump_events_since(&self, start: usize, out: &mut Vec<PtpJumpEvent>) {
        let events = self.ptp_jump_events.lock();
        if let Some(new) = events.get(start..) {
            out.extend_from_slice(new);
        }
    }

    /// `len(self._ptp_jump_events)`.
    pub fn ptp_jump_event_count(&self) -> usize {
        self.ptp_jump_events.lock().len()
    }

    /// `self._timespread_alerts` (also what `validate_sync` returns from).
    pub fn timespread_alerts(&self) -> TimespreadAlerts {
        *self.timespread_alerts.lock()
    }

    /// A copy of `self._sync_timeout_events`.
    pub fn sync_timeout_events(&self) -> Vec<SyncTimeoutEvent> {
        self.sync_timeout_events.lock().clone()
    }

    /// The value teardown attaches to `config_metadata` for one of the two
    /// aligner-owned keys (`fra:2194-2198`), by Python's rule:
    /// `timespread_alerts` only if `count > 0`, `sync_timeout_events` only if
    /// the list is non-empty. `None` for every other key.
    ///
    /// The caller applies the `diagnostics_level >= 1` gate of `fra:2185` and
    /// calls this only after the aligner has been joined, as Python does.
    ///
    /// # Panics
    /// If `cam_serials` has fewer entries than the trial had cameras.
    pub fn late_value(&self, key: LateKey, cam_serials: &[String]) -> Option<PyValue> {
        match key {
            LateKey::TimespreadAlerts => {
                let alerts = self.timespread_alerts();
                (alerts.count > 0).then(|| alerts.to_py())
            }
            LateKey::SyncTimeoutEvents => {
                let events = self.sync_timeout_events.lock();
                (!events.is_empty())
                    .then(|| PyValue::List(events.iter().map(|e| e.to_py(cam_serials)).collect()))
            }
            _ => None,
        }
    }

    fn set_exit(&self, info: AlignerExitInfo) {
        *self.exit.lock() = Some(info);
        self.exited.store(true, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// Why Python's aligner thread would have died with an exception inside a
/// row (the future is never inspected, so the death is silent, K6). Rust ends
/// the aligner at the same point, with the same side effects, and logs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignerDeath {
    /// K28: `serial_enabled` without `chunk_data`. The grab loop only adds
    /// `frame_count` and `serial_msg` to an item when chunk data is on, so
    /// `frame_data["frame_count"]` raises `KeyError` on the first row
    /// (`fra:2081`), after the progress update and the row's clock reads.
    SerialWithoutChunk,
    /// Continuous mode with `video_segment_len == 0`: `frame_idx / total`
    /// raises `ZeroDivisionError` in `update_progress` (`fra:1400`).
    ZeroSegmentLength,
    /// `acquisition_frame_rate == 0`: `1000.0 / fps` raises
    /// `ZeroDivisionError` in the PTP-jump rule (`fra:2107`).
    ZeroFrameRate,
}

/// Why the aligner left its loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignerEnd {
    /// `frame_idx` reached `max_frames` (max-frame mode).
    MaxFrames,
    /// `frame_idx == stop_frame` after a stop (`fra:2006-2008`).
    StopFrame,
    /// A popped item was the end marker: the tuple is discarded (K6). The
    /// other grab threads are not stopped (K46).
    EndItem,
    /// DV25: the cameras the stop was waiting for completed no grab for
    /// [`AlignerConfig::stop_liveness`]; they were aborted.
    StopLiveness,
    /// Python's aligner would have died with an exception at this point.
    Died(AlignerDeath),
    /// The process-level [`HardAbort`] was set while the JSON channel was
    /// full; the row being sent is lost with the rest of the shutdown.
    HardAbort,
    /// The aligner unwound.
    Panic,
}

impl AlignerEnd {
    /// The reason reported through [`Sched::aligner_exit`]. The trace schema
    /// has no kind for a death or a hard abort: a death is recorded as
    /// [`AlignerExit::EndItem`] (the aligner thread died, as on K6) and a
    /// hard abort as [`AlignerExit::Panic`] (an abnormal end).
    pub const fn sched_reason(self) -> AlignerExit {
        match self {
            Self::MaxFrames => AlignerExit::MaxFrames,
            Self::StopFrame => AlignerExit::StopFrame,
            Self::EndItem | Self::Died(_) => AlignerExit::EndItem,
            Self::StopLiveness => AlignerExit::StopLiveness,
            Self::HardAbort | Self::Panic => AlignerExit::Panic,
        }
    }
}

/// What [`Aligner::run`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignerReport {
    /// Why the loop was left.
    pub end: AlignerEnd,
    /// Rows formed: the final `frame_counter`.
    pub frame_counter: u64,
    /// The final `frame_idx` (segment-relative in continuous mode).
    pub frame_idx: i64,
    /// The cameras whose abort latch the aligner set (DV25: the silent ones;
    /// a hard abort: all of them).
    pub aborted: Vec<CamIdx>,
    /// `self.initial_timestamp`: per camera, the timestamp of the first row
    /// of the latest segment; `0` before the first row.
    pub initial_timestamps: Vec<i64>,
}

// ---------------------------------------------------------------------------
// The aligner
// ---------------------------------------------------------------------------

/// Everything the aligner talks to.
#[derive(Clone)]
pub struct AlignerDeps {
    /// The scheduling seam: live channels and latches, or a trace.
    pub sched: Arc<dyn Sched>,
    /// Used for the 100 ms poll only; every other time reading is a
    /// [`Sched`] observation.
    pub clock: Arc<dyn Clock>,
    /// Python's stdout (`setting stop frame`, `stop_frame N`, `cleaning_up`,
    /// `exiting metadata loop`).
    pub console: Arc<dyn Console>,
    /// `set_progress`.
    pub progress: Arc<dyn ProgressSink>,
    /// `self._system_monitor`: `None` when no monitor was started (level 0,
    /// or no network interface was found).
    pub monitor: Option<Arc<dyn SnapshotSource>>,
    /// `self.preview_callback`: `None` when the trial has no preview.
    pub preview: Option<Arc<dyn PreviewTap>>,
    /// The preview slots, cleared on every exit.
    pub slots: Arc<dyn PreviewSlots>,
    /// One abort latch per camera, in `cam_serials` order.
    pub cam_abort: Vec<Arc<CamAbort>>,
    /// The epoch of this trial (`TrialEpoch::begin_trial`), with which the
    /// latches are set.
    pub epoch: u64,
    /// The process-level hard abort.
    pub hard_abort: Arc<HardAbort>,
    /// The aligner-owned trial state.
    pub state: Arc<AlignerState>,
}

impl fmt::Debug for AlignerDeps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignerDeps")
            .field("monitor", &self.monitor.is_some())
            .field("preview", &self.preview.is_some())
            .field("cameras", &self.cam_abort.len())
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

/// The aligner of one trial. Build it with [`Aligner::new`] and call
/// [`Aligner::run`] on the `aligner` thread.
#[derive(Debug)]
pub struct Aligner {
    config: AlignerConfig,
    deps: AlignerDeps,
}

/// The loop's position, kept outside the loop so that the report can be built
/// on every exit path.
#[derive(Debug)]
struct Position {
    frame_idx: i64,
    initial_timestamps: Vec<i64>,
}

/// Runs the exit protocol exactly once, also when the loop unwinds.
struct ExitGuard<'a> {
    aligner: &'a Aligner,
    done: bool,
}

impl ExitGuard<'_> {
    fn finish(mut self, end: AlignerEnd, aborted: &[CamIdx]) {
        self.done = true;
        self.aligner.leave(end, aborted);
    }
}

impl Drop for ExitGuard<'_> {
    fn drop(&mut self) {
        if !self.done {
            // A panic in the aligner aborts every camera (QA §4.11): nobody
            // would align their frames or see a stop any more.
            let all = self.aligner.all_cameras();
            self.aligner.leave(AlignerEnd::Panic, &all);
        }
    }
}

impl Aligner {
    /// An aligner for one trial.
    ///
    /// # Errors
    /// [`AlignerSetupError`] if the configuration and the dependencies do not
    /// describe the same set of cameras.
    pub fn new(config: AlignerConfig, deps: AlignerDeps) -> Result<Self, AlignerSetupError> {
        let n = config.cam_count;
        if n == 0 {
            return Err(AlignerSetupError::NoCameras);
        }
        if n > usize::from(u16::MAX) {
            return Err(AlignerSetupError::TooManyCameras(n));
        }
        if deps.cam_abort.len() != n {
            return Err(AlignerSetupError::CamAbortCount { cameras: n, latches: deps.cam_abort.len() });
        }
        Ok(Self { config, deps })
    }

    /// The trial configuration.
    pub fn config(&self) -> &AlignerConfig {
        &self.config
    }

    /// The body of the `aligner` thread: run `process_synchronized_metadata`
    /// to its end and perform the exit protocol.
    ///
    /// If the loop panics, the exit protocol still runs (with
    /// [`AlignerEnd::Panic`] and every camera aborted) and the panic
    /// continues to the caller, which catches it at the thread entry.
    pub fn run(self) -> AlignerReport {
        let mut position =
            Position { frame_idx: 0, initial_timestamps: vec![0; self.config.cam_count] };
        let guard = ExitGuard { aligner: &self, done: false };
        let (end, aborted) = self.run_loop(&mut position);
        guard.finish(end, &aborted);
        AlignerReport {
            end,
            frame_counter: self.deps.state.frame_counter(),
            frame_idx: position.frame_idx,
            aborted,
            initial_timestamps: position.initial_timestamps,
        }
    }

    fn all_cameras(&self) -> Vec<CamIdx> {
        // `new` checked that the count fits a `u16`.
        (0..self.config.cam_count).map(|cam| CamIdx(cam as u16)).collect()
    }

    /// The exit protocol (QA §4.10): abort latches first, then the exit flag
    /// with the final `frame_counter`, then the receivers, then the preview
    /// slots. A grab thread that sees its channel closed can therefore rely
    /// on [`AlignerState::has_exited`].
    fn leave(&self, end: AlignerEnd, aborted: &[CamIdx]) {
        let deps = &self.deps;
        for cam in aborted {
            deps.cam_abort[cam.index()].set(deps.epoch);
        }
        let frame_counter = deps.state.frame_counter();
        deps.state.set_exit(AlignerExitInfo { end, frame_counter });
        deps.sched.aligner_exit(end.sched_reason(), aborted);
        deps.slots.clear_all();
        match end {
            AlignerEnd::MaxFrames | AlignerEnd::StopFrame | AlignerEnd::EndItem => {
                tracing::debug!(?end, frame_counter, "aligner exited");
            }
            AlignerEnd::StopLiveness => tracing::warn!(
                target: "mct::rust_only",
                condition = "stop_liveness",
                frame_counter,
                aborted = ?aborted.iter().map(|cam| cam.0).collect::<Vec<_>>(),
                "stop liveness (DV25): the stop waited for cameras that complete no grab; \
                 they were aborted and the aligner exited"
            ),
            AlignerEnd::Died(cause) => tracing::error!(
                target: "mct::rust_only",
                condition = "aligner_died",
                ?cause,
                frame_counter,
                "the aligner ended where Python's aligner thread dies with an exception"
            ),
            AlignerEnd::HardAbort | AlignerEnd::Panic => {
                tracing::error!(?end, frame_counter, "aligner ended abnormally; every camera aborted");
            }
        }
    }

    /// `process_synchronized_metadata` (`fra:1990-2150`). Returns why the loop
    /// ended and the cameras to abort.
    fn run_loop(&self, position: &mut Position) -> (AlignerEnd, Vec<CamIdx>) {
        let cfg = &self.config;
        let deps = &self.deps;
        let sched = &*deps.sched;
        let n = cfg.cam_count;
        let max_frames = cfg.max_frames;
        let diagnostics = cfg.diagnostics_level >= 1;
        let liveness_ns = u64::try_from(cfg.stop_liveness.as_nanos()).unwrap_or(u64::MAX);

        // `self.frame_counter = 0` (`fra:1992`).
        deps.state.frame_counter.store(0, Ordering::Release);
        let mut frame_idx: i64 = 0;
        let mut sync_wait_cycles: u64 = 0;
        let mut last_empty: Vec<u16> = Vec::new();
        let mut wait_start: Option<f64> = None;
        // DV25: monotonic nanoseconds at the first waiting iteration since the
        // stop frame was set or since the last row.
        let mut stop_wait_start: Option<u64> = None;
        // `self.prev_timestamp`, used only by the PTP-jump rule.
        let mut prev_timestamps = vec![0i64; n];

        let mut first = vec![false; n];
        let mut second = vec![false; n];
        let mut depths = vec![0u64; n];
        let mut last_grab: Vec<Option<u64>> = vec![None; n];
        let mut frames = vec![FrameMeta::placeholder(0, SegTag(0)); n];
        let mut preview_cams: Vec<CamIdx> = Vec::new();
        let mut preview_ids: Vec<i64> = Vec::new();

        loop {
            position.frame_idx = frame_idx;
            if !(cfg.continuous || frame_idx < max_frames) {
                return (AlignerEnd::MaxFrames, Vec::new());
            }

            // B-38: stop and cleanup. The latches are cleared only outside a
            // trial, so `stopping` also says that `stop_frame_set` is set.
            let stopping = sched.aligner_stop_recording();
            if stopping {
                if !sched.aligner_stop_frame_set() {
                    deps.console.line(&line::setting_stop_frame());
                    let frame_counter = deps.state.frame_counter();
                    let stop_frame = frame_counter + CLEANUP_FRAMES;
                    sched.set_stop_frame(frame_counter, stop_frame);
                    deps.console.line(&line::stop_frame(Some(to_i64(stop_frame))));
                } else {
                    let stop_frame = to_i64(sched.aligner_stop_frame());
                    deps.console.line(&line::cleaning_up(frame_idx, stop_frame, max_frames));
                    if frame_idx == stop_frame {
                        deps.console.line(&line::exiting_metadata_loop());
                        return (AlignerEnd::StopFrame, Vec::new());
                    }
                }
            }

            // B-39: wait while any channel is empty.
            sched.empty_scan_first(&mut first);
            if first.iter().any(|empty| *empty) {
                // A second, independent read: a frame can arrive between the
                // scans, and this is the one Python stores.
                sched.empty_scan_second(&mut second);
                last_empty.clear();
                last_empty.extend((0..n).filter(|cam| second[*cam]).map(|cam| cam as u16));
                sync_wait_cycles += 1;

                match wait_start {
                    None => wait_start = Some(sched.aligner_monotonic(MonoSite::WaitStart)),
                    Some(start) if diagnostics => {
                        let elapsed = sched.aligner_monotonic(MonoSite::WaitElapsed) - start;
                        if elapsed > cfg.sync_timeout_s {
                            sched.timeout_queue_depths(&mut depths);
                            let system_snapshot = deps
                                .monitor
                                .as_ref()
                                .and_then(|monitor| sched.latest_snapshot(monitor.latest_snapshot()));
                            deps.state.sync_timeout_events.lock().push(SyncTimeoutEvent {
                                frame_idx,
                                elapsed_s: py_round(elapsed, 2),
                                empty_cameras: last_empty.iter().map(|cam| CamIdx(*cam)).collect(),
                                queue_depths: depths.clone(),
                                system_snapshot,
                            });
                            wait_start = Some(sched.aligner_monotonic(MonoSite::WaitReset));
                        }
                    }
                    Some(_) => {}
                }

                // DV25: stop liveness, on its own timer.
                if stopping {
                    let now = sched.stop_liveness(&mut last_grab);
                    match stop_wait_start {
                        None => stop_wait_start = Some(now),
                        Some(start) => {
                            let silent = |cam: &u16| match last_grab[usize::from(*cam)] {
                                // No grab ever completed in this trial.
                                None => true,
                                Some(stamp) => now.saturating_sub(stamp) >= liveness_ns,
                            };
                            if now.saturating_sub(start) >= liveness_ns
                                && !last_empty.is_empty()
                                && last_empty.iter().all(silent)
                            {
                                let aborted = last_empty.iter().map(|cam| CamIdx(*cam)).collect();
                                return (AlignerEnd::StopLiveness, aborted);
                            }
                        }
                    }
                }

                deps.clock.sleep(ALIGNER_POLL);
                continue;
            }
            wait_start = None;

            // B-40: `queue_depths`, then one item per camera. The tuple is
            // popped completely before Python looks at any item, so an end
            // marker costs every camera one item (K6).
            sched.row_queue_depths(&mut depths);
            let mut end_item = false;
            for (cam, frame) in frames.iter_mut().enumerate() {
                match sched.aligner_get(CamIdx(cam as u16)) {
                    MetaItem::Frame(meta) => *frame = meta,
                    MetaItem::End => end_item = true,
                }
            }
            if end_item {
                return (AlignerEnd::EndItem, Vec::new());
            }

            // B-41.
            let min_frame_id = frames.iter().map(|f| f.frame_id).min().unwrap_or(0);

            // B-42: `update_progress`, then the frame counter.
            if max_frames == 0 {
                return (AlignerEnd::Died(AlignerDeath::ZeroSegmentLength), Vec::new());
            }
            deps.progress.set_progress(frame_idx as f64 / max_frames as f64);
            if cfg.continuous && frame_idx != 0 && frame_idx % max_frames == 0 {
                frame_idx = 0;
                position.frame_idx = 0;
            }
            deps.state.frame_counter.fetch_add(1, Ordering::AcqRel);

            // B-43: `initialize_frame_metadata` reads the two wall clocks.
            let times = sched.row_times();
            if cfg.serial_enabled && !cfg.chunk_data {
                return (AlignerEnd::Died(AlignerDeath::SerialWithoutChunk), Vec::new());
            }

            // B-43/B-44 per camera: preview tuple, `initial_timestamp`, the
            // PTP-jump rule.
            preview_cams.clear();
            preview_ids.clear();
            for (cam, frame) in frames.iter().enumerate() {
                if deps.preview.is_some() && !frame.skipped {
                    preview_cams.push(CamIdx(cam as u16));
                    preview_ids.push(frame.frame_id);
                }
                if frame_idx == 0 {
                    position.initial_timestamps[cam] = frame.timestamp;
                }
                let previous = prev_timestamps[cam];
                let current = frame.timestamp;
                if frame_idx > 0 && previous > 0 && current > 0 {
                    if cfg.acquisition_frame_rate == 0.0 {
                        return (AlignerEnd::Died(AlignerDeath::ZeroFrameRate), Vec::new());
                    }
                    let interval_ms = (current - previous) as f64 / 1e6;
                    let expected_ms = 1000.0 / cfg.acquisition_frame_rate;
                    if (interval_ms - expected_ms).abs() > expected_ms * 10.0 {
                        let jump_ms = interval_ms - expected_ms;
                        deps.state.ptp_jump_events.lock().push(PtpJumpEvent {
                            cam: CamIdx(cam as u16),
                            frame_idx,
                            jump_ms: py_round(jump_ms, 3),
                            direction: if jump_ms > 0.0 {
                                JumpDirection::Forward
                            } else {
                                JumpDirection::Backward
                            },
                        });
                    }
                }
                prev_timestamps[cam] = current;
            }

            // B-46: timespread alert over the non-placeholder timestamps.
            if diagnostics {
                let mut real = frames.iter().map(|f| f.timestamp).filter(|t| *t != 0);
                if let Some(first_ts) = real.next() {
                    let mut count = 1usize;
                    let (mut low, mut high) = (first_ts, first_ts);
                    for t in real {
                        count += 1;
                        low = low.min(t);
                        high = high.max(t);
                    }
                    if count >= 2 {
                        let spread_ms = (high - low) as f64 / 1e6;
                        if spread_ms > cfg.timespread_alert_threshold_ms {
                            deps.state.timespread_alerts.lock().record(frame_idx, spread_ms);
                        }
                    }
                }
            }

            // B-45/B-47: the row, with the wait accounting, to the JSON writer.
            if cfg.recording {
                let row = self.build_row(
                    &frames,
                    times.utc,
                    times.local,
                    sync_wait_cycles,
                    std::mem::take(&mut last_empty),
                    &depths,
                    min_frame_id,
                );
                let mut item = JsonItem::Row(Box::new(row));
                while let Err(back) = sched.json_put(item, JSON_SEND_POLL) {
                    if deps.hard_abort.is_set() {
                        return (AlignerEnd::HardAbort, self.all_cameras());
                    }
                    item = back;
                }
            }
            sync_wait_cycles = 0;
            last_empty.clear();
            stop_wait_start = None;

            // B-48.
            if let Some(preview) = &deps.preview {
                preview.on_row(&PreviewRow { cams: &preview_cams, frame_ids: &preview_ids });
            }

            frame_idx += 1;
        }
    }

    /// The `frame_metadata` dict of one row (`fra:2067-2125`, `2143`).
    #[allow(clippy::too_many_arguments)]
    fn build_row(
        &self,
        frames: &[FrameMeta],
        real_time: chrono::NaiveDateTime,
        local_time: chrono::NaiveDateTime,
        sync_wait_cycles: u64,
        sync_bottleneck_cameras: Vec<u16>,
        queue_depths: &[u64],
        min_frame_id: i64,
    ) -> SyncedRow {
        let cfg = &self.config;
        let column = |f: fn(&FrameMeta) -> i64| -> Vec<i64> { frames.iter().map(f).collect() };
        SyncedRow {
            real_time,
            local_time,
            timestamps: column(|f| f.timestamp),
            frame_ids: column(|f| f.frame_id),
            frame_ids_abs: cfg.chunk_data.then(|| column(|f| f.frame_id_abs)),
            chunk_serial_data: cfg.serial_enabled.then(|| column(|f| f.serial_frame_count)),
            serial_msgs: cfg
                .serial_enabled
                .then(|| frames.iter().map(|f| f.serial_msg).collect::<Vec<SerialMsg>>()),
            skipped: frames.iter().map(|f| f.skipped).collect(),
            sync_wait_cycles,
            sync_bottleneck_cameras,
            queue_depths: queue_depths.to_vec(),
            frame_id_cross_delta: frames.iter().map(|f| f.frame_id - min_frame_id).collect(),
            // Python reads the loop variable after the loop: the last
            // camera's `base_filename` (`fra:2143`).
            seg_tag: frames.last().map_or(SegTag(0), |f| f.seg_tag),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Python's `round(x, ndigits)` for the finite, modest values of this module.
fn py_round(x: f64, ndigits: i64) -> f64 {
    // `round_ndigits` fails only when the rounded value exceeds the double
    // range, which a value rounded to 2 or 3 decimals cannot do unless it is
    // already at the range's edge; Python raises `OverflowError` there.
    round_ndigits(x, ndigits).unwrap_or(x)
}

fn to_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn py_int(value: impl Into<PyInt>) -> PyValue {
    PyValue::Int(value.into())
}

/// A [`SchedValue`] (a SystemMonitor snapshot) as the Python value it stands
/// for, with dict order and float bits kept.
pub fn sched_value_to_py(value: &SchedValue) -> PyValue {
    match value {
        SchedValue::Null => PyValue::None,
        SchedValue::Bool(b) => PyValue::Bool(*b),
        SchedValue::Int(i) => py_int(*i),
        SchedValue::Float(x) => PyValue::Float(*x),
        SchedValue::Str(s) => PyValue::str(s.as_str()),
        SchedValue::List(items) => PyValue::List(items.iter().map(sched_value_to_py).collect()),
        SchedValue::Dict(entries) => PyValue::Dict(
            entries
                .iter()
                .map(|(key, item)| (PyValue::str(key.as_str()), sched_value_to_py(item)))
                .collect(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    use chrono::{NaiveDate, NaiveDateTime};
    use pycompat::pyjson::{dumps, Profile};

    use super::*;
    use crate::console::CaptureConsole;
    use crate::engine_handle::{BusEvent, RecordingStatusBus};
    use crate::sched::{
        Admission, LiveConfig, MetaPutOutcome, RecordCounts, RowTimes, StopClearSite,
    };
    use crate::types::{Arena, TrialEpoch};
    use encoder::sink::RawPixelFormat;

    fn at(micro: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 1, 1).unwrap().and_hms_micro_opt(12, 0, 0, micro).unwrap()
    }

    fn frame(frame_id: i64, timestamp: i64) -> MetaItem {
        MetaItem::Frame(FrameMeta {
            timestamp,
            frame_id,
            frame_id_abs: frame_id + 1000,
            serial_frame_count: frame_id + 7,
            serial_msg: SerialMsg::EMPTY,
            seg_tag: SegTag(0),
            skipped: false,
        })
    }

    fn placeholder(frame_id: i64) -> MetaItem {
        MetaItem::Frame(FrameMeta::placeholder(frame_id, SegTag(0)))
    }

    /// What one aligner iteration observes, scripted.
    #[derive(Debug, Clone)]
    enum Step {
        /// Both scans, the monotonic reading taken by the wait accounting
        /// (seconds), and the stop-liveness answer if one is asked for.
        Wait { first: Vec<bool>, second: Vec<bool>, mono: f64 },
        /// A row: `queue_depths` and one item per camera.
        Row { depths: Vec<u64>, items: Vec<MetaItem> },
    }

    #[derive(Debug, Default)]
    struct Script {
        steps: VecDeque<Step>,
        /// Items of the row being popped.
        pending: VecDeque<MetaItem>,
        /// The monotonic reading of the wait being processed.
        mono: f64,
        /// `stop_recording` becomes true at this iteration (0-based).
        stop_at: Option<usize>,
        iteration: usize,
        stop_frame: Option<u64>,
        /// Stop liveness: now and stamps, per call.
        liveness: VecDeque<(u64, Vec<Option<u64>>)>,
        rows: Vec<SyncedRow>,
        exits: Vec<(AlignerExit, Vec<CamIdx>)>,
        calls: Vec<&'static str>,
        json_full_for: usize,
        timeout_depths: Vec<u64>,
    }

    /// A single-threaded scripted [`Sched`] for the aligner's observations.
    #[derive(Debug, Default)]
    struct ScriptSched {
        script: Mutex<Script>,
    }

    impl ScriptSched {
        fn new(steps: Vec<Step>) -> Self {
            Self { script: Mutex::new(Script { steps: steps.into(), ..Script::default() }) }
        }

        fn with<R>(&self, f: impl FnOnce(&mut Script) -> R) -> R {
            f(&mut self.script.lock())
        }
    }

    impl Sched for ScriptSched {
        fn stop_clear(&self, _site: StopClearSite) {}
        fn stop_request(&self) {}

        fn aligner_stop_recording(&self) -> bool {
            self.with(|s| {
                s.calls.push("stop_recording");
                let now = s.iteration;
                s.iteration += 1;
                s.stop_at.is_some_and(|at| now >= at)
            })
        }

        fn aligner_stop_frame_set(&self) -> bool {
            self.with(|s| {
                s.calls.push("stop_frame_set");
                s.stop_frame.is_some()
            })
        }

        fn set_stop_frame(&self, _frame_counter: u64, stop_frame: u64) {
            self.with(|s| {
                s.calls.push("set_stop_frame");
                s.stop_frame = Some(stop_frame);
            });
        }

        fn aligner_stop_frame(&self) -> u64 {
            self.with(|s| {
                s.calls.push("stop_frame");
                s.stop_frame.expect("stop frame set")
            })
        }

        fn empty_scan_first(&self, empty: &mut [bool]) {
            self.with(|s| {
                s.calls.push("scan_first");
                match s.steps.front().expect("script exhausted at the first scan") {
                    Step::Wait { first, mono, .. } => {
                        empty.copy_from_slice(first);
                        s.mono = *mono;
                    }
                    Step::Row { .. } => empty.fill(false),
                }
            });
        }

        fn empty_scan_second(&self, empty: &mut [bool]) {
            self.with(|s| {
                s.calls.push("scan_second");
                match s.steps.pop_front() {
                    Some(Step::Wait { second, .. }) => empty.copy_from_slice(&second),
                    other => panic!("second scan outside a wait: {other:?}"),
                }
            });
        }

        fn aligner_monotonic(&self, site: MonoSite) -> f64 {
            self.with(|s| {
                s.calls.push(match site {
                    MonoSite::WaitStart => "mono_start",
                    MonoSite::WaitElapsed => "mono_elapsed",
                    MonoSite::WaitReset => "mono_reset",
                });
                s.mono
            })
        }

        fn timeout_queue_depths(&self, depths: &mut [u64]) {
            self.with(|s| {
                s.calls.push("timeout_depths");
                depths.copy_from_slice(&s.timeout_depths);
            });
        }

        fn latest_snapshot(&self, live: Option<SchedValue>) -> Option<SchedValue> {
            self.with(|s| s.calls.push("latest_snapshot"));
            live
        }

        fn row_queue_depths(&self, depths: &mut [u64]) {
            self.with(|s| {
                s.calls.push("row_depths");
                match s.steps.pop_front() {
                    Some(Step::Row { depths: d, items }) => {
                        depths.copy_from_slice(&d);
                        s.pending = items.into();
                    }
                    other => panic!("row depths outside a row: {other:?}"),
                }
            });
        }

        fn aligner_get(&self, _cam: CamIdx) -> MetaItem {
            self.with(|s| s.pending.pop_front().expect("one item per camera"))
        }

        fn row_times(&self) -> RowTimes {
            let n = self.with(|s| s.rows.len() as u32);
            RowTimes { utc: at(n * 1000), local: at(n * 1000 + 1) }
        }

        fn json_put(&self, item: JsonItem, _timeout: Duration) -> Result<(), JsonItem> {
            self.with(|s| {
                if s.json_full_for > 0 {
                    s.json_full_for -= 1;
                    s.calls.push("json_full");
                    return Err(item);
                }
                s.calls.push("json_put");
                if let JsonItem::Row(row) = item {
                    s.rows.push(*row);
                }
                Ok(())
            })
        }

        fn stop_liveness(&self, last_grab_ns: &mut [Option<u64>]) -> u64 {
            self.with(|s| {
                s.calls.push("stop_liveness");
                let (now, stamps) = s.liveness.pop_front().expect("stop liveness scripted");
                last_grab_ns.copy_from_slice(&stamps);
                now
            })
        }

        fn aligner_exit(&self, reason: AlignerExit, aborted: &[CamIdx]) {
            self.with(|s| s.exits.push((reason, aborted.to_vec())));
        }

        fn thread_map(&self, _cam: CamIdx) {}
        fn grab_stop_frame_set(&self, _cam: CamIdx, _frame_idx: u64) -> bool {
            unreachable!("grab observation in an aligner test")
        }
        fn grab_stop_frame(&self, _cam: CamIdx) -> u64 {
            unreachable!()
        }
        fn grab_cam_abort(&self, _cam: CamIdx, live: bool) -> bool {
            live
        }
        fn grab_timeout(&self, _cam: CamIdx, _wait: &mut dyn FnMut() -> bool) -> bool {
            unreachable!()
        }
        fn admission(&self, _cam: CamIdx, live: Admission) -> Admission {
            live
        }
        fn throttle_monotonic(&self, _cam: CamIdx) -> f64 {
            unreachable!()
        }
        fn skip_event(&self, _cam: CamIdx) -> u64 {
            unreachable!()
        }
        fn lane_put(&self, _cam: CamIdx, _placeholder: bool, _seg: SegTag) {}
        fn meta_put(&self, _cam: CamIdx, _item: MetaItem, _timeout: Duration) -> MetaPutOutcome {
            unreachable!()
        }
        fn diagnostic_fired(&self, _serial: &str, _code: &str) -> u64 {
            unreachable!()
        }
        fn json_get(&self, _timeout: Duration) -> Option<JsonItem> {
            unreachable!()
        }
        fn live_config(&self, _file_index: u32, live: LiveConfig) -> LiveConfig {
            live
        }
        fn record_counts(&self, _file_index: u32, live: RecordCounts) -> RecordCounts {
            live
        }
        fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue> {
            live
        }
    }

    /// Counts sleeps and their total; never blocks.
    #[derive(Debug, Default)]
    struct CountingClock {
        sleeps: Mutex<Vec<Duration>>,
    }

    impl Clock for CountingClock {
        fn monotonic(&self) -> Duration {
            unreachable!("the aligner reads time only through Sched")
        }
        fn utc_now(&self) -> NaiveDateTime {
            unreachable!("the aligner reads time only through Sched")
        }
        fn local_now(&self) -> NaiveDateTime {
            unreachable!("the aligner reads time only through Sched")
        }
        fn sleep(&self, duration: Duration) {
            self.sleeps.lock().push(duration);
        }
    }

    #[derive(Debug, Default)]
    struct TapLog {
        rows: Mutex<Vec<Vec<(u16, i64)>>>,
    }

    impl PreviewTap for TapLog {
        fn on_row(&self, row: &PreviewRow<'_>) {
            assert_eq!(row.cams.len(), row.frame_ids.len());
            self.rows.lock().push(row.cams.iter().map(|c| c.0).zip(row.frame_ids.iter().copied()).collect());
        }
    }

    #[derive(Debug, Default)]
    struct SlotLog {
        clears: AtomicUsize,
    }

    impl PreviewSlots for SlotLog {
        fn latest(&self, _cam: CamIdx) -> Option<PreviewFrame> {
            None
        }
        fn clear_all(&self) {
            self.clears.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct FixedSnapshot(Option<SchedValue>);

    impl SnapshotSource for FixedSnapshot {
        fn latest_snapshot(&self) -> Option<SchedValue> {
            self.0.clone()
        }
    }

    struct Rig {
        sched: Arc<ScriptSched>,
        clock: Arc<CountingClock>,
        console: Arc<CaptureConsole>,
        bus: Arc<RecordingStatusBus>,
        tap: Arc<TapLog>,
        slots: Arc<SlotLog>,
        state: Arc<AlignerState>,
        cam_abort: Vec<Arc<CamAbort>>,
        epoch: Arc<TrialEpoch>,
        hard_abort: Arc<HardAbort>,
        config: AlignerConfig,
        monitor: Option<Arc<dyn SnapshotSource>>,
        preview: bool,
    }

    impl Rig {
        fn new(n: usize, max_frames: i64, steps: Vec<Step>) -> Self {
            let epoch = Arc::new(TrialEpoch::new());
            epoch.begin_trial();
            Self {
                sched: Arc::new(ScriptSched::new(steps)),
                clock: Arc::new(CountingClock::default()),
                console: Arc::new(CaptureConsole::new()),
                bus: Arc::new(RecordingStatusBus::new()),
                tap: Arc::new(TapLog::default()),
                slots: Arc::new(SlotLog::default()),
                state: Arc::new(AlignerState::new()),
                cam_abort: (0..n).map(|_| Arc::new(CamAbort::new())).collect(),
                epoch,
                hard_abort: Arc::new(HardAbort::new()),
                config: AlignerConfig {
                    cam_count: n,
                    max_frames,
                    continuous: false,
                    recording: true,
                    chunk_data: false,
                    serial_enabled: false,
                    diagnostics_level: 1,
                    sync_timeout_s: 5.0,
                    timespread_alert_threshold_ms: 5.0,
                    acquisition_frame_rate: 30.0,
                    stop_liveness: DEFAULT_STOP_LIVENESS,
                },
                monitor: None,
                preview: false,
            }
        }

        fn aligner(&self) -> Aligner {
            let deps = AlignerDeps {
                sched: self.sched.clone(),
                clock: self.clock.clone(),
                console: self.console.clone(),
                progress: Arc::new(BusProgress::new(self.bus.clone(), "Recording")),
                monitor: self.monitor.clone(),
                preview: self.preview.then(|| self.tap.clone() as Arc<dyn PreviewTap>),
                slots: self.slots.clone(),
                cam_abort: self.cam_abort.clone(),
                epoch: self.epoch.current(),
                hard_abort: self.hard_abort.clone(),
                state: self.state.clone(),
            };
            Aligner::new(self.config.clone(), deps).expect("valid aligner setup")
        }

        fn run(&self) -> AlignerReport {
            self.aligner().run()
        }

        fn rows(&self) -> Vec<SyncedRow> {
            self.sched.with(|s| s.rows.clone())
        }

        fn progress(&self) -> Vec<f64> {
            self.bus
                .events()
                .into_iter()
                .filter_map(|e| match e {
                    BusEvent::Status(StatusEvent { status, progress: Some(p) }) => {
                        assert_eq!(status, "Recording");
                        Some(p)
                    }
                    _ => None,
                })
                .collect()
        }

        fn aborted(&self) -> Vec<bool> {
            self.cam_abort.iter().map(|latch| latch.is_active(&self.epoch)).collect()
        }
    }

    fn row(items: Vec<MetaItem>) -> Step {
        Step::Row { depths: vec![1; items.len()], items }
    }

    fn wait(first: &[bool], second: &[bool], mono: f64) -> Step {
        Step::Wait { first: first.to_vec(), second: second.to_vec(), mono }
    }

    const MS: i64 = 1_000_000;
    /// The frame period at 30 fps, as the cameras' integer timestamps.
    const PERIOD: i64 = 33_333_333;

    #[test]
    fn clean_rows_carry_python_values_and_end_at_max_frames() {
        let rig = Rig::new(
            2,
            3,
            vec![
                row(vec![frame(5, 100 * MS), frame(7, 101 * MS)]),
                row(vec![frame(6, 100 * MS + PERIOD), frame(8, 101 * MS + PERIOD)]),
                row(vec![frame(7, 100 * MS + 2 * PERIOD), frame(9, 101 * MS + 2 * PERIOD)]),
            ],
        );
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::MaxFrames);
        assert_eq!((report.frame_counter, report.frame_idx), (3, 3));
        assert!(report.aborted.is_empty());
        assert_eq!(report.initial_timestamps, vec![100 * MS, 101 * MS]);

        let rows = rig.rows();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].timestamps, vec![100 * MS, 101 * MS]);
        assert_eq!(rows[0].frame_ids, vec![5, 7]);
        assert_eq!(rows[0].frame_id_cross_delta, vec![0, 2]);
        assert_eq!(rows[0].queue_depths, vec![1, 1]);
        assert_eq!(rows[0].sync_wait_cycles, 0);
        assert!(rows[0].sync_bottleneck_cameras.is_empty());
        assert_eq!((rows[1].real_time, rows[1].local_time), (at(1000), at(1001)));
        assert_eq!(rows[0].frame_ids_abs, None);
        assert_eq!(rows[0].chunk_serial_data, None);
        assert_eq!(rows[0].serial_msgs, None);

        // Progress is emitted before each row: frame_idx / max_frames.
        assert_eq!(rig.progress(), vec![0.0, 1.0 / 3.0, 2.0 / 3.0]);
        // Exit protocol: flag with the final counter, receivers, slots.
        assert_eq!(
            rig.state.exit(),
            Some(AlignerExitInfo { end: AlignerEnd::MaxFrames, frame_counter: 3 })
        );
        assert!(rig.state.has_exited());
        assert_eq!(rig.sched.with(|s| s.exits.clone()), vec![(AlignerExit::MaxFrames, vec![])]);
        assert_eq!(rig.slots.clears.load(Ordering::SeqCst), 1);
        assert_eq!(rig.aborted(), vec![false, false]);
        assert!(rig.clock.sleeps.lock().is_empty());
        assert!(rig.console.lines().is_empty());
    }

    #[test]
    fn chunk_and_serial_columns_follow_the_config() {
        let mut rig = Rig::new(1, 1, vec![row(vec![frame(3, 5)])]);
        rig.config.chunk_data = true;
        rig.config.serial_enabled = true;
        rig.run();
        let rows = rig.rows();
        assert_eq!(rows[0].frame_ids_abs, Some(vec![1003]));
        assert_eq!(rows[0].chunk_serial_data, Some(vec![10]));
        assert_eq!(rows[0].serial_msgs, Some(vec![SerialMsg::EMPTY]));
    }

    #[test]
    fn waits_poll_every_100_ms_and_the_second_scan_is_the_one_stored() {
        // The first scan finds camera 0 empty; by the second scan camera 0 has
        // a frame and camera 1 is the empty one. Then a wait whose second scan
        // is empty altogether, then the row.
        let rig = Rig::new(
            2,
            1,
            vec![
                wait(&[true, false], &[false, true], 10.0),
                wait(&[false, true], &[false, false], 10.1),
                row(vec![frame(1, 5), frame(1, 6)]),
            ],
        );
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::MaxFrames);
        let rows = rig.rows();
        assert_eq!(rows[0].sync_wait_cycles, 2);
        // The last second scan, although it found nothing empty.
        assert!(rows[0].sync_bottleneck_cameras.is_empty());
        assert_eq!(*rig.clock.sleeps.lock(), vec![ALIGNER_POLL, ALIGNER_POLL]);
        assert_eq!(ALIGNER_POLL, Duration::from_millis(100));

        let rig = Rig::new(
            2,
            1,
            vec![wait(&[true, false], &[false, true], 10.0), row(vec![frame(1, 5), frame(1, 6)])],
        );
        rig.run();
        assert_eq!(rig.rows()[0].sync_bottleneck_cameras, vec![1]);
        // Both scans were made, each once, in Python's order.
        let calls = rig.sched.with(|s| s.calls.clone());
        assert_eq!(
            calls,
            vec![
                "stop_recording", "scan_first", "scan_second", "mono_start",
                "stop_recording", "scan_first", "row_depths", "json_put",
            ]
        );
    }

    #[test]
    fn wait_accounting_is_reset_by_every_row() {
        let rig = Rig::new(
            1,
            2,
            vec![
                wait(&[true], &[true], 1.0),
                row(vec![frame(1, 5)]),
                row(vec![frame(2, 5 + PERIOD)]),
            ],
        );
        rig.run();
        let rows = rig.rows();
        assert_eq!((rows[0].sync_wait_cycles, rows[1].sync_wait_cycles), (1, 0));
        assert_eq!(rows[0].sync_bottleneck_cameras, vec![0]);
        assert!(rows[1].sync_bottleneck_cameras.is_empty());
    }

    #[test]
    fn timeout_events_follow_pythons_rule_and_rounding() {
        // Waits at t = 100.0 (start), 105.0 (not > 5), 105.126 (5.126 > 5:
        // event, timer reset to 105.126), 110.1 (4.974: nothing), then a row.
        let mut rig = Rig::new(
            2,
            1,
            vec![
                wait(&[false, true], &[false, true], 100.0),
                wait(&[false, true], &[false, true], 105.0),
                wait(&[false, true], &[true, true], 105.126),
                wait(&[false, true], &[false, true], 110.1),
                row(vec![frame(1, 5), frame(1, 6)]),
            ],
        );
        let snapshot = SchedValue::Dict(vec![
            ("wall_clock".into(), SchedValue::Float(1.5)),
            ("nic".into(), SchedValue::Str("lo".into())),
            ("cpu".into(), SchedValue::List(vec![SchedValue::Int(3), SchedValue::Null])),
        ]);
        rig.monitor = Some(Arc::new(FixedSnapshot(Some(snapshot))));
        rig.sched.with(|s| s.timeout_depths = vec![9, 0]);
        rig.run();

        let events = rig.state.sync_timeout_events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].frame_idx, 0);
        assert_eq!(events[0].elapsed_s.to_bits(), 5.13f64.to_bits());
        assert_eq!(events[0].empty_cameras, vec![CamIdx(0), CamIdx(1)]);
        assert_eq!(events[0].queue_depths, vec![9, 0]);

        let serials = vec!["24000001".to_owned(), "24000002".to_owned()];
        let value = rig.state.late_value(LateKey::SyncTimeoutEvents, &serials).expect("non-empty");
        assert_eq!(
            dumps(&value, &Profile::SIDECAR).unwrap(),
            "[{\"frame_idx\": 0, \"elapsed_s\": 5.13, \"empty_cameras\": [\"24000001\", \
             \"24000002\"], \"queue_depths\": {\"24000001\": 9, \"24000002\": 0}, \
             \"system_snapshot\": {\"wall_clock\": 1.5, \"nic\": \"lo\", \"cpu\": [3, null]}}]"
        );
        assert_eq!(rig.state.late_value(LateKey::TimespreadAlerts, &serials), None);
        assert_eq!(rig.state.late_value(LateKey::PtpOffsetEnd, &serials), None);

        let calls = rig.sched.with(|s| s.calls.clone());
        let monos: Vec<_> = calls.iter().filter(|c| c.starts_with("mono")).copied().collect();
        assert_eq!(
            monos,
            vec!["mono_start", "mono_elapsed", "mono_elapsed", "mono_reset", "mono_elapsed"]
        );
    }

    #[test]
    fn a_monitor_without_a_snapshot_and_no_monitor_leave_the_key_out() {
        for monitor in [None, Some(Arc::new(FixedSnapshot(None)) as Arc<dyn SnapshotSource>)] {
            let asked = monitor.is_some();
            let mut rig = Rig::new(
                1,
                1,
                vec![wait(&[true], &[true], 0.0), wait(&[true], &[true], 6.0), row(vec![frame(1, 5)])],
            );
            rig.monitor = monitor;
            rig.sched.with(|s| s.timeout_depths = vec![0]);
            rig.run();
            let events = rig.state.sync_timeout_events();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].system_snapshot, None);
            // The monitor is consulted (an observation) only when it exists.
            let calls = rig.sched.with(|s| s.calls.clone());
            assert_eq!(calls.contains(&"latest_snapshot"), asked);
        }
    }

    #[test]
    fn level_0_reads_no_elapsed_time_and_writes_no_timeout_event() {
        let mut rig = Rig::new(
            1,
            1,
            vec![wait(&[true], &[true], 0.0), wait(&[true], &[true], 60.0), row(vec![frame(1, 5)])],
        );
        rig.config.diagnostics_level = 0;
        rig.run();
        assert!(rig.state.sync_timeout_events().is_empty());
        let calls = rig.sched.with(|s| s.calls.clone());
        assert_eq!(calls.iter().filter(|c| c.starts_with("mono")).count(), 1);
        assert_eq!(rig.rows()[0].sync_wait_cycles, 2);
    }

    #[test]
    fn stop_sets_the_stop_frame_and_ends_ten_rows_later() {
        let steps: Vec<Step> = (1..=20).map(|i| row(vec![frame(i, i * PERIOD)])).collect();
        let rig = Rig::new(1, 100, steps);
        // Seen at the top of the fourth iteration: three rows exist.
        rig.sched.with(|s| s.stop_at = Some(3));
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::StopFrame);
        assert_eq!((report.frame_counter, report.frame_idx), (13, 13));
        assert_eq!(rig.rows().len(), 13);
        assert_eq!(rig.sched.with(|s| s.stop_frame), Some(13));

        let lines = rig.console.lines();
        assert_eq!(lines[0], "setting stop frame");
        assert_eq!(lines[1], "stop_frame 13");
        assert_eq!(lines[2], "cleaning_up 4 13 100");
        assert_eq!(lines[lines.len() - 2], "cleaning_up 13 13 100");
        assert_eq!(lines[lines.len() - 1], "exiting metadata loop");
        assert_eq!(lines.len(), 2 + 10 + 1);
        assert_eq!(rig.sched.with(|s| s.exits.clone()), vec![(AlignerExit::StopFrame, vec![])]);
    }

    #[test]
    fn an_end_item_discards_the_tuple_after_popping_every_camera() {
        // K6: camera 0 delivers its end marker; camera 1's frame of the same
        // tuple is popped and lost, and nothing of the row is produced.
        let rig = Rig::new(
            2,
            10,
            vec![
                row(vec![frame(1, PERIOD), frame(1, PERIOD)]),
                row(vec![MetaItem::End, frame(2, 2 * PERIOD)]),
            ],
        );
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::EndItem);
        assert_eq!(report.frame_counter, 1);
        assert_eq!(rig.rows().len(), 1);
        assert_eq!(rig.progress(), vec![0.0]);
        assert_eq!(rig.sched.with(|s| s.pending.len()), 0, "both items of the tuple were popped");
        assert_eq!(rig.sched.with(|s| s.exits.clone()), vec![(AlignerExit::EndItem, vec![])]);
        // K46: nobody is aborted.
        assert_eq!(rig.aborted(), vec![false, false]);
        assert_eq!(rig.slots.clears.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn continuous_mode_restarts_frame_idx_each_segment_and_never_matches_the_stop_frame() {
        // Segment length 3. K6: after the first segment the segment-relative
        // frame_idx cannot reach the global stop frame; the end marker ends it.
        let mut steps: Vec<Step> = (1..=8).map(|i| row(vec![frame(i, i * PERIOD)])).collect();
        steps.push(row(vec![MetaItem::End]));
        let mut rig = Rig::new(1, 3, steps);
        rig.config.continuous = true;
        rig.sched.with(|s| s.stop_at = Some(4));
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::EndItem);
        assert_eq!(report.frame_counter, 8);
        // update_progress: 0/3, 1/3, 2/3, 3/3 (then reset), 1/3, 2/3, 3/3, 1/3.
        let third = 1.0 / 3.0;
        assert_eq!(rig.progress(), vec![0.0, third, 2.0 / 3.0, 1.0, third, 2.0 / 3.0, 1.0, third]);
        assert_eq!(rig.sched.with(|s| s.stop_frame), Some(14));
        // The timestamp of the first row of the latest segment (row 7).
        assert_eq!(report.initial_timestamps, vec![7 * PERIOD]);
        let lines = rig.console.lines();
        assert_eq!(lines[1], "stop_frame 14");
        assert!(lines.iter().all(|l| l != "exiting metadata loop"));
    }

    #[test]
    fn ptp_jump_rule_is_exact() {
        // 30 fps: expected 33.333... ms, threshold 10 x expected.
        let expected_ms = 1000.0 / 30.0;
        let t0 = 1_000 * MS;
        let at_limit = t0 + (11.0 * expected_ms * 1e6) as i64; // |jump| == 10 x expected: no event
        let forward = at_limit + 400 * MS; // interval 400 ms
        let backward = forward - 350 * MS; // interval -350 ms
        let rig = Rig::new(
            2,
            6,
            vec![
                row(vec![frame(1, t0), frame(1, t0)]),
                row(vec![frame(2, at_limit), frame(2, t0 + PERIOD)]),
                row(vec![frame(3, forward), placeholder(3)]),
                row(vec![frame(4, backward), frame(4, t0 + 500 * MS)]),
                row(vec![frame(5, backward + PERIOD), frame(5, t0 + 500 * MS + PERIOD)]),
                row(vec![frame(6, backward + 2 * PERIOD), frame(6, t0 + 500 * MS + 2 * PERIOD)]),
            ],
        );
        rig.run();
        let mut events = Vec::new();
        rig.state.ptp_jump_events_since(0, &mut events);
        assert_eq!(rig.state.ptp_jump_event_count(), 2);
        // Camera 1: a placeholder (timestamp 0) hides both of its intervals,
        // also the 466 ms one across it, because prev becomes 0.
        assert_eq!(
            events,
            vec![
                PtpJumpEvent {
                    cam: CamIdx(0),
                    frame_idx: 2,
                    jump_ms: py_round(400.0 - expected_ms, 3),
                    direction: JumpDirection::Forward,
                },
                PtpJumpEvent {
                    cam: CamIdx(0),
                    frame_idx: 3,
                    jump_ms: py_round(-350.0 - expected_ms, 3),
                    direction: JumpDirection::Backward,
                },
            ]
        );
        assert_eq!(events[0].jump_ms, 366.667);
        assert_eq!(events[1].jump_ms, -383.333);

        // `ptp_jump_events_since` is the LiveState contract: a suffix.
        let mut tail = Vec::new();
        rig.state.ptp_jump_events_since(1, &mut tail);
        assert_eq!(tail, events[1..]);
        rig.state.ptp_jump_events_since(7, &mut tail);
        assert_eq!(tail.len(), 1);
    }

    #[test]
    fn the_first_row_of_a_segment_never_reports_a_jump() {
        // Continuous, segment length 2: row 3 has frame_idx 0 after the reset
        // (K7), so its huge interval is not an event.
        let mut rig = Rig::new(
            1,
            2,
            vec![
                row(vec![frame(1, PERIOD)]),
                row(vec![frame(2, 2 * PERIOD)]),
                row(vec![frame(3, 3 * PERIOD)]),
                row(vec![frame(4, 900 * PERIOD)]),
                row(vec![MetaItem::End]),
            ],
        );
        rig.config.continuous = true;
        rig.run();
        let mut events = Vec::new();
        rig.state.ptp_jump_events_since(0, &mut events);
        // Row 3 (index 2): update_progress sees frame_idx 2 == segment length
        // and resets to 0. Row 4 is frame_idx 1 of the second segment.
        assert_eq!(events.len(), 1);
        assert_eq!((events[0].frame_idx, events[0].direction), (1, JumpDirection::Forward));
    }

    #[test]
    fn timespread_alerts_compare_unrounded_against_rounded() {
        let t = 1_000 * MS;
        let mut rig = Rig::new(
            3,
            6,
            vec![
                // Exactly at the threshold: not an alert.
                row(vec![frame(1, t), frame(1, t + 5 * MS), frame(1, t)]),
                // 6.0004 ms: alert, stored as 6.0.
                row(vec![frame(2, t), frame(2, t + 6_000_400), frame(2, t + 1)]),
                // 6.0003 ms > the stored 6.0: replaces it (also 6.0).
                row(vec![frame(3, t), frame(3, t + 6_000_300), frame(3, t)]),
                // Placeholders are left out: only one real timestamp, no alert.
                row(vec![frame(4, t), placeholder(4), placeholder(4)]),
                // 7.2506 ms: stored as 7.251.
                row(vec![placeholder(5), frame(5, t + 7_250_600), frame(5, t)]),
                // 5.5 ms: an alert, the maximum stays.
                row(vec![frame(6, t), frame(6, t + 5_500_000), frame(6, t)]),
            ],
        );
        rig.config.acquisition_frame_rate = 1e-9; // keep the PTP rule quiet
        rig.run();
        let alerts = rig.state.timespread_alerts();
        assert_eq!(
            alerts,
            TimespreadAlerts { count: 4, first_frame: 1, last_frame: 5, max_spread_ms: 7.251 }
        );
        let value = rig.state.late_value(LateKey::TimespreadAlerts, &[]).expect("count > 0");
        assert_eq!(
            dumps(&value, &Profile::SIDECAR).unwrap(),
            "{\"count\": 4, \"first_frame\": 1, \"last_frame\": 5, \"max_spread_ms\": 7.251}"
        );
        assert_eq!(TimespreadAlerts::default().to_py().get("max_spread_ms"), Some(&PyValue::Float(0.0)));
    }

    #[test]
    fn level_0_keeps_no_alerts() {
        let t = 1_000 * MS;
        let mut rig = Rig::new(2, 1, vec![row(vec![frame(1, t), frame(1, t + 50 * MS)])]);
        rig.config.diagnostics_level = 0;
        rig.run();
        assert_eq!(rig.state.timespread_alerts(), TimespreadAlerts::default());
        assert_eq!(rig.state.late_value(LateKey::TimespreadAlerts, &[]), None);
    }

    #[test]
    fn preview_rows_exclude_placeholders_and_may_be_empty() {
        let mut rig = Rig::new(
            2,
            3,
            vec![
                row(vec![frame(1, PERIOD), frame(1, PERIOD)]),
                row(vec![placeholder(2), frame(2, 2 * PERIOD)]),
                row(vec![placeholder(3), placeholder(3)]),
            ],
        );
        rig.preview = true;
        rig.config.recording = false;
        rig.run();
        // K34: the all-placeholder row still reaches the callback, empty.
        assert_eq!(*rig.tap.rows.lock(), vec![vec![(0, 1), (1, 1)], vec![(1, 2)], vec![]]);
        // Not recording: nothing goes to the JSON channel, progress still does.
        assert!(rig.rows().is_empty());
        assert_eq!(rig.progress().len(), 3);
        assert!(!rig.sched.with(|s| s.calls.contains(&"json_put")));
    }

    #[test]
    fn without_a_preview_callback_the_tap_is_not_called() {
        let rig = Rig::new(1, 1, vec![row(vec![frame(1, PERIOD)])]);
        rig.run();
        assert!(rig.tap.rows.lock().is_empty());
        // The slots are cleared all the same.
        assert_eq!(rig.slots.clears.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn stop_liveness_aborts_only_the_silent_cameras() {
        const S: u64 = 1_000_000_000;
        // Three cameras. After the stop, cameras 1 and 2 are empty. Camera 2
        // keeps completing grabs for a while (refused or incomplete frames),
        // camera 1 is silent.
        let waits = 4;
        let mut steps = vec![row(vec![frame(1, 5), frame(1, 5), frame(1, 5)])];
        steps.extend((0..waits).map(|i| wait(&[false, true, true], &[false, true, true], i as f64)));
        let mut rig = Rig::new(3, 100, steps);
        rig.config.diagnostics_level = 0;
        rig.sched.with(|s| {
            s.stop_at = Some(1);
            s.liveness = VecDeque::from(vec![
                // The stop wait starts at t = 10 s.
                (10 * S, vec![Some(9 * S), Some(9 * S), Some(9 * S)]),
                // 5 s later camera 1 is silent, but camera 2 grabbed 1 s ago.
                (15 * S, vec![Some(9 * S), Some(9 * S), Some(14 * S)]),
                // Just under the limit for camera 2.
                (19 * S - 1, vec![Some(9 * S), Some(9 * S), Some(14 * S)]),
                // Both silent for 5 s: abort both, not camera 0.
                (19 * S, vec![Some(18 * S), Some(9 * S), Some(14 * S)]),
            ]);
        });
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::StopLiveness);
        assert_eq!(report.aborted, vec![CamIdx(1), CamIdx(2)]);
        assert_eq!(rig.aborted(), vec![false, true, true]);
        assert_eq!(
            rig.sched.with(|s| s.exits.clone()),
            vec![(AlignerExit::StopLiveness, vec![CamIdx(1), CamIdx(2)])]
        );
        assert_eq!(
            rig.state.exit(),
            Some(AlignerExitInfo { end: AlignerEnd::StopLiveness, frame_counter: 1 })
        );
        // The aborting iteration does not sleep.
        assert_eq!(rig.clock.sleeps.lock().len(), waits - 1);
        // Level 0: the DV25 timer is independent of the diagnostics level and
        // no timeout event is invented.
        assert!(rig.state.sync_timeout_events().is_empty());
        assert_eq!(rig.slots.clears.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn stop_liveness_counts_a_camera_that_never_grabbed_as_silent() {
        const S: u64 = 1_000_000_000;
        let steps = vec![wait(&[true], &[true], 0.0), wait(&[true], &[true], 0.1)];
        let rig = Rig::new(1, 100, steps);
        rig.sched.with(|s| {
            s.stop_at = Some(0);
            s.liveness = VecDeque::from(vec![(S, vec![None]), (6 * S, vec![None])]);
        });
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::StopLiveness);
        assert_eq!(report.aborted, vec![CamIdx(0)]);
        assert_eq!(report.frame_counter, 0);
    }

    #[test]
    fn stop_liveness_timer_restarts_at_every_row_and_needs_an_empty_camera() {
        const S: u64 = 1_000_000_000;
        // Stop seen at iteration 0. A wait at t = 0, a row, then waits at
        // t = 100 s and 104 s: the timer restarted at the row, so 104 s is
        // only 4 s into the new wait. Then a wait whose second scan found
        // nothing empty at 200 s: no camera to judge, no abort. Then rows to
        // the stop frame.
        let mut steps = vec![
            wait(&[true], &[true], 0.0),
            row(vec![frame(1, 5)]),
            wait(&[true], &[true], 1.0),
            wait(&[true], &[true], 2.0),
            wait(&[true], &[false], 3.0),
        ];
        steps.extend((2..=10).map(|i| row(vec![frame(i, 5 + i * PERIOD)])));
        let mut rig = Rig::new(1, 100, steps);
        rig.config.diagnostics_level = 0;
        rig.sched.with(|s| {
            s.stop_at = Some(0);
            s.liveness = VecDeque::from(vec![
                (0, vec![None]),
                (100 * S, vec![None]),
                (104 * S, vec![None]),
                (200 * S, vec![None]),
            ]);
        });
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::StopFrame);
        assert_eq!(report.frame_counter, 10);
        assert_eq!(rig.aborted(), vec![false]);
    }

    #[test]
    fn without_a_stop_a_silent_camera_is_waited_for() {
        // Max-frame mode, no stop: the aligner keeps waiting, as Python does,
        // and never asks for the liveness stamps.
        let mut steps: Vec<Step> = (0..100).map(|i| wait(&[true], &[true], i as f64)).collect();
        steps.push(row(vec![frame(1, 5)]));
        let mut rig = Rig::new(1, 1, steps);
        rig.config.diagnostics_level = 0;
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::MaxFrames);
        assert!(!rig.sched.with(|s| s.calls.contains(&"stop_liveness")));
        assert_eq!(rig.rows()[0].sync_wait_cycles, 100);
    }

    #[test]
    fn a_full_json_channel_is_retried_until_the_row_is_sent() {
        let rig = Rig::new(1, 1, vec![row(vec![frame(1, 5)])]);
        rig.sched.with(|s| s.json_full_for = 3);
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::MaxFrames);
        assert_eq!(rig.rows().len(), 1);
        let calls = rig.sched.with(|s| s.calls.clone());
        assert_eq!(calls.iter().filter(|c| **c == "json_full").count(), 3);
    }

    #[test]
    fn hard_abort_ends_a_blocked_json_send_and_aborts_every_camera() {
        let rig = Rig::new(2, 5, vec![row(vec![frame(1, 5), frame(1, 5)])]);
        rig.sched.with(|s| s.json_full_for = usize::MAX);
        rig.hard_abort.set();
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::HardAbort);
        assert_eq!(report.aborted, vec![CamIdx(0), CamIdx(1)]);
        assert_eq!(rig.aborted(), vec![true, true]);
        assert!(rig.state.has_exited());
        assert_eq!(rig.slots.clears.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn serial_without_chunk_data_ends_where_pythons_aligner_dies() {
        // K28: after the progress update, the frame counter and the clock
        // reads of the first row; nothing is sent.
        let mut rig = Rig::new(1, 8, vec![row(vec![frame(1, 5)])]);
        rig.config.serial_enabled = true;
        rig.config.chunk_data = false;
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::Died(AlignerDeath::SerialWithoutChunk));
        assert_eq!(report.frame_counter, 1);
        assert_eq!(rig.progress(), vec![0.0]);
        assert!(rig.rows().is_empty());
        assert_eq!(report.initial_timestamps, vec![0]);
        assert_eq!(rig.sched.with(|s| s.exits.clone()), vec![(AlignerExit::EndItem, vec![])]);
    }

    #[test]
    fn zero_divisions_end_the_aligner_like_python() {
        // Continuous with segment length 0: dies in update_progress, before
        // the progress callback and the frame counter.
        let mut rig = Rig::new(1, 0, vec![row(vec![frame(1, 5)])]);
        rig.config.continuous = true;
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::Died(AlignerDeath::ZeroSegmentLength));
        assert_eq!(report.frame_counter, 0);
        assert!(rig.progress().is_empty());

        // Max-frame mode with 0 (or fewer) frames: the loop never runs.
        for max_frames in [0, -3] {
            let rig = Rig::new(1, max_frames, vec![]);
            assert_eq!(rig.run().end, AlignerEnd::MaxFrames);
        }

        // Frame rate 0: dies in the PTP rule of the second row, after the
        // counter, with the first row sent.
        let mut rig =
            Rig::new(1, 5, vec![row(vec![frame(1, PERIOD)]), row(vec![frame(2, 2 * PERIOD)])]);
        rig.config.acquisition_frame_rate = 0.0;
        let report = rig.run();
        assert_eq!(report.end, AlignerEnd::Died(AlignerDeath::ZeroFrameRate));
        assert_eq!(report.frame_counter, 2);
        assert_eq!(rig.rows().len(), 1);
    }

    #[test]
    fn a_panic_runs_the_exit_protocol_and_aborts_every_camera() {
        // The script ends early: the scripted Sched panics inside the loop.
        let rig = Rig::new(2, 5, vec![row(vec![frame(1, 5), frame(1, 5)])]);
        let aligner = rig.aligner();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| aligner.run()));
        assert!(result.is_err());
        assert_eq!(
            rig.state.exit(),
            Some(AlignerExitInfo { end: AlignerEnd::Panic, frame_counter: 1 })
        );
        assert_eq!(rig.aborted(), vec![true, true]);
        assert_eq!(
            rig.sched.with(|s| s.exits.clone()),
            vec![(AlignerExit::Panic, vec![CamIdx(0), CamIdx(1)])]
        );
        assert_eq!(rig.slots.clears.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cam_abort_of_an_earlier_trial_is_inert_and_this_trials_is_scoped_to_its_epoch() {
        const S: u64 = 1_000_000_000;
        let steps = vec![wait(&[true], &[true], 0.0), wait(&[true], &[true], 0.1)];
        let rig = Rig::new(1, 100, steps);
        rig.sched.with(|s| {
            s.stop_at = Some(0);
            s.liveness = VecDeque::from(vec![(S, vec![None]), (6 * S, vec![None])]);
        });
        rig.run();
        assert_eq!(rig.aborted(), vec![true]);
        // The next trial's epoch makes the latch inert (T16's aligner half).
        rig.epoch.begin_trial();
        assert_eq!(rig.aborted(), vec![false]);
    }

    #[test]
    fn setup_errors_are_reported() {
        let rig = Rig::new(2, 1, vec![]);
        let deps = |latches: usize| AlignerDeps {
            sched: rig.sched.clone(),
            clock: rig.clock.clone(),
            console: rig.console.clone(),
            progress: Arc::new(NoProgress),
            monitor: None,
            preview: None,
            slots: Arc::new(NoPreviewSlots),
            cam_abort: (0..latches).map(|_| Arc::new(CamAbort::new())).collect(),
            epoch: 1,
            hard_abort: rig.hard_abort.clone(),
            state: rig.state.clone(),
        };
        let config = |n: usize| AlignerConfig { cam_count: n, ..rig.config.clone() };
        assert_eq!(Aligner::new(config(0), deps(0)).unwrap_err(), AlignerSetupError::NoCameras);
        assert_eq!(
            Aligner::new(config(2), deps(1)).unwrap_err(),
            AlignerSetupError::CamAbortCount { cameras: 2, latches: 1 }
        );
        assert_eq!(
            Aligner::new(config(70_000), deps(70_000)).unwrap_err(),
            AlignerSetupError::TooManyCameras(70_000)
        );
        assert!(Aligner::new(config(2), deps(2)).is_ok());
        assert!(AlignerSetupError::NoCameras.to_string().contains("at least one camera"));
    }

    // ----- SlotPreview -----

    struct ArenaSlots {
        frames: Mutex<Vec<Option<PreviewFrame>>>,
    }

    impl PreviewSlots for ArenaSlots {
        fn latest(&self, cam: CamIdx) -> Option<PreviewFrame> {
            self.frames.lock()[cam.index()].clone()
        }
        fn clear_all(&self) {
            self.frames.lock().iter_mut().for_each(|slot| *slot = None);
        }
    }

    #[derive(Default)]
    struct SinkLog {
        rows: Mutex<Vec<Vec<u16>>>,
        ends: AtomicUsize,
    }

    impl PreviewSink for SinkLog {
        fn on_row(&self, frames: &[PreviewFrame]) {
            self.rows.lock().push(frames.iter().map(|f| f.camera_index).collect());
        }
        fn on_end(&self) {
            self.ends.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn slot_preview_is_a_no_op_for_an_empty_row_and_holds_no_slab_afterwards() {
        let arena = Arena::new(64, 4).expect("arena");
        let slot = |cam: u16| {
            Some(PreviewFrame {
                camera_index: cam,
                pixel_format: RawPixelFormat::Mono8,
                width: 8,
                height: 8,
                slab: arena.try_acquire().expect("free slab"),
            })
        };
        // Camera 1's slot is empty (it has not delivered a frame yet).
        let slots = Arc::new(ArenaSlots { frames: Mutex::new(vec![slot(0), None, slot(2)]) });
        let sink = Arc::new(SinkLog::default());
        let tap = SlotPreview::new(slots.clone(), sink.clone());
        assert_eq!(arena.in_use(), 2);

        let cams = [CamIdx(0), CamIdx(1), CamIdx(2)];
        tap.on_row(&PreviewRow { cams: &cams, frame_ids: &[4, 4, 4] });
        // K34: an all-placeholder row shows nothing and does not reach the sink.
        tap.on_row(&PreviewRow { cams: &[], frame_ids: &[] });
        // Only a camera without a frame: nothing to show either.
        tap.on_row(&PreviewRow { cams: &cams[1..2], frame_ids: &[5] });
        assert_eq!(*sink.rows.lock(), vec![vec![0, 2]]);
        assert_eq!(sink.ends.load(Ordering::SeqCst), 0);

        // The tap keeps no lease: clearing the slots frees every slab.
        slots.clear_all();
        assert_eq!(arena.in_use(), 0);
    }

    #[test]
    fn sched_values_convert_with_order_and_float_bits() {
        let value = SchedValue::Dict(vec![
            ("b".into(), SchedValue::Float(f64::from_bits(0x3FB9_9999_9999_999A))),
            ("a".into(), SchedValue::List(vec![SchedValue::Bool(true), SchedValue::Null])),
            ("n".into(), SchedValue::Int(-4)),
        ]);
        assert_eq!(
            dumps(&sched_value_to_py(&value), &Profile::SIDECAR).unwrap(),
            "{\"b\": 0.1, \"a\": [true, null], \"n\": -4}"
        );
    }
}
