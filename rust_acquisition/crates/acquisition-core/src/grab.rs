//! The per-camera grab loop (WP22): the port of `get_camera_image`
//! (`flir_recording_api.py:1735-1988`, plan Appendix D.4 B-25 … B-36 with
//! B-33a) in the order the queue architecture fixes (QA §4.4).
//!
//! One thread per camera runs [`run_grab`]. Per iteration it:
//!
//! 1. reads the stop latch (B-25): at its stop frame it prints, sends
//!    [`MetaItem::End`] and exits; then it reads its epoch-tagged camera abort
//!    and exits **without** `End` if it is active;
//! 2. rolls the segment name over on a segment boundary (B-26, K9);
//! 3. waits for an image with a timeout (DV3; an expiry is not an error and
//!    goes back to 1), and handles an incomplete image (B-27);
//! 4. **admits** the frame (B-33a) before reading anything else from it:
//!    parity always admits; production refuses a frame when the lane's arena is
//!    exhausted (`drop_as_gap`, bounded refusal runs, [`crate::skip`]);
//! 5. reads the timestamp, the frame id and the chunk data (B-28);
//! 6. copies the pixels into the admitted slab and releases the SDK buffer;
//! 7. applies the gap rule (B-29, B-30): skip event, placeholders (K3, K4, K9,
//!    K12);
//! 8. publishes: lane push, **then** the metadata send, then the preview slot
//!    (B-33), and counts the frame (B-35).
//!
//! Every interleaving-dependent step goes through [`Sched`], so a recorded
//! trace (a Python oracle trace or a Rust one) replays the loop
//! deterministically (`tests/replay_grab.rs`).
//!
//! # Differences from Python that are visible only outside the JSON
//!
//! * **The SDK buffer is always released.** Python leaks the image when a
//!   read in step 5 or the gap rule raises (the `except` path has no
//!   `Release()`); here dropping the image returns it. The node-op log
//!   therefore has a `Release` entry Python lacks on those paths.
//! * **Copy before the gap rule.** Python converts the image
//!   (`GetNDArray()`) after inserting placeholders; here the copy and the
//!   `Release` come first, so the SDK buffer is not held across placeholder
//!   sends. A failed conversion is still reported where Python reports it
//!   (after the gap rule, B-34).
//! * A `Release()` that fails where Python's `finally` runs it ends the
//!   thread after the frame was published, as the uncaught exception does in
//!   Python ([`GrabExit::Crashed`]).
//!
//! # Real-time rules (QA §4.1 R1)
//!
//! After the first frame of a trial the steady-state path (steps 1 to 8 for a
//! complete, admitted, in-sequence frame) performs no heap allocation, takes
//! no contended lock and does no file I/O. Rollovers, error paths, skip
//! events and console lines may allocate; they are not steady state.
//! `tests/grab_alloc.rs` asserts the allocation count with a counting
//! allocator.
//!
//! # First-pass scope and extension points (plan §14)
//!
//! Not built: the DV24 continuous-mode placeholder fill (placeholders follow
//! Python in both buffer modes, K4/K44 included; the arm belongs in
//! [`crate::skip::placeholder_piece`]), the ladder beyond L3, quarantine.
//! [`LaneSink::bypassed`] is the hook through which a failed or shed lane
//! (DV27, L4s) makes its grab thread admit without a slab.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use spin_api::{GrabTimeout, ImageOps, NodeValue, SpinError, SpinErrorCode, SpinResult, StreamOps};

use crate::buffers::PreviewLease;
use crate::clock::Clock;
use crate::console::{line, Console, ErrorType, ThrottledPrinter};
use crate::diag::{log_rust_only, DiagnosticsOnce};
use crate::engine_handle::DiagLevel;
use crate::errors::{self, GrabErrorKind};
use crate::eventlog::EventLog;
use crate::naming::TrialNames;
use crate::sched::{Admission, CamIdx, ErrorCounters, MetaPutOutcome, Sched};
use crate::serial_chunk::{process_serial_data, SerialChunkSource, SerialDecode, SerialText};
use crate::sidecar::FrameSkipEvent;
use crate::skip::{
    gap_between, gap_magnitude, inserts_placeholders, placeholder_piece, skip_event, DropLog,
    GapGuard, OverflowPolicy, RefusalRun, RunStep, WARN_GAP_ABOVE,
};
use crate::types::{
    BufferMode, CamAbort, FrameMeta, LaneItem, LanePool, MetaItem, SegTag, SerialMsg, SlabRef,
    TrialEpoch,
};

/// How long one metadata send or lane push waits before the camera abort is
/// checked again (QA §4.4, "Metadata send loop").
pub const SEND_POLL: Duration = Duration::from_millis(100);

/// The step in which a grab thread waits for a slab where it must not refuse
/// (parity, and production before the trial's first admitted frame).
pub const ARENA_WAIT_STEP: Duration = Duration::from_millis(10);

// ---------------------------------------------------------------------------
// Shared trial state
// ---------------------------------------------------------------------------

/// The live counters of one camera's grab thread. Written by that thread
/// only; read by the JSON writer (K8), the watchdog and metrics.
#[derive(Debug, Default)]
pub struct GrabCounters {
    // Python's `camera_error_counters[serial]`, in its key order.
    incomplete_frames: AtomicU64,
    exceptions: AtomicU64,
    image_none: AtomicU64,
    bad_frames: AtomicU64,
    total_acquired: AtomicU64,
    frame_id_gaps: AtomicU64,
    // Rust only: never in the JSON.
    recorder_overflow_drops: AtomicU64,
    grab_timeouts: AtomicU64,
    serial_unrepresentable: AtomicU64,
    lane_bypassed: AtomicU64,
    send_waits: AtomicU64,
    frame_idx: AtomicU64,
    last_grab_ns: AtomicU64,
    last_admit_ns: AtomicU64,
    copy_ns_total: AtomicU64,
    copy_ns_max: AtomicU64,
    copies: AtomicU64,
}

/// The Rust-only counters of one camera (attribution outside the JSON, R4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RustCounters {
    /// Frames refused at admission (`drop_as_gap`, DV22).
    pub recorder_overflow_drops: u64,
    /// Timed image waits that expired (DV3); not an error.
    pub grab_timeouts: u64,
    /// Serial messages the fixed-size [`SerialMsg`] could not hold exactly.
    pub serial_unrepresentable: u64,
    /// Frames and placeholder runs not pushed because the lane was bypassed.
    pub lane_bypassed: u64,
    /// Metadata sends and lane pushes that found their channel full for a
    /// whole [`SEND_POLL`].
    pub send_waits: u64,
    /// The loop's `frame_idx`.
    pub frame_idx: u64,
    /// Monotonic nanoseconds of the last completed grab and of the last
    /// admitted frame; 0 before the first.
    pub last_grab_ns: u64,
    pub last_admit_ns: u64,
    /// Pixel copies made, their total and their longest duration.
    pub copies: u64,
    pub copy_ns_total: u64,
    pub copy_ns_max: u64,
}

fn add(counter: &AtomicU64, n: u64) -> u64 {
    // One writer per counter: a plain load/store pair is enough and cheaper
    // than a locked add.
    let value = counter.load(Ordering::Relaxed).wrapping_add(n);
    counter.store(value, Ordering::Relaxed);
    value
}

impl GrabCounters {
    /// Python's six counters.
    pub fn python(&self) -> ErrorCounters {
        ErrorCounters {
            incomplete_frames: self.incomplete_frames.load(Ordering::Relaxed),
            exceptions: self.exceptions.load(Ordering::Relaxed),
            image_none: self.image_none.load(Ordering::Relaxed),
            bad_frames: self.bad_frames.load(Ordering::Relaxed),
            total_acquired: self.total_acquired.load(Ordering::Relaxed),
            frame_id_gaps: self.frame_id_gaps.load(Ordering::Relaxed),
        }
    }

    /// The Rust-only counters.
    pub fn rust(&self) -> RustCounters {
        RustCounters {
            recorder_overflow_drops: self.recorder_overflow_drops.load(Ordering::Relaxed),
            grab_timeouts: self.grab_timeouts.load(Ordering::Relaxed),
            serial_unrepresentable: self.serial_unrepresentable.load(Ordering::Relaxed),
            lane_bypassed: self.lane_bypassed.load(Ordering::Relaxed),
            send_waits: self.send_waits.load(Ordering::Relaxed),
            frame_idx: self.frame_idx.load(Ordering::Relaxed),
            last_grab_ns: self.last_grab_ns.load(Ordering::Relaxed),
            last_admit_ns: self.last_admit_ns.load(Ordering::Relaxed),
            copies: self.copies.load(Ordering::Relaxed),
            copy_ns_total: self.copy_ns_total.load(Ordering::Relaxed),
            copy_ns_max: self.copy_ns_max.load(Ordering::Relaxed),
        }
    }

    fn clear(&self) {
        for counter in [
            &self.incomplete_frames,
            &self.exceptions,
            &self.image_none,
            &self.bad_frames,
            &self.total_acquired,
            &self.frame_id_gaps,
            &self.recorder_overflow_drops,
            &self.grab_timeouts,
            &self.serial_unrepresentable,
            &self.lane_bypassed,
            &self.send_waits,
            &self.frame_idx,
            &self.last_grab_ns,
            &self.last_admit_ns,
            &self.copy_ns_total,
            &self.copy_ns_max,
            &self.copies,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }
}

/// The segment names of one camera: tag `n` is the `n`-th distinct
/// `base_filename` under which this camera published an item (the trace's
/// `seg`). The grab thread registers a name before it publishes the first
/// item of that segment.
#[derive(Debug, Default)]
pub struct SegmentTable {
    names: Mutex<Vec<String>>,
}

impl SegmentTable {
    fn register(&self, tag: SegTag, name: &str) {
        let mut names = self.names.lock();
        let index = tag.0 as usize;
        if names.len() <= index {
            names.resize_with(index + 1, String::new);
        }
        name.clone_into(&mut names[index]);
    }

    /// Python's `base_filename` of segment `tag`, if the camera has published
    /// under it.
    pub fn name(&self, tag: SegTag) -> Option<String> {
        self.names.lock().get(tag.0 as usize).cloned()
    }

    /// Number of segments announced so far.
    pub fn len(&self) -> usize {
        self.names.lock().len()
    }

    /// `true` before the first published item.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One camera's share of [`TrialShared`].
#[derive(Debug)]
pub struct CamShared {
    serial: String,
    /// The live counters.
    pub counters: GrabCounters,
    /// What the lane refused.
    pub drops: DropLog,
    /// The names of the segments the camera has published.
    pub segments: SegmentTable,
}

impl CamShared {
    /// The camera's serial.
    pub fn serial(&self) -> &str {
        &self.serial
    }
}

/// What the grab threads of one trial share with the rest of the engine: the
/// live state Python keeps in `camera_error_counters` and
/// `_frame_skip_events`, plus the Rust-only attribution.
///
/// The engine builds it once per configure and calls [`TrialShared::begin_trial`]
/// at every trial start. The two `LiveState`-shaped methods
/// ([`TrialShared::error_counters`], [`TrialShared::frame_skip_events_since`])
/// are what the JSON writer's `crate::sidecar::LiveState` forwards to.
#[derive(Debug)]
pub struct TrialShared {
    cams: Box<[CamShared]>,
    skip_events: EventLog<FrameSkipEvent>,
}

impl TrialShared {
    /// State for cameras `serials`, in `cam_serials` order.
    pub fn new<S: AsRef<str>>(serials: &[S]) -> Self {
        let cams = serials
            .iter()
            .map(|serial| CamShared {
                serial: serial.as_ref().to_owned(),
                counters: GrabCounters::default(),
                drops: DropLog::default(),
                segments: SegmentTable::default(),
            })
            .collect();
        Self { cams, skip_events: EventLog::new() }
    }

    /// Reset everything for a new trial. Call before any grab thread of the
    /// trial exists.
    pub fn begin_trial(&self) {
        for cam in self.cams.iter() {
            cam.counters.clear();
            cam.drops.clear();
            cam.segments.names.lock().clear();
        }
        self.skip_events.clear();
    }

    /// Number of cameras.
    pub fn len(&self) -> usize {
        self.cams.len()
    }

    /// `true` for a rig without cameras.
    pub fn is_empty(&self) -> bool {
        self.cams.is_empty()
    }

    /// One camera's state.
    pub fn cam(&self, cam: CamIdx) -> &CamShared {
        &self.cams[cam.index()]
    }

    /// All cameras, in `cam_serials` order.
    pub fn cams(&self) -> &[CamShared] {
        &self.cams
    }

    /// The trial's `frame_skip_events` list.
    pub fn skip_events(&self) -> &EventLog<FrameSkipEvent> {
        &self.skip_events
    }

    /// `LiveState::error_counters`: every camera's six counters as they are
    /// right now.
    pub fn error_counters(&self, out: &mut [ErrorCounters]) {
        for (slot, cam) in out.iter_mut().zip(self.cams.iter()) {
            *slot = cam.counters.python();
        }
    }

    /// `LiveState::frame_skip_events_since`.
    pub fn frame_skip_events_since(&self, start: usize, out: &mut Vec<FrameSkipEvent>) {
        self.skip_events.copy_since(start, out);
    }

    /// The `base_filename` of segment `tag` of camera `cam`. The JSON writer
    /// follows the **last** camera's tags (its frame's `base_filename` is the
    /// row's); each lane's muxer follows its own camera's.
    pub fn segment_name(&self, cam: CamIdx, tag: SegTag) -> Option<String> {
        self.cams.get(cam.index())?.segments.name(tag)
    }

    /// `recorder_overflow_drops` summed over the cameras.
    pub fn recorder_overflow_drops(&self) -> u64 {
        self.cams.iter().map(|cam| cam.counters.rust().recorder_overflow_drops).sum()
    }

    /// The run-log lines for every refusal run of the trial (teardown).
    pub fn drop_report(&self) -> Vec<String> {
        self.cams.iter().flat_map(|cam| cam.drops.report_lines(&cam.serial)).collect()
    }
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// The result of one [`LaneSink::push`].
#[derive(Debug)]
pub enum LanePush {
    /// The item is in the lane.
    Pushed,
    /// The lane stayed full for the whole timeout; the item comes back.
    Full(LaneItem),
    /// The lane's video has stopped; the item comes back and is dropped by
    /// the caller.
    Bypassed(LaneItem),
}

/// The producer end of one camera's lane (QA §4.3). End of stream is
/// signalled by dropping the sink, which [`run_grab`] does on every exit
/// path, unwinding included.
pub trait LaneSink: Send {
    /// `true` once the lane's video has stopped (failed or shed lane): the
    /// grab thread then admits frames without a slab and keeps publishing
    /// metadata (B-33a bypass).
    fn bypassed(&self) -> bool {
        false
    }

    /// Push one item, waiting at most `timeout` for room.
    fn push(&mut self, item: LaneItem, timeout: Duration) -> LanePush;
}

/// A bounded channel as a lane: full means "wait", a dropped receiver means
/// the lane is gone (bypass).
impl LaneSink for crossbeam_channel::Sender<LaneItem> {
    fn push(&mut self, item: LaneItem, timeout: Duration) -> LanePush {
        use crossbeam_channel::SendTimeoutError;
        match self.send_timeout(item, timeout) {
            Ok(()) => LanePush::Pushed,
            Err(SendTimeoutError::Timeout(item)) => LanePush::Full(item),
            Err(SendTimeoutError::Disconnected(item)) => LanePush::Bypassed(item),
        }
    }
}

/// The preview's tap on a grab thread (DV13): a slot per camera that keeps
/// the latest real frame.
pub trait PreviewTap: Send + Sync {
    /// `true` while a preview consumer wants frames. Read once per frame; a
    /// frame is leased for the preview only when it is.
    fn active(&self) -> bool;

    /// Store the frame. Called after the frame's metadata send. Must not
    /// block: the slot replaces its previous content.
    fn store(&self, cam: CamIdx, frame: PreviewLease, meta: &FrameMeta);
}

/// The two camera attributes `process_serial_data` reads on the grab thread
/// (`camera.ChunkSerialDataLength`, `camera.ChunkSerialData`), through
/// simple_pyspin's attribute access.
pub trait ChunkNodes: Send {
    /// `cam.<name>`.
    fn read(&mut self, name: &str) -> SpinResult<NodeValue>;
}

impl<F> ChunkNodes for F
where
    F: FnMut(&str) -> SpinResult<NodeValue> + Send,
{
    fn read(&mut self, name: &str) -> SpinResult<NodeValue> {
        self(name)
    }
}

/// [`ChunkNodes`] for a camera that is never asked (no chunk data, or serial
/// off): every read fails.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoChunkNodes;

impl ChunkNodes for NoChunkNodes {
    fn read(&mut self, name: &str) -> SpinResult<NodeValue> {
        Err(SpinError::Attribute(name.to_owned()))
    }
}

/// Fault injection at the two points where the oracle's scenario harness
/// injects (`acq_put_raise`, `release_raise`). Production uses [`NoFaults`].
pub trait GrabFaults: Send {
    /// Called after the lane push of a real frame and before its metadata
    /// send. `Err(text)` is an exception Python would raise there: the frame
    /// stays in the video and is counted as a bad frame (B-34, the §6.5
    /// model's `+1`).
    fn before_meta_send(&mut self, _frame_id: i64) -> Result<(), String> {
        Ok(())
    }

    /// Called after an image was released. `Some(text)` is a `Release()` that
    /// raised after releasing.
    fn after_release(&mut self, _frame_id: Option<i64>) -> Option<String> {
        None
    }
}

/// No injected faults.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoFaults;

impl GrabFaults for NoFaults {}

struct NodesSource<'a, N: ChunkNodes + ?Sized>(&'a mut N);

/// What reading a chunk node can fail with: the camera's error, or a value
/// the decoder cannot take.
enum ChunkReadError {
    Spin(SpinError),
    Value(String),
}

impl<N: ChunkNodes + ?Sized> SerialChunkSource for NodesSource<'_, N> {
    type Error = ChunkReadError;

    fn chunk_serial_data_length(&mut self) -> Result<i64, Self::Error> {
        match self.0.read("ChunkSerialDataLength").map_err(ChunkReadError::Spin)? {
            NodeValue::Int(length) => Ok(length),
            // Python compares the attribute with 5; a non-integer is not 5.
            _ => Ok(-1),
        }
    }

    fn chunk_serial_data(&mut self) -> Result<SerialText, Self::Error> {
        match self.0.read("ChunkSerialData").map_err(ChunkReadError::Spin)? {
            NodeValue::Str(text) => {
                SerialText::from_str_lossless(&text).map_err(|e| ChunkReadError::Value(e.to_string()))
            }
            other => Err(ChunkReadError::Value(format!("ChunkSerialData is not a string: {other:?}"))),
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration and result
// ---------------------------------------------------------------------------

/// The recording part of a trial, absent for preview and `validate_sync`
/// (`video_base_file is None`).
#[derive(Debug, Clone)]
pub struct GrabRecording {
    /// `self.video_base_file`: the first segment's `base_filename`.
    pub first_filename: String,
    /// The parts of the trial name `update_filename` needs.
    pub names: TrialNames,
}

impl GrabRecording {
    /// From `start_acquisition`'s `recording_path`.
    pub fn from_recording_path(recording_path: &str) -> Self {
        let names = TrialNames::from_recording_path(recording_path);
        Self { first_filename: names.video_base_file.clone(), names }
    }
}

/// What one grab thread needs to know about its trial.
#[derive(Debug, Clone)]
pub struct GrabConfig {
    /// The camera's index in `cam_serials`.
    pub cam: CamIdx,
    /// `camera.DeviceSerialNumber`.
    pub serial: String,
    pub mode: BufferMode,
    /// `acquisition_type == "continuous"`.
    pub continuous: bool,
    /// `self.video_segment_len`, which is also the loop's `max_frames`
    /// (`fra:1597`): the trial length in max-frame mode, the segment length
    /// in continuous mode.
    pub video_segment_len: i64,
    /// `Some` when the trial records.
    pub recording: Option<GrabRecording>,
    /// `self.acquisition_frame_rate` (K10: the last camera's rate), used by
    /// `update_filename`.
    pub acquisition_frame_rate: f64,
    /// `self.chunk_data`: read `ChunkFrameID` and the serial chunk.
    pub chunk_data: bool,
    /// `gpio_settings["line3"]`; only `SerialOn` enables the serial decode.
    pub line3: String,
    /// `frame_skip_recovery`.
    pub frame_skip_recovery: bool,
    /// The refusal-run rule of the lane (production).
    pub overflow: OverflowPolicy,
    /// The timeout of one image wait (DV3).
    pub grab_timeout: GrabTimeout,
}

impl GrabConfig {
    /// A max-frame, non-recording parity trial of `max_frames` frames with
    /// everything optional switched off; set the other fields as needed.
    pub fn new(cam: CamIdx, serial: impl Into<String>, max_frames: i64) -> Self {
        Self {
            cam,
            serial: serial.into(),
            mode: BufferMode::Parity,
            continuous: false,
            video_segment_len: max_frames,
            recording: None,
            acquisition_frame_rate: 30.0,
            chunk_data: false,
            line3: "Off".to_owned(),
            frame_skip_recovery: true,
            overflow: OverflowPolicy { exit_lane_in_use: 0, hysteresis: Duration::from_secs(2) },
            grab_timeout: GrabTimeout::ENGINE,
        }
    }
}

/// Why a grab thread ended (QA §4.11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrabExit {
    /// The loop condition became false (`frame_idx >= max_frames`). No `End`.
    MaxFrames,
    /// The stop frame was reached (B-25). `End` was sent.
    Stop,
    /// `-1002` / `no longer valid` (B-31). `End` was sent.
    Disconnected,
    /// `-1012` / `aborted` (B-31). `End` was sent.
    StreamAborted,
    /// The camera abort was active (DV25, shutdown). No `End`.
    Aborted,
    /// An error Python does not catch ended the thread (a failing
    /// `update_filename` at the loop top, a `Release()` that raised in the
    /// `finally`). No `End`: the camera looks silent, as in Python.
    Crashed(String),
    /// The loop panicked; caught at the thread entry. No `End`.
    Panicked(String),
}

impl GrabExit {
    /// `true` for the exits after which the thread sent `End` (unless the
    /// metadata channel was already closed).
    pub const fn sends_end(&self) -> bool {
        matches!(self, Self::Stop | Self::Disconnected | Self::StreamAborted)
    }
}

/// What a grab thread reports when it ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrabReport {
    pub exit: GrabExit,
    /// The loop's final `frame_idx`.
    pub frame_idx: i64,
    /// The aligner had dropped its receiver (K46).
    pub meta_closed: bool,
    /// The trial admitted at least one frame.
    pub first_admitted: bool,
}

/// What a grab thread borrows from the engine.
pub struct GrabCtx<'a> {
    pub sched: &'a dyn Sched,
    pub clock: &'a dyn Clock,
    pub console: &'a dyn Console,
    pub diagnostics: &'a DiagnosticsOnce,
    pub shared: &'a TrialShared,
    /// The camera's lane pool. `None` when the trial has no pixel path at all
    /// (no recording and no preview).
    pub pool: Option<&'a LanePool>,
    pub cam_abort: &'a CamAbort,
    pub epoch: &'a TrialEpoch,
    pub preview: Option<&'a dyn PreviewTap>,
}

/// What a grab thread owns: dropped when the loop ends, which closes the
/// lane (EOS) and returns the stream handle.
pub struct GrabParts<S, N, L, F = NoFaults> {
    pub stream: S,
    pub nodes: N,
    pub lane: L,
    pub faults: F,
}

// ---------------------------------------------------------------------------
// The timed wait
// ---------------------------------------------------------------------------

enum Grabbed<I> {
    /// The wait expired (DV3).
    Expired,
    Image(I),
    Failed(SpinError),
}

fn is_timeout(error: &SpinError) -> bool {
    matches!(error, SpinError::Spinnaker { code, .. } if *code == SpinErrorCode::TIMEOUT)
}

/// One [`Sched::grab_timeout`] round: wait for the next image.
fn timed_grab<'s, S: StreamOps>(
    sched: &dyn Sched,
    cam: CamIdx,
    stream: &'s mut S,
    timeout: GrabTimeout,
) -> Grabbed<S::Image<'s>> {
    // `Sched::grab_timeout` takes the wait as a closure that it may call more
    // than once (replay retries an expiry that is its own timing). The image
    // borrows the stream, so a safe closure could not hand it out; the stream
    // is reborrowed through a raw pointer instead.
    let stream: *mut S = stream;
    let mut slot: Option<SpinResult<S::Image<'s>>> = None;
    let expired = sched.grab_timeout(cam, &mut || {
        // Drop what an earlier call stored before the stream is used again.
        slot = None;
        // SAFETY: `stream` comes from an exclusive borrow that lasts for `'s`
        // and is used nowhere else in this function. The line above dropped
        // any image an earlier call of this closure stored, so no borrow of
        // the stream is alive here. The image stored in `slot` carries `'s`,
        // the lifetime of the caller's exclusive borrow, so the caller cannot
        // touch the stream while the image lives.
        let result = unsafe { (*stream).next_image(timeout) };
        match result {
            Err(error) if is_timeout(&error) => true,
            other => {
                slot = Some(other);
                false
            }
        }
    });
    match slot {
        _ if expired => Grabbed::Expired,
        Some(Ok(image)) => Grabbed::Image(image),
        Some(Err(error)) => Grabbed::Failed(error),
        // The wait was reported complete without having run.
        None => Grabbed::Expired,
    }
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

enum Flow {
    Continue,
    Exit(GrabExit),
}

/// What step 5 read from an admitted image.
struct FrameReads {
    timestamp: i64,
    frame_id: i64,
    frame_id_abs: i64,
    serial: SerialDecode,
}

struct GrabLoop<'a, N, L, F> {
    cfg: &'a GrabConfig,
    ctx: &'a GrabCtx<'a>,
    counters: &'a GrabCounters,
    drops: &'a DropLog,
    segments: &'a SegmentTable,
    nodes: N,
    lane: L,
    faults: F,
    printer: ThrottledPrinter,
    guard: GapGuard,
    run: RefusalRun,
    in_drop_run: bool,
    frame_idx: i64,
    prev_frame_id: i64,
    first_admitted: bool,
    shape_known: bool,
    meta_closed: bool,
    mapped: bool,
    /// `current_filename`; `None` when not recording.
    current_filename: Option<String>,
    /// Bumped whenever `current_filename` changes to a different name.
    name_version: u64,
    /// `name_version` of the last published item; `None` before the first.
    published_version: Option<u64>,
    tag: SegTag,
}

/// The message of a caught panic.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&'static str>() {
        (*text).to_owned()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

/// Run one camera's grab loop to its end. Blocking; call it on the camera's
/// grab thread ([`spawn_grab`]). `parts` is dropped before the function
/// returns, also when the loop panics: that drop is the lane's end of stream.
/// A panic is caught and reported as [`GrabExit::Panicked`].
pub fn run_grab<S, N, L, F>(cfg: &GrabConfig, ctx: &GrabCtx<'_>, parts: GrabParts<S, N, L, F>) -> GrabReport
where
    S: StreamOps,
    N: ChunkNodes,
    L: LaneSink,
    F: GrabFaults,
{
    let GrabParts { mut stream, nodes, lane, faults } = parts;
    let cam = ctx.shared.cam(cfg.cam);
    let mut state = GrabLoop {
        cfg,
        ctx,
        counters: &cam.counters,
        drops: &cam.drops,
        segments: &cam.segments,
        nodes,
        lane,
        faults,
        printer: ThrottledPrinter::new(),
        guard: GapGuard::for_mode(cfg.mode),
        run: RefusalRun::new(cfg.overflow),
        in_drop_run: false,
        frame_idx: 0,
        prev_frame_id: 0,
        first_admitted: false,
        shape_known: false,
        meta_closed: false,
        mapped: false,
        current_filename: cfg.recording.as_ref().map(|r| r.first_filename.clone()),
        name_version: 0,
        published_version: None,
        tag: SegTag(0),
    };
    let exit = match catch_unwind(AssertUnwindSafe(|| state.run(&mut stream))) {
        Ok(exit) => exit,
        Err(payload) => GrabExit::Panicked(panic_text(payload.as_ref())),
    };
    let report = GrabReport {
        exit,
        frame_idx: state.frame_idx,
        meta_closed: state.meta_closed,
        first_admitted: state.first_admitted,
    };
    // The lane's end of stream, then the stream handle.
    drop(state);
    drop(stream);
    report
}

impl<N: ChunkNodes, L: LaneSink, F: GrabFaults> GrabLoop<'_, N, L, F> {
    fn cam(&self) -> CamIdx {
        self.cfg.cam
    }

    fn now_ns(&self) -> u64 {
        u64::try_from(self.ctx.clock.monotonic().as_nanos()).unwrap_or(u64::MAX)
    }

    fn recording(&self) -> bool {
        self.current_filename.is_some()
    }

    fn abort_active(&self) -> bool {
        self.ctx.sched.grab_cam_abort(self.cam(), self.ctx.cam_abort.is_active(self.ctx.epoch))
    }

    /// `throttled_print(error_type, msg)`; the message is built only when it
    /// is printed.
    fn throttled(&mut self, error_type: ErrorType, count: u64, msg: &dyn Fn() -> String) {
        let now = self.ctx.sched.throttle_monotonic(self.cam());
        if let Some(text) = self.printer.poll(error_type.as_str(), now, || count, LazyText(msg)) {
            self.ctx.console.line(&text);
        }
    }

    fn run<S: StreamOps>(&mut self, stream: &mut S) -> GrabExit {
        let max_frames = self.cfg.video_segment_len;
        while self.cfg.continuous || self.frame_idx < max_frames {
            // B-25: the stop check, then the camera abort.
            let frame_idx = u64::try_from(self.frame_idx).unwrap_or(0);
            let stop_set = self.ctx.sched.grab_stop_frame_set(self.cam(), frame_idx);
            if stop_set {
                let stop_frame = self.ctx.sched.grab_stop_frame(self.cam());
                if frame_idx >= stop_frame {
                    self.ctx.console.line(&line::stopping_recording(
                        &self.cfg.serial,
                        self.frame_idx,
                        i64::try_from(stop_frame).unwrap_or(i64::MAX),
                    ));
                    return match self.send_meta(MetaItem::End) {
                        Ok(()) => GrabExit::Stop,
                        Err(exit) => exit,
                    };
                }
            }
            if self.abort_active() {
                return GrabExit::Aborted;
            }

            // B-26: rollover. Python evaluates `frame_idx % video_segment_len`
            // outside any `try`, so a failure here ends the thread.
            if self.recording() {
                if self.cfg.video_segment_len == 0 {
                    return GrabExit::Crashed("integer modulo by zero".to_owned());
                }
                if self.frame_idx % self.cfg.video_segment_len == 0 && self.frame_idx != 0 {
                    if let Err(error) = self.update_filename() {
                        return GrabExit::Crashed(error);
                    }
                    let name = self.current_filename.as_deref().unwrap_or_default();
                    self.ctx.console.line(&line::starting_segment(self.frame_idx, &self.cfg.serial, name));
                }
            }

            if !self.mapped {
                self.ctx.sched.thread_map(self.cam());
                self.mapped = true;
            }

            // B-27: the timed wait.
            let flow = match timed_grab(self.ctx.sched, self.cam(), stream, self.cfg.grab_timeout) {
                Grabbed::Expired => {
                    add(&self.counters.grab_timeouts, 1);
                    Flow::Continue
                }
                Grabbed::Failed(error) => {
                    self.counters.last_grab_ns.store(self.now_ns(), Ordering::Relaxed);
                    self.exception(error.to_string())
                }
                Grabbed::Image(image) => {
                    self.counters.last_grab_ns.store(self.now_ns(), Ordering::Relaxed);
                    self.frame(image, stop_set)
                }
            };
            self.counters.frame_idx.store(u64::try_from(self.frame_idx).unwrap_or(0), Ordering::Relaxed);
            if let Flow::Exit(exit) = flow {
                return exit;
            }
        }
        GrabExit::MaxFrames
    }

    /// `current_filename = self.update_filename(current_filename)`.
    fn update_filename(&mut self) -> Result<(), String> {
        let (Some(recording), Some(current)) = (&self.cfg.recording, &self.current_filename) else {
            return Ok(());
        };
        let next = recording
            .names
            .update_filename(current, self.cfg.video_segment_len, self.cfg.acquisition_frame_rate)
            .map_err(|e| e.to_string())?;
        if next != *current {
            // A step of 0 s gives the same name, which is the same file.
            self.name_version += 1;
            self.current_filename = Some(next);
        }
        Ok(())
    }

    /// The tag of the item about to be published, announcing its name first
    /// when this is the first item under that name.
    fn publish_tag(&mut self) -> SegTag {
        let Some(name) = &self.current_filename else {
            return SegTag(0);
        };
        if self.published_version != Some(self.name_version) {
            if self.published_version.is_some() {
                self.tag = SegTag(self.tag.0 + 1);
            }
            self.segments.register(self.tag, name);
            self.published_version = Some(self.name_version);
        }
        self.tag
    }

    /// The metadata send loop (QA §4.4): timed sends until the item is in the
    /// channel, the channel is closed (`meta_closed`, K46) or the camera
    /// abort is active.
    fn send_meta(&mut self, item: MetaItem) -> Result<(), GrabExit> {
        if self.meta_closed {
            return Ok(());
        }
        loop {
            match self.ctx.sched.meta_put(self.cam(), item, SEND_POLL) {
                MetaPutOutcome::Sent => return Ok(()),
                MetaPutOutcome::Closed => {
                    // The aligner is gone: stop publishing, keep recording.
                    self.meta_closed = true;
                    return Ok(());
                }
                MetaPutOutcome::TimedOut => {
                    add(&self.counters.send_waits, 1);
                    if self.abort_active() {
                        return Err(GrabExit::Aborted);
                    }
                }
            }
        }
    }

    /// Push one item to the lane and report it to the scheduler. `Ok(false)`
    /// when the lane is bypassed and the item was dropped.
    fn push_lane(&mut self, mut item: LaneItem) -> Result<bool, GrabExit> {
        let placeholder = matches!(item, LaneItem::Zero { .. });
        let seg = item.seg_tag();
        loop {
            match self.lane.push(item, SEND_POLL) {
                LanePush::Pushed => {
                    self.ctx.sched.lane_put(self.cam(), placeholder, seg);
                    return Ok(true);
                }
                LanePush::Bypassed(_) => {
                    add(&self.counters.lane_bypassed, 1);
                    return Ok(false);
                }
                LanePush::Full(back) => {
                    item = back;
                    add(&self.counters.send_waits, 1);
                    if self.abort_active() {
                        return Err(GrabExit::Aborted);
                    }
                }
            }
        }
    }

    /// B-31: the `except Exception` body of the first `try`.
    fn exception(&mut self, err_text: String) -> Flow {
        let count = add(&self.counters.exceptions, 1);
        let cfg = self.cfg;
        self.throttled(ErrorType::Exceptions, count, &|| line::failed_to_get_image(&cfg.serial, &err_text));
        let action = errors::grab_exception(&self.cfg.serial, &err_text);
        let (kind, backoff) = (action.kind, action.backoff());
        let sched = self.ctx.sched;
        self.ctx.diagnostics.fire_observed(&self.cfg.serial, action.diagnostic, |serial, code| {
            sched.diagnostic_fired(serial, code);
        });
        let exit = match kind {
            GrabErrorKind::Disconnected => GrabExit::Disconnected,
            GrabErrorKind::StreamAborted => GrabExit::StreamAborted,
            GrabErrorKind::Classified | GrabErrorKind::Other => {
                if let Some(backoff) = backoff {
                    self.ctx.clock.sleep(backoff);
                }
                return Flow::Continue;
            }
        };
        match self.send_meta(MetaItem::End) {
            Ok(()) => Flow::Exit(exit),
            Err(aborted) => Flow::Exit(aborted),
        }
    }

    /// B-34: `bad_frames += 1` and its throttled print.
    fn bad_frame(&mut self, err_text: &str) {
        let count = add(&self.counters.bad_frames, 1);
        let cfg = self.cfg;
        self.throttled(ErrorType::BadFrames, count, &|| line::bad_frame(&cfg.serial, err_text));
    }

    /// Release an image; the error text if `Release()` failed.
    fn release<I: ImageOps>(&mut self, image: I, frame_id: Option<i64>) -> Option<String> {
        let failed = image.release().err().map(|e| e.to_string());
        failed.or_else(|| self.faults.after_release(frame_id))
    }

    /// Wait for a slab where refusing is not allowed, in
    /// [`ARENA_WAIT_STEP`]s, giving up only on the camera abort or the stop
    /// frame.
    fn wait_for_slab(&mut self, pool: &LanePool) -> Result<SlabRef, GrabExit> {
        loop {
            if let Some(slab) = pool.try_acquire() {
                return Ok(slab);
            }
            self.ctx.clock.sleep(ARENA_WAIT_STEP);
            if self.abort_active() {
                return Err(GrabExit::Aborted);
            }
            let frame_idx = u64::try_from(self.frame_idx).unwrap_or(0);
            if self.ctx.sched.grab_stop_frame_set(self.cam(), frame_idx)
                && frame_idx >= self.ctx.sched.grab_stop_frame(self.cam())
            {
                return match self.send_meta(MetaItem::End) {
                    Ok(()) => Err(GrabExit::Stop),
                    Err(exit) => Err(exit),
                };
            }
        }
    }

    /// B-33a: the live admission decision for the image just grabbed.
    fn admit(&mut self, stop_set: bool, preview: bool) -> Result<(Admission, Option<SlabRef>), GrabExit> {
        let recording = self.recording();
        if recording && self.lane.bypassed() {
            return Ok((Admission::Bypass, None));
        }
        let Some(pool) = self.ctx.pool else {
            return Ok((if recording { Admission::Bypass } else { Admission::Admitted }, None));
        };
        if !recording {
            // Pixels are wanted by the preview only: never wait, never refuse.
            return Ok((Admission::Admitted, if preview { pool.try_acquire() } else { None }));
        }
        if self.cfg.mode == BufferMode::Parity {
            // Parity never refuses; its arena does not bind (QA §4.3).
            return Ok((Admission::Admitted, Some(self.wait_for_slab(pool)?)));
        }
        let now = self.now_ns();
        if self.first_admitted
            && self.run.step(now, pool.current().lane_in_use(), stop_set) == RunStep::Refuse
        {
            return Ok((Admission::Refused, None));
        }
        let slab = pool.try_acquire();
        if !self.first_admitted {
            // The overflow policy is never applied before the first admitted
            // frame of the trial.
            return match slab {
                Some(slab) => Ok((Admission::Admitted, Some(slab))),
                None => Ok((Admission::Admitted, Some(self.wait_for_slab(pool)?))),
            };
        }
        self.run.acquired(slab.is_some(), now, stop_set);
        Ok(match slab {
            Some(slab) => (Admission::Admitted, Some(slab)),
            None => (Admission::Refused, None),
        })
    }

    /// B-28: timestamp, frame id, chunk frame id and serial chunk.
    fn read_frame<I: ImageOps>(&mut self, image: &I) -> Result<FrameReads, String> {
        // Two's complement, as the SDK's unsigned values reach Python.
        #[allow(clippy::cast_possible_wrap)]
        let timestamp = image.timestamp().map_err(|e| e.to_string())? as i64;
        #[allow(clippy::cast_possible_wrap)]
        let frame_id = image.frame_id().map_err(|e| e.to_string())? as i64;
        let (mut frame_id_abs, mut serial) = (0, SerialDecode::NONE);
        if self.cfg.chunk_data {
            frame_id_abs = image.chunk_frame_id().map_err(|e| e.to_string())?;
            serial = process_serial_data(&self.cfg.line3, &mut NodesSource(&mut self.nodes)).map_err(
                |error| match error {
                    ChunkReadError::Spin(error) => error.to_string(),
                    ChunkReadError::Value(text) => text,
                },
            )?;
        }
        Ok(FrameReads { timestamp, frame_id, frame_id_abs, serial })
    }

    /// Steps 3 (incomplete) to 8 for one grabbed image.
    fn frame<I: ImageOps>(&mut self, image: I, stop_set: bool) -> Flow {
        // B-27: incomplete.
        match image.is_incomplete() {
            Err(error) => return self.exception(error.to_string()),
            Ok(false) => {}
            Ok(true) => {
                let status = match image.status() {
                    Ok(status) => status,
                    Err(error) => return self.exception(error.to_string()),
                };
                let count = add(&self.counters.incomplete_frames, 1);
                let cfg = self.cfg;
                let image_ref = &image;
                self.throttled(ErrorType::IncompleteFrames, count, &|| {
                    line::image_incomplete(&cfg.serial, &image_ref.status_description(status))
                });
                // Python's `Release()` here is inside the `try`.
                return match self.release(image, None) {
                    Some(error) => self.exception(error),
                    None => Flow::Continue,
                };
            }
        }

        // B-33a: admission, before any other read.
        let preview = self.ctx.preview.filter(|tap| tap.active());
        let (live, slab) = match self.admit(stop_set, preview.is_some()) {
            Ok(decision) => decision,
            Err(exit) => return Flow::Exit(exit),
        };
        let decision = self.ctx.sched.admission(self.cam(), live);
        let mut slab = match (decision, slab) {
            (Admission::Refused, _) => return self.refuse(image),
            (Admission::Bypass, _) => None,
            (Admission::Admitted, slab) => slab,
        };
        let bypass = decision == Admission::Bypass || (self.recording() && slab.is_none());
        if self.in_drop_run {
            self.drops.admitted();
            self.in_drop_run = false;
        }

        // B-28.
        let reads = match self.read_frame(&image) {
            Ok(reads) => reads,
            // Python leaves the image unreleased here; dropping it returns
            // the buffer.
            Err(error) => return self.exception(error),
        };
        self.counters.last_admit_ns.store(self.now_ns(), Ordering::Relaxed);

        // B-33, first half: `GetNDArray()` as a copy into the slab, then
        // `Release()`. A failure is reported after the gap rule, where Python
        // meets it.
        let copied = self.copy_pixels(&image, slab.as_mut());
        let release_error = self.release(image, Some(reads.frame_id));

        // B-29: the gap rule.
        let guard_open = self.guard.open(self.prev_frame_id, self.first_admitted);
        if let Some(gap) = gap_between(self.prev_frame_id, reads.frame_id, guard_open) {
            add(&self.counters.frame_id_gaps, gap_magnitude(gap));
            let recovery = self.cfg.frame_skip_recovery;
            let event =
                skip_event(self.cam(), self.frame_idx, self.prev_frame_id, reads.frame_id, gap, recovery);
            let slot = self.ctx.sched.skip_event(self.cam());
            if let Err(error) = self.ctx.shared.skip_events.store(slot, event) {
                log_rust_only(DiagLevel::Error, "skip_event_slot", Some(&self.cfg.serial), &error.to_string());
            }
            if recovery && gap > 0 {
                if gap > WARN_GAP_ABOVE {
                    self.ctx.console.line(&line::skip_gap_warning(
                        &self.cfg.serial,
                        gap,
                        self.prev_frame_id,
                        reads.frame_id,
                    ));
                }
                if inserts_placeholders(recovery, gap, self.recording(), self.shape_known) {
                    match self.placeholders(gap) {
                        Ok(()) => {}
                        Err(PlaceholderStop::Exit(exit)) => return Flow::Exit(exit),
                        // Raised inside Python's first `try`: the `except`
                        // path, with `prev_frame_id` left as it was.
                        Err(PlaceholderStop::Exception(error)) => return self.exception(error),
                    }
                }
            }
        }
        // B-30.
        self.prev_frame_id = reads.frame_id;
        self.first_admitted = true;

        // B-33, second half: publish.
        if let Err(error) = copied {
            self.bad_frame(&error);
            return match release_error {
                Some(error) => Flow::Exit(GrabExit::Crashed(error)),
                None => Flow::Continue,
            };
        }
        self.shape_known = true;
        let seg_tag = self.publish_tag();
        let meta = self.frame_meta(&reads, seg_tag);
        let lease = match (&slab, preview) {
            (Some(slab), Some(_)) => Some(PreviewLease::new(slab)),
            _ => None,
        };
        if self.recording() && !bypass {
            if let Some(slab) = slab.take() {
                let item = LaneItem::Frame { slab, ts: reads.timestamp, seg_tag };
                if let Err(exit) = self.push_lane(item) {
                    return Flow::Exit(exit);
                }
            }
        } else if self.recording() {
            add(&self.counters.lane_bypassed, 1);
        }
        drop(slab);
        if let Err(error) = self.faults.before_meta_send(reads.frame_id) {
            self.bad_frame(&error);
            return match release_error {
                Some(error) => Flow::Exit(GrabExit::Crashed(error)),
                None => Flow::Continue,
            };
        }
        if let Err(exit) = self.send_meta(MetaItem::Frame(meta)) {
            return Flow::Exit(exit);
        }
        if let (Some(tap), Some(lease)) = (preview, lease) {
            tap.store(self.cam(), lease, &meta);
        }
        if let Some(error) = release_error {
            // Python's `finally: im_ref.Release()` raised: nothing catches it.
            return Flow::Exit(GrabExit::Crashed(error));
        }

        // B-35.
        self.frame_idx += 1;
        add(&self.counters.total_acquired, 1);
        Flow::Continue
    }

    /// A refused frame (DV22): the control path of an incomplete frame, with
    /// no read except the frame id for the drop log.
    fn refuse<I: ImageOps>(&mut self, image: I) -> Flow {
        #[allow(clippy::cast_possible_wrap)]
        let frame_id = image.frame_id().ok().map(|id| id as i64);
        // A failed release of a frame that is dropped anyway changes nothing.
        let _ = image.release();
        add(&self.counters.recorder_overflow_drops, 1);
        self.drops.refused(self.frame_idx, frame_id, self.now_ns());
        self.in_drop_run = true;
        Flow::Continue
    }

    /// `im = im_ref.GetNDArray()` into the slab. The pixel bytes are fetched
    /// even when the frame has no slab, so a bad frame is one in every mode.
    fn copy_pixels<I: ImageOps>(&mut self, image: &I, slab: Option<&mut SlabRef>) -> Result<(), String> {
        let data = image.data().map_err(|e| e.to_string())?;
        let Some(slab) = slab else {
            return Ok(());
        };
        let started = Instant::now();
        let target = slab
            .as_mut_slice()
            .ok_or_else(|| "the frame buffer is shared before it was filled".to_owned())?;
        if data.len() != target.len() {
            return Err(format!(
                "image is {} bytes, the configured frame is {} bytes",
                data.len(),
                target.len()
            ));
        }
        target.copy_from_slice(data);
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        add(&self.counters.copies, 1);
        add(&self.counters.copy_ns_total, elapsed);
        if elapsed > self.counters.copy_ns_max.load(Ordering::Relaxed) {
            self.counters.copy_ns_max.store(elapsed, Ordering::Relaxed);
        }
        Ok(())
    }

    fn frame_meta(&mut self, reads: &FrameReads, seg_tag: SegTag) -> FrameMeta {
        let serial_msg = match reads.serial.to_serial_msg() {
            Ok(msg) => msg,
            Err(error) => {
                // `""` and strings with a lone surrogate have no exact
                // `SerialMsg`; the frame count is still exact.
                if add(&self.counters.serial_unrepresentable, 1) == 1 {
                    log_rust_only(
                        DiagLevel::Warn,
                        "serial_msg_unrepresentable",
                        Some(&self.cfg.serial),
                        &error.to_string(),
                    );
                }
                SerialMsg::EMPTY
            }
        };
        FrameMeta {
            timestamp: reads.timestamp,
            frame_id: reads.frame_id,
            frame_id_abs: reads.frame_id_abs,
            serial_frame_count: reads.serial.frame_count,
            serial_msg,
            seg_tag,
            skipped: false,
        }
    }

    /// The placeholder loop of B-29 for a positive `gap` (K3, K4, K9).
    fn placeholders(&mut self, gap: i64) -> Result<(), PlaceholderStop> {
        let max_frames = self.cfg.video_segment_len;
        let mut missing = self.prev_frame_id.wrapping_add(1);
        let mut remaining = gap.unsigned_abs();
        while remaining > 0 {
            let piece = placeholder_piece(remaining, self.frame_idx, self.cfg.video_segment_len, max_frames);
            let seg_tag = self.publish_tag();
            for n in 0..piece {
                // Lane first, then metadata (trace item 6). Parity sends one
                // `Zero{1}` per placeholder, so the lane holds what Python's
                // image queue holds; production sends the piece as one run.
                let count = match self.cfg.mode {
                    BufferMode::Parity => Some(1),
                    BufferMode::Production if n == 0 => Some(u32::try_from(piece).unwrap_or(u32::MAX)),
                    BufferMode::Production => None,
                };
                if let Some(count) = count {
                    let item = LaneItem::Zero { count, first_fid: missing, seg_tag };
                    self.push_lane(item).map_err(PlaceholderStop::Exit)?;
                }
                self.send_meta(MetaItem::Frame(FrameMeta::placeholder(missing, seg_tag)))
                    .map_err(PlaceholderStop::Exit)?;
                missing = missing.wrapping_add(1);
                remaining -= 1;
                self.frame_idx += 1;
                add(&self.counters.total_acquired, 1);
            }
            // K9: on a boundary the name advances here, without a print, and
            // again (with one) at the loop top.
            if self.cfg.video_segment_len != 0
                && self.frame_idx % self.cfg.video_segment_len == 0
                && self.frame_idx != 0
            {
                self.update_filename().map_err(PlaceholderStop::Exception)?;
            }
            // K3; in continuous mode K4/K44.
            if self.frame_idx >= max_frames {
                break;
            }
        }
        Ok(())
    }
}

enum PlaceholderStop {
    Exit(GrabExit),
    Exception(String),
}

/// A message that is formatted only if it is displayed.
struct LazyText<'f>(&'f dyn Fn() -> String);

impl std::fmt::Display for LazyText<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&(self.0)())
    }
}

// ---------------------------------------------------------------------------
// Thread entry
// ---------------------------------------------------------------------------

/// The nice value of a grab thread (QA §4.2: `SCHED_OTHER`, nice −5, never
/// above the Spinnaker threads).
pub const GRAB_NICE: i32 = -5;

/// Lower the calling thread's nice value to [`GRAB_NICE`]. Best effort:
/// without `CAP_SYS_NICE` the kernel refuses and the thread keeps its
/// priority. Returns whether it worked.
pub fn raise_grab_priority() -> bool {
    // SAFETY: `setpriority` with `PRIO_PROCESS` and id 0 changes the nice
    // value of the calling thread on Linux and has no memory effects.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, GRAB_NICE) == 0 }
}

/// Spawn a grab thread named `grab-{serial}` running `body` (normally a call
/// of [`run_grab`]) at [`GRAB_NICE`]. A panic that escapes `body` is caught
/// and reported as [`GrabExit::Panicked`], so the join never fails.
///
/// # Errors
///
/// The OS error of the thread spawn.
pub fn spawn_grab<B>(serial: &str, body: B) -> std::io::Result<std::thread::JoinHandle<GrabReport>>
where
    B: FnOnce() -> GrabReport + Send + 'static,
{
    std::thread::Builder::new().name(format!("grab-{serial}")).spawn(move || {
        raise_grab_priority();
        match catch_unwind(AssertUnwindSafe(body)) {
            Ok(report) => report,
            Err(payload) => GrabReport {
                exit: GrabExit::Panicked(panic_text(payload.as_ref())),
                frame_idx: 0,
                meta_closed: false,
                first_admitted: false,
            },
        }
    })
}
