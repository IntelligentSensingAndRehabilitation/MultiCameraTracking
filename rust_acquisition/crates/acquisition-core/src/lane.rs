//! The lane runtime (WP26): one camera's video path between its grab thread
//! and its [`EncoderSink`] (plan §4.2, §4.4; queue architecture §4.3, §4.5,
//! §4.10, §4.11).
//!
//! ```text
//!  grab-{serial} ──LaneItem──► lane channel ──► enc-{serial} ──► EncoderSink ──► mux-{serial} ──► file
//!      LaneTx (LaneSink)        (bounded)        this module      (encoder crate)
//! ```
//!
//! A [`Lane`] is built at configure around the sink the capacity check
//! assigned to the camera and lives until reset. Per recorded trial,
//! [`Lane::start_trial`] spawns the `enc-{serial}` thread and returns the
//! producer end, a [`LaneTx`], which the engine hands to the camera's grab
//! thread as its [`LaneSink`]; [`Lane::join`] (or [`join_all`]) collects the
//! thread and the sink at trial end.
//!
//! # Rules this module keeps
//!
//! * **R1: a grab thread never waits on encoding, disk or preview.** In
//!   production [`LaneTx::push`] is a non-blocking `try_send` into a channel
//!   that cannot fill by construction ([`crate::overflow::lane_capacity`]);
//!   back-pressure reaches the grab thread only as an exhausted arena, which
//!   it answers by refusing frames (`drop_as_gap`, L3). In parity the push
//!   blocks at Python's image-queue bound, in timed steps, exactly where
//!   Python's `put` blocks.
//! * **End of stream is dropping the [`LaneTx`]** (X6). `run_grab` owns it and
//!   drops it on every exit path, unwinding included, so the drop is the RAII
//!   guard of QA §4.11. The channel delivers every buffered item before it
//!   reports the disconnect, which is the normative "EOS, then drain"
//!   consumer: pushed = popped on every clean exit (I7).
//! * **X4: an encoder or I/O error stops that lane's video and nothing else.**
//!   The lane becomes failed: the encode thread stops calling `push_*`, keeps
//!   taking items (so slabs return to the arena and a parity push never
//!   blocks on a dead lane) and still calls `end_trial`, which finalizes the
//!   file. The grab thread sees [`LaneSink::bypassed`], admits frames without
//!   a slab and keeps publishing metadata, so rows continue.
//! * **Abort scopes** (QA §4.10): the lane ignores the camera abort. It ends
//!   at end of stream, at its own shutdown bound ([`Lane::join`] sets the
//!   lane's `abort_finalize`) or at the process-level [`HardAbort`]; the last
//!   two finalize what was encoded (`MCT_TRUNCATED`).
//! * **Zero runs** arrive already split per segment piece (the grab loop cuts
//!   a placeholder run at every rollover point with
//!   [`crate::skip::placeholder_piece`]), so one `push_placeholders` call
//!   never spans two files. Parity sends one `Zero { count: 1 }` per
//!   placeholder; the item bound then counts as Python's queue does.
//! * **Console.** The sink sees no timestamps, so the two lines Python's
//!   writer thread prints come from here: `Writing FPS: …` when a segment
//!   starts and `{serial}: Finished writing images. Final fps: …` at the end,
//!   with the value NumPy computes ([`FinalFps`]).
//!
//! # First-pass scope (plan §14.2 X2, X4, X6, X8)
//!
//! Built: the lane on a `crossbeam` bounded channel, the parity item bound,
//! failure by error or panic, the shutdown bound with truncation, thread
//! names and nice levels, lane and ladder metrics (L0/L3).
//!
//! Not built, with the place each belongs: the own SPSC ring
//! ([`crate::lane_ring`]; it replaces the channel behind [`LaneTx`] and the
//! receive loop of the encode thread), wedge detection and the DV27 bypass of
//! an encoder stuck inside a driver call ([`crate::watchdog`]; it calls
//! [`LaneStats::fail`], which is all the grab side needs), L4s shedding (a
//! second cause for [`LaneStats::fail`]-like bypass), quarantine
//! ([`crate::quarantine`]) and cpusets ([`crate::affinity`]). In the first
//! pass a lane whose encode thread does not return within its bound plus the
//! abort grace is reported as [`LaneOutcome::Stuck`]: the thread is detached
//! with its sink, [`Lane::needs_restart`] becomes true and the lane refuses
//! further trials, which is the engine's cue to refuse configure until the
//! process restarts.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, RecvTimeoutError, Sender, TrySendError};
use encoder::mux_stage::AbortProbe;
use encoder::segment::LaneControl;
use encoder::sink::{EncoderSink, LaneSummary, RawFrame, SegmentRef, SinkError, TrialEnd};
use parking_lot::{Condvar, Mutex};

use crate::console::{line, Console};
use crate::grab::{LanePush, LaneSink};
use crate::overflow::{self, LadderMetrics, Observation, Params, Policy, Transition};
use crate::types::{BufferMode, HardAbort, LaneItem, SegTag};

/// The nice value of an encode thread (QA §4.2: enc threads run at nice +5,
/// below the grab threads and the control plane).
pub const ENC_NICE: i32 = 5;

/// The default period of the encode thread's timed wait on an empty lane.
pub const LANE_TICK: Duration = Duration::from_millis(50);

/// The failure reason of a production push that found the lane full.
pub const REASON_RING_INVARIANT: &str = "ring_invariant";

/// The engine's process-level hard abort is what the mux stage of every lane
/// polls (`SegmentOptions::hard_abort`).
impl AbortProbe for HardAbort {
    fn is_set(&self) -> bool {
        HardAbort::is_set(self)
    }
}

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Python's `base_filename` of a camera's segments, by tag. The grab thread
/// registers a name before it publishes the first item of that segment
/// (`grab::SegmentTable`), so the encode thread always finds it.
pub trait SegmentNames: Send + Sync {
    /// The name of segment `tag`, if it was announced.
    fn name(&self, tag: SegTag) -> Option<String>;
}

impl<F> SegmentNames for F
where
    F: Fn(SegTag) -> Option<String> + Send + Sync,
{
    fn name(&self, tag: SegTag) -> Option<String> {
        self(tag)
    }
}

/// What the lane asks of the video path from outside the encode thread.
pub trait LaneAbort: Send + Sync {
    /// The lane's shutdown bound expired: finalize what is written
    /// (`MCT_TRUNCATED`) and make a blocked `push_*` or `end_trial` return.
    fn abort_finalize(&self);

    /// Frames the recorder refused at admission so far in this trial
    /// (`MCT_RECORDER_DROPS`).
    fn set_recorder_drops(&self, frames: u64);
}

impl LaneAbort for LaneControl {
    fn abort_finalize(&self) {
        LaneControl::abort_finalize(self);
    }

    fn set_recorder_drops(&self, frames: u64) {
        LaneControl::set_recorder_drops(self, frames);
    }
}

/// A [`LaneAbort`] for sinks without a control handle: both calls do nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoLaneControl;

impl LaneAbort for NoLaneControl {
    fn abort_finalize(&self) {}
    fn set_recorder_drops(&self, _frames: u64) {}
}

// ---------------------------------------------------------------------------
// Shared lane state
// ---------------------------------------------------------------------------

/// Why a lane's video stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneFailure {
    /// The sink's error text, a panic text or [`REASON_RING_INVARIANT`].
    pub reason: String,
    /// Frames (placeholders included) the lane had encoded when it failed:
    /// the index of the first frame that is not in the video.
    pub first_unencoded_frame: u64,
}

/// A snapshot of one lane's counters for one trial. Frames count real frames
/// and placeholders; items count channel items (a placeholder run is one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LaneCounters {
    pub pushed_items: u64,
    pub pushed_frames: u64,
    pub pushed_placeholders: u64,
    pub popped_items: u64,
    pub popped_frames: u64,
    pub popped_placeholders: u64,
    /// Frames and placeholders handed to the sink without an error.
    pub encoded_frames: u64,
    /// Frames and placeholders taken from the lane and not encoded (after a
    /// failure, or cut by the shutdown bound or the hard abort).
    pub unencoded_frames: u64,
    /// Frames and placeholders a push refused because the lane had failed.
    pub bypassed_frames: u64,
    /// Parity pushes that found the lane at its item bound for a whole wait.
    pub full_waits: u64,
    /// The largest number of items that waited in the lane at once.
    pub backlog_items_max: u64,
    /// Nanoseconds the encode thread spent inside sink calls.
    pub encode_ns: u64,
}

impl LaneCounters {
    /// Real frames waiting in the lane.
    pub fn backlog_frames(&self) -> u64 {
        self.pushed_frames.saturating_sub(self.popped_frames)
    }

    /// Placeholder frames waiting in the lane.
    pub fn backlog_placeholders(&self) -> u64 {
        self.pushed_placeholders.saturating_sub(self.popped_placeholders)
    }

    /// Items waiting in the lane.
    pub fn backlog_items(&self) -> u64 {
        self.pushed_items.saturating_sub(self.popped_items)
    }

    /// Frames per second of sink time; 0 before the first encoded frame.
    pub fn measured_encode_fps(&self) -> f64 {
        if self.encode_ns == 0 || self.encoded_frames == 0 {
            0.0
        } else {
            self.encoded_frames as f64 / (self.encode_ns as f64 * 1e-9)
        }
    }

    /// `true` when everything pushed was taken out again (I7).
    pub fn pushed_equals_popped(&self) -> bool {
        self.pushed_items == self.popped_items
            && self.pushed_frames == self.popped_frames
            && self.pushed_placeholders == self.popped_placeholders
    }
}

/// The parity item bound: a counting semaphore of `max_frames` permits. A
/// push takes one; the encode thread returns it when it takes the item out,
/// as Python's `Queue.get` frees a slot.
#[derive(Debug)]
struct ItemGate {
    permits: Mutex<u64>,
    freed: Condvar,
}

enum GateOutcome {
    Acquired,
    TimedOut,
    Failed,
}

impl ItemGate {
    fn new(permits: u64) -> Self {
        Self { permits: Mutex::new(permits), freed: Condvar::new() }
    }

    /// Take a permit, waiting at most `timeout`. `stopped` is polled under
    /// the lock; whoever makes it true must call [`ItemGate::wake`] after.
    fn acquire(&self, timeout: Duration, stopped: &dyn Fn() -> bool) -> GateOutcome {
        let deadline = Instant::now() + timeout;
        let mut permits = self.permits.lock();
        loop {
            // Checked under the lock: `wake` takes it too, so a stop
            // between this check and the wait cannot be missed.
            if stopped() {
                return GateOutcome::Failed;
            }
            if *permits > 0 {
                *permits -= 1;
                return GateOutcome::Acquired;
            }
            if self.freed.wait_until(&mut permits, deadline).timed_out() {
                return if stopped() {
                    GateOutcome::Failed
                } else if *permits > 0 {
                    *permits -= 1;
                    GateOutcome::Acquired
                } else {
                    GateOutcome::TimedOut
                };
            }
        }
    }

    fn release(&self) {
        *self.permits.lock() += 1;
        self.freed.notify_one();
    }

    fn wake(&self) {
        let _guard = self.permits.lock();
        self.freed.notify_all();
    }
}

/// The live state of one lane for one trial, shared by the grab thread (through
/// its [`LaneTx`]), the encode thread and whoever reads metrics.
#[derive(Debug)]
pub struct LaneStats {
    serial: String,
    failed: AtomicBool,
    failure: Mutex<Option<LaneFailure>>,
    /// The lane's shutdown bound expired.
    abort: AtomicBool,
    /// The producer end was dropped.
    eos: AtomicBool,
    /// The encode thread was cut short (shutdown bound or hard abort) and
    /// takes no more items.
    closed: AtomicBool,
    gate: Option<ItemGate>,
    pushed_items: AtomicU64,
    pushed_frames: AtomicU64,
    pushed_placeholders: AtomicU64,
    popped_items: AtomicU64,
    popped_frames: AtomicU64,
    popped_placeholders: AtomicU64,
    encoded_frames: AtomicU64,
    unencoded_frames: AtomicU64,
    bypassed_frames: AtomicU64,
    full_waits: AtomicU64,
    backlog_items_max: AtomicU64,
    encode_ns: AtomicU64,
}

impl LaneStats {
    fn new(serial: &str, parity_items: Option<u64>) -> Self {
        Self {
            serial: serial.to_owned(),
            failed: AtomicBool::new(false),
            failure: Mutex::new(None),
            abort: AtomicBool::new(false),
            eos: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            gate: parity_items.map(ItemGate::new),
            pushed_items: AtomicU64::new(0),
            pushed_frames: AtomicU64::new(0),
            pushed_placeholders: AtomicU64::new(0),
            popped_items: AtomicU64::new(0),
            popped_frames: AtomicU64::new(0),
            popped_placeholders: AtomicU64::new(0),
            encoded_frames: AtomicU64::new(0),
            unencoded_frames: AtomicU64::new(0),
            bypassed_frames: AtomicU64::new(0),
            full_waits: AtomicU64::new(0),
            backlog_items_max: AtomicU64::new(0),
            encode_ns: AtomicU64::new(0),
        }
    }

    /// The camera serial of the lane.
    pub fn serial(&self) -> &str {
        &self.serial
    }

    /// `true` once the lane's video has stopped in this trial.
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Why the lane's video stopped, if it did.
    pub fn failure(&self) -> Option<LaneFailure> {
        self.failure.lock().clone()
    }

    /// `true` once the producer end was dropped (the grab thread ended).
    pub fn eos(&self) -> bool {
        self.eos.load(Ordering::Acquire)
    }

    /// `true` once the lane takes no more frames in this trial: its video
    /// stopped ([`LaneStats::failed`]) or the lane was cut short by its
    /// shutdown bound or the hard abort. The grab thread then bypasses it.
    pub fn bypassed(&self) -> bool {
        self.failed() || self.closed.load(Ordering::Acquire)
    }

    /// The encode thread stops taking items (truncation). Wakes a parity push
    /// blocked on the item bound.
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        if let Some(gate) = &self.gate {
            gate.wake();
        }
    }

    /// Stop the lane's video for the rest of the trial: the grab thread
    /// bypasses the lane from its next frame, a parity push blocked on the
    /// item bound returns at once, and the encode thread stops encoding. The
    /// first reason wins. Returns whether this call made the lane fail.
    ///
    /// The lane calls this on a sink error or panic; it is also the hook for
    /// the deferred watchdog (wedge) and L4s shedding.
    pub fn fail(&self, reason: impl Into<String>) -> bool {
        let first = {
            let mut failure = self.failure.lock();
            if failure.is_some() {
                false
            } else {
                *failure = Some(LaneFailure {
                    reason: reason.into(),
                    first_unencoded_frame: self.encoded_frames.load(Ordering::Acquire),
                });
                self.failed.store(true, Ordering::Release);
                true
            }
        };
        if first {
            if let Some(gate) = &self.gate {
                gate.wake();
            }
        }
        first
    }

    /// The counters right now.
    pub fn counters(&self) -> LaneCounters {
        let load = |c: &AtomicU64| c.load(Ordering::Acquire);
        // Popped first: a concurrent push between the two reads then shows as
        // backlog, never as a negative one.
        let popped_items = load(&self.popped_items);
        let popped_frames = load(&self.popped_frames);
        let popped_placeholders = load(&self.popped_placeholders);
        LaneCounters {
            pushed_items: load(&self.pushed_items),
            pushed_frames: load(&self.pushed_frames),
            pushed_placeholders: load(&self.pushed_placeholders),
            popped_items,
            popped_frames,
            popped_placeholders,
            encoded_frames: load(&self.encoded_frames),
            unencoded_frames: load(&self.unencoded_frames),
            bypassed_frames: load(&self.bypassed_frames),
            full_waits: load(&self.full_waits),
            backlog_items_max: load(&self.backlog_items_max),
            encode_ns: load(&self.encode_ns),
        }
    }

    fn count_pushed(&self, frames: u64, placeholders: u64) {
        self.pushed_frames.fetch_add(frames, Ordering::AcqRel);
        self.pushed_placeholders.fetch_add(placeholders, Ordering::AcqRel);
        let pushed = self.pushed_items.fetch_add(1, Ordering::AcqRel) + 1;
        let backlog = pushed.saturating_sub(self.popped_items.load(Ordering::Acquire));
        self.backlog_items_max.fetch_max(backlog, Ordering::AcqRel);
    }

    fn count_popped(&self, frames: u64, placeholders: u64) {
        self.popped_frames.fetch_add(frames, Ordering::AcqRel);
        self.popped_placeholders.fetch_add(placeholders, Ordering::AcqRel);
        self.popped_items.fetch_add(1, Ordering::AcqRel);
        if let Some(gate) = &self.gate {
            gate.release();
        }
    }
}

fn split(item: &LaneItem) -> (u64, u64) {
    match item {
        LaneItem::Frame { .. } => (1, 0),
        LaneItem::Zero { count, .. } => (0, u64::from(*count)),
    }
}

// ---------------------------------------------------------------------------
// The producer end
// ---------------------------------------------------------------------------

/// The producer end of one lane for one trial: the grab thread's
/// [`LaneSink`]. Dropping it is the lane's end of stream; the encode thread
/// then drains what is buffered and finalizes.
pub struct LaneTx {
    tx: Sender<LaneItem>,
    stats: Arc<LaneStats>,
    mode: BufferMode,
}

impl LaneTx {
    /// The lane's shared state.
    pub fn stats(&self) -> &Arc<LaneStats> {
        &self.stats
    }

    fn bypass(&self, item: LaneItem) -> LanePush {
        self.stats.bypassed_frames.fetch_add(item.frame_count(), Ordering::AcqRel);
        LanePush::Bypassed(item)
    }
}

impl LaneSink for LaneTx {
    fn bypassed(&self) -> bool {
        self.stats.bypassed()
    }

    /// Production: never waits (`timeout` is unused). Parity: waits at most
    /// `timeout` for the item bound and returns [`LanePush::Full`] so the
    /// caller can check its camera abort; a failed lane ends the wait at once.
    fn push(&mut self, item: LaneItem, timeout: Duration) -> LanePush {
        if self.stats.bypassed() {
            return self.bypass(item);
        }
        if let Some(gate) = &self.stats.gate {
            match gate.acquire(timeout, &|| self.stats.bypassed()) {
                GateOutcome::Acquired => {}
                GateOutcome::TimedOut => {
                    self.stats.full_waits.fetch_add(1, Ordering::AcqRel);
                    return LanePush::Full(item);
                }
                GateOutcome::Failed => return self.bypass(item),
            }
        }
        let (frames, placeholders) = split(&item);
        match self.tx.try_send(item) {
            Ok(()) => {
                self.stats.count_pushed(frames, placeholders);
                LanePush::Pushed
            }
            Err(TrySendError::Full(item)) => {
                // Production: the capacity formula makes this unreachable.
                // Parity: the channel is as large as the item bound, so a
                // held permit guarantees room. Either way an invariant broke:
                // stop the lane's video rather than block or lose silently.
                if let Some(gate) = &self.stats.gate {
                    gate.release();
                }
                if self.stats.fail(REASON_RING_INVARIANT) {
                    tracing::error!(
                        serial = %self.stats.serial,
                        mode = self.mode.as_str(),
                        "lane channel full: invariant broken, the lane's video stops"
                    );
                }
                self.bypass(item)
            }
            Err(TrySendError::Disconnected(item)) => {
                // The encode thread is gone. When it was cut short it closed
                // the lane first; anything else is a failure of the lane.
                if !self.stats.closed.load(Ordering::Acquire) {
                    self.stats.fail("the encode thread ended before the grab thread");
                }
                self.bypass(item)
            }
        }
    }
}

impl Drop for LaneTx {
    fn drop(&mut self) {
        // The sender drops right after this body: that disconnect is the EOS
        // the encode thread acts on. The flag is for observers.
        self.stats.eos.store(true, Ordering::Release);
    }
}

impl fmt::Debug for LaneTx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LaneTx").field("serial", &self.stats.serial).field("mode", &self.mode).finish()
    }
}

// ---------------------------------------------------------------------------
// Final fps (NumPy-exact)
// ---------------------------------------------------------------------------

/// NumPy's cast buffer: `np.mean` of an integer array sums it in blocks of
/// this many elements.
const NUMPY_BUFSIZE: usize = 8192;

/// The value Python's writer prints as `Final fps`:
/// `1.0 / (np.mean(np.diff(np.asarray(timestamps))) * 1e-9)` over the
/// timestamps of the **last** segment, placeholders included as 0.
///
/// The arithmetic follows NumPy bit for bit, in constant memory: `np.diff` on
/// `int64` (wrapping), then `np.mean`, which converts each difference to
/// `float64` and sums it with pairwise summation per block of 8192 elements,
/// adding the block sums in order. With placeholders the differences are of
/// the order 10¹⁸ and the summation order decides the last bits. Fewer than
/// two timestamps give NaN, as the mean of an empty array does.
#[derive(Clone)]
pub struct FinalFps {
    prev: Option<i64>,
    block: Vec<f64>,
    sum: f64,
    diffs: u64,
}

impl FinalFps {
    /// No timestamps yet.
    pub fn new() -> Self {
        Self { prev: None, block: Vec::with_capacity(NUMPY_BUFSIZE), sum: 0.0, diffs: 0 }
    }

    /// A new segment starts: Python resets the list to the frame that opened
    /// the new file.
    pub fn restart(&mut self) {
        self.prev = None;
        self.block.clear();
        self.sum = 0.0;
        self.diffs = 0;
    }

    /// Append one timestamp (nanoseconds; 0 for a placeholder).
    pub fn push(&mut self, timestamp: i64) {
        if let Some(prev) = self.prev {
            if self.block.len() == NUMPY_BUFSIZE {
                self.flush();
            }
            self.block.push(timestamp.wrapping_sub(prev) as f64);
            self.diffs += 1;
        }
        self.prev = Some(timestamp);
    }

    fn flush(&mut self) {
        self.sum += pairwise_sum(&self.block);
        self.block.clear();
    }

    /// The fps of the timestamps so far.
    pub fn fps(&self) -> f64 {
        if self.diffs == 0 {
            return f64::NAN;
        }
        let sum = self.sum + pairwise_sum(&self.block);
        let delta = (sum / self.diffs as f64) * 1e-9;
        1.0 / delta
    }
}

impl Default for FinalFps {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FinalFps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FinalFps").field("diffs", &self.diffs).field("fps", &self.fps()).finish()
    }
}

/// NumPy's `pairwise_sum` for `float64` (`loops_utils.h.src`).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let unrolled = n - n % 8;
        let mut i = 8;
        while i < unrolled {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for x in &a[i..] {
            res += x;
        }
        res
    } else {
        let mut half = n / 2;
        half -= half % 8;
        pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
    }
}

// ---------------------------------------------------------------------------
// The encode thread
// ---------------------------------------------------------------------------

/// What the encode thread hands back when it ends.
struct EncDone {
    /// `None` if a panic left the sink in an unknown state.
    sink: Option<Box<dyn EncoderSink>>,
    summary: Option<LaneSummary>,
    end_error: Option<String>,
    truncated: bool,
    final_fps: f64,
}

struct EncCtx {
    serial: String,
    stride: u32,
    acquisition_fps: f64,
    tick: Duration,
    stats: Arc<LaneStats>,
    names: Arc<dyn SegmentNames>,
    hard_abort: Arc<HardAbort>,
    console: Arc<dyn Console>,
}

impl EncCtx {
    fn cut_short(&self) -> bool {
        self.stats.abort.load(Ordering::Acquire) || self.hard_abort.is_set()
    }
}

/// The segment the encode thread is writing.
#[derive(Default)]
struct Segment {
    tag: Option<SegTag>,
    name: Option<String>,
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&'static str>() {
        (*text).to_owned()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

/// Lower the calling thread to [`ENC_NICE`]. Best effort; returns whether it
/// worked. Raising the nice value needs no privilege.
pub fn lower_encode_priority() -> bool {
    crate::affinity::set_current_thread_nice(ENC_NICE)
}

/// Encode one item. The slab of a frame is released when this returns,
/// whether or not the sink accepted it.
fn encode_item(
    sink: &mut dyn EncoderSink,
    item: LaneItem,
    segment: &mut Segment,
    fps: &mut FinalFps,
    ctx: &EncCtx,
) -> Result<(), SinkError> {
    let tag = item.seg_tag();
    if segment.tag != Some(tag) {
        let name = ctx.names.name(tag).ok_or_else(|| SinkError::Protocol {
            serial: ctx.serial.clone(),
            message: format!("segment {} was pushed before its name was announced", tag.0),
        })?;
        // Python's rollover test is the `base_filename` comparison.
        if segment.name.as_deref() != Some(name.as_str()) {
            ctx.console.line(&line::writing_fps(ctx.acquisition_fps));
            fps.restart();
            segment.name = Some(name);
        }
        segment.tag = Some(tag);
    }
    let base_filename = Path::new(segment.name.as_deref().unwrap_or_default());
    let seg = SegmentRef { tag, base_filename };
    match item {
        LaneItem::Frame { slab, ts, .. } => {
            fps.push(ts);
            sink.push_frame(seg, RawFrame { data: slab.as_slice(), stride: ctx.stride })
        }
        LaneItem::Zero { count, .. } => {
            for _ in 0..count {
                fps.push(0);
            }
            sink.push_placeholders(seg, count)
        }
    }
}

/// The body of `enc-{serial}`: the normative consumer. Take items until the
/// producer end is dropped **and** the lane is empty (the channel reports the
/// disconnect only after its last item), or until the lane is cut short.
fn enc_main(mut sink: Box<dyn EncoderSink>, rx: Receiver<LaneItem>, ctx: EncCtx) -> EncDone {
    let stats = Arc::clone(&ctx.stats);
    match catch_unwind(AssertUnwindSafe(|| sink.begin_trial())) {
        Ok(Ok(())) => {}
        // A sink that refuses to begin because the process is being cut short
        // (hard abort) is a truncated lane, not a failed one; the loop below
        // sees the same latch and ends the trial at once.
        Ok(Err(_)) if ctx.cut_short() => {}
        Ok(Err(error)) => {
            stats.fail(error.to_string());
            tracing::error!(serial = %ctx.serial, %error, "lane could not begin the trial; its video stops");
        }
        Err(payload) => {
            stats.fail(format!("panic in begin_trial: {}", panic_text(payload.as_ref())));
        }
    }

    let mut segment = Segment::default();
    let mut fps = FinalFps::new();
    let mut truncated = false;
    loop {
        if ctx.cut_short() {
            truncated = true;
            break;
        }
        let item = match rx.recv_timeout(ctx.tick) {
            Ok(item) => item,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let (frames, placeholders) = split(&item);
        stats.count_popped(frames, placeholders);
        let count = frames + placeholders;
        if stats.failed() {
            // X4: the video has stopped. Keep taking items so slabs return to
            // the arena; nothing more reaches the sink until `end_trial`.
            stats.unencoded_frames.fetch_add(count, Ordering::AcqRel);
            continue;
        }
        let started = Instant::now();
        let result = catch_unwind(AssertUnwindSafe(|| {
            encode_item(sink.as_mut(), item, &mut segment, &mut fps, &ctx)
        }));
        let spent = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        stats.encode_ns.fetch_add(spent, Ordering::AcqRel);
        match result {
            Ok(Ok(())) => {
                stats.encoded_frames.fetch_add(count, Ordering::AcqRel);
            }
            Ok(Err(_)) if ctx.cut_short() => {
                // The sink refused the frame because the lane is being cut
                // short (its own abort latch or the hard abort): that is a
                // truncation, not a failure of the lane.
                stats.unencoded_frames.fetch_add(count, Ordering::AcqRel);
                truncated = true;
                break;
            }
            Ok(Err(error)) => {
                stats.unencoded_frames.fetch_add(count, Ordering::AcqRel);
                if stats.fail(error.to_string()) {
                    tracing::error!(
                        serial = %ctx.serial, %error,
                        "lane video stopped; the file is finalized and metadata rows continue"
                    );
                }
            }
            Err(payload) => {
                stats.unencoded_frames.fetch_add(count, Ordering::AcqRel);
                let text = panic_text(payload.as_ref());
                if stats.fail(format!("panic in the encode thread: {text}")) {
                    tracing::error!(serial = %ctx.serial, panic = %text, "lane video stopped after a panic");
                }
            }
        }
    }
    if truncated {
        // Cut short: what is still buffered is not encoded. The lane is
        // closed first, so the grab thread bypasses it from its next frame
        // and a push that still races in finds the lane disconnected.
        stats.close();
        for item in rx.try_iter() {
            let (frames, placeholders) = split(&item);
            stats.count_popped(frames, placeholders);
            stats.unencoded_frames.fetch_add(frames + placeholders, Ordering::AcqRel);
        }
    }
    drop(rx);

    let end = if truncated { TrialEnd::Truncate } else { TrialEnd::Eos };
    // A sink that failed or panicked mid-trial and then ends its trial is
    // kept: `end_trial` leaves it ready for the next trial unless it errors.
    let (sink, summary, end_error) = match catch_unwind(AssertUnwindSafe(|| sink.end_trial(end))) {
        Ok(Ok(summary)) => (Some(sink), Some(summary), None),
        Ok(Err(error)) => (Some(sink), None, Some(error.to_string())),
        Err(payload) => {
            // The sink's state is unknown; dropping it finalizes what it can
            // (DV14a).
            let text = format!("panic in end_trial: {}", panic_text(payload.as_ref()));
            stats.fail(text.clone());
            (None, None, Some(text))
        }
    };
    let final_fps = fps.fps();
    ctx.console.line(&line::finished_writing(&ctx.serial, final_fps));
    EncDone { sink, summary, end_error, truncated, final_fps }
}

// ---------------------------------------------------------------------------
// The lane
// ---------------------------------------------------------------------------

/// The fixed properties of one lane.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneConfig {
    /// Camera serial: the thread is `enc-{serial}`.
    pub serial: String,
    /// Bytes per row of the raw frames (the frame width).
    pub stride: u32,
    /// The camera's `AcquisitionFrameRate`: printed as `Writing FPS` and used
    /// as the camera rate of `lag_s`.
    pub acquisition_fps: f64,
    /// The period of the encode thread's wait on an empty lane, which is also
    /// how soon it notices its shutdown bound or the hard abort.
    pub tick: Duration,
    /// How long a lane gets after its `abort_finalize` before it is reported
    /// as stuck.
    pub abort_grace: Duration,
    pub params: Params,
}

impl LaneConfig {
    /// A lane with the default timings and policy parameters.
    pub fn new(serial: impl Into<String>, stride: u32, acquisition_fps: f64) -> Self {
        Self {
            serial: serial.into(),
            stride,
            acquisition_fps,
            tick: LANE_TICK,
            abort_grace: Duration::from_secs(5),
            params: Params::default(),
        }
    }
}

/// What one trial needs from its lane.
#[derive(Clone)]
pub struct LaneTrial {
    pub mode: BufferMode,
    /// The grab loop's `max_frames` (the parity item bound).
    pub max_frames: u64,
    /// `video_segment_len`.
    pub video_segment_len: u64,
    /// Slabs of the lane's arena (C).
    pub arena_capacity: u32,
    /// The camera's segment names.
    pub names: Arc<dyn SegmentNames>,
}

/// Why a lane cannot start a trial.
#[derive(Debug)]
pub enum LaneError {
    /// The previous trial was not joined.
    TrialRunning { serial: String },
    /// The lane lost its sink (a stuck or panicked encode thread). The process
    /// has to restart before this camera can record again.
    NeedsRestart { serial: String },
    /// The encode thread could not be spawned.
    Spawn { serial: String, source: std::io::Error },
}

impl fmt::Display for LaneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TrialRunning { serial } => write!(f, "lane {serial}: the previous trial is still running"),
            Self::NeedsRestart { serial } => write!(
                f,
                "lane {serial}: the encoder did not stop within its bound; restart the acquisition service"
            ),
            Self::Spawn { serial, source } => write!(f, "lane {serial}: cannot start the encode thread: {source}"),
        }
    }
}

impl std::error::Error for LaneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// How a lane's trial ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaneOutcome {
    /// Every pushed frame was encoded and every file finalized.
    Clean,
    /// The lane's video stopped early (X4); its file was finalized and the
    /// metadata rows continued.
    Failed(LaneFailure),
    /// The shutdown bound or the hard abort cut the lane short; the files hold
    /// what was encoded and are tagged `MCT_TRUNCATED`.
    Truncated,
    /// The encode thread did not return within the bound plus the abort
    /// grace. It was detached together with the sink.
    Stuck,
}

/// What [`Lane::join`] reports.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneReport {
    pub serial: String,
    pub outcome: LaneOutcome,
    /// The sink's summary; `None` when `end_trial` failed or never returned.
    pub summary: Option<LaneSummary>,
    /// The error of `end_trial`, if it failed.
    pub end_error: Option<String>,
    pub counters: LaneCounters,
    /// The ladder metrics as of the last [`Lane::observe`].
    pub ladder: LadderMetrics,
    /// The printed `Final fps`; `None` for a stuck lane.
    pub final_fps: Option<f64>,
    /// The bound the join applied and how long the join waited.
    pub bound: Duration,
    pub waited: Duration,
}

impl LaneReport {
    /// Frames of the camera that are in no file (plan §6.5), given the
    /// camera's `total_acquired`. This also covers frames the grab thread
    /// admitted without a slab after the lane failed, which never reach the
    /// lane.
    pub fn sink_dropped(&self, total_acquired: u64) -> u64 {
        let written = self.summary.as_ref().map_or(0, |s| s.frames_written);
        total_acquired.saturating_sub(written)
    }

    /// One line for stderr and the run log (never the JSON).
    pub fn run_log_line(&self) -> String {
        let c = &self.counters;
        let written = self.summary.as_ref().map_or(0, |s| s.frames_written);
        format!(
            "lane {}: outcome={} pushed={} popped={} encoded={} written={} unencoded={} bypassed={} \
             recorder_overflow_drops={} l3_entries={} backlog_max_items={} encode_fps={:.1} join={:.3}s/{:.3}s",
            self.serial,
            match &self.outcome {
                LaneOutcome::Clean => "clean".to_owned(),
                LaneOutcome::Failed(failure) => format!(
                    "failed(first_unencoded_frame={};reason={})",
                    failure.first_unencoded_frame, failure.reason
                ),
                LaneOutcome::Truncated => "truncated".to_owned(),
                LaneOutcome::Stuck => "stuck".to_owned(),
            },
            c.pushed_frames + c.pushed_placeholders,
            c.popped_frames + c.popped_placeholders,
            c.encoded_frames,
            written,
            c.unencoded_frames,
            c.bypassed_frames,
            self.ladder.recorder_overflow_drops,
            self.ladder.l3_entries,
            c.backlog_items_max,
            c.measured_encode_fps(),
            self.waited.as_secs_f64(),
            self.bound.as_secs_f64(),
        )
    }
}

/// The lane and ladder metrics of one lane at one moment (exported outside
/// the JSON, QA §5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaneMetrics {
    pub counters: LaneCounters,
    pub work_backlog: f64,
    pub lag_s: f64,
    pub ladder: LadderMetrics,
    pub transition: Transition,
    pub failed: bool,
}

struct Running {
    done: Receiver<EncDone>,
    thread: std::thread::JoinHandle<()>,
    finished: Option<EncDone>,
}

/// One camera's lane. See the module documentation.
pub struct Lane {
    cfg: LaneConfig,
    sink: Option<Box<dyn EncoderSink>>,
    control: Arc<dyn LaneAbort>,
    hard_abort: Arc<HardAbort>,
    console: Arc<dyn Console>,
    stats: Arc<LaneStats>,
    policy: Policy,
    running: Option<Running>,
    needs_restart: bool,
}

impl Lane {
    /// A lane around the sink opened for this camera at configure. `control`
    /// is the sink's cross-thread handle (`SegmentSinkFactory::lane_control`),
    /// or [`NoLaneControl`].
    pub fn new(
        cfg: LaneConfig,
        sink: Box<dyn EncoderSink>,
        control: Arc<dyn LaneAbort>,
        hard_abort: Arc<HardAbort>,
        console: Arc<dyn Console>,
    ) -> Self {
        let stats = Arc::new(LaneStats::new(&cfg.serial, None));
        Self {
            cfg,
            sink: Some(sink),
            control,
            hard_abort,
            console,
            stats,
            policy: Policy::new(),
            running: None,
            needs_restart: false,
        }
    }

    /// The lane's configuration.
    pub fn config(&self) -> &LaneConfig {
        &self.cfg
    }

    /// The shared state of the current (or last) trial.
    pub fn stats(&self) -> &Arc<LaneStats> {
        &self.stats
    }

    /// `true` between [`Lane::start_trial`] and [`Lane::join`].
    pub fn is_running(&self) -> bool {
        self.running.is_some()
    }

    /// `true` once the lane lost its sink to a stuck or panicked encode
    /// thread. The engine then refuses configure until the process restarts
    /// (plan §14.2 X4).
    pub fn needs_restart(&self) -> bool {
        self.needs_restart
    }

    /// Start a recorded trial: spawn `enc-{serial}` at [`ENC_NICE`] and return
    /// the producer end for the camera's grab thread.
    ///
    /// # Errors
    ///
    /// [`LaneError`] if the previous trial was not joined, the lane needs a
    /// restart or the thread cannot be spawned.
    pub fn start_trial(&mut self, trial: LaneTrial) -> Result<LaneTx, LaneError> {
        let serial = self.cfg.serial.clone();
        if self.running.is_some() {
            return Err(LaneError::TrialRunning { serial });
        }
        if self.needs_restart {
            return Err(LaneError::NeedsRestart { serial });
        }
        let Some(sink) = self.sink.take() else {
            self.needs_restart = true;
            return Err(LaneError::NeedsRestart { serial });
        };
        let gap_max = overflow::placeholder_gap_max_frames(self.cfg.acquisition_fps, &self.cfg.params);
        let capacity = overflow::lane_capacity(
            trial.mode,
            trial.arena_capacity,
            trial.max_frames,
            trial.video_segment_len,
            gap_max,
        );
        let parity_items = (trial.mode == BufferMode::Parity).then_some(capacity as u64);
        let stats = Arc::new(LaneStats::new(&serial, parity_items));
        let (tx, rx) = bounded(capacity);
        let (done_tx, done_rx) = bounded(1);
        let ctx = EncCtx {
            serial: serial.clone(),
            stride: self.cfg.stride,
            acquisition_fps: self.cfg.acquisition_fps,
            tick: self.cfg.tick,
            stats: Arc::clone(&stats),
            names: trial.names,
            hard_abort: Arc::clone(&self.hard_abort),
            console: Arc::clone(&self.console),
        };
        // The sink travels through a slot so that a failed spawn gives it back.
        let slot = Arc::new(Mutex::new(Some(sink)));
        let thread_slot = Arc::clone(&slot);
        let spawned = std::thread::Builder::new().name(format!("enc-{serial}")).spawn(move || {
            lower_encode_priority();
            let Some(sink) = thread_slot.lock().take() else { return };
            let done = enc_main(sink, rx, ctx);
            // The receiver is gone only if the lane gave up on this thread.
            let _ = done_tx.send(done);
        });
        let thread = match spawned {
            Ok(thread) => thread,
            Err(source) => {
                self.sink = slot.lock().take();
                return Err(LaneError::Spawn { serial, source });
            }
        };
        self.stats = Arc::clone(&stats);
        self.policy = Policy::new();
        self.running = Some(Running { done: done_rx, thread, finished: None });
        Ok(LaneTx { tx, stats, mode: trial.mode })
    }

    /// Sample the lane: counters, backlog, lag and the L0/L3 ladder.
    /// `recorder_overflow_drops` is the camera's refusal count from its grab
    /// counters; it is also passed on to the video path for the
    /// `MCT_RECORDER_DROPS` tag. Call it periodically (metrics) and once
    /// before the join.
    pub fn observe(&mut self, now_ns: u64, recorder_overflow_drops: u64) -> LaneMetrics {
        let counters = self.stats.counters();
        let work_backlog =
            overflow::work_backlog(counters.backlog_frames(), counters.backlog_placeholders(), &self.cfg.params);
        let lag_s = overflow::lag_s(work_backlog, self.cfg.acquisition_fps);
        let transition = self.policy.observe(Observation { now_ns, recorder_overflow_drops, lag_s });
        if let Transition::EnteredL3 { new_drops } = transition {
            tracing::warn!(
                serial = %self.cfg.serial, new_drops, total = recorder_overflow_drops, lag_s,
                "recorder overflow: frames refused at admission (drop_as_gap)"
            );
        }
        self.control.set_recorder_drops(recorder_overflow_drops);
        LaneMetrics {
            counters,
            work_backlog,
            lag_s,
            ladder: self.policy.metrics(),
            transition,
            failed: self.stats.failed(),
        }
    }

    /// The lane's shutdown bound right now:
    /// `5 s + 2 × work_backlog / max(measured_encode_fps, 1)`, capped at
    /// `shutdown.max_drain_s` ([`overflow::shutdown_bound`]).
    pub fn shutdown_bound(&self) -> Duration {
        let counters = self.stats.counters();
        let backlog =
            overflow::work_backlog(counters.backlog_frames(), counters.backlog_placeholders(), &self.cfg.params);
        overflow::shutdown_bound(backlog, counters.measured_encode_fps(), &self.cfg.params)
    }

    /// Wait for the encode thread until `deadline`. `true` once it is done.
    fn wait_until(&mut self, deadline: Instant) -> bool {
        let Some(running) = &mut self.running else { return true };
        if running.finished.is_some() {
            return true;
        }
        match running.done.recv_deadline(deadline) {
            Ok(done) => {
                running.finished = Some(done);
                true
            }
            // Disconnected: the thread died without reporting (it cannot,
            // short of an abort inside a panic); treat it as done-without-sink.
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => true,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => false,
        }
    }

    /// The bound expired: make the lane finalize what it has.
    fn abort(&self) {
        self.stats.abort.store(true, Ordering::Release);
        self.control.abort_finalize();
        tracing::warn!(serial = %self.cfg.serial, "lane shutdown bound expired; finalizing what is encoded");
    }

    fn conclude(&mut self, bound: Duration, waited: Duration) -> Option<LaneReport> {
        let running = self.running.take()?;
        let counters = self.stats.counters();
        let ladder = self.policy.metrics();
        let serial = self.cfg.serial.clone();
        let Some(done) = running.finished else {
            let stuck = !running.thread.is_finished();
            // Detach: the thread may still be inside a sink call and owns the
            // sink. Nothing it holds is freed from here.
            drop(running.thread);
            self.needs_restart = true;
            tracing::error!(%serial, stuck, "lane encode thread did not return; the lane needs a process restart");
            return Some(LaneReport {
                serial,
                outcome: LaneOutcome::Stuck,
                summary: None,
                end_error: None,
                counters,
                ladder,
                final_fps: None,
                bound,
                waited,
            });
        };
        // The thread has sent its result, so this join returns at once.
        let _ = running.thread.join();
        self.sink = done.sink;
        if self.sink.is_none() {
            self.needs_restart = true;
        }
        let truncated = done.truncated || done.summary.as_ref().is_some_and(|s| s.truncated);
        let outcome = if let Some(failure) = self.stats.failure() {
            LaneOutcome::Failed(failure)
        } else if done.truncated {
            // Cut short by the bound or the hard abort. An `end_trial` error
            // on top of that is reported in `end_error`.
            LaneOutcome::Truncated
        } else if let Some(error) = &done.end_error {
            LaneOutcome::Failed(LaneFailure {
                reason: error.clone(),
                first_unencoded_frame: counters.encoded_frames,
            })
        } else if truncated {
            LaneOutcome::Truncated
        } else {
            LaneOutcome::Clean
        };
        Some(LaneReport {
            serial,
            outcome,
            summary: done.summary,
            end_error: done.end_error,
            counters,
            ladder,
            final_fps: Some(done.final_fps),
            bound,
            waited,
        })
    }

    /// Join the lane at trial end. Call it after the camera's grab thread has
    /// ended (its [`LaneTx`] dropped); the encode thread then drains the lane
    /// and finalizes.
    ///
    /// The join waits at most `bound` (`None`: [`Lane::shutdown_bound`]).
    /// Past it the lane's `abort_finalize` is set, the backlog is discarded
    /// and the files are finalized as they are (`MCT_TRUNCATED`); a thread
    /// that has still not returned after the abort grace is detached
    /// ([`LaneOutcome::Stuck`]). Returns `None` if no trial was running.
    pub fn join(&mut self, bound: Option<Duration>) -> Option<LaneReport> {
        self.running.as_ref()?;
        let started = Instant::now();
        let bound = bound.unwrap_or_else(|| self.shutdown_bound());
        if !self.wait_until(started + bound) {
            self.abort();
            self.wait_until(Instant::now() + self.cfg.abort_grace);
        }
        self.conclude(bound, started.elapsed())
    }
}

impl fmt::Debug for Lane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lane")
            .field("cfg", &self.cfg)
            .field("running", &self.running.is_some())
            .field("needs_restart", &self.needs_restart)
            .finish()
    }
}

/// Join every lane in parallel (QA §4.10 step 8): each lane has its own bound,
/// all bounds start now, and a slow lane does not extend another lane's
/// bound. Lanes without a running trial are skipped. Reports are in lane
/// order.
pub fn join_all(lanes: &mut [Lane]) -> Vec<LaneReport> {
    let started = Instant::now();
    let bounds: Vec<Duration> = lanes.iter().map(Lane::shutdown_bound).collect();
    // Phase 1: every lane until its own deadline. Waiting on one lane lets the
    // others run on, so the order of the waits does not matter.
    let mut expired = Vec::new();
    for (index, lane) in lanes.iter_mut().enumerate() {
        if lane.running.is_some() && !lane.wait_until(started + bounds[index]) {
            lane.abort();
            expired.push((index, Instant::now() + lane.cfg.abort_grace));
        }
    }
    // Phase 2: the aborted lanes get their grace, again concurrently.
    for (index, deadline) in expired {
        lanes[index].wait_until(deadline);
    }
    let waited = started.elapsed();
    lanes
        .iter_mut()
        .zip(bounds)
        .filter_map(|(lane, bound)| lane.conclude(bound, waited))
        .collect()
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn final_fps_matches_numpy_on_small_cases() {
        // np.mean(np.diff([])) is nan; so is a single timestamp.
        let mut fps = FinalFps::new();
        assert!(fps.fps().is_nan());
        fps.push(1_000);
        assert!(fps.fps().is_nan());
        // Two frames 40 ms apart: 1 / (4e7 * 1e-9).
        fps.push(40_001_000);
        assert_eq!(fps.fps().to_bits(), (1.0f64 / (40_000_000.0f64 * 1e-9)).to_bits());
        // Equal timestamps: delta 0, 1.0 / 0.0 = inf (NumPy warns, no raise).
        let mut flat = FinalFps::new();
        flat.push(5);
        flat.push(5);
        assert_eq!(flat.fps(), f64::INFINITY);
        // A rollover keeps only the frames of the new segment.
        fps.restart();
        assert!(fps.fps().is_nan());
    }

    #[test]
    fn pairwise_sum_has_numpy_block_structure() {
        // Below 8: a plain left-to-right sum.
        assert_eq!(pairwise_sum(&[]), 0.0);
        let small = [1e16, 1.0, -1e16, 1.0];
        assert_eq!(pairwise_sum(&small), ((1e16 + 1.0) - 1e16) + 1.0);
        // 8 to 128: eight interleaved accumulators, then the tail.
        let mut a = vec![1.0; 16];
        a[0] = 1e16;
        a[8] = -1e16;
        // Accumulator 0 holds 1e16 + -1e16 = 0; the other seven hold 2 each.
        assert_eq!(pairwise_sum(&a), 14.0);
        // Above 128: split at n/2 rounded down to a multiple of 8.
        let n = 300;
        let b: Vec<f64> = (0..n).map(|i| i as f64).collect();
        assert_eq!(pairwise_sum(&b), (n * (n - 1) / 2) as f64);
    }

    #[test]
    fn item_gate_bounds_times_out_and_wakes_on_failure() {
        let failed = AtomicBool::new(false);
        let gate = ItemGate::new(2);
        let stopped = || failed.load(Ordering::Acquire);
        assert!(matches!(gate.acquire(Duration::ZERO, &stopped), GateOutcome::Acquired));
        assert!(matches!(gate.acquire(Duration::ZERO, &stopped), GateOutcome::Acquired));
        let started = Instant::now();
        assert!(matches!(gate.acquire(Duration::from_millis(30), &stopped), GateOutcome::TimedOut));
        assert!(started.elapsed() >= Duration::from_millis(30));
        gate.release();
        assert!(matches!(gate.acquire(Duration::ZERO, &stopped), GateOutcome::Acquired));
        failed.store(true, Ordering::Release);
        gate.release();
        // A stopped lane never hands out a permit.
        assert!(matches!(gate.acquire(Duration::from_secs(5), &stopped), GateOutcome::Failed));
    }

    #[test]
    fn stats_fail_keeps_the_first_reason() {
        let stats = LaneStats::new("1", Some(1));
        assert!(!stats.failed());
        stats.encoded_frames.store(7, Ordering::Release);
        assert!(stats.fail("first"));
        assert!(!stats.fail("second"));
        assert_eq!(
            stats.failure(),
            Some(LaneFailure { reason: "first".to_owned(), first_unencoded_frame: 7 })
        );
    }

    #[test]
    fn hard_abort_is_an_abort_probe() {
        let hard = Arc::new(HardAbort::new());
        let probe: Arc<dyn AbortProbe> = hard.clone();
        assert!(!probe.is_set());
        hard.set();
        assert!(probe.is_set());
    }
}
