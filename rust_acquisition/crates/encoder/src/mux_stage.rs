//! The mux stage of one lane: the `mux-{serial}` thread, the packet ring that
//! feeds it and the segment-tag routing that puts every compressed packet into
//! the file of its segment (plan §6.4 "Packet routing across segments",
//! queue design §4.2 and §4.3).
//!
//! ```text
//!  enc-{serial}                                  mux-{serial}
//!  SegmentSink ──(SegTag, PacketKind)──► ring ──► MuxCore ──► {base}.{serial}.mkv
//!        │                                           ▲
//!        └────────────── LaneShared ─────────────────┘   (abort, counters, stop cause)
//! ```
//!
//! Encode and file I/O are split so that a slow disk accumulates compressed
//! packets, never raw frames. The ring is a bounded `crossbeam` channel with
//! byte accounting ([`RingBudget`]); the first pass uses it in place of the
//! own SPSC ring of the queue design (plan §14 X6).
//!
//! # Routing rules ([`MuxCore`])
//!
//! * A segment is announced ([`MuxMsg::Segment`]) before its first packet. Its
//!   file is opened when that first packet arrives, so a segment whose frames
//!   never leave the encoder creates no file.
//! * Packets arrive in submission order (`bf=0`). A file is finalized when a
//!   packet of a later segment arrives (the tag head moved past it), at end of
//!   stream, on the lane's `abort_finalize` or on the process hard abort.
//! * The first packet of every file must be a keyframe.
//! * Timestamps are CFR and come from the mux's own frame counter: the muxer
//!   receives the index of each packet within its file.
//! * At finalize the number of packets written must equal the number of frames
//!   the encode side tagged for the file ([`MuxMsg::Seal`]).
//! * Every muxer is finalized exactly once, whatever path ends the trial.
//!
//! # Failure and truncation
//!
//! * **I/O error (DV19).** An open, write or finalize error stops this lane's
//!   video for the rest of the trial. The file that was open is finalized with
//!   the packets it has and the tags `MCT_LANE_FAILED` and `MCT_SINK_DROPPED`.
//!   The mux keeps consuming the ring and discards what arrives, so the encode
//!   thread is never blocked by a failed lane.
//! * **Encoder error.** The encode side sends [`MuxMsg::Fail`]; the outcome is
//!   the same (v1 behaviour of DV16, plan §14 X5).
//! * **Truncation.** When the lane's `abort_finalize` latch or the hard abort
//!   is set, the mux finalizes what it has written and tags the file
//!   `MCT_TRUNCATED`; packets still in the ring are discarded.
//!
//! # Deferred (plan §14)
//!
//! [`PacketKind::SkipRun`] is carried by the ring type but never produced in
//! the first pass. A marker that does arrive stops the lane's video with an
//! explicit reason; [`MuxCore::packet`] is the place where `crate::sri`
//! expansion is added later.

use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel as channel;
use parking_lot::{Condvar, Mutex};

use crate::sink::{PacketKind, SegTag, TrialEnd};

// ---------------------------------------------------------------------------
// Backend traits
// ---------------------------------------------------------------------------

/// One compressed access unit as the mux stage sees it.
pub trait EncodedPacket: Send + 'static {
    /// Size of the compressed data, for the ring's byte accounting.
    fn byte_len(&self) -> usize;
    /// `true` if the packet can start a file (IDR for HEVC and H.264).
    fn is_keyframe(&self) -> bool;
}

/// The muxer of one video file.
///
/// The mux stage calls [`SegmentMuxer::finalize`] at most once and never
/// writes after it. An implementation must not `fsync`; it may start
/// writeback with [`start_writeback`] before it closes the file (plan §6.4
/// "Durability").
pub trait SegmentMuxer: Send {
    type Packet: EncodedPacket;

    /// Append one packet. `frame_index` is the packet's position within this
    /// file, starting at 0; CFR timestamps are derived from it
    /// (`PTS = frame_index × den/num`).
    fn write_packet(&mut self, frame_index: u64, packet: Self::Packet) -> io::Result<()>;

    /// Write the index and the duration (Cues, Duration), store `tags` and
    /// close the file.
    fn finalize(&mut self, tags: &FinalTags) -> io::Result<()>;
}

/// Opens the muxers of one lane. It lives on the `mux-{serial}` thread and
/// holds whatever the muxers need from the encoder (codec parameters, time
/// base, the constant tags `MCT_ENCODER`, `MCT_CODEC`, `MCT_FPS_RATIONAL`).
pub trait MuxerOpener: Send + 'static {
    type Packet: EncodedPacket;
    type Muxer: SegmentMuxer<Packet = Self::Packet>;

    /// The file extension without the dot (`mkv`).
    fn extension(&self) -> &str;

    /// Create the file at `path` (truncating an existing one, as
    /// `cv2.VideoWriter` does) and write the container header.
    fn open(&mut self, path: &Path) -> io::Result<Self::Muxer>;
}

// ---------------------------------------------------------------------------
// MKV tags written at finalize
// ---------------------------------------------------------------------------

/// MKV tag: frames the recorder refused at admission in this trial (lane
/// overflow, DV22). Written when the count is not zero.
pub const TAG_RECORDER_DROPS: &str = "MCT_RECORDER_DROPS";
/// MKV tag: the lane's video stopped; `first_unencoded_frame=<n>;reason=<text>`.
pub const TAG_LANE_FAILED: &str = "MCT_LANE_FAILED";
/// MKV tag: frames pushed to the lane but not written, counted in frames at
/// the time the file was finalized. The final count goes to the run log.
pub const TAG_SINK_DROPPED: &str = "MCT_SINK_DROPPED";
/// MKV tag: the file was finalized early; the value is `frames_missing`, the
/// frames pushed but not written at that time.
pub const TAG_TRUNCATED: &str = "MCT_TRUNCATED";

/// Why and where a lane's video stopped, for `MCT_LANE_FAILED`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneFailure {
    /// Index, within the lane's frames of this trial, of the first frame that
    /// is not in any file.
    pub first_unencoded_frame: u64,
    pub reason: String,
}

/// The trial-dependent tags of one file. A clean file has none.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FinalTags {
    /// `MCT_RECORDER_DROPS`, omitted when 0.
    pub recorder_drops: u64,
    /// `MCT_LANE_FAILED`.
    pub lane_failed: Option<LaneFailure>,
    /// `MCT_SINK_DROPPED`, in frames.
    pub sink_dropped: Option<u64>,
    /// `MCT_TRUNCATED`: `frames_missing`.
    pub truncated: Option<u64>,
}

impl FinalTags {
    /// `true` if no tag would be written.
    pub fn is_clean(&self) -> bool {
        self.recorder_drops == 0
            && self.lane_failed.is_none()
            && self.sink_dropped.is_none()
            && self.truncated.is_none()
    }

    /// The tags as `(name, value)` pairs, in a fixed order.
    pub fn pairs(&self) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if self.recorder_drops != 0 {
            out.push((TAG_RECORDER_DROPS, self.recorder_drops.to_string()));
        }
        if let Some(f) = &self.lane_failed {
            out.push((
                TAG_LANE_FAILED,
                format!(
                    "first_unencoded_frame={};reason={}",
                    f.first_unencoded_frame, f.reason
                ),
            ));
        }
        if let Some(n) = self.sink_dropped {
            out.push((TAG_SINK_DROPPED, n.to_string()));
        }
        if let Some(n) = self.truncated {
            out.push((TAG_TRUNCATED, n.to_string()));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Durability helpers (plan §6.4 "Durability")
// ---------------------------------------------------------------------------

/// Start writeback of a file's dirty pages without waiting for it
/// (`sync_file_range(SYNC_FILE_RANGE_WRITE)`). Muxers call it in `finalize`
/// right before closing. It is not a durability guarantee and never blocks on
/// the journal. On platforms without the call it does nothing.
pub fn start_writeback(file: &File) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for the lifetime of `file`; the call
        // takes no pointers.
        let rc =
            unsafe { libc::sync_file_range(file.as_raw_fd(), 0, 0, libc::SYNC_FILE_RANGE_WRITE) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
    Ok(())
}

/// `fdatasync` a finalized file. This is the body of the post-`Idle`
/// durability task; the first pass does not schedule it (plan §14 X9).
pub fn fdatasync_path(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_data()
}

// ---------------------------------------------------------------------------
// I/O fault injection (plan §8 L-A, DV19)
// ---------------------------------------------------------------------------

/// A point of the muxer file layer at which a fault can be injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoPoint {
    /// Creating the file.
    Open,
    /// Writing the packet with this index within the file.
    Write { frame_index: u64 },
    /// Finalizing the file.
    Finalize,
}

/// Fault injection on the muxer file layer. `check` runs before the real
/// operation: an `Err` is returned in its place, and an implementation may
/// sleep to model a stalled disk.
pub trait IoFaults: Send + Sync {
    fn check(&self, path: &Path, point: IoPoint) -> io::Result<()>;
}

/// Wraps any [`MuxerOpener`] with [`IoFaults`]. Without faults it only
/// forwards.
pub struct FaultyOpener<O> {
    inner: O,
    faults: Option<Arc<dyn IoFaults>>,
}

impl<O> FaultyOpener<O> {
    pub fn new(inner: O, faults: Option<Arc<dyn IoFaults>>) -> Self {
        Self { inner, faults }
    }
}

/// The muxer of a [`FaultyOpener`].
pub struct FaultyMuxer<M> {
    inner: M,
    path: PathBuf,
    faults: Option<Arc<dyn IoFaults>>,
}

impl<O: MuxerOpener> MuxerOpener for FaultyOpener<O> {
    type Packet = O::Packet;
    type Muxer = FaultyMuxer<O::Muxer>;

    fn extension(&self) -> &str {
        self.inner.extension()
    }

    fn open(&mut self, path: &Path) -> io::Result<Self::Muxer> {
        if let Some(f) = &self.faults {
            f.check(path, IoPoint::Open)?;
        }
        let inner = self.inner.open(path)?;
        Ok(FaultyMuxer {
            inner,
            path: path.to_owned(),
            faults: self.faults.clone(),
        })
    }
}

impl<M: SegmentMuxer> SegmentMuxer for FaultyMuxer<M> {
    type Packet = M::Packet;

    fn write_packet(&mut self, frame_index: u64, packet: Self::Packet) -> io::Result<()> {
        if let Some(f) = &self.faults {
            f.check(&self.path, IoPoint::Write { frame_index })?;
        }
        self.inner.write_packet(frame_index, packet)
    }

    fn finalize(&mut self, tags: &FinalTags) -> io::Result<()> {
        if let Some(f) = &self.faults {
            // An injected failure replaces the real finalize; the inner muxer
            // releases its file when it is dropped.
            f.check(&self.path, IoPoint::Finalize)?;
        }
        self.inner.finalize(tags)
    }
}

// ---------------------------------------------------------------------------
// Abort signals and the state shared by the two threads of a lane
// ---------------------------------------------------------------------------

/// A latch the mux and the encode side poll. The engine implements it for its
/// process-level `HardAbort`; tests use an `AtomicBool`.
pub trait AbortProbe: Send + Sync {
    fn is_set(&self) -> bool;
}

impl AbortProbe for AtomicBool {
    fn is_set(&self) -> bool {
        self.load(Ordering::Acquire)
    }
}

/// An [`AbortProbe`] that is never set.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeverAbort;

impl AbortProbe for NeverAbort {
    fn is_set(&self) -> bool {
        false
    }
}

/// Why a lane's video stopped during a trial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopCause {
    /// The encoder returned an error, or broke the one-packet-per-frame rule.
    Encoder { message: String },
    /// A file could not be created, written or finalized (DV19).
    Io {
        path: PathBuf,
        kind: io::ErrorKind,
        os_error: Option<i32>,
        message: String,
    },
    /// The mux received something it cannot write (a `SkipRun` marker in the
    /// first pass, or a segment that does not start with a keyframe).
    Mux { message: String },
}

impl StopCause {
    fn io(path: &Path, e: &io::Error) -> Self {
        Self::Io {
            path: path.to_owned(),
            kind: e.kind(),
            os_error: e.raw_os_error(),
            message: e.to_string(),
        }
    }

    /// The path and the rebuilt `io::Error` of a [`StopCause::Io`].
    pub fn io_parts(&self) -> Option<(PathBuf, io::Error)> {
        match self {
            Self::Io {
                path,
                kind,
                os_error,
                message,
            } => {
                let error = match os_error {
                    Some(code) => io::Error::from_raw_os_error(*code),
                    None => io::Error::new(*kind, message.clone()),
                };
                Some((path.clone(), error))
            }
            _ => None,
        }
    }
}

impl fmt::Display for StopCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encoder { message } => write!(f, "encoder error: {message}"),
            Self::Io { path, message, .. } => {
                write!(f, "I/O error on {}: {message}", path.display())
            }
            Self::Mux { message } => write!(f, "mux error: {message}"),
        }
    }
}

/// State shared by the encode side, the mux thread and the lane's
/// [`LaneControl`](crate::segment::LaneControl). All of it is per trial except
/// the high-water mark.
#[derive(Debug, Default)]
pub struct LaneShared {
    /// The lane's `abort_finalize` latch: finalize what is written, discard
    /// the rest. Cleared at `begin_trial`.
    abort_finalize: AtomicBool,
    /// Set once the lane's video stopped in this trial; `stop_cause` says why.
    stopped: AtomicBool,
    stop_cause: Mutex<Option<StopCause>>,
    /// Frames pushed to the sink in this trial (placeholders count 1 each).
    frames_pushed: AtomicU64,
    /// Packets written to muxers in this trial.
    packets_written: AtomicU64,
    /// Frames the recorder refused at admission, set by the engine.
    recorder_drops: AtomicU64,
    /// Highest number of packet bytes that were in the ring at once.
    ring_bytes_high_water: AtomicUsize,
}

impl LaneShared {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Reset the per-trial state.
    pub fn begin_trial(&self) {
        self.abort_finalize.store(false, Ordering::Release);
        self.stopped.store(false, Ordering::Release);
        *self.stop_cause.lock() = None;
        self.frames_pushed.store(0, Ordering::Release);
        self.packets_written.store(0, Ordering::Release);
        self.recorder_drops.store(0, Ordering::Release);
    }

    /// Set the `abort_finalize` latch.
    pub fn set_abort_finalize(&self) {
        self.abort_finalize.store(true, Ordering::Release);
    }

    pub fn abort_finalize(&self) -> bool {
        self.abort_finalize.load(Ordering::Acquire)
    }

    /// `true` once the lane's video stopped in this trial.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Why the video stopped, if it did.
    pub fn stop_cause(&self) -> Option<StopCause> {
        self.stop_cause.lock().clone()
    }

    /// Record the first stop cause of the trial. Returns `false` if one was
    /// already recorded.
    pub fn stop(&self, cause: StopCause) -> bool {
        let mut slot = self.stop_cause.lock();
        if slot.is_some() {
            return false;
        }
        *slot = Some(cause);
        self.stopped.store(true, Ordering::Release);
        true
    }

    pub fn add_frames_pushed(&self, n: u64) {
        self.frames_pushed.fetch_add(n, Ordering::AcqRel);
    }

    pub fn frames_pushed(&self) -> u64 {
        self.frames_pushed.load(Ordering::Acquire)
    }

    pub fn packets_written(&self) -> u64 {
        self.packets_written.load(Ordering::Acquire)
    }

    pub fn set_recorder_drops(&self, n: u64) {
        self.recorder_drops.store(n, Ordering::Release);
    }

    pub fn recorder_drops(&self) -> u64 {
        self.recorder_drops.load(Ordering::Acquire)
    }

    pub fn ring_bytes_high_water(&self) -> usize {
        self.ring_bytes_high_water.load(Ordering::Acquire)
    }
}

// ---------------------------------------------------------------------------
// Packet ring
// ---------------------------------------------------------------------------

/// The size of a lane's packet ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingBudget {
    /// Compressed bytes the ring may hold. One packet is always admitted into
    /// an empty ring, whatever its size.
    pub bytes: usize,
    /// Messages the ring may hold.
    pub items: usize,
}

impl RingBudget {
    /// The floor of the byte budget (queue design §4.3).
    pub const MIN_BYTES: usize = 64 << 20;
    /// The default ring duration in seconds (`packet_ring_s`).
    pub const DEFAULT_SECONDS: f64 = 180.0;

    /// `packet_ring_s × bitrate`, at least [`RingBudget::MIN_BYTES`], with
    /// room for `packet_ring_s × fps` packets plus the control messages.
    pub fn for_bitrate(packet_ring_s: f64, bits_per_second: f64, fps: f64) -> Self {
        let bytes = (packet_ring_s.max(0.0) * bits_per_second.max(0.0) / 8.0).ceil();
        let items = (packet_ring_s.max(0.0) * fps.max(1.0)).ceil();
        Self {
            bytes: (bytes as usize).max(Self::MIN_BYTES),
            items: (items as usize).max(256) + 64,
        }
    }
}

impl Default for RingBudget {
    /// The byte floor and room for 180 s at 60 fps.
    fn default() -> Self {
        Self {
            bytes: Self::MIN_BYTES,
            items: 180 * 60 + 64,
        }
    }
}

#[derive(Debug)]
struct ByteAccount {
    budget: usize,
    in_flight: Mutex<usize>,
    freed: Condvar,
}

/// Why a push did not deliver its message; the message is handed back.
#[derive(Debug)]
pub enum PushError<T> {
    /// The caller's stop condition became true while the ring was full.
    Stopped(T),
    /// The receiver is gone.
    Disconnected(T),
}

/// The sending half of a packet ring.
#[derive(Debug)]
pub struct RingSender<T> {
    tx: channel::Sender<(T, usize)>,
    account: Arc<ByteAccount>,
    shared: Option<Arc<LaneShared>>,
}

/// The receiving half of a packet ring.
#[derive(Debug)]
pub struct RingReceiver<T> {
    rx: channel::Receiver<(T, usize)>,
    account: Arc<ByteAccount>,
}

/// Create a byte-accounted ring. `shared`, when given, receives the byte
/// high-water mark.
pub fn packet_ring<T>(
    budget: RingBudget,
    shared: Option<Arc<LaneShared>>,
) -> (RingSender<T>, RingReceiver<T>) {
    let (tx, rx) = channel::bounded(budget.items.max(1));
    let account = Arc::new(ByteAccount {
        budget: budget.bytes,
        in_flight: Mutex::new(0),
        freed: Condvar::new(),
    });
    (
        RingSender {
            tx,
            account: Arc::clone(&account),
            shared,
        },
        RingReceiver { rx, account },
    )
}

impl<T> RingSender<T> {
    /// Push `item`, which accounts for `bytes` of the budget. While the ring is
    /// full the call waits in steps of `tick` and gives up as soon as `stop()`
    /// is true. Dropping the sender is the end-of-stream signal.
    pub fn push(
        &self,
        item: T,
        bytes: usize,
        tick: Duration,
        stop: &dyn Fn() -> bool,
    ) -> Result<(), PushError<T>> {
        if bytes != 0 {
            let mut in_flight = self.account.in_flight.lock();
            while *in_flight != 0 && in_flight.saturating_add(bytes) > self.account.budget {
                if stop() {
                    return Err(PushError::Stopped(item));
                }
                self.account.freed.wait_for(&mut in_flight, tick);
            }
            *in_flight += bytes;
            if let Some(shared) = &self.shared {
                shared
                    .ring_bytes_high_water
                    .fetch_max(*in_flight, Ordering::AcqRel);
            }
        }
        let mut msg = (item, bytes);
        loop {
            match self.tx.send_timeout(msg, tick) {
                Ok(()) => return Ok(()),
                Err(channel::SendTimeoutError::Timeout(back)) => {
                    if stop() {
                        self.release(bytes);
                        return Err(PushError::Stopped(back.0));
                    }
                    msg = back;
                }
                Err(channel::SendTimeoutError::Disconnected(back)) => {
                    self.release(bytes);
                    return Err(PushError::Disconnected(back.0));
                }
            }
        }
    }

    /// Packet bytes currently in the ring.
    pub fn bytes_in_flight(&self) -> usize {
        *self.account.in_flight.lock()
    }

    fn release(&self, bytes: usize) {
        if bytes != 0 {
            *self.account.in_flight.lock() -= bytes;
            self.account.freed.notify_all();
        }
    }
}

impl<T> RingReceiver<T> {
    /// Pop the next message, waiting at most `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, channel::RecvTimeoutError> {
        let (item, bytes) = self.rx.recv_timeout(timeout)?;
        if bytes != 0 {
            *self.account.in_flight.lock() -= bytes;
            self.account.freed.notify_all();
        }
        Ok(item)
    }
}

// ---------------------------------------------------------------------------
// Messages and report
// ---------------------------------------------------------------------------

/// What the encode side sends to the mux thread, in order.
#[derive(Debug)]
pub enum MuxMsg<P> {
    /// A trial starts: per-trial state is reset.
    Begin,
    /// Announces the file of a segment before its first packet.
    Segment { tag: SegTag, path: PathBuf },
    /// The encode side has submitted the last frame of this segment: `frames`
    /// is the number of packets its file must receive.
    Seal { tag: SegTag, frames: u64 },
    /// One unit of compressed output for the segment `tag`.
    Packet { tag: SegTag, kind: PacketKind<P> },
    /// The encoder failed: finalize what is written and stop the lane's video.
    Fail { reason: String },
    /// The trial ends; the report is sent back on `reply`.
    End {
        end: TrialEnd,
        reply: channel::Sender<MuxReport>,
    },
}

/// What the mux did in one trial.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MuxReport {
    /// The files that were finalized without error, in segment order.
    pub files: Vec<PathBuf>,
    /// Frames in those files.
    pub frames_written: u64,
    /// Frames (packets, or the frames of a marker) that reached the mux and
    /// were not written to a successfully finalized file.
    pub frames_discarded: u64,
    /// `true` if the trial was cut short (`MCT_TRUNCATED`).
    pub truncated: bool,
    /// Why the lane's video stopped, if it did.
    pub stop_cause: Option<StopCause>,
}

// ---------------------------------------------------------------------------
// MuxCore: the routing state machine
// ---------------------------------------------------------------------------

struct Segment<M> {
    tag: SegTag,
    path: PathBuf,
    /// Frames tagged for this file, once sealed.
    expected: Option<u64>,
    muxer: Option<M>,
    written: u64,
}

/// The mux stage of one lane as a state machine without threads or channels:
/// feed it the messages of [`MuxMsg`] in order. [`MuxStage`] runs it on the
/// `mux-{serial}` thread.
pub struct MuxCore<O: MuxerOpener> {
    serial: String,
    opener: O,
    shared: Arc<LaneShared>,
    /// Announced segments that are not finalized yet, oldest first. At most
    /// the front one has an open muxer.
    segments: VecDeque<Segment<O::Muxer>>,
    report: MuxReport,
    active: bool,
    /// The video stopped (failure or truncation): everything is discarded.
    halted: bool,
}

impl<O: MuxerOpener> MuxCore<O> {
    pub fn new(serial: impl Into<String>, opener: O, shared: Arc<LaneShared>) -> Self {
        Self {
            serial: serial.into(),
            opener,
            shared,
            segments: VecDeque::new(),
            report: MuxReport::default(),
            active: false,
            halted: false,
        }
    }

    /// The file extension of this lane's muxers.
    pub fn extension(&self) -> &str {
        self.opener.extension()
    }

    /// `true` between `Begin` and `End`.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Apply one message. `End` is answered through its reply channel.
    pub fn handle(&mut self, msg: MuxMsg<O::Packet>) {
        match msg {
            MuxMsg::Begin => self.begin(),
            MuxMsg::Segment { tag, path } => self.announce(tag, path),
            MuxMsg::Seal { tag, frames } => self.seal(tag, frames),
            MuxMsg::Packet { tag, kind } => self.packet(tag, kind),
            MuxMsg::Fail { reason } => self.fail(StopCause::Encoder { message: reason }),
            MuxMsg::End { end, reply } => {
                // The requester may have given up waiting; that is not an error.
                let _ = reply.send(self.end(end));
            }
        }
    }

    /// Start a trial. A trial that was never ended is finalized first.
    pub fn begin(&mut self) {
        if self.active {
            self.end(TrialEnd::Eos);
        }
        self.segments.clear();
        self.report = MuxReport::default();
        self.active = true;
        self.halted = false;
    }

    /// Announce the file of segment `tag`.
    pub fn announce(&mut self, tag: SegTag, path: PathBuf) {
        if !self.active || self.halted {
            return;
        }
        self.segments.push_back(Segment {
            tag,
            path,
            expected: None,
            muxer: None,
            written: 0,
        });
    }

    /// Record how many frames were tagged for segment `tag`.
    pub fn seal(&mut self, tag: SegTag, frames: u64) {
        if let Some(seg) = self.segments.iter_mut().find(|s| s.tag == tag) {
            seg.expected = Some(frames);
        }
    }

    /// Route one unit of compressed output to the file of its segment.
    pub fn packet(&mut self, tag: SegTag, kind: PacketKind<O::Packet>) {
        let frames = match &kind {
            PacketKind::Encoded(_) => 1,
            PacketKind::SkipRun { count } => u64::from(*count),
        };
        if !self.active || self.halted {
            self.report.frames_discarded += frames;
            return;
        }
        // The tag head moved: every older segment has all its packets.
        while self.segments.front().is_some_and(|s| s.tag < tag) {
            self.finalize_front(&FinalTags::default());
            if self.halted {
                self.report.frames_discarded += frames;
                return;
            }
        }
        let packet = match kind {
            PacketKind::Encoded(p) => p,
            PacketKind::SkipRun { .. } => {
                // Extension point (plan §14 X1): `crate::sri` expands the run
                // into template access units here.
                self.report.frames_discarded += frames;
                self.fail(StopCause::Mux {
                    message: "skip-run injection is not built in this version".into(),
                });
                return;
            }
        };
        let Some(seg) = self.segments.front_mut().filter(|s| s.tag == tag) else {
            self.report.frames_discarded += 1;
            self.fail(StopCause::Mux {
                message: format!("packet for segment {} which was never announced", tag.0),
            });
            return;
        };
        if seg.muxer.is_none() {
            if !packet.is_keyframe() {
                self.report.frames_discarded += 1;
                let message = format!(
                    "segment {} does not start with a keyframe ({})",
                    tag.0,
                    seg.path.display()
                );
                self.fail(StopCause::Mux { message });
                return;
            }
            match self.opener.open(&seg.path) {
                Ok(m) => seg.muxer = Some(m),
                Err(e) => {
                    let cause = StopCause::io(&seg.path, &e);
                    self.report.frames_discarded += 1;
                    self.fail(cause);
                    return;
                }
            }
        }
        let muxer = seg.muxer.as_mut().expect("opened above");
        match muxer.write_packet(seg.written, packet) {
            Ok(()) => {
                seg.written += 1;
                self.shared.packets_written.fetch_add(1, Ordering::AcqRel);
            }
            Err(e) => {
                let cause = StopCause::io(&seg.path, &e);
                self.report.frames_discarded += 1;
                self.fail(cause);
            }
        }
    }

    /// Stop the lane's video: finalize the open file with the failure tags and
    /// discard everything that follows in this trial.
    pub fn fail(&mut self, cause: StopCause) {
        if !self.active || self.halted {
            return;
        }
        self.halted = true;
        let first = self.shared.stop(cause.clone());
        if first {
            tracing::error!(serial = %self.serial, %cause, "lane video stopped for the rest of the trial");
        }
        if self.report.stop_cause.is_none() {
            self.report.stop_cause = Some(cause.clone());
        }
        let written = self.shared.packets_written();
        let tags = FinalTags {
            recorder_drops: self.shared.recorder_drops(),
            lane_failed: Some(LaneFailure {
                first_unencoded_frame: written,
                reason: cause.to_string(),
            }),
            sink_dropped: Some(self.shared.frames_pushed().saturating_sub(written)),
            truncated: None,
        };
        self.finalize_all(&tags);
    }

    /// Finalize what is written and discard the rest (`abort_finalize`, hard
    /// abort or [`TrialEnd::Truncate`]).
    pub fn truncate(&mut self) {
        if !self.active || self.halted {
            return;
        }
        self.halted = true;
        self.report.truncated = true;
        let written = self.shared.packets_written();
        let missing = self.shared.frames_pushed().saturating_sub(written);
        tracing::warn!(serial = %self.serial, frames_missing = missing, "lane video truncated");
        let tags = FinalTags {
            recorder_drops: self.shared.recorder_drops(),
            truncated: Some(missing),
            ..FinalTags::default()
        };
        self.finalize_all(&tags);
    }

    /// End the trial and return its report. Calling it again without a new
    /// `begin` returns the same report and touches no file.
    pub fn end(&mut self, end: TrialEnd) -> MuxReport {
        if self.active {
            if end == TrialEnd::Truncate {
                self.truncate();
            }
            let tags = FinalTags {
                recorder_drops: self.shared.recorder_drops(),
                ..FinalTags::default()
            };
            self.finalize_all(&tags);
            self.active = false;
        }
        self.report.clone()
    }

    fn finalize_all(&mut self, tags: &FinalTags) {
        while !self.segments.is_empty() {
            self.finalize_front(tags);
        }
    }

    /// Finalize the oldest segment. Its muxer, if any, is taken out first, so
    /// no path can finalize it twice.
    fn finalize_front(&mut self, tags: &FinalTags) {
        let Some(mut seg) = self.segments.pop_front() else {
            return;
        };
        let clean = !self.halted;
        let Some(mut muxer) = seg.muxer.take() else {
            // No packet arrived: no file (a 0-frame segment, or a failed lane).
            if clean {
                if let Some(expected) = seg.expected.filter(|n| *n != 0) {
                    self.count_mismatch(&seg.path, expected, 0);
                }
            }
            return;
        };
        let mut tags = tags.clone();
        if clean && tags.recorder_drops == 0 {
            tags.recorder_drops = self.shared.recorder_drops();
        }
        match muxer.finalize(&tags) {
            Ok(()) => {
                if clean {
                    if let Some(expected) = seg.expected.filter(|n| *n != seg.written) {
                        self.count_mismatch(&seg.path, expected, seg.written);
                    }
                }
                self.report.frames_written += seg.written;
                self.report.files.push(seg.path);
            }
            Err(e) => {
                // The file is not usable: its frames count as dropped.
                self.report.frames_discarded += seg.written;
                let cause = StopCause::io(&seg.path, &e);
                if self.shared.stop(cause.clone()) {
                    tracing::error!(serial = %self.serial, %cause, "finalize failed; lane video stopped");
                }
                if self.report.stop_cause.is_none() {
                    self.report.stop_cause = Some(cause);
                }
                if !self.halted {
                    self.halted = true;
                    self.segments.clear();
                }
            }
        }
    }

    /// The per-muxer packet count differs from the frames tagged for it. This
    /// is a bug in the encoder or the routing: it aborts debug and test
    /// builds, and is logged in release builds.
    fn count_mismatch(&self, path: &Path, expected: u64, written: u64) {
        tracing::error!(
            serial = %self.serial,
            path = %path.display(),
            expected,
            written,
            "packet count differs from the frames tagged for this file"
        );
        debug_assert!(
            false,
            "lane {}: {} received {written} packets but {expected} frames were tagged for it",
            self.serial,
            path.display()
        );
    }
}

impl<O: MuxerOpener> Drop for MuxCore<O> {
    /// A core that is dropped inside a trial (the encode side went away
    /// without `End`) still finalizes its files (DV14a).
    fn drop(&mut self) {
        if self.active && !std::thread::panicking() {
            self.end(TrialEnd::Eos);
        }
    }
}

// ---------------------------------------------------------------------------
// MuxStage: the thread
// ---------------------------------------------------------------------------

/// Settings of a lane's mux thread.
#[derive(Clone)]
pub struct MuxConfig {
    pub ring: RingBudget,
    /// The period of every timed wait.
    pub tick: Duration,
    /// How long the encode side waits for the mux to answer after an abort
    /// was requested, before it reports the mux as unresponsive.
    pub abort_reply_timeout: Duration,
    /// The process-level hard abort.
    pub hard_abort: Arc<dyn AbortProbe>,
}

impl Default for MuxConfig {
    fn default() -> Self {
        Self {
            ring: RingBudget::default(),
            tick: Duration::from_millis(50),
            abort_reply_timeout: Duration::from_secs(5),
            hard_abort: Arc::new(NeverAbort),
        }
    }
}

impl fmt::Debug for MuxConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MuxConfig")
            .field("ring", &self.ring)
            .field("tick", &self.tick)
            .field("abort_reply_timeout", &self.abort_reply_timeout)
            .field("hard_abort", &self.hard_abort.is_set())
            .finish()
    }
}

/// How a send to the mux thread ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SendOutcome {
    Sent,
    /// Not sent: the lane is aborting or its video stopped. The message was
    /// dropped, which is what the mux would have done with it.
    Dropped,
    /// The mux thread is gone.
    Gone,
}

/// The mux thread did not produce a report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MuxEndError {
    /// The thread exited (it panicked).
    Gone,
    /// An abort was requested and the thread did not answer within
    /// `abort_reply_timeout`: it is blocked in file I/O.
    Unresponsive,
}

impl fmt::Display for MuxEndError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gone => f.write_str("the mux thread exited"),
            Self::Unresponsive => f.write_str("the mux thread is blocked in file I/O"),
        }
    }
}

/// The handle of a lane's `mux-{serial}` thread. The thread lives as long as
/// the handle; dropping the handle is end of stream: the thread finalizes
/// every open file and exits.
pub struct MuxStage<P: EncodedPacket> {
    tx: Option<RingSender<MuxMsg<P>>>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<LaneShared>,
    config: MuxConfig,
}

impl<P: EncodedPacket> MuxStage<P> {
    /// Spawn the mux thread of lane `serial`.
    pub fn spawn<O>(
        serial: &str,
        opener: O,
        config: MuxConfig,
        shared: Arc<LaneShared>,
    ) -> io::Result<Self>
    where
        O: MuxerOpener<Packet = P>,
    {
        let (tx, rx) = packet_ring::<MuxMsg<P>>(config.ring, Some(Arc::clone(&shared)));
        let mut core = MuxCore::new(serial, opener, Arc::clone(&shared));
        let hard_abort = Arc::clone(&config.hard_abort);
        let tick = config.tick;
        let lane = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name(format!("mux-{serial}"))
            .spawn(move || {
                loop {
                    let msg = rx.recv_timeout(tick);
                    if core.is_active() && (lane.abort_finalize() || hard_abort.is_set()) {
                        core.truncate();
                    }
                    match msg {
                        Ok(msg) => core.handle(msg),
                        Err(channel::RecvTimeoutError::Timeout) => {}
                        // End of stream by a dropped sender: `core` finalizes in
                        // its `Drop`.
                        Err(channel::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            thread: Some(thread),
            shared,
            config,
        })
    }

    fn sender(&self) -> &RingSender<MuxMsg<P>> {
        self.tx.as_ref().expect("the sender lives until drop")
    }

    fn aborting(&self) -> bool {
        self.shared.abort_finalize() || self.config.hard_abort.is_set()
    }

    /// `true` once the mux thread has exited, which it only does by a panic
    /// while this handle lives. Messages still in the ring are then never
    /// consumed, so every wait must test this.
    fn gone(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Send one packet. Waits while the ring is full (back-pressure from the
    /// disk) unless the lane is aborting or its video stopped.
    pub fn send_packet(&self, tag: SegTag, kind: PacketKind<P>) -> SendOutcome {
        let bytes = match &kind {
            PacketKind::Encoded(p) => p.byte_len(),
            PacketKind::SkipRun { .. } => 0,
        };
        let stop = || self.aborting() || self.shared.stopped();
        self.push(MuxMsg::Packet { tag, kind }, bytes, &stop)
    }

    /// Send a control message (`Begin`, `Segment`, `Seal`, `Fail`). Waits
    /// while the ring is full unless the lane is aborting.
    pub fn send_control(&self, msg: MuxMsg<P>) -> SendOutcome {
        let stop = || self.aborting();
        self.push(msg, 0, &stop)
    }

    fn push(&self, msg: MuxMsg<P>, bytes: usize, stop: &dyn Fn() -> bool) -> SendOutcome {
        if self.gone() {
            return SendOutcome::Gone;
        }
        let stop_or_gone = || stop() || self.gone();
        match self
            .sender()
            .push(msg, bytes, self.config.tick, &stop_or_gone)
        {
            Ok(()) => SendOutcome::Sent,
            Err(PushError::Stopped(_)) if self.gone() => SendOutcome::Gone,
            Err(PushError::Stopped(_)) => SendOutcome::Dropped,
            Err(PushError::Disconnected(_)) => SendOutcome::Gone,
        }
    }

    /// End the trial and wait for the mux's report.
    ///
    /// Without an abort the wait is unbounded: the mux writes everything that
    /// is in the ring. The bound is the caller's: whoever supervises the lane
    /// sets `abort_finalize` (or the hard abort), the mux then finalizes what
    /// it has, and if it does not answer within `abort_reply_timeout` this
    /// returns [`MuxEndError::Unresponsive`].
    pub fn end(&self, end: TrialEnd) -> Result<MuxReport, MuxEndError> {
        let (reply_tx, reply_rx) = channel::bounded(1);
        // Becomes true once an abort has been pending for `abort_reply_timeout`.
        let abort_seen: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
        let stop_fn = || {
            if !self.aborting() {
                return false;
            }
            let since = abort_seen.get().unwrap_or_else(Instant::now);
            abort_seen.set(Some(since));
            since.elapsed() >= self.config.abort_reply_timeout
        };
        let stop_or_gone = || stop_fn() || self.gone();
        let end_msg = MuxMsg::End {
            end,
            reply: reply_tx,
        };
        match self
            .sender()
            .push(end_msg, 0, self.config.tick, &stop_or_gone)
        {
            Ok(()) => {}
            Err(PushError::Stopped(_)) if self.gone() => return Err(MuxEndError::Gone),
            Err(PushError::Stopped(_)) => return Err(MuxEndError::Unresponsive),
            Err(PushError::Disconnected(_)) => return Err(MuxEndError::Gone),
        }
        loop {
            match reply_rx.recv_timeout(self.config.tick) {
                Ok(report) => return Ok(report),
                Err(channel::RecvTimeoutError::Disconnected) => return Err(MuxEndError::Gone),
                Err(channel::RecvTimeoutError::Timeout) => {
                    if self.gone() {
                        // The thread died with `End` still in the ring; it may
                        // have answered just before.
                        return reply_rx.try_recv().map_err(|_| MuxEndError::Gone);
                    }
                    if stop_fn() {
                        return Err(MuxEndError::Unresponsive);
                    }
                }
            }
        }
    }

    /// Packet bytes currently waiting in the ring.
    pub fn ring_bytes(&self) -> usize {
        self.sender().bytes_in_flight()
    }
}

impl<P: EncodedPacket> Drop for MuxStage<P> {
    fn drop(&mut self) {
        // End of stream: the thread finalizes what is open and exits.
        self.tx = None;
        if let Some(thread) = self.thread.take() {
            if thread.join().is_err() {
                tracing::error!("a mux thread panicked");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// A minimal packet and muxer, independent of `crate::mock`, so that the
    /// routing rules are tested on their own.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Pkt {
        id: u32,
        key: bool,
        bytes: usize,
    }

    impl EncodedPacket for Pkt {
        fn byte_len(&self) -> usize {
            self.bytes
        }
        fn is_keyframe(&self) -> bool {
            self.key
        }
    }

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    struct Rec {
        path: PathBuf,
        packets: Vec<(u64, u32)>,
        finalized: u32,
        tags: Vec<(&'static str, String)>,
    }

    type Log = Arc<Mutex<Vec<Rec>>>;

    struct Opener {
        log: Log,
        opens: Arc<AtomicU32>,
    }

    struct Muxer {
        log: Log,
        slot: usize,
    }

    impl MuxerOpener for Opener {
        type Packet = Pkt;
        type Muxer = Muxer;
        fn extension(&self) -> &str {
            "mkv"
        }
        fn open(&mut self, path: &Path) -> io::Result<Muxer> {
            self.opens.fetch_add(1, Ordering::AcqRel);
            let mut log = self.log.lock();
            log.push(Rec {
                path: path.to_owned(),
                ..Rec::default()
            });
            Ok(Muxer {
                log: Arc::clone(&self.log),
                slot: log.len() - 1,
            })
        }
    }

    impl SegmentMuxer for Muxer {
        type Packet = Pkt;
        fn write_packet(&mut self, frame_index: u64, packet: Pkt) -> io::Result<()> {
            self.log.lock()[self.slot]
                .packets
                .push((frame_index, packet.id));
            Ok(())
        }
        fn finalize(&mut self, tags: &FinalTags) -> io::Result<()> {
            let mut log = self.log.lock();
            log[self.slot].finalized += 1;
            log[self.slot].tags = tags.pairs();
            Ok(())
        }
    }

    fn core() -> (MuxCore<Opener>, Log, Arc<LaneShared>) {
        let log = Log::default();
        let shared = LaneShared::new();
        let opener = Opener {
            log: Arc::clone(&log),
            opens: Arc::default(),
        };
        (MuxCore::new("7", opener, Arc::clone(&shared)), log, shared)
    }

    fn pkt(id: u32, key: bool) -> PacketKind<Pkt> {
        PacketKind::Encoded(Pkt { id, key, bytes: 10 })
    }

    #[test]
    fn tags_are_written_in_a_fixed_order_and_only_when_set() {
        assert!(FinalTags::default().is_clean());
        assert!(FinalTags::default().pairs().is_empty());
        let tags = FinalTags {
            recorder_drops: 3,
            lane_failed: Some(LaneFailure {
                first_unencoded_frame: 12,
                reason: "disk".into(),
            }),
            sink_dropped: Some(5),
            truncated: Some(2),
        };
        assert!(!tags.is_clean());
        assert_eq!(
            tags.pairs(),
            vec![
                ("MCT_RECORDER_DROPS", "3".to_owned()),
                (
                    "MCT_LANE_FAILED",
                    "first_unencoded_frame=12;reason=disk".to_owned()
                ),
                ("MCT_SINK_DROPPED", "5".to_owned()),
                ("MCT_TRUNCATED", "2".to_owned()),
            ]
        );
    }

    #[test]
    fn a_file_is_finalized_when_the_tag_head_moves_past_it() {
        let (mut core, log, shared) = core();
        core.begin();
        shared.add_frames_pushed(5);
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        // Segment 1 is announced and segment 0 sealed while two of its
        // packets are still inside the encoder.
        core.seal(SegTag(0), 3);
        core.announce(SegTag(1), "b.mkv".into());
        core.packet(SegTag(0), pkt(2, false));
        assert_eq!(
            log.lock()[0].finalized,
            0,
            "segment 0 stays open until a later packet arrives"
        );
        core.packet(SegTag(0), pkt(3, false));
        core.packet(SegTag(1), pkt(4, true));
        assert_eq!(log.lock()[0].finalized, 1);
        core.packet(SegTag(1), pkt(5, false));
        core.seal(SegTag(1), 2);
        let report = core.end(TrialEnd::Eos);
        assert_eq!(
            report.files,
            vec![PathBuf::from("a.mkv"), PathBuf::from("b.mkv")]
        );
        assert_eq!((report.frames_written, report.frames_discarded), (5, 0));
        assert!(!report.truncated && report.stop_cause.is_none());
        let log = log.lock();
        assert_eq!(log[0].packets, vec![(0, 1), (1, 2), (2, 3)]);
        assert_eq!(
            log[1].packets,
            vec![(0, 4), (1, 5)],
            "the frame index restarts in every file"
        );
        assert!(log.iter().all(|r| r.finalized == 1 && r.tags.is_empty()));
    }

    #[test]
    fn end_is_idempotent_and_a_segment_without_packets_has_no_file() {
        let (mut core, log, _shared) = core();
        core.begin();
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        core.announce(SegTag(1), "never.mkv".into());
        let first = core.end(TrialEnd::Eos);
        let again = core.end(TrialEnd::Eos);
        let truncated_later = core.end(TrialEnd::Truncate);
        assert_eq!(first, again);
        assert_eq!(
            first, truncated_later,
            "an ended trial cannot be truncated afterwards"
        );
        assert_eq!(first.files, vec![PathBuf::from("a.mkv")]);
        assert_eq!(log.lock().len(), 1);
        assert_eq!(log.lock()[0].finalized, 1);
        // A trial without any message produces nothing.
        core.begin();
        assert_eq!(core.end(TrialEnd::Eos), MuxReport::default());
    }

    #[test]
    fn dropping_the_core_inside_a_trial_finalizes_the_open_file() {
        let (mut core, log, _shared) = core();
        core.begin();
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        drop(core);
        assert_eq!(log.lock()[0].finalized, 1);
    }

    #[test]
    fn truncate_tags_the_open_file_and_discards_the_rest() {
        let (mut core, log, shared) = core();
        core.begin();
        shared.add_frames_pushed(6);
        shared.set_recorder_drops(4);
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        core.packet(SegTag(0), pkt(2, false));
        core.truncate();
        core.packet(SegTag(0), pkt(3, false));
        core.announce(SegTag(1), "b.mkv".into());
        core.packet(SegTag(1), pkt(4, true));
        let report = core.end(TrialEnd::Eos);
        assert!(report.truncated);
        assert_eq!((report.frames_written, report.frames_discarded), (2, 2));
        assert_eq!(report.files, vec![PathBuf::from("a.mkv")]);
        let log = log.lock();
        assert_eq!(log.len(), 1, "nothing is opened after a truncation");
        assert_eq!(log[0].finalized, 1);
        assert_eq!(
            log[0].tags,
            vec![
                ("MCT_RECORDER_DROPS", "4".to_owned()),
                ("MCT_TRUNCATED", "4".to_owned())
            ]
        );
    }

    #[test]
    fn encoder_failure_finalizes_with_the_failure_tags() {
        let (mut core, log, shared) = core();
        core.begin();
        shared.add_frames_pushed(9);
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        core.handle(MuxMsg::Fail {
            reason: "session lost".into(),
        });
        core.packet(SegTag(0), pkt(2, false));
        let report = core.end(TrialEnd::Eos);
        assert_eq!(
            report.stop_cause,
            Some(StopCause::Encoder {
                message: "session lost".into()
            })
        );
        assert_eq!((report.frames_written, report.frames_discarded), (1, 1));
        assert!(shared.stopped());
        assert_eq!(
            log.lock()[0].tags,
            vec![
                (
                    "MCT_LANE_FAILED",
                    "first_unencoded_frame=1;reason=encoder error: session lost".to_owned()
                ),
                ("MCT_SINK_DROPPED", "8".to_owned()),
            ]
        );
    }

    #[test]
    fn a_skip_run_marker_stops_the_lane_until_sri_is_built() {
        let (mut core, log, shared) = core();
        core.begin();
        shared.add_frames_pushed(5);
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        core.packet(SegTag(0), PacketKind::SkipRun { count: 4 });
        let report = core.end(TrialEnd::Eos);
        assert!(matches!(report.stop_cause, Some(StopCause::Mux { .. })));
        assert_eq!((report.frames_written, report.frames_discarded), (1, 4));
        assert_eq!(log.lock()[0].finalized, 1);
    }

    #[test]
    fn a_segment_must_start_with_a_keyframe() {
        let (mut core, log, _shared) = core();
        core.begin();
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, false));
        let report = core.end(TrialEnd::Eos);
        assert!(matches!(report.stop_cause, Some(StopCause::Mux { .. })));
        assert!(report.files.is_empty());
        assert!(log.lock().is_empty(), "the file is not even created");
    }

    #[test]
    #[should_panic(expected = "received 1 packets but 2 frames were tagged")]
    fn a_packet_count_mismatch_aborts_the_test_build() {
        let (mut core, _log, _shared) = core();
        core.begin();
        core.announce(SegTag(0), "a.mkv".into());
        core.packet(SegTag(0), pkt(1, true));
        core.seal(SegTag(0), 2);
        core.end(TrialEnd::Eos);
    }

    #[test]
    fn ring_budget_follows_duration_times_bitrate_with_a_floor() {
        // 180 s at 1 Mb/s is 22.5 MB: the 64 MB floor applies.
        let low = RingBudget::for_bitrate(180.0, 1e6, 29.08);
        assert_eq!(low.bytes, RingBudget::MIN_BYTES);
        assert_eq!(low.items, 5235 + 64);
        // 180 s at 8 Mb/s is 180 MB.
        let high = RingBudget::for_bitrate(180.0, 8e6, 60.0);
        assert_eq!(high.bytes, 180_000_000);
        assert_eq!(high.items, 10_800 + 64);
        assert_eq!(RingBudget::default().bytes, 64 << 20);
    }

    #[test]
    fn ring_blocks_on_bytes_and_wakes_when_the_consumer_frees_them() {
        let shared = LaneShared::new();
        let (tx, rx) = packet_ring::<u32>(
            RingBudget {
                bytes: 100,
                items: 16,
            },
            Some(Arc::clone(&shared)),
        );
        let tick = Duration::from_millis(5);
        let never = || false;
        tx.push(1, 60, tick, &never).unwrap();
        tx.push(2, 40, tick, &never).unwrap();
        assert_eq!(tx.bytes_in_flight(), 100);
        // The third push does not fit; a stop condition ends the wait.
        let polls = AtomicU32::new(0);
        let stop_after_three = || polls.fetch_add(1, Ordering::AcqRel) >= 3;
        assert!(matches!(
            tx.push(3, 1, tick, &stop_after_three),
            Err(PushError::Stopped(3))
        ));
        assert_eq!(tx.bytes_in_flight(), 100, "a refused push reserves nothing");
        // With a consumer it goes through.
        let consumer = std::thread::spawn(move || {
            let mut got = Vec::new();
            while let Ok(v) = rx.recv_timeout(Duration::from_secs(5)) {
                got.push(v);
            }
            got
        });
        tx.push(3, 100, tick, &never).unwrap();
        // An oversized packet is admitted once the ring is empty.
        tx.push(4, 1000, tick, &never).unwrap();
        tx.push(5, 0, tick, &never).unwrap();
        drop(tx);
        assert_eq!(consumer.join().unwrap(), vec![1, 2, 3, 4, 5]);
        assert_eq!(shared.ring_bytes_high_water(), 1000);
    }

    #[test]
    fn ring_reports_a_dropped_receiver() {
        let (tx, rx) = packet_ring::<u32>(
            RingBudget {
                bytes: 10,
                items: 1,
            },
            None,
        );
        drop(rx);
        let never = || false;
        assert!(matches!(
            tx.push(1, 5, Duration::from_millis(1), &never),
            Err(PushError::Disconnected(1))
        ));
        assert_eq!(tx.bytes_in_flight(), 0);
    }

    #[test]
    fn stage_thread_routes_and_finalizes_on_a_dropped_sender() {
        let log = Log::default();
        let shared = LaneShared::new();
        let opener = Opener {
            log: Arc::clone(&log),
            opens: Arc::default(),
        };
        let stage =
            MuxStage::spawn("9", opener, MuxConfig::default(), Arc::clone(&shared)).unwrap();
        assert_eq!(stage.send_control(MuxMsg::Begin), SendOutcome::Sent);
        shared.add_frames_pushed(2);
        stage.send_control(MuxMsg::Segment {
            tag: SegTag(0),
            path: "a.mkv".into(),
        });
        assert_eq!(
            stage.send_packet(SegTag(0), pkt(1, true)),
            SendOutcome::Sent
        );
        let report = stage.end(TrialEnd::Eos).unwrap();
        assert_eq!(report.frames_written, 1);
        // Second trial, ended only by dropping the stage (EOS by drop).
        stage.send_control(MuxMsg::Begin);
        stage.send_control(MuxMsg::Segment {
            tag: SegTag(0),
            path: "b.mkv".into(),
        });
        stage.send_packet(SegTag(0), pkt(2, true));
        drop(stage);
        let log = log.lock();
        assert_eq!(log.len(), 2);
        assert!(log.iter().all(|r| r.finalized == 1));
    }

    #[test]
    fn writeback_and_fdatasync_helpers_work_on_a_real_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.bin");
        let file = File::create(&path).unwrap();
        std::io::Write::write_all(&mut &file, b"abc").unwrap();
        start_writeback(&file).unwrap();
        drop(file);
        fdatasync_path(&path).unwrap();
        assert!(fdatasync_path(&dir.path().join("missing")).is_err());
    }
}
