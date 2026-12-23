//! Shared fixtures of the grab-loop tests (`tests/grab_*.rs`, WP22): a fake
//! image stream that a test feeds step by step (or that runs on its own), and
//! a harness that owns everything a grab thread borrows and runs the real
//! [`run_grab`] on the live scheduler.
//!
//! Each test file includes this file as a module. Compiled on its own (cargo
//! builds every `tests/*.rs` as a test crate) it has no tests.

#![allow(dead_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use parking_lot::Mutex;

use acquisition_core::clock::Clock;
use acquisition_core::console::CaptureConsole;
use acquisition_core::diag::DiagnosticsOnce;
use acquisition_core::engine_handle::{BusEvent, RecordingStatusBus};
use acquisition_core::grab::{
    run_grab, spawn_grab, ChunkNodes, GrabConfig, GrabCtx, GrabFaults, GrabParts, GrabReport,
    LaneSink, PreviewTap, TrialShared,
};
use acquisition_core::sched::{
    CamIdx, JsonChannel, LiveSched, MetaChannel, RecordOptions, Sched, StopClearSite, Trace,
    TrialSetup,
};
use acquisition_core::types::{BufferMode, CamAbort, LanePool, MetaItem, TrialEpoch};
use spin_api::{GrabTimeout, ImageOps, ImageStatus, SpinError, SpinErrorCode, SpinResult, StreamOps};

// ---------------------------------------------------------------------------
// The fake stream
// ---------------------------------------------------------------------------

/// What one `GetNextImage` of a [`FakeStream`] returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// A complete image.
    Frame { id: u64, ts: u64 },
    /// An image with a non-zero status.
    Incomplete { id: u64 },
    /// A complete image whose pixel data cannot be read (`GetNDArray` raises).
    BadData { id: u64, ts: u64 },
    /// A complete image whose buffer has the wrong size.
    WrongSize { id: u64, ts: u64 },
    /// `GetNextImage` raises a `SpinnakerException`.
    Error { code: i32, message: &'static str },
    /// `GetNextImage` panics (a bug in a backend).
    Panic,
}

impl Step {
    /// A complete frame whose timestamp is `id * 1000`.
    pub fn frame(id: u64) -> Self {
        Self::Frame { id, ts: id * 1000 }
    }
}

/// Counters of a [`FakeStream`], shared with the test.
#[derive(Debug, Default)]
pub struct StreamStats {
    /// `GetNextImage` calls that returned an image or raised (not timeouts).
    pub completed: AtomicU64,
    /// `GetNextImage` calls whose wait expired.
    pub timeouts: AtomicU64,
    /// Images released (explicitly or by being dropped).
    pub released: AtomicU64,
    /// Images handed out and not yet released.
    pub outstanding: AtomicU64,
    /// Time from handing out an image to the next `GetNextImage` call: the
    /// grab loop's service time for that image, in nanoseconds.
    pub service_ns: Mutex<Vec<u64>>,
}

enum Source {
    /// The test sends the steps. A dropped sender is a camera that went
    /// silent.
    Fed(Receiver<Step>),
    /// Frames `next, next + 1, ...` without end, `pace` apart. After every
    /// `gap.0` frames, `gap.1` frame ids are missing (`gap.0 == 0`: none).
    Endless { next: u64, pace: Duration, gap: (u64, u64), sent: u64 },
}

/// A scripted `StreamOps`.
pub struct FakeStream {
    source: Source,
    frame_len: usize,
    buffer: Vec<u8>,
    wrong: Vec<u8>,
    stats: Arc<StreamStats>,
    handed_out: Option<Instant>,
    /// Record service times (needs a pre-reserved `StreamStats::service_ns`).
    timed: bool,
}

impl FakeStream {
    /// A stream the test feeds through the returned sender.
    pub fn fed(frame_len: usize) -> (Self, Sender<Step>, Arc<StreamStats>) {
        let (sender, receiver) = crossbeam_channel::unbounded();
        let stream = Self::new(Source::Fed(receiver), frame_len);
        let stats = Arc::clone(&stream.stats);
        (stream, sender, stats)
    }

    /// A stream that plays `steps` and is silent afterwards.
    pub fn scripted(frame_len: usize, steps: impl IntoIterator<Item = Step>) -> (Self, Arc<StreamStats>) {
        let (stream, sender, stats) = Self::fed(frame_len);
        for step in steps {
            sender.send(step).expect("the stream holds the receiver");
        }
        (stream, stats)
    }

    /// A stream that delivers frames `first, first + 1, ...` for ever, one
    /// every `pace` (zero: as fast as they are taken). It never allocates.
    pub fn endless(frame_len: usize, first: u64, pace: Duration) -> (Self, Arc<StreamStats>) {
        let stream = Self::new(Source::Endless { next: first, pace, gap: (0, 0), sent: 0 }, frame_len);
        let stats = Arc::clone(&stream.stats);
        (stream, stats)
    }

    fn new(source: Source, frame_len: usize) -> Self {
        Self {
            source,
            frame_len,
            buffer: vec![0; frame_len],
            wrong: vec![0; frame_len + 1],
            stats: Arc::new(StreamStats::default()),
            handed_out: None,
            timed: false,
        }
    }

    /// An endless stream that loses `missing` frame ids after every `every`
    /// frames.
    pub fn with_gaps(mut self, every: u64, missing: u64) -> Self {
        match &mut self.source {
            Source::Endless { gap, .. } => *gap = (every, missing),
            Source::Fed(_) => panic!("only an endless stream has gaps"),
        }
        self
    }

    /// Record the service time of every image into
    /// [`StreamStats::service_ns`], which gets room for `samples` entries.
    pub fn timed(mut self, samples: usize) -> Self {
        self.stats.service_ns.lock().reserve(samples);
        self.timed = true;
        self
    }
}

/// The bytes a [`FakeStream`] delivers for frame `id`: the id in the first
/// eight bytes (as far as they fit), then its low byte.
pub fn stamp(buffer: &mut [u8], id: u64) {
    buffer.fill(id as u8);
    let head = id.to_le_bytes();
    let n = buffer.len().min(8);
    buffer[..n].copy_from_slice(&head[..n]);
}

/// `true` if `bytes` is exactly what [`stamp`] writes for `id`.
pub fn is_stamped(bytes: &[u8], id: u64) -> bool {
    let head = id.to_le_bytes();
    let n = bytes.len().min(8);
    bytes[..n] == head[..n] && bytes[n..].iter().all(|&b| b == id as u8)
}

fn timeout_error() -> SpinError {
    SpinError::spinnaker(SpinErrorCode::TIMEOUT, "Failed waiting for EventData on NEW_BUFFER_DATA event.")
}

impl StreamOps for FakeStream {
    type Image<'a> = FakeImage<'a>;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<FakeImage<'_>> {
        if let Some(at) = self.handed_out.take() {
            if self.timed {
                let mut samples = self.stats.service_ns.lock();
                if samples.len() < samples.capacity() {
                    samples.push(u64::try_from(at.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
            }
        }
        let wait = match timeout {
            GrabTimeout::Infinite => Duration::from_secs(3600),
            GrabTimeout::After(wait) => wait,
        };
        let step = match &mut self.source {
            Source::Fed(receiver) => match receiver.recv_timeout(wait) {
                Ok(step) => step,
                Err(RecvTimeoutError::Timeout) => {
                    self.stats.timeouts.fetch_add(1, Ordering::Relaxed);
                    return Err(timeout_error());
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // A silent camera: the wait runs out.
                    std::thread::sleep(wait);
                    self.stats.timeouts.fetch_add(1, Ordering::Relaxed);
                    return Err(timeout_error());
                }
            },
            Source::Endless { next, pace, gap, sent } => {
                if !pace.is_zero() {
                    std::thread::sleep(*pace);
                }
                if gap.0 != 0 && *sent != 0 && *sent % gap.0 == 0 {
                    *next += gap.1;
                }
                *sent += 1;
                let id = *next;
                *next += 1;
                Step::Frame { id, ts: id * 1000 }
            }
        };
        self.stats.completed.fetch_add(1, Ordering::Relaxed);
        let (id, ts, kind) = match step {
            Step::Frame { id, ts } => (id, ts, Kind::Good),
            Step::Incomplete { id } => (id, 0, Kind::Incomplete),
            Step::BadData { id, ts } => (id, ts, Kind::BadData),
            Step::WrongSize { id, ts } => (id, ts, Kind::WrongSize),
            Step::Error { code, message } => return Err(SpinError::spinnaker(SpinErrorCode(code), message)),
            Step::Panic => panic!("injected: the backend panicked in GetNextImage"),
        };
        stamp(&mut self.buffer, id);
        self.stats.outstanding.fetch_add(1, Ordering::Relaxed);
        self.handed_out = Some(Instant::now());
        Ok(FakeImage { stream: self, id, ts, kind, released: false })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Good,
    Incomplete,
    BadData,
    WrongSize,
}

/// An image of a [`FakeStream`].
pub struct FakeImage<'a> {
    stream: &'a FakeStream,
    id: u64,
    ts: u64,
    kind: Kind,
    released: bool,
}

impl FakeImage<'_> {
    fn release_once(&mut self) {
        if !self.released {
            self.released = true;
            self.stream.stats.released.fetch_add(1, Ordering::Relaxed);
            self.stream.stats.outstanding.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for FakeImage<'_> {
    fn drop(&mut self) {
        self.release_once();
    }
}

impl ImageOps for FakeImage<'_> {
    fn is_incomplete(&self) -> SpinResult<bool> {
        Ok(self.kind == Kind::Incomplete)
    }
    fn status(&self) -> SpinResult<ImageStatus> {
        Ok(ImageStatus(if self.kind == Kind::Incomplete { 9 } else { 0 }))
    }
    fn status_description(&self, status: ImageStatus) -> String {
        format!("Image status {}.", status.0)
    }
    fn timestamp(&self) -> SpinResult<u64> {
        Ok(self.ts)
    }
    fn frame_id(&self) -> SpinResult<u64> {
        Ok(self.id)
    }
    fn chunk_frame_id(&self) -> SpinResult<i64> {
        Ok(i64::try_from(self.id).unwrap_or(i64::MAX) + 100_000)
    }
    fn width(&self) -> SpinResult<u32> {
        Ok(u32::try_from(self.stream.frame_len).unwrap_or(u32::MAX))
    }
    fn height(&self) -> SpinResult<u32> {
        Ok(1)
    }
    fn stride(&self) -> SpinResult<u32> {
        self.width()
    }
    fn data(&self) -> SpinResult<&[u8]> {
        match self.kind {
            Kind::BadData => Err(SpinError::spinnaker(SpinErrorCode::ERROR, "Unknown error.")),
            Kind::WrongSize => Ok(&self.stream.wrong),
            Kind::Good | Kind::Incomplete => Ok(&self.stream.buffer),
        }
    }
    fn release(mut self) -> SpinResult<()> {
        self.release_once();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------

/// Everything the grab threads of a test borrow: the live scheduler, the
/// shared trial state, the abort flags, one optional pool per camera.
pub struct Harness {
    pub serials: Vec<String>,
    pub sched: LiveSched,
    pub clock: Arc<dyn Clock>,
    pub console: Arc<CaptureConsole>,
    pub bus: Arc<RecordingStatusBus>,
    pub diagnostics: DiagnosticsOnce,
    pub shared: TrialShared,
    pub pools: Vec<Option<Arc<LanePool>>>,
    pub aborts: Vec<CamAbort>,
    pub epoch: TrialEpoch,
    pub preview: Option<Arc<dyn PreviewTap>>,
}

/// The parameters of one trial on a [`Harness`].
#[derive(Debug, Clone)]
pub struct Trial {
    /// Capacity of every camera's metadata channel (0: unbounded).
    pub meta_capacity: usize,
    pub mode: BufferMode,
    pub recording: bool,
    pub chunk_data: bool,
    /// Record a trace of the trial ([`Harness::end_trial`] returns it).
    pub record: bool,
}

impl Default for Trial {
    fn default() -> Self {
        Self { meta_capacity: 0, mode: BufferMode::Production, recording: true, chunk_data: false, record: false }
    }
}

impl Harness {
    /// A harness for cameras `serials`, each with its pool (or none).
    pub fn new(
        serials: &[&str],
        pools: Vec<Option<Arc<LanePool>>>,
        clock: Arc<dyn Clock>,
        preview: Option<Arc<dyn PreviewTap>>,
    ) -> Arc<Self> {
        assert_eq!(serials.len(), pools.len());
        let console = Arc::new(CaptureConsole::new());
        let bus = Arc::new(RecordingStatusBus::new());
        Arc::new(Self {
            serials: serials.iter().map(|s| (*s).to_owned()).collect(),
            sched: LiveSched::new(Arc::clone(&clock)),
            clock,
            diagnostics: DiagnosticsOnce::new(bus.clone(), console.clone()),
            console,
            bus,
            shared: TrialShared::new(serials),
            pools,
            aborts: serials.iter().map(|_| CamAbort::new()).collect(),
            epoch: TrialEpoch::new(),
            preview,
        })
    }

    /// Start a trial as `start_acquisition` does: a new epoch, cleared stop
    /// latches, fresh channels and counters. Returns the epoch.
    pub fn begin_trial(&self, trial: &Trial) -> u64 {
        let epoch = self.epoch.begin_trial();
        self.sched.begin_trial(TrialSetup {
            cam_serials: self.serials.clone(),
            meta: self.serials.iter().map(|_| MetaChannel::bounded(trial.meta_capacity)).collect(),
            json: JsonChannel::bounded(1),
            recording: trial.recording,
            chunk_data: trial.chunk_data,
            serial_enabled: false,
            buffer_mode: trial.mode,
            record: trial.record.then(RecordOptions::default),
        });
        self.sched.stop_clear(StopClearSite::Start);
        self.shared.begin_trial();
        self.diagnostics.clear();
        epoch
    }

    /// End the trial; the trace if it was recorded.
    pub fn end_trial(&self) -> Option<Trace> {
        self.sched.end_trial()
    }

    /// Run the grab loop of `cfg.cam` on its own thread.
    pub fn spawn<S, N, L, F>(
        self: &Arc<Self>,
        cfg: GrabConfig,
        stream: S,
        nodes: N,
        lane: L,
        faults: F,
    ) -> JoinHandle<GrabReport>
    where
        S: StreamOps + 'static,
        N: ChunkNodes + 'static,
        L: LaneSink + 'static,
        F: GrabFaults + 'static,
    {
        let harness = Arc::clone(self);
        let serial = cfg.serial.clone();
        spawn_grab(&serial, move || {
            let index = cfg.cam.index();
            let ctx = GrabCtx {
                sched: &harness.sched,
                clock: harness.clock.as_ref(),
                console: harness.console.as_ref(),
                diagnostics: &harness.diagnostics,
                shared: &harness.shared,
                pool: harness.pools[index].as_deref(),
                cam_abort: &harness.aborts[index],
                epoch: &harness.epoch,
                preview: harness.preview.as_deref(),
            };
            run_grab(&cfg, &ctx, GrabParts { stream, nodes, lane, faults })
        })
        .expect("spawn a grab thread")
    }

    /// Take everything that is in camera `cam`'s metadata channel right now.
    /// Must not be called after [`Harness::aligner_exit`].
    pub fn drain_meta(&self, cam: usize) -> Vec<MetaItem> {
        let mut depths = vec![0; self.serials.len()];
        self.sched.row_queue_depths(&mut depths);
        (0..depths[cam]).map(|_| self.sched.aligner_get(CamIdx(cam as u16))).collect()
    }

    /// Items waiting in camera `cam`'s metadata channel.
    pub fn meta_depth(&self, cam: usize) -> u64 {
        let mut depths = vec![0; self.serials.len()];
        self.sched.row_queue_depths(&mut depths);
        depths[cam]
    }

    /// The aligner exits: its receivers are dropped.
    pub fn aligner_exit(&self) {
        self.sched.aligner_exit(acquisition_core::sched::AlignerExit::EndItem, &[]);
    }

    /// The `(serial, code)` of every diagnostic published so far.
    pub fn diagnostics_fired(&self) -> Vec<(String, String)> {
        self.bus
            .events()
            .into_iter()
            .filter_map(|event| match event {
                BusEvent::Diagnostic(envelope) => Some((envelope.serial, envelope.code)),
                BusEvent::Status(_) => None,
            })
            .collect()
    }
}

/// Wait for `done` to hold, at most `within`; panics with `what` otherwise.
pub fn wait_for(what: &str, within: Duration, done: impl Fn() -> bool) {
    let give_up = Instant::now() + within;
    while !done() {
        assert!(Instant::now() < give_up, "timed out after {within:?} waiting for {what}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Join a grab thread that must end within `within`.
pub fn join_within(handle: JoinHandle<GrabReport>, within: Duration) -> GrabReport {
    wait_for("the grab thread to end", within, || handle.is_finished());
    handle.join().expect("grab threads catch their panics")
}

/// The `p`-quantile (0..=1) of `samples`, which gets sorted.
pub fn quantile(samples: &mut [u64], p: f64) -> u64 {
    assert!(!samples.is_empty());
    samples.sort_unstable();
    let rank = ((samples.len() as f64 - 1.0) * p).round() as usize;
    samples[rank.min(samples.len() - 1)]
}
