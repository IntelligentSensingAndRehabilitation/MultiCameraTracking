//! The grab thread makes no heap allocation in steady state (WP22; queue
//! architecture §4.4: "no allocation, no I/O and no blocking call on the grab
//! thread"), and neither does a slab's acquire/release cycle.
//!
//! The test binary's global allocator counts allocation calls per thread
//! while that thread has counting switched on. The fake stream switches it on
//! from inside `GetNextImage`, on the grab thread itself, after a warm-up and
//! off again some thousand frames later, so the count covers whole loop
//! iterations of exactly that thread: admission, pixel copy, release, gap
//! rule, placeholders, lane push, metadata send, preview lease, counters.
//!
//! Not covered, because they allocate by design and are events, not steady
//! state: segment rollover (a new file name), console lines Python prints
//! too (gap > 10, bad frames), the first use of a diagnostic.

#[path = "grab_common.rs"]
mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use acquisition_core::buffers::PreviewLease;
use acquisition_core::clock::SystemClock;
use acquisition_core::grab::{
    ChunkNodes, GrabConfig, GrabExit, GrabRecording, NoChunkNodes, NoFaults, PreviewTap,
};
use acquisition_core::sched::{CamIdx, Sched};
use acquisition_core::skip::OverflowPolicy;
use acquisition_core::types::{Arena, BufferMode, FrameMeta, LaneItem, LanePool, MetaItem};
use spin_api::{GrabTimeout, NodeValue, SpinResult, StreamOps};

use common::{join_within, wait_for, FakeImage, FakeStream, Harness, Trial};

// ---------------------------------------------------------------------------
// The counting allocator
// ---------------------------------------------------------------------------

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

impl Counting {
    fn note(size: usize) {
        // `try_with`: the allocator also runs while a thread is torn down.
        let _ = COUNTING.try_with(|on| {
            if on.get() {
                let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
                let _ = BYTES.try_with(|n| n.set(n.get() + size as u64));
            }
        });
    }
}

// SAFETY: every call is forwarded unchanged to the system allocator; the
// bookkeeping touches only const-initialized thread-local `Cell`s, which
// neither allocate nor have destructors.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::note(layout.size());
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::note(layout.size());
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::note(new_size);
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

/// Start counting this thread's allocations from zero.
fn start_counting() {
    ALLOCATIONS.with(|n| n.set(0));
    BYTES.with(|n| n.set(0));
    COUNTING.with(|on| on.set(true));
}

/// Stop counting; `(allocation calls, bytes)` since [`start_counting`].
fn stop_counting() -> (u64, u64) {
    COUNTING.with(|on| on.set(false));
    (ALLOCATIONS.with(Cell::get), BYTES.with(Cell::get))
}

/// The allocator does count: a guard against a test that passes because the
/// counter is dead.
#[test]
fn the_counter_sees_allocations_of_its_own_thread_only() {
    start_counting();
    let other = std::thread::spawn(|| drop(std::hint::black_box(vec![0u8; 4096]))).join();
    let (spawned, _) = stop_counting();
    other.unwrap();
    assert!(spawned > 0, "spawning a thread allocates on the spawning thread");

    start_counting();
    let boxed = std::hint::black_box(Box::new([0u8; 100]));
    let mut grown: Vec<u8> = Vec::with_capacity(10);
    grown.extend_from_slice(&[0; 200]);
    let (count, bytes) = stop_counting();
    drop((boxed, grown));
    assert_eq!(count, 3, "the box, the vector and its one reallocation");
    assert!(bytes >= 310);

    // Another thread's allocations are not this thread's.
    let go = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let worker = std::thread::spawn({
        let (go, done) = (Arc::clone(&go), Arc::clone(&done));
        move || {
            while !go.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            let v: Vec<Vec<u8>> = (0..100).map(|n| vec![0u8; 64 + n]).collect();
            done.store(true, Ordering::SeqCst);
            v.len()
        }
    });
    start_counting();
    go.store(true, Ordering::SeqCst);
    while !done.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }
    let (count, _) = stop_counting();
    assert_eq!(worker.join().unwrap(), 100);
    assert_eq!(count, 0, "the worker's 101 allocations are not this thread's");
}

// ---------------------------------------------------------------------------
// The grab loop
// ---------------------------------------------------------------------------

/// What the grab thread allocated while it was being counted.
#[derive(Default)]
struct Measured {
    done: AtomicBool,
    allocations: AtomicU64,
    bytes: AtomicU64,
}

/// A stream that counts the grab thread's allocations between its
/// `from`-th and its `to`-th `GetNextImage`.
struct CountedStream {
    inner: FakeStream,
    calls: u64,
    from: u64,
    to: u64,
    measured: Arc<Measured>,
}

impl StreamOps for CountedStream {
    type Image<'a> = FakeImage<'a>;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<FakeImage<'_>> {
        self.calls += 1;
        if self.calls == self.to {
            let (allocations, bytes) = stop_counting();
            self.measured.allocations.store(allocations, Ordering::SeqCst);
            self.measured.bytes.store(bytes, Ordering::SeqCst);
            self.measured.done.store(true, Ordering::SeqCst);
        }
        if self.calls == self.from {
            start_counting();
        }
        self.inner.next_image(timeout)
    }
}

const SERIAL: &str = "24000001";
const FRAME_LEN: usize = 4096;
const WARM_UP: u64 = 300;
const COUNTED: u64 = 2000;

#[derive(Default)]
struct Slot {
    latest: Mutex<Option<PreviewLease>>,
    stored: AtomicU64,
}

impl PreviewTap for Slot {
    fn active(&self) -> bool {
        true
    }
    fn store(&self, _cam: CamIdx, frame: PreviewLease, _meta: &FrameMeta) {
        self.stored.fetch_add(1, Ordering::Relaxed);
        *self.latest.lock() = Some(frame);
    }
}

struct Scenario {
    mode: BufferMode,
    recording: bool,
    chunk_data: bool,
    preview: bool,
    /// `(every, missing)`: frame ids lost by the camera.
    gaps: (u64, u64),
    /// The encoder stops taking frames after the warm-up, so every counted
    /// frame is refused.
    encoder_stalls: bool,
    slabs: u32,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            mode: BufferMode::Production,
            recording: true,
            chunk_data: false,
            preview: false,
            gaps: (0, 0),
            encoder_stalls: false,
            slabs: 256,
        }
    }
}

struct Outcome {
    allocations: u64,
    bytes: u64,
    drops: u64,
    gaps: u64,
    skip_events: usize,
    previewed: u64,
    frames: u64,
    placeholders: u64,
}

/// A chunk-node reader that never allocates (integers only).
struct IntNodes;

impl ChunkNodes for IntNodes {
    fn read(&mut self, _name: &str) -> SpinResult<NodeValue> {
        Ok(NodeValue::Int(0))
    }
}

fn run(scenario: &Scenario) -> Outcome {
    let pool = Arc::new(LanePool::new(Arena::new(FRAME_LEN, scenario.slabs).expect("arena")));
    let slot = Arc::new(Slot::default());
    let preview = scenario.preview.then(|| slot.clone() as Arc<dyn PreviewTap>);
    let harness = Harness::new(&[SERIAL], vec![Some(Arc::clone(&pool))], Arc::new(SystemClock), preview);
    harness.begin_trial(&Trial {
        meta_capacity: 256,
        mode: scenario.mode,
        recording: scenario.recording,
        chunk_data: scenario.chunk_data,
        record: false,
    });

    let mut cfg = GrabConfig::new(CamIdx(0), SERIAL, 1_000_000);
    cfg.mode = scenario.mode;
    cfg.continuous = true;
    cfg.video_segment_len = 1_000_000;
    cfg.chunk_data = scenario.chunk_data;
    cfg.acquisition_frame_rate = 30.0;
    cfg.overflow = OverflowPolicy::new(scenario.slabs, 30.0, 3600.0);
    cfg.grab_timeout = GrabTimeout::After(Duration::from_millis(50));
    if scenario.recording {
        cfg.recording = Some(GrabRecording::from_recording_path("/data/rust-acq-test/rec/trial_20260101_120000"));
    }

    let measured = Arc::new(Measured::default());
    let (inner, _stats) = FakeStream::endless(FRAME_LEN, 1, Duration::from_micros(250));
    let stream = CountedStream {
        inner: inner.with_gaps(scenario.gaps.0, scenario.gaps.1),
        calls: 0,
        from: WARM_UP,
        to: WARM_UP + COUNTED,
        measured: Arc::clone(&measured),
    };

    // The encoder and the aligner: they only take items.
    let (lane_tx, lane_rx) = crossbeam_channel::bounded::<LaneItem>(256);
    let stalled = Arc::new(AtomicBool::new(false));
    let encoder = std::thread::spawn({
        let stalled = Arc::clone(&stalled);
        move || {
            let (mut frames, mut placeholders) = (0u64, 0u64);
            loop {
                if stalled.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                match lane_rx.recv_timeout(Duration::from_millis(5)) {
                    Ok(LaneItem::Frame { .. }) => frames += 1,
                    Ok(LaneItem::Zero { count, .. }) => placeholders += u64::from(count),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return (frames, placeholders),
                }
            }
        }
    });
    let aligner = std::thread::spawn({
        let harness = Arc::clone(&harness);
        move || while harness.sched.aligner_get(CamIdx(0)) != MetaItem::End {}
    });

    let handle = if scenario.chunk_data {
        harness.spawn(cfg, stream, IntNodes, lane_tx, NoFaults)
    } else {
        harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults)
    };
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    if scenario.encoder_stalls {
        // Stall the encoder well inside the warm-up, so the arena is full
        // and the refusal run has begun before counting starts.
        wait_for("some frames", Duration::from_secs(10), || counters.python().total_acquired >= 20);
        stalled.store(true, Ordering::Relaxed);
    }
    wait_for("the counted frames", Duration::from_secs(60), || measured.done.load(Ordering::SeqCst));

    let outcome_counters = (counters.rust(), counters.python());
    // Stop at once: the loop's next stop check ends it and sends `End`.
    harness.sched.set_stop_frame(0, 0);
    let report = join_within(handle, Duration::from_secs(10));
    assert_eq!(report.exit, GrabExit::Stop);
    stalled.store(false, Ordering::Relaxed);
    aligner.join().unwrap();
    let (frames, placeholders) = encoder.join().unwrap();
    *slot.latest.lock() = None;
    assert_eq!(pool.current().in_use(), 0);
    let (rust, python) = outcome_counters;
    assert_eq!(python.exceptions, 0);
    Outcome {
        allocations: measured.allocations.load(Ordering::SeqCst),
        bytes: measured.bytes.load(Ordering::SeqCst),
        drops: rust.recorder_overflow_drops,
        gaps: python.frame_id_gaps,
        skip_events: harness.shared.skip_events().len(),
        previewed: slot.stored.load(Ordering::Relaxed),
        frames,
        placeholders,
    }
}

fn report(name: &str, outcome: &Outcome) {
    println!(
        "grab_alloc {name}: {} allocation(s), {} byte(s) on the grab thread over {COUNTED} frames \
         (frames to the lane {}, placeholders {}, refused {}, skip events {}, previewed {})",
        outcome.allocations,
        outcome.bytes,
        outcome.frames,
        outcome.placeholders,
        outcome.drops,
        outcome.skip_events,
        outcome.previewed
    );
}

#[test]
fn production_recording_allocates_nothing() {
    let outcome = run(&Scenario::default());
    report("production", &outcome);
    assert_eq!(outcome.drops, 0, "the encoder kept up, so the counted frames were all admitted");
    assert!(outcome.frames >= COUNTED);
    assert_eq!(outcome.allocations, 0);
}

#[test]
fn production_recording_with_preview_and_chunk_data_allocates_nothing() {
    let outcome = run(&Scenario { preview: true, chunk_data: true, ..Scenario::default() });
    report("production+preview+chunk", &outcome);
    assert_eq!(outcome.drops, 0);
    assert!(outcome.previewed >= COUNTED, "every counted frame was leased to the preview");
    assert_eq!(outcome.allocations, 0);
}

#[test]
fn gaps_and_placeholders_allocate_nothing() {
    // Three ids lost after every 25 frames: a skip event and a run of
    // placeholders about 80 times while counting.
    let outcome = run(&Scenario { gaps: (25, 3), ..Scenario::default() });
    report("production+gaps", &outcome);
    assert_eq!(outcome.drops, 0);
    assert!(outcome.skip_events >= 80 && outcome.gaps >= 240, "{} events", outcome.skip_events);
    assert_eq!(outcome.placeholders, outcome.gaps);
    assert_eq!(outcome.allocations, 0);
}

#[test]
fn refusing_frames_allocates_nothing() {
    let outcome = run(&Scenario { encoder_stalls: true, slabs: 16, ..Scenario::default() });
    report("production+refusal", &outcome);
    assert!(outcome.drops >= COUNTED, "every counted frame was refused: {}", outcome.drops);
    assert_eq!(outcome.allocations, 0);
}

#[test]
fn parity_recording_allocates_nothing() {
    let outcome = run(&Scenario { mode: BufferMode::Parity, gaps: (40, 2), ..Scenario::default() });
    report("parity+gaps", &outcome);
    assert_eq!(outcome.drops, 0);
    assert!(outcome.skip_events >= 45);
    assert_eq!(outcome.allocations, 0);
}

#[test]
fn preview_only_allocates_nothing() {
    let outcome = run(&Scenario { recording: false, preview: true, ..Scenario::default() });
    report("preview only", &outcome);
    assert_eq!(outcome.frames, 0, "nothing reaches the lane without a recording");
    assert!(outcome.previewed >= COUNTED);
    assert_eq!(outcome.allocations, 0);
}

// ---------------------------------------------------------------------------
// The arena
// ---------------------------------------------------------------------------

#[test]
fn slab_acquire_share_and_release_allocate_nothing() {
    let pool = LanePool::new(Arena::new(FRAME_LEN, 64).expect("arena"));
    // Warm up: touch every slab once.
    drop((0..64).map(|_| pool.try_acquire().expect("a slab")).collect::<Vec<_>>());
    let mut held = Vec::with_capacity(64);

    start_counting();
    for round in 0..20_000u32 {
        let mut slab = pool.try_acquire().expect("a free slab");
        slab.as_mut_slice().expect("sole owner")[0] = round as u8;
        let for_encoder = slab.clone();
        let for_preview = PreviewLease::new(&slab);
        drop(slab);
        assert_eq!(for_preview.as_slice()[0], round as u8);
        drop(for_encoder);
        drop(for_preview);
    }
    // Exhaustion and recovery.
    for _ in 0..64 {
        held.push(pool.try_acquire().expect("a free slab"));
    }
    assert!(pool.try_acquire().is_none());
    held.clear();
    let current = pool.current();
    let (allocations, bytes) = stop_counting();

    println!("grab_alloc arena: {allocations} allocation(s), {bytes} byte(s) over 20000 acquire/share/release cycles");
    assert_eq!(allocations, 0);
    assert_eq!(current.in_use(), 0);
}
