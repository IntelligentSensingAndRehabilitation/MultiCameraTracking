//! T3 for the first pass (WP26; queue architecture §6.2 T3 as scoped by §0.5):
//! real-thread stress of the lane on its `crossbeam` channel. No loom (the own
//! ring is deferred, plan §14.2 X6).
//!
//! * every pushed item is popped, frames and `Zero` counts, in order, with
//!   random parks on both sides, in production and in parity;
//! * end of stream while the lane is non-empty, at maximum occupancy and
//!   while the consumer is parked on an empty lane: nothing is lost and there
//!   is no lost wakeup;
//! * the production lane never fills;
//! * a 10⁴-frame gap through the real grab loop: one `Zero` run per segment
//!   piece in production, 10⁴ single items under the item bound in parity.
//!
//! The item count of the big stress is `LANE_STRESS_ITEMS` (default 2 × 10⁶,
//! sized for a debug build on a shared host; the plan's figure is 10⁸, which
//! the release run of the acceptance uses).

#[path = "lane_common.rs"]
mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use acquisition_core::console::{Console, NullConsole};
use acquisition_core::grab::{GrabExit, LanePush, LaneSink};
use acquisition_core::lane::{Lane, LaneConfig, LaneOutcome, NoLaneControl};
use acquisition_core::types::{Arena, BufferMode, HardAbort, LaneItem};
use encoder::mock::MockEncoderConfig;
use encoder::sink::{EncoderSink, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkError, TrialEnd};

use common::grab::{FakeStream, Step};
use common::{frame, spec, trial, zero, Rig, RigSpec, Rng, Video, FRAME_LEN, WIDTH};

/// What the checking sink saw.
#[derive(Default)]
struct Seen {
    frames: AtomicU64,
    placeholders: AtomicU64,
    calls: AtomicU64,
    out_of_order: AtomicU64,
    tag_went_back: AtomicU64,
    trials: AtomicU64,
}

/// A sink without an encoder: it checks order and counts. Real frames carry a
/// strictly increasing id; segment tags never decrease.
struct CheckSink {
    spec: LaneSpec,
    seen: Arc<Seen>,
    next_id: u64,
    last_tag: u32,
    pushed: u64,
    rng: Rng,
    /// One call in `park_one_in` sleeps a little (0: never).
    park_one_in: u64,
}

impl CheckSink {
    fn new(seen: Arc<Seen>, park_one_in: u64) -> Self {
        Self { spec: spec("stress", 30.0), seen, next_id: 0, last_tag: 0, pushed: 0, rng: Rng(0x5EED), park_one_in }
    }

    fn step(&mut self, tag: u32) {
        if tag < self.last_tag {
            self.seen.tag_went_back.fetch_add(1, Ordering::Relaxed);
        }
        self.last_tag = tag;
        self.seen.calls.fetch_add(1, Ordering::Relaxed);
        if self.park_one_in != 0 && self.rng.below(self.park_one_in) == 0 {
            std::thread::sleep(Duration::from_micros(50 + self.rng.below(400)));
        }
    }
}

impl EncoderSink for CheckSink {
    fn lane(&self) -> &LaneSpec {
        &self.spec
    }

    fn begin_trial(&mut self) -> Result<(), SinkError> {
        self.next_id = 0;
        self.last_tag = 0;
        self.pushed = 0;
        self.seen.trials.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn push_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
        let id = u64::from_le_bytes(frame.data[..8].try_into().expect("eight bytes"));
        if id != self.next_id || frame.data.len() != FRAME_LEN || frame.stride != WIDTH {
            self.seen.out_of_order.fetch_add(1, Ordering::Relaxed);
        }
        self.next_id = id + 1;
        self.pushed += 1;
        self.seen.frames.fetch_add(1, Ordering::Relaxed);
        self.step(segment.tag.0);
        Ok(())
    }

    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        self.pushed += u64::from(count);
        self.seen.placeholders.fetch_add(u64::from(count), Ordering::Relaxed);
        self.step(segment.tag.0);
        Ok(())
    }

    fn end_trial(&mut self, _: TrialEnd) -> Result<LaneSummary, SinkError> {
        Ok(LaneSummary { frames_pushed: self.pushed, frames_written: self.pushed, ..LaneSummary::default() })
    }
}

fn check_lane(seen: &Arc<Seen>, park_one_in: u64, tick: Duration) -> Lane {
    let mut cfg = LaneConfig::new("stress", WIDTH, 30.0);
    cfg.tick = tick;
    let console: Arc<dyn Console> = Arc::new(NullConsole);
    Lane::new(
        cfg,
        Box::new(CheckSink::new(Arc::clone(seen), park_one_in)),
        Arc::new(NoLaneControl),
        Arc::new(HardAbort::new()),
        console,
    )
}

fn stress_items() -> u64 {
    std::env::var("LANE_STRESS_ITEMS").ok().and_then(|v| v.parse().ok()).unwrap_or(2_000_000)
}

/// Push `items` items (about one in ten a `Zero` run) with random parks and
/// check that every one of them came out, in order.
fn stress(mode: BufferMode, items: u64, seed: u64) {
    const SLABS: u32 = 64;
    /// The parity item bound: small, so the producer really blocks on it.
    const PARITY_ITEMS: u64 = 32;
    let seen = Arc::new(Seen::default());
    let mut lane = check_lane(&seen, 1 << 16, Duration::from_millis(50));
    let arena = Arena::new(FRAME_LEN, SLABS).unwrap();
    let mut tx = lane.start_trial(trial(mode, PARITY_ITEMS, SLABS)).unwrap();
    let stats = Arc::clone(lane.stats());

    let mut rng = Rng(seed);
    let (mut frames, mut placeholders, mut waits) = (0u64, 0u64, 0u64);
    let mut tag = 0u32;
    // As in the grab loop, a placeholder run is always followed by the frame
    // that revealed the gap, so two runs are never adjacent. That is what
    // bounds a production lane at 2C + 1 items.
    let mut last_was_run = false;
    let started = Instant::now();
    for n in 0..items {
        if rng.below(1 << 14) == 0 {
            tag += 1;
        }
        let run = !last_was_run && rng.below(10) == 0;
        last_was_run = run;
        let item = if run {
            let count = 1 + rng.below(5) as u32;
            placeholders += u64::from(count);
            zero(count, n as i64, tag)
        } else {
            // The test plays admission: `frame` waits for a slab like a
            // parity grab thread does. The encode thread frees one per frame.
            frames += 1;
            frame(&arena, frames - 1, n as i64 * 1000, tag)
        };
        let mut item = item;
        loop {
            match tx.push(item, Duration::from_millis(100)) {
                LanePush::Pushed => break,
                LanePush::Full(back) => {
                    assert_eq!(mode, BufferMode::Parity, "a production lane never fills (item {n})");
                    waits += 1;
                    item = back;
                }
                LanePush::Bypassed(_) => panic!("the lane failed at item {n}: {:?}", stats.failure()),
            }
        }
        if rng.below(1 << 16) == 0 {
            std::thread::sleep(Duration::from_micros(50 + rng.below(400)));
        }
    }
    // End of stream with whatever is still buffered.
    drop(tx);
    let report = lane.join(Some(Duration::from_secs(120))).expect("a running trial");
    let elapsed = started.elapsed();

    assert_eq!(report.outcome, LaneOutcome::Clean);
    let c = report.counters;
    assert!(c.pushed_equals_popped(), "{c:?}");
    assert_eq!((c.pushed_items, c.pushed_frames, c.pushed_placeholders), (items, frames, placeholders));
    assert_eq!(c.encoded_frames, frames + placeholders);
    assert_eq!((c.unencoded_frames, c.bypassed_frames), (0, 0));
    assert_eq!(seen.frames.load(Ordering::Relaxed), frames);
    assert_eq!(seen.placeholders.load(Ordering::Relaxed), placeholders);
    assert_eq!(seen.calls.load(Ordering::Relaxed), items);
    assert_eq!(seen.out_of_order.load(Ordering::Relaxed), 0, "frames out of order or damaged");
    assert_eq!(seen.tag_went_back.load(Ordering::Relaxed), 0);
    assert_eq!(arena.in_use(), 0, "every slab is back in the arena");
    match mode {
        BufferMode::Production => {
            assert_eq!(c.full_waits, 0);
            // At most one frame per slab and one run per frame, plus one.
            assert!(c.backlog_items_max <= 2 * u64::from(SLABS) + 1, "{c:?}");
        }
        BufferMode::Parity => {
            assert!(c.backlog_items_max <= PARITY_ITEMS, "the item bound held: {c:?}");
            assert_eq!(c.full_waits, waits);
        }
    }
    eprintln!(
        "lane stress {}: {items} items ({frames} frames, {placeholders} placeholders) pushed = popped in {:.2} s \
         ({:.0} items/s), backlog max {} items, parity waits {waits}",
        mode.as_str(),
        elapsed.as_secs_f64(),
        items as f64 / elapsed.as_secs_f64(),
        c.backlog_items_max,
    );
}

#[test]
fn t3_stress_production_pushed_equals_popped() {
    stress(BufferMode::Production, stress_items(), 0x00C0_FFEE);
}

#[test]
fn t3_stress_parity_pushed_equals_popped() {
    // The parity lane is slower per item (a mutex per push and pop); a tenth
    // of the production count keeps the two tests comparable in time.
    stress(BufferMode::Parity, (stress_items() / 10).max(1), 0x0BAD_5EED);
}

/// EOS in every lane state: empty with the consumer parked, non-empty, and at
/// maximum occupancy. The consumer's wait is 30 s long, so a lost wakeup would
/// show as a join that takes that long.
#[test]
fn t3_eos_in_every_occupancy_loses_nothing_and_wakes_the_consumer() {
    const SLABS: u32 = 8;
    const BOUND: u64 = 8;
    let rounds: u64 = if cfg!(debug_assertions) { 3_000 } else { 30_000 };
    for mode in [BufferMode::Production, BufferMode::Parity] {
        let seen = Arc::new(Seen::default());
        let mut lane = check_lane(&seen, 0, Duration::from_secs(30));
        let arena = Arena::new(FRAME_LEN, SLABS).unwrap();
        let mut rng = Rng(7 + mode as u64);
        let mut total = 0u64;
        let mut slowest = Duration::ZERO;
        for round in 0..rounds {
            let mut tx = lane.start_trial(trial(mode, BOUND, SLABS)).unwrap();
            // 0 items (EOS on an empty lane), a few, or as many as fit.
            let want = match round % 3 {
                0 => 0,
                1 => 1 + rng.below(BOUND - 1),
                _ => BOUND,
            };
            let mut pushed = 0u64;
            for id in 0..want {
                let item: LaneItem = frame(&arena, id, id as i64, 0);
                match tx.push(item, Duration::ZERO) {
                    LanePush::Pushed => pushed += 1,
                    // Parity at its bound: the item comes back; stop here,
                    // the lane is at maximum occupancy.
                    LanePush::Full(_) => break,
                    LanePush::Bypassed(_) => panic!("lane failed: {:?}", lane.stats().failure()),
                }
            }
            if round % 7 == 0 {
                // Let the consumer drain and park before the EOS arrives.
                std::thread::sleep(Duration::from_micros(200));
            }
            let started = Instant::now();
            drop(tx);
            let report = lane.join(Some(Duration::from_secs(20))).unwrap();
            slowest = slowest.max(started.elapsed());
            assert_eq!(report.outcome, LaneOutcome::Clean, "round {round}");
            assert!(report.counters.pushed_equals_popped(), "round {round}: {:?}", report.counters);
            assert_eq!(report.counters.pushed_frames, pushed, "round {round}");
            assert_eq!(report.summary.unwrap().frames_written, pushed, "round {round}");
            total += pushed;
        }
        assert_eq!(seen.frames.load(Ordering::Relaxed), total);
        assert_eq!(seen.out_of_order.load(Ordering::Relaxed), 0);
        assert_eq!(seen.trials.load(Ordering::Relaxed), rounds);
        assert_eq!(arena.in_use(), 0);
        assert!(slowest < Duration::from_secs(5), "{mode:?}: a join took {slowest:?}: lost wakeup");
        eprintln!("lane EOS {}: {rounds} trials, {total} frames, slowest join {slowest:?}", mode.as_str());
    }
}

/// A 10⁴-frame gap through the real grab loop and the real video path
/// (max-frame mode, so recovery fills the whole gap).
#[test]
fn t3_gap_of_ten_thousand_frames_is_one_run_in_production_and_single_items_in_parity() {
    const GAP: u64 = 10_000;
    const MAX_FRAMES: i64 = 10_010;
    for mode in [BufferMode::Production, BufferMode::Parity] {
        let video = Video::with_config(MockEncoderConfig::with_delay(3));
        let mut rig_spec = RigSpec::production(1, MAX_FRAMES, 16, 30.0);
        rig_spec.mode = mode;
        let mut rig = Rig::new(&video, rig_spec);
        let serial = rig.spec.serials[0].clone();
        // Frames 1, 2, 3, then 10 004 … 10 010: ids 4 … 10 003 are missing.
        let ids: Vec<u64> = (1..=3).chain(GAP + 4..=GAP + 10).collect();
        let (stream, _stats) = FakeStream::scripted(FRAME_LEN, ids.iter().map(|&id| Step::frame(id)));
        rig.start(0, stream);
        let report = rig.join_grab(0, Duration::from_secs(60));
        assert_eq!(report.exit, GrabExit::MaxFrames, "{mode:?}");
        let lane = rig.lanes[0].join(None).unwrap();
        assert_eq!(lane.outcome, LaneOutcome::Clean, "{mode:?}");
        let c = lane.counters;
        assert!(c.pushed_equals_popped(), "{mode:?}: {c:?}");
        assert_eq!((c.pushed_frames, c.pushed_placeholders), (10, GAP), "{mode:?}");
        match mode {
            // One `Zero` run for the one segment piece.
            BufferMode::Production => assert_eq!(c.pushed_items, 11),
            // One item per placeholder, all under the item bound.
            BufferMode::Parity => {
                assert_eq!(c.pushed_items, 10 + GAP);
                assert!(c.backlog_items_max <= MAX_FRAMES as u64);
            }
        }
        let frames = video.frame_ids(&serial);
        let expected: Vec<Option<u64>> = (1..=3)
            .map(Some)
            .chain(std::iter::repeat_n(None, GAP as usize))
            .chain((GAP + 4..=GAP + 10).map(Some))
            .collect();
        assert_eq!(frames.len(), MAX_FRAMES as usize, "{mode:?}");
        assert!(frames == expected, "{mode:?}: the file holds the frames and the placeholders in order");
        assert_eq!(rig.python_counters(0).total_acquired, MAX_FRAMES as u64);
        let files = video.files(&serial);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].finalize_calls, 1);
    }
}

/// A gap that crosses a rollover in continuous mode: the run is cut at the
/// segment boundary (and, as in Python, not continued beyond it: K4).
#[test]
fn t3_zero_runs_are_split_at_the_segment_boundary() {
    let video = Video::with_config(MockEncoderConfig::with_delay(1));
    // 1 fps: a segment of 6 frames is 6 s long, so every segment has its own
    // file name.
    let mut rig_spec = RigSpec::production(1, 6, 16, 1.0);
    rig_spec.continuous = true;
    let mut rig = Rig::new(&video, rig_spec);
    let serial = rig.spec.serials[0].clone();
    // Two frames, then ten ids missing, then five more frames.
    let ids = [1u64, 2, 13, 14, 15, 16, 17];
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, ids.iter().map(|&id| Step::frame(id)));
    rig.start(0, stream);
    common::grab::wait_for("the stream to be consumed", Duration::from_secs(20), || {
        stats.completed.load(Ordering::Relaxed) == ids.len() as u64
            && rig.rust_counters(0).frame_idx == 11
    });
    rig.abort(0);
    assert_eq!(rig.join_grab(0, Duration::from_secs(20)).exit, GrabExit::Aborted);
    let lane = rig.lanes[0].join(None).unwrap();
    assert_eq!(lane.outcome, LaneOutcome::Clean);
    // 7 frames + one run of 4 placeholders (frame_idx 2..6, the rest of
    // segment 0).
    assert_eq!((lane.counters.pushed_frames, lane.counters.pushed_placeholders), (7, 4));
    assert_eq!(lane.counters.pushed_items, 8);
    let files = video.files(&serial);
    assert_eq!(files.len(), 2, "{files:?}");
    assert_eq!(files[0].frame_ids(), vec![Some(1), Some(2), None, None, None, None]);
    assert_eq!(files[1].frame_ids(), vec![Some(13), Some(14), Some(15), Some(16), Some(17)]);
    assert!(files.iter().all(|f| f.finalize_calls == 1));
}
