//! The lane runtime driven directly (WP26): clean trials and sink reuse, the
//! console lines of Python's writer thread against goldens from the oracle O,
//! lane failure (X4), the parity bypass, the shutdown bound, the hard abort, a
//! stuck encoder, lane metrics, and T5 (shutdown under backlog).
//!
//! The video path is the real segment sink and mux thread around
//! `MockEncoder` (WP32), with files recorded in memory.

#[path = "lane_common.rs"]
mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use proptest::prelude::*;

use acquisition_core::console::{CaptureConsole, Console};
use acquisition_core::grab::{LanePush, LaneSink};
use acquisition_core::lane::{
    FinalFps, Lane, LaneConfig, LaneError, LaneOutcome, LaneTrial, LaneTx, NoLaneControl, SegmentNames, ENC_NICE,
};
use acquisition_core::overflow::{Level, Transition};
use acquisition_core::types::{Arena, BufferMode, HardAbort, LaneItem, SegTag};
use encoder::mock::{
    FaultAction, FaultAt, FaultRule, MockBackend, MockCost, MockEncoderConfig, MockStore, ScriptedIoFaults, DELAYS,
};
use encoder::mux_stage::{TAG_LANE_FAILED, TAG_RECORDER_DROPS, TAG_TRUNCATED};
use encoder::segment::SegmentOptions;
use encoder::sink::{EncoderSink, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkError, TrialEnd};

use common::grab::wait_for;
use common::{frame, segment_path, spec, trial, zero, Rng, Video, FRAME_LEN, WIDTH};

const SERIAL: &str = "24000001";
const SOON: Duration = Duration::from_secs(10);

fn lane_config() -> LaneConfig {
    let mut cfg = LaneConfig::new(SERIAL, WIDTH, 29.08);
    cfg.tick = Duration::from_millis(5);
    cfg
}

/// Push an item that must be accepted.
fn push(tx: &mut LaneTx, item: LaneItem) {
    match tx.push(item, Duration::from_secs(5)) {
        LanePush::Pushed => {}
        other => panic!("expected the lane to take the item, got {other:?}"),
    }
}

/// A frame from `arena`, waiting for a free slab if need be (the test plays
/// admission).
fn next_frame(arena: &Arc<Arena>, id: u64, ts: i64, tag: u32) -> LaneItem {
    frame(arena, id, ts, tag)
}

// ---------------------------------------------------------------------------
// Clean trials
// ---------------------------------------------------------------------------

#[test]
fn clean_trial_writes_every_frame_per_segment_and_the_sink_is_reused() {
    let video = Video::with_config(MockEncoderConfig::with_delay(3));
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 8).unwrap();
    assert!(lane.join(None).is_none(), "no trial is running yet");

    for round in 0..2u64 {
        video.store().clear();
        let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
        assert!(lane.is_running());
        assert!(matches!(
            lane.start_trial(trial(BufferMode::Production, 100, 8)),
            Err(LaneError::TrialRunning { .. })
        ));
        let base = 1_000_000_000 + round as i64;
        for id in 0..5 {
            push(&mut tx, next_frame(&arena, id, base + id as i64 * 40_000_000, 0));
        }
        push(&mut tx, zero(2, 5, 0));
        for id in 7..10 {
            push(&mut tx, next_frame(&arena, id, base + id as i64 * 40_000_000, 1));
        }
        assert!(!tx.bypassed());
        drop(tx);
        let report = lane.join(None).unwrap();
        assert_eq!(report.outcome, LaneOutcome::Clean, "round {round}");
        assert!(!lane.is_running() && !lane.needs_restart());
        let c = report.counters;
        assert!(c.pushed_equals_popped());
        assert_eq!((c.pushed_items, c.pushed_frames, c.pushed_placeholders), (9, 8, 2));
        assert_eq!((c.encoded_frames, c.unencoded_frames, c.bypassed_frames), (10, 0, 0));
        let summary = report.summary.clone().unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written, summary.truncated), (10, 10, false));
        assert_eq!(report.sink_dropped(10), 0);
        assert_eq!(arena.in_use(), 0);

        let files = video.files(SERIAL);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].path, segment_path(0, SERIAL));
        assert_eq!(files[1].path, segment_path(1, SERIAL));
        assert_eq!(
            files[0].frame_ids(),
            vec![Some(0), Some(1), Some(2), Some(3), Some(4), None, None]
        );
        assert_eq!(files[1].frame_ids(), vec![Some(7), Some(8), Some(9)]);
        assert!(files.iter().all(|f| f.finalize_calls == 1 && f.tags.is_empty()));
        // Every file starts with a keyframe.
        assert!(files.iter().all(|f| f.frames[0].keyframe));

        // Python's writer prints: one line per opened file, one at the end,
        // with the fps of the last segment's timestamps (three frames 40 ms
        // apart).
        assert_eq!(
            video.console.take(),
            vec![
                "Writing FPS: 29.08".to_owned(),
                "Writing FPS: 29.08".to_owned(),
                format!("{SERIAL}: Finished writing images. Final fps: 25.0"),
            ]
        );
        assert_eq!(report.final_fps, Some(25.0));
        assert!(report.run_log_line().starts_with(&format!("lane {SERIAL}: outcome=clean pushed=10 popped=10")));
    }
}

#[test]
fn a_trial_without_frames_writes_no_file_and_prints_nan() {
    let video = Video::with_config(MockEncoderConfig::default());
    let mut lane = video.lane(lane_config());
    let tx = lane.start_trial(trial(BufferMode::Parity, 10, 4)).unwrap();
    drop(tx);
    let report = lane.join(None).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Clean);
    assert!(video.files(SERIAL).is_empty());
    assert!(report.final_fps.unwrap().is_nan());
    assert_eq!(video.console.take(), vec![format!("{SERIAL}: Finished writing images. Final fps: nan")]);
}

#[test]
fn the_encode_thread_is_named_and_niced() {
    struct Probe(LaneSpec, Arc<parking_lot::Mutex<Option<(String, i32)>>>);
    impl EncoderSink for Probe {
        fn lane(&self) -> &LaneSpec {
            &self.0
        }
        fn begin_trial(&mut self) -> Result<(), SinkError> {
            let name = std::thread::current().name().unwrap_or_default().to_owned();
            // SAFETY: reads the calling thread's nice value; no memory effects.
            let nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t) };
            *self.1.lock() = Some((name, nice));
            Ok(())
        }
        fn push_frame(&mut self, _: SegmentRef<'_>, _: RawFrame<'_>) -> Result<(), SinkError> {
            Ok(())
        }
        fn push_placeholders(&mut self, _: SegmentRef<'_>, _: u32) -> Result<(), SinkError> {
            Ok(())
        }
        fn end_trial(&mut self, _: TrialEnd) -> Result<LaneSummary, SinkError> {
            Ok(LaneSummary::default())
        }
    }
    let seen = Arc::new(parking_lot::Mutex::new(None));
    let console: Arc<dyn Console> = Arc::new(CaptureConsole::new());
    let mut lane = Lane::new(
        lane_config(),
        Box::new(Probe(spec(SERIAL, 29.08), Arc::clone(&seen))),
        Arc::new(NoLaneControl),
        Arc::new(HardAbort::new()),
        console,
    );
    drop(lane.start_trial(trial(BufferMode::Production, 10, 4)).unwrap());
    lane.join(None).unwrap();
    let (name, nice) = seen.lock().clone().unwrap();
    assert_eq!(name, format!("enc-{SERIAL}"));
    assert_eq!(nice, ENC_NICE, "the encode thread runs at nice +5");
}

// ---------------------------------------------------------------------------
// Console goldens from the oracle
// ---------------------------------------------------------------------------

/// The generator of the Python cases below (same xorshift64* as
/// [`common::Rng`]).
fn series(seed: u64, n: usize, zero_one_in: u64, period: i64) -> Vec<i64> {
    let mut rng = Rng(seed);
    let mut t: i64 = 1_700_000_000_000_000_000;
    (0..n)
        .map(|_| {
            t += period + rng.below(10_001) as i64 - 5_000;
            if zero_one_in != 0 && rng.below(zero_one_in) == 0 {
                0
            } else {
                t
            }
        })
        .collect()
}

/// The lines O's `write_image_queue` prints (`Writing FPS: …` once per opened
/// file, then `Finished writing images. Final fps: …`), for item sequences
/// built by [`series`].
///
/// Provenance: generated by running the oracle O's own `write_image_queue`
/// (materialised with `oracle/gen_pure.py::materialise_oracle`, `4e91529` +
/// both fixes) on a `queue.Queue` of `{"im", "real_times": 0, "timestamps",
/// "base_filename"}` dicts with `cv2.VideoWriter` replaced by a no-op, pixel
/// format `Mono8`, NumPy 2.2.6, capturing stdout. Each case is
/// `(name, acquisition_fps, [(base_filename, timestamps)], final fps text)`.
/// Provisional under D11 like every golden that depends on the NumPy version.
#[test]
fn console_lines_match_the_oracle_writer() {
    const P: i64 = 34_387_895;
    let cases: Vec<(&str, f64, Vec<Vec<i64>>, &str)> = vec![
        ("empty", 29.08, vec![], "nan"),
        ("one", 29.08, vec![vec![5]], "nan"),
        ("two_40ms", 30.0, vec![vec![1_000, 40_001_000]], "25.0"),
        ("equal", 30.0, vec![vec![7, 7]], "inf"),
        ("clean_100", 29.08, vec![series(1, 100, 0, P)], "29.080323592493357"),
        ("gaps_100", 29.08, vec![series(2, 100, 9, P)], "5.823529399984718e-08"),
        ("clean_9000", 29.08, vec![series(3, 9000, 0, P)], "29.080016306796843"),
        ("gaps_9000", 29.08, vec![series(4, 9000, 50, P)], "29.079998854089446"),
        ("gaps_20000", 60.0, vec![series(5, 20000, 7, 16_666_667)], "60.000037524999705"),
        ("rollover", 29.08, vec![series(6, 300, 0, P), series(7, 130, 11, P)], "29.08018350277484"),
        ("rollover_one_frame_tail", 29.08, vec![series(8, 50, 0, P), vec![123]], "nan"),
    ];
    for (name, fps, segments, final_fps) in cases {
        let video = Video::with_config(MockEncoderConfig::default());
        let mut cfg = lane_config();
        cfg.acquisition_fps = fps;
        let mut lane = video.lane(cfg);
        let arena = Arena::new(FRAME_LEN, 64).unwrap();
        let mut tx = lane.start_trial(trial(BufferMode::Production, 100_000, 64)).unwrap();
        let mut id = 0;
        for (tag, timestamps) in segments.iter().enumerate() {
            for &ts in timestamps {
                // A placeholder is a `Zero` item; Python queues it with
                // timestamp 0.
                let item = if ts == 0 { zero(1, id as i64, tag as u32) } else { next_frame(&arena, id, ts, tag as u32) };
                push(&mut tx, item);
                id += 1;
            }
        }
        drop(tx);
        let report = lane.join(None).unwrap();
        assert_eq!(report.outcome, LaneOutcome::Clean, "{name}");
        let mut expected: Vec<String> =
            segments.iter().map(|_| format!("Writing FPS: {}", if fps == 30.0 { "30.0" } else if fps == 60.0 { "60.0" } else { "29.08" })).collect();
        expected.push(format!("{SERIAL}: Finished writing images. Final fps: {final_fps}"));
        assert_eq!(video.console.take(), expected, "{name}");
    }
}

#[test]
fn final_fps_is_independent_of_how_runs_are_grouped() {
    // A `Zero { count: k }` run and k single placeholders give the same bits.
    let timestamps = series(9, 20_000, 4, 34_387_895);
    let mut single = FinalFps::new();
    for &ts in &timestamps {
        single.push(ts);
    }
    assert!(single.fps().is_finite());
    let mut restarted = FinalFps::new();
    restarted.push(1);
    restarted.push(2);
    restarted.restart();
    for &ts in &timestamps {
        restarted.push(ts);
    }
    assert_eq!(single.fps().to_bits(), restarted.fps().to_bits());
}

// ---------------------------------------------------------------------------
// Lane failure (X4)
// ---------------------------------------------------------------------------

#[test]
fn an_encoder_error_stops_that_lanes_video_finalizes_the_file_and_the_next_trial_is_clean() {
    let video = Video::with_config(MockEncoderConfig::default());
    let control = video.factory.backend().control(SERIAL);
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 8).unwrap();

    control.fail_encode_at(Some(5));
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    let stats = Arc::clone(tx.stats());
    for id in 0..6 {
        push(&mut tx, next_frame(&arena, id, id as i64 * 1000, 0));
    }
    wait_for("the lane to fail", SOON, || stats.failed());
    // The grab thread's view: bypass from the next frame on, never a wait.
    assert!(tx.bypassed());
    let started = Instant::now();
    for id in 6..10 {
        assert!(matches!(tx.push(next_frame(&arena, id, 0, 0), Duration::from_secs(5)), LanePush::Bypassed(_)));
    }
    assert!(started.elapsed() < Duration::from_millis(500));
    drop(tx);
    let report = lane.join(None).unwrap();
    let LaneOutcome::Failed(failure) = &report.outcome else { panic!("{:?}", report.outcome) };
    assert_eq!(failure.first_unencoded_frame, 5);
    assert!(failure.reason.contains("mock encoder failure at frame 5"), "{}", failure.reason);
    let c = report.counters;
    assert!(c.pushed_equals_popped(), "{c:?}");
    assert_eq!((c.pushed_frames, c.encoded_frames, c.unencoded_frames, c.bypassed_frames), (6, 5, 1, 4));
    assert_eq!(arena.in_use(), 0, "every slab went back to the arena");
    assert!(!lane.needs_restart());

    // The file holds the frames before the failure, finalized once and tagged.
    let files = video.files(SERIAL);
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].finalize_calls, 1);
    assert_eq!(files[0].frame_ids(), (0..5).map(Some).collect::<Vec<_>>());
    assert!(files[0].tag(TAG_LANE_FAILED).is_some(), "{:?}", files[0].tags);
    assert!(report.run_log_line().contains("outcome=failed(first_unencoded_frame=5;reason="));

    // The next trial on the same lane records normally.
    control.fail_encode_at(None);
    video.store().clear();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    assert!(!tx.bypassed());
    for id in 0..7 {
        push(&mut tx, next_frame(&arena, id, id as i64 * 1000, 0));
    }
    drop(tx);
    let report = lane.join(None).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Clean);
    assert_eq!(video.frame_ids(SERIAL), (0..7).map(Some).collect::<Vec<_>>());
}

#[test]
fn an_io_error_stops_that_lanes_video_and_the_next_trial_is_clean() {
    let faults = ScriptedIoFaults::new([FaultRule::errno(FaultAt::Write(3), libc::ENOSPC)]);
    let options = SegmentOptions { io_faults: Some(faults.clone()), ..SegmentOptions::default() };
    let video = Video::new(MockBackend::new(MockEncoderConfig::default(), MockStore::in_memory()), options);
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 8).unwrap();

    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    let stats = Arc::clone(tx.stats());
    let mut bypassed = 0;
    for id in 0..200 {
        match tx.push(next_frame(&arena, id, id as i64 * 1000, 0), Duration::from_secs(5)) {
            LanePush::Pushed => {}
            LanePush::Bypassed(_) => bypassed += 1,
            LanePush::Full(_) => panic!("a production lane never fills"),
        }
        if id % 20 == 19 {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    wait_for("the lane to fail", SOON, || stats.failed());
    drop(tx);
    let report = lane.join(None).unwrap();
    let LaneOutcome::Failed(failure) = &report.outcome else { panic!("{:?}", report.outcome) };
    assert!(failure.reason.contains("video I/O error"), "{}", failure.reason);
    let c = report.counters;
    assert!(c.pushed_equals_popped(), "{c:?}");
    assert_eq!(c.pushed_frames + c.bypassed_frames, 200);
    assert_eq!(c.bypassed_frames, bypassed);
    assert_eq!(c.encoded_frames + c.unencoded_frames, c.pushed_frames);
    assert!(c.unencoded_frames + c.bypassed_frames > 0);
    assert_eq!(arena.in_use(), 0);
    // Only the frames written before ENOSPC are in the file.
    assert_eq!(video.frame_ids(SERIAL), (0..3).map(Some).collect::<Vec<_>>());

    // The "disk" is repaired: the next trial is clean.
    faults.set_rules([]);
    video.store().clear();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    for id in 0..9 {
        push(&mut tx, next_frame(&arena, id, id as i64 * 1000, 0));
    }
    drop(tx);
    assert_eq!(lane.join(None).unwrap().outcome, LaneOutcome::Clean);
    assert_eq!(video.frame_ids(SERIAL), (0..9).map(Some).collect::<Vec<_>>());
}

/// A sink that panics on one frame.
struct PanicSink {
    spec: LaneSpec,
    frames: u64,
    ended: Arc<AtomicU64>,
}

impl EncoderSink for PanicSink {
    fn lane(&self) -> &LaneSpec {
        &self.spec
    }
    fn begin_trial(&mut self) -> Result<(), SinkError> {
        self.frames = 0;
        Ok(())
    }
    fn push_frame(&mut self, _: SegmentRef<'_>, _: RawFrame<'_>) -> Result<(), SinkError> {
        assert!(self.frames != 3, "injected: boom");
        self.frames += 1;
        Ok(())
    }
    fn push_placeholders(&mut self, _: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        self.frames += u64::from(count);
        Ok(())
    }
    fn end_trial(&mut self, _: TrialEnd) -> Result<LaneSummary, SinkError> {
        self.ended.fetch_add(1, Ordering::AcqRel);
        Ok(LaneSummary { frames_pushed: self.frames, frames_written: self.frames, ..LaneSummary::default() })
    }
}

#[test]
fn a_panic_in_the_sink_fails_the_lane_and_still_ends_the_trial() {
    let ended = Arc::new(AtomicU64::new(0));
    let console: Arc<dyn Console> = Arc::new(CaptureConsole::new());
    let mut lane = Lane::new(
        lane_config(),
        Box::new(PanicSink { spec: spec(SERIAL, 29.08), frames: 0, ended: Arc::clone(&ended) }),
        Arc::new(NoLaneControl),
        Arc::new(HardAbort::new()),
        console,
    );
    let arena = Arena::new(FRAME_LEN, 8).unwrap();
    let mut tx = lane.start_trial(trial(BufferMode::Parity, 16, 8)).unwrap();
    let stats = Arc::clone(tx.stats());
    for id in 0..4 {
        push(&mut tx, next_frame(&arena, id, 0, 0));
    }
    wait_for("the lane to fail", SOON, || stats.failed());
    assert!(matches!(tx.push(zero(3, 4, 0), Duration::from_secs(5)), LanePush::Bypassed(_)));
    drop(tx);
    let report = lane.join(None).unwrap();
    let LaneOutcome::Failed(failure) = &report.outcome else { panic!("{:?}", report.outcome) };
    assert_eq!(failure.first_unencoded_frame, 3);
    assert!(failure.reason.contains("panic in the encode thread") && failure.reason.contains("boom"));
    assert_eq!(ended.load(Ordering::Acquire), 1, "end_trial ran once");
    assert_eq!((report.counters.encoded_frames, report.counters.unencoded_frames), (3, 1));
    assert_eq!(report.counters.bypassed_frames, 3);
    assert_eq!(arena.in_use(), 0);
    assert!(!lane.needs_restart(), "the sink ended its trial and is kept");
}

#[test]
fn an_unannounced_segment_fails_the_lane_instead_of_guessing_a_file_name() {
    let video = Video::with_config(MockEncoderConfig::default());
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 4).unwrap();
    let names: Arc<dyn SegmentNames> = Arc::new(|_tag: SegTag| None);
    let mut tx = lane
        .start_trial(LaneTrial {
            mode: BufferMode::Production,
            max_frames: 10,
            video_segment_len: 10,
            arena_capacity: 4,
            names,
        })
        .unwrap();
    push(&mut tx, frame(&arena, 0, 0, 0));
    drop(tx);
    let report = lane.join(None).unwrap();
    let LaneOutcome::Failed(failure) = &report.outcome else { panic!("{:?}", report.outcome) };
    assert!(failure.reason.contains("before its name was announced"), "{}", failure.reason);
    assert!(video.files(SERIAL).is_empty());
}

// ---------------------------------------------------------------------------
// Parity item bound (T8, parity variant)
// ---------------------------------------------------------------------------

#[test]
fn parity_push_blocks_at_the_item_bound_and_bypasses_within_100_ms_of_failure() {
    const BOUND: u64 = 4;
    let video = Video::with_config(MockEncoderConfig::default());
    let control = video.factory.backend().control(SERIAL);
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 16).unwrap();

    // The encoder stops inside its first encode call.
    control.stall();
    let mut tx = lane.start_trial(trial(BufferMode::Parity, BOUND, 16)).unwrap();
    let stats = Arc::clone(tx.stats());
    push(&mut tx, frame(&arena, 0, 0, 0));
    wait_for("the encoder to take the first frame", SOON, || control.in_encode());
    // Python's queue now holds nothing; `max_frames` more items fit.
    for id in 1..=BOUND {
        push(&mut tx, frame(&arena, id, 0, 0));
    }
    assert_eq!(stats.counters().backlog_items(), BOUND);

    // Full: the push waits its whole timeout and hands the item back, as the
    // grab loop needs it to (it then checks its camera abort and retries).
    let started = Instant::now();
    let back = match tx.push(frame(&arena, 5, 0, 0), Duration::from_millis(100)) {
        LanePush::Full(item) => item,
        other => panic!("expected Full, got {other:?}"),
    };
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(100) && waited < Duration::from_secs(2), "{waited:?}");
    assert_eq!(stats.counters().full_waits, 1);
    assert!(!tx.bypassed());

    // The lane fails while the grab thread is blocked in the push: it leaves
    // the push within 100 ms and bypasses the lane.
    let failer = {
        let stats = Arc::clone(&stats);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            let at = Instant::now();
            assert!(stats.fail("test: lane declared failed"));
            at
        })
    };
    let outcome = tx.push(back, Duration::from_secs(30));
    let returned = Instant::now();
    let failed_at = failer.join().unwrap();
    assert!(matches!(outcome, LanePush::Bypassed(_)), "{outcome:?}");
    let latency = returned.saturating_duration_since(failed_at);
    assert!(latency < Duration::from_millis(100), "bypass took {latency:?} after the failure");
    assert!(tx.bypassed());
    drop(outcome);

    control.resume();
    drop(tx);
    let report = lane.join(None).unwrap();
    let LaneOutcome::Failed(failure) = &report.outcome else { panic!("{:?}", report.outcome) };
    assert_eq!(failure.reason, "test: lane declared failed");
    let c = report.counters;
    assert!(c.pushed_equals_popped(), "{c:?}");
    assert_eq!((c.pushed_frames, c.bypassed_frames), (BOUND + 1, 1));
    assert_eq!(c.encoded_frames + c.unencoded_frames, BOUND + 1);
    assert_eq!(arena.in_use(), 0);
}

// ---------------------------------------------------------------------------
// Shutdown bound, hard abort, stuck encoder
// ---------------------------------------------------------------------------

fn slow_video(unit: Duration) -> Video {
    Video::with_config(MockEncoderConfig {
        cost: MockCost { unit, placeholder_units: 1.0 },
        ..MockEncoderConfig::default()
    })
}

#[test]
fn a_lane_past_its_shutdown_bound_is_truncated_tagged_and_reusable() {
    let video = slow_video(Duration::from_millis(20));
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 64).unwrap();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 64)).unwrap();
    for id in 0..40 {
        push(&mut tx, frame(&arena, id, id as i64 * 1000, 0));
    }
    drop(tx);
    // 40 frames at 20 ms are 800 ms of work; the bound is 100 ms.
    let report = lane.join(Some(Duration::from_millis(100))).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Truncated);
    assert!(report.waited >= Duration::from_millis(100) && report.waited < Duration::from_secs(3), "{report:?}");
    let c = report.counters;
    assert!(c.pushed_equals_popped(), "{c:?}");
    assert!(c.unencoded_frames > 0 && c.encoded_frames > 0, "{c:?}");
    assert_eq!(c.encoded_frames + c.unencoded_frames, 40);
    let summary = report.summary.clone().unwrap();
    assert!(summary.truncated);
    assert!(summary.frames_written <= c.encoded_frames);
    assert_eq!(report.sink_dropped(40), 40 - summary.frames_written);
    assert_eq!(arena.in_use(), 0);
    let files = video.files(SERIAL);
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].finalize_calls, 1);
    assert!(files[0].tag(TAG_TRUNCATED).is_some(), "{:?}", files[0].tags);
    // What is in the file is a prefix of what was pushed.
    assert_eq!(files[0].frame_ids(), (0..summary.frames_written).map(Some).collect::<Vec<_>>());

    // With the formula bound the same backlog drains completely.
    video.store().clear();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 64)).unwrap();
    for id in 0..40 {
        push(&mut tx, frame(&arena, id, id as i64 * 1000, 0));
    }
    drop(tx);
    assert!(lane.shutdown_bound() >= Duration::from_secs(5));
    let report = lane.join(None).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Clean);
    assert_eq!(video.frame_ids(SERIAL).len(), 40);
    assert!(video.files(SERIAL)[0].tags.is_empty());
}

#[test]
fn the_hard_abort_truncates_a_lane_that_is_still_fed() {
    let video = slow_video(Duration::from_millis(10));
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 64).unwrap();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 64)).unwrap();
    let stats = Arc::clone(tx.stats());
    for id in 0..30 {
        push(&mut tx, frame(&arena, id, 0, 0));
    }
    wait_for("the first encoded frame", SOON, || stats.counters().encoded_frames >= 1);
    video.hard_abort.set();
    // The producer is still alive: the lane must not wait for its EOS.
    let report = lane.join(Some(Duration::from_secs(20))).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Truncated);
    assert!(report.waited < Duration::from_secs(5), "{:?}", report.waited);
    // A push after the lane ended bypasses it.
    assert!(matches!(tx.push(frame(&arena, 30, 0, 0), Duration::from_secs(5)), LanePush::Bypassed(_)));
    drop(tx);
    assert_eq!(arena.in_use(), 0);
    let files = video.files(SERIAL);
    assert!(files.iter().all(|f| f.finalize_calls == 1));
    assert!(video.frame_ids(SERIAL).len() < 30);
}

/// The hard abort is never cleared: a trial that starts after it (a SIGTERM
/// racing a trial start) records nothing and ends as truncated, not as a
/// failed lane.
#[test]
fn a_trial_started_after_the_hard_abort_is_truncated_at_once() {
    let video = Video::with_config(MockEncoderConfig::default());
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 8).unwrap();
    video.hard_abort.set();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    // Whether the push lands before the encode thread leaves is a race; both
    // outcomes are fine for the grab thread, which is never blocked.
    let outcome = tx.push(frame(&arena, 0, 0, 0), Duration::from_secs(5));
    assert!(matches!(outcome, LanePush::Pushed | LanePush::Bypassed(_)), "{outcome:?}");
    drop(outcome);
    drop(tx);
    let report = lane.join(Some(Duration::from_secs(20))).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Truncated, "{report:?}");
    assert!(report.waited < Duration::from_secs(5));
    assert_eq!(report.counters.encoded_frames, 0);
    assert_eq!(arena.in_use(), 0);
    assert!(video.files(SERIAL).is_empty());
}

#[test]
fn an_encoder_that_never_returns_makes_the_lane_stuck_and_asks_for_a_restart() {
    let video = Video::with_config(MockEncoderConfig::default());
    let control = video.factory.backend().control(SERIAL);
    let mut cfg = lane_config();
    cfg.abort_grace = Duration::from_millis(200);
    let mut lane = video.lane(cfg);
    let arena = Arena::new(FRAME_LEN, 8).unwrap();
    control.stall();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    for id in 0..3 {
        push(&mut tx, frame(&arena, id, 0, 0));
    }
    wait_for("the encoder to stall", SOON, || control.in_encode());
    // The grab side is never blocked by it.
    assert!(matches!(tx.push(frame(&arena, 3, 0, 0), Duration::ZERO), LanePush::Pushed));
    drop(tx);
    let report = lane.join(Some(Duration::from_millis(50))).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Stuck);
    assert!(report.summary.is_none() && report.final_fps.is_none());
    assert!(report.waited < Duration::from_secs(3), "{:?}", report.waited);
    assert!(lane.needs_restart());
    assert!(matches!(
        lane.start_trial(trial(BufferMode::Production, 100, 8)),
        Err(LaneError::NeedsRestart { .. })
    ));
    assert!(report.run_log_line().contains("outcome=stuck"));
    // Let the detached thread finish so the test process exits cleanly.
    control.resume();
    wait_for("the detached thread to release its slabs", SOON, || arena.in_use() == 0);
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[test]
fn observe_reports_backlog_lag_and_the_l0_l3_ladder_and_tags_recorder_drops() {
    let video = Video::with_config(MockEncoderConfig::default());
    let control = video.factory.backend().control(SERIAL);
    let mut cfg = lane_config();
    cfg.acquisition_fps = 20.0;
    let mut lane = video.lane(cfg);
    let arena = Arena::new(FRAME_LEN, 8).unwrap();
    control.stall();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 8)).unwrap();
    push(&mut tx, frame(&arena, 0, 0, 0));
    wait_for("the encoder to stall", SOON, || control.in_encode());
    for id in 1..5 {
        push(&mut tx, frame(&arena, id, 0, 0));
    }
    push(&mut tx, zero(6, 5, 0));

    let m = lane.observe(1_000_000_000, 0);
    assert_eq!((m.counters.backlog_frames(), m.counters.backlog_placeholders()), (4, 6));
    // Placeholders are charged as full frames (c_ph = 1): 10 units, 0.5 s.
    assert_eq!((m.work_backlog, m.lag_s), (10.0, 0.5));
    assert_eq!((m.ladder.level, m.transition), (Level::L0, Transition::Stay(Level::L0)));
    assert!(!m.failed);

    let m = lane.observe(1_100_000_000, 7);
    assert_eq!(m.transition, Transition::EnteredL3 { new_drops: 7 });
    assert_eq!(m.ladder.level, Level::L3);
    let m = lane.observe(1_300_000_000, 7);
    assert_eq!(m.transition, Transition::LeftL3 { spent_ns: 200_000_000 });

    control.resume();
    drop(tx);
    let report = lane.join(None).unwrap();
    assert_eq!(report.outcome, LaneOutcome::Clean);
    assert_eq!((report.ladder.l3_entries, report.ladder.recorder_overflow_drops), (1, 7));
    assert!(report.counters.measured_encode_fps() > 0.0);
    assert!(report.run_log_line().contains("recorder_overflow_drops=7 l3_entries=1"));
    // The refusal count reached the video path: the file carries the tag.
    let files = video.files(SERIAL);
    assert_eq!(files[0].tag(TAG_RECORDER_DROPS), Some("7"));
    assert_eq!(files[0].frames.len(), 11);
}

// ---------------------------------------------------------------------------
// T5: shutdown under backlog
// ---------------------------------------------------------------------------

/// The per-file frame sequences Python's writer produces for `items`.
fn model(items: &[(u32, Option<u64>, u32)]) -> Vec<Vec<Option<u64>>> {
    let mut files: Vec<(u32, Vec<Option<u64>>)> = Vec::new();
    for &(tag, id, count) in items {
        if files.last().map(|f| f.0) != Some(tag) {
            files.push((tag, Vec::new()));
        }
        let file = &mut files.last_mut().unwrap().1;
        match id {
            Some(id) => file.push(Some(id)),
            None => file.extend(std::iter::repeat_n(None, count as usize)),
        }
    }
    files.into_iter().map(|f| f.1).collect()
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, max_shrink_iters: 0, ..ProptestConfig::default() })]

    /// T5: random backlog, EOS timing and mux delay. Every file is finalized
    /// exactly once; a clean lane's files hold exactly the pushed frames per
    /// segment; the join stays within its bound; truncation happens only when
    /// the bound fires, and is then tagged.
    #[test]
    fn t5_shutdown_under_backlog(
        seed in any::<u64>(),
        items in 0usize..60,
        unit_us in 0u64..400,
        delay in 0usize..DELAYS.len(),
        mux_delay_us in 0u64..300,
        eos_delay_us in 0u64..3_000,
        tight in any::<bool>(),
        tight_bound_ms in 1u64..15,
    ) {
        let faults = ScriptedIoFaults::new([FaultRule {
            path_contains: None,
            at: FaultAt::AnyWrite,
            action: FaultAction::Delay(Duration::from_micros(mux_delay_us)),
            times: None,
        }]);
        let options = SegmentOptions { io_faults: Some(faults), ..SegmentOptions::default() };
        let config = MockEncoderConfig {
            delay: DELAYS[delay],
            cost: MockCost { unit: Duration::from_micros(unit_us), placeholder_units: 0.87 },
            ..MockEncoderConfig::default()
        };
        let video = Video::new(MockBackend::new(config, MockStore::in_memory()), options);
        let mut lane = video.lane(lane_config());
        let arena = Arena::new(FRAME_LEN, 64).unwrap();
        let mut tx = lane.start_trial(trial(BufferMode::Production, 100, 64)).unwrap();

        let mut rng = Rng(seed | 1);
        let mut pushed = Vec::new();
        let (mut tag, mut id, mut total) = (0u32, 0u64, 0u64);
        for _ in 0..items {
            if rng.below(12) == 0 {
                tag += 1;
            }
            if rng.below(6) == 0 {
                let count = 1 + rng.below(4) as u32;
                push(&mut tx, zero(count, id as i64, tag));
                pushed.push((tag, None, count));
                total += u64::from(count);
            } else {
                push(&mut tx, frame(&arena, id, id as i64 * 1000, tag));
                pushed.push((tag, Some(id), 1));
                total += 1;
            }
            id += 1;
        }
        std::thread::sleep(Duration::from_micros(eos_delay_us));
        drop(tx);
        let bound = if tight { Duration::from_millis(tight_bound_ms) } else { Duration::from_secs(60) };
        let report = lane.join(Some(bound)).unwrap();

        let files = video.files(SERIAL);
        for file in &files {
            prop_assert_eq!(file.finalize_calls, 1, "{:?} finalized {} times", &file.path, file.finalize_calls);
        }
        let expected = model(&pushed);
        let written: Vec<Vec<Option<u64>>> = files.iter().map(|f| f.frame_ids()).collect();
        let c = report.counters;
        prop_assert!(c.pushed_equals_popped(), "{:?}", c);
        prop_assert_eq!(c.pushed_frames + c.pushed_placeholders, total);
        prop_assert_eq!(arena.in_use(), 0);
        prop_assert!(report.waited <= bound + Duration::from_secs(3), "join took {:?} for a bound of {:?}", report.waited, bound);
        match &report.outcome {
            LaneOutcome::Clean => {
                // Packets per muxer = frames tagged for its segment.
                prop_assert_eq!(&written, &expected);
                prop_assert_eq!(report.summary.as_ref().unwrap().frames_written, total);
                prop_assert!(files.iter().all(|f| f.tags.is_empty()));
            }
            LaneOutcome::Truncated => {
                prop_assert!(tight, "truncated although the bound ({:?}) did not fire", bound);
                prop_assert!(report.summary.as_ref().unwrap().truncated);
                // What was written is a prefix of what was pushed.
                let flat: Vec<Option<u64>> = written.concat();
                let all: Vec<Option<u64>> = expected.concat();
                prop_assert!(flat.len() <= all.len() && all[..flat.len()] == flat[..]);
                if flat.len() < all.len() && !files.is_empty() {
                    prop_assert!(files.iter().any(|f| f.tag(TAG_TRUNCATED).is_some()), "truncation is tagged");
                }
            }
            other => prop_assert!(false, "unexpected outcome {:?}", other),
        }
        prop_assert!(!lane.needs_restart());
    }
}

/// The camera abort never truncates a lane: the grab thread just ends, and
/// the lane drains everything it was given (QA §4.10, Q26). The abort is not
/// visible to the lane at all, so this is a property of the interface: there
/// is no way to pass one in.
#[test]
fn eos_with_a_backlog_drains_completely() {
    let video = slow_video(Duration::from_millis(2));
    let mut lane = video.lane(lane_config());
    let arena = Arena::new(FRAME_LEN, 128).unwrap();
    let mut tx = lane.start_trial(trial(BufferMode::Production, 1000, 128)).unwrap();
    for id in 0..120 {
        push(&mut tx, frame(&arena, id, 0, 0));
    }
    let done = Arc::new(AtomicBool::new(false));
    drop(tx);
    let report = lane.join(None).unwrap();
    done.store(true, Ordering::Release);
    assert_eq!(report.outcome, LaneOutcome::Clean);
    assert_eq!(video.frame_ids(SERIAL), (0..120).map(Some).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------
// Generator of the goldens in `console_lines_match_the_oracle_writer`
// ---------------------------------------------------------------------------
//
// Kept here because this package owns no fixture directory. Save the lines
// below (without the leading `// `) as a Python file and run it with
// `python3`; it loads the guards, builds O in a temp dir, runs O's own
// `write_image_queue` and prints one line per case: the name, then what O
// printed. No hardware, no DataJoint, nothing written to the repository.
//
// import os, sys, io, contextlib, tempfile, queue, warnings
// sys.path.insert(0, "/workspaces/MultiCameraTracking")
// import rust_acquisition.oracle.gen_pure as gp
// import numpy as np
// warnings.simplefilter("ignore")
//
// class Rng:
//     def __init__(self, seed): self.s = seed
//     def next(self):
//         self.s ^= self.s >> 12; self.s ^= (self.s << 25) & (2**64-1); self.s ^= self.s >> 27
//         return (self.s * 0x2545F4914F6CDD1D) & (2**64-1)
//     def below(self, n): return self.next() % max(n, 1)
//
// def series(seed, n, zero_one_in, start=1_700_000_000_000_000_000, period=34_387_895, jitter=5000):
//     """n timestamps; one in `zero_one_in` is a placeholder (0); 0 = never."""
//     r = Rng(seed); t = start; out = []
//     for _ in range(n):
//         t += period + r.below(2 * jitter + 1) - jitter
//         out.append(0 if (zero_one_in and r.below(zero_one_in) == 0) else t)
//     return out
//
// CASES = [
//     ("empty", 29.08, []),
//     ("one", 29.08, [("a", [5])]),
//     ("two_40ms", 30.0, [("a", [1_000, 40_001_000])]),
//     ("equal", 30.0, [("a", [7, 7])]),
//     ("clean_100", 29.08, [("a", series(1, 100, 0))]),
//     ("gaps_100", 29.08, [("a", series(2, 100, 9))]),
//     ("clean_9000", 29.08, [("a", series(3, 9000, 0))]),
//     ("gaps_9000", 29.08, [("a", series(4, 9000, 50))]),
//     ("gaps_20000", 60.0, [("a", series(5, 20000, 7, period=16_666_667))]),
//     ("rollover", 29.08, [("a", series(6, 300, 0)), ("b", series(7, 130, 11))]),
//     ("rollover_one_frame_tail", 29.08, [("a", series(8, 50, 0)), ("b", [123])]),
// ]
//
// with tempfile.TemporaryDirectory() as work:
//     info = gp.materialise_oracle(work)
//     fra, _ = gp.load_oracle(info["tree"])
//     class W:
//         def __init__(self, *a, **k): pass
//         def write(self, im): pass
//         def release(self): pass
//     fra.cv2.VideoWriter = W
//     im = np.zeros((2, 2), dtype=np.uint8)
//     for name, fps, segs in CASES:
//         q = queue.Queue()
//         for base, tss in segs:
//             for ts in tss:
//                 q.put({"im": im, "real_times": 0, "timestamps": ts, "base_filename": base})
//         q.put(None)
//         buf = io.StringIO()
//         with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
//             fra.write_image_queue("x", q, "24000001", "Mono8", fps, "max_frames", 1000)
//         lines = buf.getvalue().splitlines()
//         print(name, "|", " ; ".join(lines))
