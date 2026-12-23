//! Exit paths of the grab loop on real threads (WP22; queue architecture
//! §4.11, tests T4 "grab part", T4c and T16 "grab part").
//!
//! | Path | Metadata channel | Lane |
//! |---|---|---|
//! | natural max-frame completion | no `End` | end of stream |
//! | stop (B-25) | `End` | end of stream |
//! | `-1002` / `-1012` (B-31) | `End` | end of stream |
//! | camera abort (DV25, shutdown) | no `End` | end of stream |
//! | panic in the loop | no `End` | end of stream |
//! | receiver dropped (K46) | stops publishing, **keeps grabbing** | end of stream at the thread's own exit |
//!
//! The lane is a bounded channel; its end of stream is the grab thread
//! dropping the sender, which the tests observe as a disconnected receiver.

#[path = "grab_common.rs"]
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, TryRecvError};

use acquisition_core::clock::SystemClock;
use acquisition_core::grab::{GrabConfig, GrabExit, GrabRecording, NoChunkNodes, NoFaults, SEND_POLL};
use acquisition_core::sched::{CamIdx, Sched};
use acquisition_core::skip::OverflowPolicy;
use acquisition_core::types::{Arena, BufferMode, LaneItem, LanePool, MetaItem};
use spin_api::GrabTimeout;

use common::{is_stamped, join_within, wait_for, FakeStream, Harness, Step, Trial};

const SERIAL: &str = "24000001";
const FRAME_LEN: usize = 256;
const SLABS: u32 = 64;
const GRAB_WAIT: Duration = Duration::from_millis(20);
/// What a join may take on this (shared, loaded) host on top of the bound
/// under test.
const SLACK: Duration = Duration::from_millis(400);

fn harness() -> (Arc<Harness>, Arc<LanePool>) {
    let pool = Arc::new(LanePool::new(Arena::new(FRAME_LEN, SLABS).expect("arena")));
    let harness = Harness::new(&[SERIAL], vec![Some(Arc::clone(&pool))], Arc::new(SystemClock), None);
    (harness, pool)
}

/// A recording production trial of `max_frames` frames.
fn config(max_frames: i64) -> GrabConfig {
    let mut cfg = GrabConfig::new(CamIdx(0), SERIAL, max_frames);
    cfg.mode = BufferMode::Production;
    cfg.recording = Some(GrabRecording::from_recording_path("/data/rust-acq-test/rec/trial_20260101_120000"));
    cfg.overflow = OverflowPolicy::new(SLABS, 30.0, 2.0);
    cfg.grab_timeout = GrabTimeout::After(GRAB_WAIT);
    cfg
}

fn frames(ids: std::ops::RangeInclusive<u64>) -> Vec<Step> {
    ids.map(Step::frame).collect()
}

/// The frame ids of the real frames among `items`, and whether (and where)
/// an `End` is among them.
fn meta_ids(items: &[MetaItem]) -> (Vec<i64>, Option<usize>) {
    let ids = items
        .iter()
        .filter_map(|item| match item {
            MetaItem::Frame(meta) => Some(meta.frame_id),
            MetaItem::End => None,
        })
        .collect();
    (ids, items.iter().position(|item| *item == MetaItem::End))
}

/// Take what is in the lane, checking each frame's pixels, and report
/// whether the lane has reached its end of stream.
fn drain_lane(lane: &Receiver<LaneItem>) -> (Vec<i64>, bool) {
    let mut ids = Vec::new();
    loop {
        match lane.try_recv() {
            Ok(LaneItem::Frame { slab, ts, .. }) => {
                let id = u64::try_from(ts / 1000).unwrap();
                assert!(is_stamped(slab.as_slice(), id), "lane frame with ts {ts} holds other pixels");
                ids.push(i64::try_from(id).unwrap());
            }
            Ok(LaneItem::Zero { count, first_fid, .. }) => {
                ids.extend((0..i64::from(count)).map(|n| -(first_fid + n)));
            }
            Err(TryRecvError::Empty) => return (ids, false),
            Err(TryRecvError::Disconnected) => return (ids, true),
        }
    }
}

#[test]
fn natural_max_frame_completion_sends_no_end() {
    let (harness, pool) = harness();
    harness.begin_trial(&Trial::default());
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, frames(1..=8));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let report = join_within(
        harness.spawn(config(5), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    assert_eq!(report.exit, GrabExit::MaxFrames);
    assert!(!report.exit.sends_end());
    assert_eq!((report.frame_idx, report.meta_closed, report.first_admitted), (5, false, true));

    let (ids, end) = meta_ids(&harness.drain_meta(0));
    assert_eq!(ids, [1, 2, 3, 4, 5]);
    assert_eq!(end, None, "natural completion must not send End (it would add 1 to the last rows' queue_depths)");
    let (lane, eos) = drain_lane(&lane_rx);
    assert_eq!(lane, [1, 2, 3, 4, 5]);
    assert!(eos, "the lane reaches end of stream when the thread ends");
    assert_eq!(pool.current().in_use(), 0);
    // Exactly the frames of the trial were taken from the camera.
    assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), 5);
    assert_eq!(stats.outstanding.load(std::sync::atomic::Ordering::Relaxed), 0);
    let counters = harness.shared.cam(CamIdx(0)).counters.python();
    assert_eq!((counters.total_acquired, counters.exceptions, counters.frame_id_gaps), (5, 0, 0));
}

#[test]
fn stop_sends_end_at_the_stop_frame() {
    let (harness, _pool) = harness();
    harness.begin_trial(&Trial::default());
    harness.sched.set_stop_frame(0, 7);
    let (stream, _stats) = FakeStream::scripted(FRAME_LEN, frames(1..=20));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(32);
    let mut cfg = config(1000);
    cfg.continuous = true;
    let report = join_within(harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults), Duration::from_secs(5));
    assert_eq!(report.exit, GrabExit::Stop);
    assert_eq!(report.frame_idx, 7);

    let items = harness.drain_meta(0);
    let (ids, end) = meta_ids(&items);
    assert_eq!(ids, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(end, Some(7), "End is the last item");
    assert_eq!(items.len(), 8);
    let (lane, eos) = drain_lane(&lane_rx);
    assert_eq!(lane, [1, 2, 3, 4, 5, 6, 7]);
    assert!(eos);
    assert!(
        harness.console.lines().iter().any(|line| line == "Stopping 24000001 recording: 7,7"),
        "{:?}",
        harness.console.lines()
    );
}

fn stream_ending_error(code: i32, message: &'static str, exit: GrabExit, diagnostic: &str) {
    let (harness, pool) = harness();
    harness.begin_trial(&Trial::default());
    let mut steps = frames(1..=3);
    steps.push(Step::Error { code, message });
    steps.extend(frames(4..=6));
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, steps);
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let report = join_within(
        harness.spawn(config(100), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    assert_eq!(report.exit, exit);
    assert!(report.exit.sends_end());
    assert_eq!(report.frame_idx, 3);

    let (ids, end) = meta_ids(&harness.drain_meta(0));
    assert_eq!(ids, [1, 2, 3]);
    assert_eq!(end, Some(3));
    let (lane, eos) = drain_lane(&lane_rx);
    assert_eq!(lane, [1, 2, 3]);
    assert!(eos);
    assert_eq!(pool.current().in_use(), 0);
    assert_eq!(harness.diagnostics_fired(), [(SERIAL.to_owned(), diagnostic.to_owned())]);
    let counters = harness.shared.cam(CamIdx(0)).counters.python();
    assert_eq!((counters.exceptions, counters.total_acquired), (1, 3));
    // The loop ended at the error: the frames behind it were never taken.
    assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), 4);
    let lines = harness.console.lines();
    assert!(
        lines.iter().any(|line| line.starts_with("24000001: Failed to get image") && line.contains(message)),
        "{lines:?}"
    );
}

#[test]
fn minus_1002_sends_end() {
    stream_ending_error(-1002, "Camera is no longer valid.", GrabExit::Disconnected, "camera_disconnected");
}

#[test]
fn minus_1012_sends_end() {
    stream_ending_error(-1012, "Stream has been aborted.", GrabExit::StreamAborted, "stream_aborted");
}

#[test]
fn any_other_error_backs_off_and_continues() {
    let (harness, _pool) = harness();
    harness.begin_trial(&Trial::default());
    let mut steps = frames(1..=2);
    steps.push(Step::Error { code: -1001, message: "Unknown error." });
    steps.extend(frames(3..=4));
    let (stream, _stats) = FakeStream::scripted(FRAME_LEN, steps);
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let started = Instant::now();
    let report = join_within(
        harness.spawn(config(4), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    assert!(started.elapsed() >= Duration::from_millis(100), "the loop sleeps 0.1 s after the error");
    assert_eq!(report.exit, GrabExit::MaxFrames);
    let (ids, end) = meta_ids(&harness.drain_meta(0));
    assert_eq!((ids, end), (vec![1, 2, 3, 4], None));
    assert_eq!(drain_lane(&lane_rx), (vec![1, 2, 3, 4], true));
    let counters = harness.shared.cam(CamIdx(0)).counters.python();
    assert_eq!((counters.exceptions, counters.total_acquired, counters.frame_id_gaps), (1, 4, 0));
    assert_eq!(harness.diagnostics_fired(), [(SERIAL.to_owned(), "camera_grab_error".to_owned())]);
}

#[test]
fn camera_abort_on_a_silent_camera_exits_without_end() {
    let (harness, pool) = harness();
    let epoch = harness.begin_trial(&Trial::default());
    // The sender stays alive: the camera is silent, not gone.
    let (stream, feed, stats) = FakeStream::fed(FRAME_LEN);
    feed.send(Step::frame(1)).unwrap();
    feed.send(Step::frame(2)).unwrap();
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let mut cfg = config(1000);
    cfg.continuous = true;
    let handle = harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults);
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    wait_for("two frames", Duration::from_secs(5), || counters.python().total_acquired == 2);
    wait_for("an expired wait", Duration::from_secs(5), || counters.rust().grab_timeouts >= 2);
    assert!(!handle.is_finished(), "a silent camera does not end the loop (DV3)");

    let aborted_at = Instant::now();
    harness.aborts[0].set(epoch);
    let report = join_within(handle, GRAB_WAIT + SLACK);
    assert!(aborted_at.elapsed() < GRAB_WAIT + SLACK);
    assert_eq!(report.exit, GrabExit::Aborted);
    assert!(!report.exit.sends_end());

    let (ids, end) = meta_ids(&harness.drain_meta(0));
    assert_eq!((ids, end), (vec![1, 2], None));
    assert_eq!(drain_lane(&lane_rx), (vec![1, 2], true));
    assert_eq!(pool.current().in_use(), 0);
    // An expired wait is neither an exception nor a diagnostic.
    assert_eq!(counters.python().exceptions, 0);
    assert!(harness.diagnostics_fired().is_empty());
    assert!(harness.console.lines().is_empty(), "{:?}", harness.console.lines());
    assert!(stats.timeouts.load(std::sync::atomic::Ordering::Relaxed) >= 2);
}

#[test]
fn camera_abort_ends_a_blocked_metadata_send() {
    let (harness, _pool) = harness();
    let epoch = harness.begin_trial(&Trial { meta_capacity: 1, ..Trial::default() });
    let (stream, _stats) = FakeStream::scripted(FRAME_LEN, frames(1..=5));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let handle = harness.spawn(config(100), stream, NoChunkNodes, lane_tx, NoFaults);
    // Frame 1 fills the channel; frame 2 is in the lane and its metadata
    // send waits for the aligner, which never comes.
    wait_for("the second lane push", Duration::from_secs(5), || lane_rx.len() == 2);
    wait_for("a send that waits", Duration::from_secs(5), || {
        harness.shared.cam(CamIdx(0)).counters.rust().send_waits >= 1
    });
    assert!(!handle.is_finished());

    let aborted_at = Instant::now();
    harness.aborts[0].set(epoch);
    let report = join_within(handle, SEND_POLL + SLACK);
    assert!(aborted_at.elapsed() < SEND_POLL + SLACK, "the send loop checks the abort every {SEND_POLL:?}");
    assert_eq!(report.exit, GrabExit::Aborted);
    let (ids, end) = meta_ids(&harness.drain_meta(0));
    assert_eq!((ids, end), (vec![1], None));
    assert_eq!(drain_lane(&lane_rx), (vec![1, 2], true));
}

/// K46 and T4c: the aligner exits while the grab thread is blocked in a send
/// on a full channel. The thread leaves the send at once, stops publishing
/// and records to its own exit condition.
#[test]
fn a_dropped_receiver_stops_publishing_but_not_grabbing() {
    let (harness, pool) = harness();
    harness.begin_trial(&Trial { meta_capacity: 2, ..Trial::default() });
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, frames(1..=30));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(64);
    let handle = harness.spawn(config(20), stream, NoChunkNodes, lane_tx, NoFaults);
    wait_for("the third lane push", Duration::from_secs(5), || lane_rx.len() == 3);
    wait_for("a send that waits", Duration::from_secs(5), || {
        harness.shared.cam(CamIdx(0)).counters.rust().send_waits >= 1
    });

    let exited_at = Instant::now();
    harness.aligner_exit();
    let report = join_within(handle, Duration::from_millis(100) + SLACK);
    assert!(exited_at.elapsed() < Duration::from_millis(100) + SLACK);
    assert_eq!(report.exit, GrabExit::MaxFrames, "the thread runs to max_frames, as Python's does");
    assert!(report.meta_closed);
    assert_eq!(report.frame_idx, 20);
    assert_eq!(drain_lane(&lane_rx), ((1..=20).collect::<Vec<i64>>(), true), "every frame reached the lane");
    assert_eq!(harness.shared.cam(CamIdx(0)).counters.python().total_acquired, 20);
    assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), 20);
    assert_eq!(pool.current().in_use(), 0);
}

/// K46 in continuous mode, then DV2's stop: with the channel closed the stop
/// exit sends nothing and does not hang.
#[test]
fn a_stop_after_the_receiver_dropped_ends_without_end() {
    let (harness, _pool) = harness();
    harness.begin_trial(&Trial { meta_capacity: 4, ..Trial::default() });
    let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, Duration::from_millis(1));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(1024);
    let mut cfg = config(1000);
    cfg.continuous = true;
    let handle = harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults);
    wait_for("a full channel", Duration::from_secs(5), || lane_rx.len() >= 5);
    harness.aligner_exit();
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    let seen = counters.python().total_acquired;
    wait_for("frames after the aligner exited", Duration::from_secs(5), || {
        counters.python().total_acquired >= seen + 10
    });
    assert!(!handle.is_finished(), "a healthy camera keeps recording after the aligner died");
    let stop_frame = counters.python().total_acquired + 10;
    harness.sched.set_stop_frame(0, stop_frame);
    let report = join_within(handle, Duration::from_secs(5));
    assert_eq!(report.exit, GrabExit::Stop);
    assert!(report.meta_closed);
    assert_eq!(u64::try_from(report.frame_idx).unwrap(), stop_frame);
    let (lane, eos) = drain_lane(&lane_rx);
    assert_eq!(lane.len() as u64, stop_frame);
    assert!(eos);
}

#[test]
fn a_panic_in_the_loop_is_caught_and_closes_the_lane() {
    let (harness, pool) = harness();
    harness.begin_trial(&Trial::default());
    let mut steps = frames(1..=2);
    steps.push(Step::Panic);
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, steps);
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let report = join_within(
        harness.spawn(config(100), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    match &report.exit {
        GrabExit::Panicked(message) => assert!(message.contains("injected"), "{message}"),
        other => panic!("expected a caught panic, got {other:?}"),
    }
    assert_eq!(report.frame_idx, 2);
    let (ids, end) = meta_ids(&harness.drain_meta(0));
    assert_eq!((ids, end), (vec![1, 2], None), "a panicked camera looks silent: no End");
    assert_eq!(drain_lane(&lane_rx), (vec![1, 2], true), "the lane gets its end of stream during the unwind");
    assert_eq!(pool.current().in_use(), 0);
    assert_eq!(stats.outstanding.load(std::sync::atomic::Ordering::Relaxed), 0);
}

/// DV3: expired waits are not errors; frames that come later are recorded.
#[test]
fn expired_waits_are_not_errors() {
    let (harness, _pool) = harness();
    harness.begin_trial(&Trial::default());
    let (stream, feed, stats) = FakeStream::fed(FRAME_LEN);
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let handle = harness.spawn(config(3), stream, NoChunkNodes, lane_tx, NoFaults);
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    wait_for("three expired waits", Duration::from_secs(5), || counters.rust().grab_timeouts >= 3);
    assert_eq!(counters.rust().last_grab_ns, 0, "an expired wait is not a completed grab");
    for id in 1..=3 {
        feed.send(Step::frame(id)).unwrap();
    }
    let report = join_within(handle, Duration::from_secs(5));
    assert_eq!(report.exit, GrabExit::MaxFrames);
    assert_eq!(meta_ids(&harness.drain_meta(0)), (vec![1, 2, 3], None));
    assert_eq!(drain_lane(&lane_rx), (vec![1, 2, 3], true));
    let python = counters.python();
    assert_eq!((python.exceptions, python.total_acquired, python.frame_id_gaps), (0, 3, 0));
    assert!(counters.rust().last_grab_ns > 0 && counters.rust().last_admit_ns > 0);
    assert!(stats.timeouts.load(std::sync::atomic::Ordering::Relaxed) >= 3);
    assert!(harness.console.lines().is_empty(), "{:?}", harness.console.lines());
    assert!(harness.shared.skip_events().is_empty());
}

/// T16 (grab part): a camera abort belongs to the trial in which it was set.
#[test]
fn a_camera_abort_never_leaks_into_the_next_trial() {
    let (harness, _pool) = harness();

    // Trial N: a silent camera, ended by its abort (DV25).
    let first = harness.begin_trial(&Trial::default());
    let (stream, _feed, _stats) = FakeStream::fed(FRAME_LEN);
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let handle = harness.spawn(config(100), stream, NoChunkNodes, lane_tx, NoFaults);
    wait_for("an expired wait", Duration::from_secs(5), || {
        harness.shared.cam(CamIdx(0)).counters.rust().grab_timeouts >= 1
    });
    harness.aborts[0].set(first);
    assert_eq!(join_within(handle, GRAB_WAIT + SLACK).exit, GrabExit::Aborted);
    assert_eq!(drain_lane(&lane_rx), (vec![], true));
    harness.end_trial();

    // Trial N + 1 on the same engine state: nothing was cleared by hand, yet
    // the abort is not active, because the epoch moved on.
    let second = harness.begin_trial(&Trial::default());
    assert_eq!(second, first + 1);
    assert!(!harness.aborts[0].is_active(&harness.epoch));
    let (stream, feed, _stats) = FakeStream::fed(FRAME_LEN);
    for id in 1..=3 {
        feed.send(Step::frame(id)).unwrap();
    }
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let handle = harness.spawn(config(6), stream, NoChunkNodes, lane_tx, NoFaults);
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    wait_for("three frames", Duration::from_secs(5), || counters.python().total_acquired == 3);
    // A late abort of trial N (its watchdog firing after the fact) arrives
    // now: it carries the old epoch and changes nothing.
    harness.aborts[0].set(first);
    wait_for("a wait after the stale abort", Duration::from_secs(5), {
        let before = counters.rust().grab_timeouts;
        move || counters.rust().grab_timeouts >= before + 2
    });
    assert!(!handle.is_finished(), "a stale abort must not end the new trial");
    for id in 4..=6 {
        feed.send(Step::frame(id)).unwrap();
    }
    let report = join_within(handle, Duration::from_secs(5));
    assert_eq!(report.exit, GrabExit::MaxFrames);
    assert_eq!(meta_ids(&harness.drain_meta(0)), ((1..=6).collect::<Vec<i64>>(), None));
    assert_eq!(drain_lane(&lane_rx), ((1..=6).collect::<Vec<i64>>(), true));
    harness.end_trial();

    // An abort set for a trial before its grab thread runs (shutdown racing
    // a start) ends the thread before it takes a frame.
    let third = harness.begin_trial(&Trial::default());
    harness.aborts[0].set(third);
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, frames(1..=3));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let report = join_within(
        harness.spawn(config(3), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    assert_eq!((report.exit, report.frame_idx), (GrabExit::Aborted, 0));
    assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert_eq!(drain_lane(&lane_rx), (vec![], true));
}

/// The stop latch persists across trials in the scheduler (as Python's
/// events do); a trial start clears it, so a stop of trial N cannot end
/// trial N + 1 (the D13 fix on the grab side).
#[test]
fn a_stop_of_the_previous_trial_does_not_end_the_next() {
    let (harness, _pool) = harness();
    harness.begin_trial(&Trial::default());
    harness.sched.set_stop_frame(0, 0);
    let (stream, stats) = FakeStream::scripted(FRAME_LEN, frames(1..=3));
    let (lane_tx, _lane_rx) = crossbeam_channel::bounded(16);
    let report = join_within(
        harness.spawn(config(3), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    assert_eq!((report.exit, report.frame_idx), (GrabExit::Stop, 0));
    assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), 0);
    harness.end_trial();

    harness.begin_trial(&Trial::default());
    let (stream, _stats) = FakeStream::scripted(FRAME_LEN, frames(1..=3));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded(16);
    let report = join_within(
        harness.spawn(config(3), stream, NoChunkNodes, lane_tx, NoFaults),
        Duration::from_secs(5),
    );
    assert_eq!(report.exit, GrabExit::MaxFrames);
    assert_eq!(drain_lane(&lane_rx), (vec![1, 2, 3], true));
}
