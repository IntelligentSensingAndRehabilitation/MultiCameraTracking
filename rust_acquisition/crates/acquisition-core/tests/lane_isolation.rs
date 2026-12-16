//! Lane isolation on real threads (WP26; queue architecture §6.2 as scoped
//! for the first pass by §0.5): the real grab loop of every camera feeds its
//! real lane, the real segment sink and mux thread, with `MockEncoder`
//! charging placeholders.
//!
//! * **T8** isolation: 12 lanes, one encoder at r ∈ {0.9, 0.5, 0.1} of the
//!   camera rate, and one that never returns (r = 0).
//! * **T10** disk stall on the mux writes of one lane, short and long.
//! * **T12b** (Rust side): continuous mode with one slow camera.
//! * **T17**: continuous mode with segment lengths 2, 3 and 150 and a preview
//!   client.
//!
//! First-pass scoping of the clauses (plan §14.5 M2): the ladder is L0/L3
//! only, so the r = 0.1 lane is expected to stay in bounded refusal runs
//! (never shed, never declared wedged), and the r = 0 lane is expected to end
//! as a stuck lane that asks for a restart (the v1 rule of X4) instead of the
//! DV27 bypass with GPU quarantine. Time is scaled: cameras run at 200 to
//! 500 fps with `hysteresis_s` of 0.1 to 0.2 s, so a trial lasts about a
//! second.

#[path = "lane_common.rs"]
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use acquisition_core::buffers::PreviewLease;
use acquisition_core::grab::{GrabExit, PreviewTap};
use acquisition_core::lane::{join_all, LaneOutcome, LaneReport};
use acquisition_core::overflow::{self, Params};
use acquisition_core::sched::CamIdx;
use acquisition_core::types::FrameMeta;
use encoder::mock::{
    FaultAction, FaultAt, FaultRule, MockBackend, MockCost, MockEncoderConfig, MockStore, ScriptedIoFaults,
};
use encoder::mux_stage::{RingBudget, TAG_RECORDER_DROPS};
use encoder::segment::SegmentOptions;

use common::grab::{wait_for, FakeStream};
use common::{Rig, RigSpec, Video, FRAME_LEN};

const LONG: Duration = Duration::from_secs(60);

fn slow_config(unit: Duration) -> MockEncoderConfig {
    MockEncoderConfig {
        // The fallback cost model of the T-tests: a placeholder is charged
        // c_ph = 0.87 of a frame (QA §6.2).
        cost: MockCost { unit, placeholder_units: 0.87 },
        ..MockEncoderConfig::default()
    }
}

fn params(hysteresis_s: f64) -> Params {
    Params { hysteresis_s, ..Params::default() }
}

/// Feed every lane's ladder once and join all lanes in parallel.
fn finish_lanes(rig: &mut Rig) -> Vec<LaneReport> {
    let now = rig.now_ns();
    for cam in 0..rig.lanes.len() {
        let drops = rig.rust_counters(cam).recorder_overflow_drops;
        rig.lanes[cam].observe(now, drops);
    }
    join_all(&mut rig.lanes)
}

/// A camera whose lane kept up: nothing refused, no gap, never blocked, and
/// a video with every frame `1..=frames` in order.
fn assert_untouched(rig: &Rig, video: &Video, cam: usize, lane: &LaneReport, frames: u64) {
    let serial = &rig.spec.serials[cam];
    let rust = rig.rust_counters(cam);
    let python = rig.python_counters(cam);
    assert_eq!(rust.recorder_overflow_drops, 0, "camera {cam}: refusals on a healthy lane");
    assert_eq!(python.frame_id_gaps, 0, "camera {cam}: gaps on a healthy lane");
    assert_eq!(rust.send_waits, 0, "camera {cam}: the grab thread waited");
    assert_eq!(rust.lane_bypassed, 0, "camera {cam}");
    assert_eq!(python.total_acquired, frames, "camera {cam}");
    assert_eq!(lane.outcome, LaneOutcome::Clean, "camera {cam}");
    assert!(lane.counters.pushed_equals_popped(), "camera {cam}: {:?}", lane.counters);
    assert_eq!(lane.counters.full_waits, 0, "camera {cam}");
    assert_eq!(lane.ladder.l3_entries, 0, "camera {cam}");
    let ids = video.frame_ids(serial);
    assert!(
        ids == (1..=frames).map(Some).collect::<Vec<_>>(),
        "camera {cam}: its video is not the complete frame sequence ({} frames)",
        ids.len()
    );
    assert!(video.files(serial).iter().all(|f| f.finalize_calls == 1 && f.tags.is_empty()), "camera {cam}");
}

// ---------------------------------------------------------------------------
// T8
// ---------------------------------------------------------------------------

const CAMERAS: usize = 12;
const SLOW: usize = 5;
/// The camera frame period (200 fps).
const PACE: Duration = Duration::from_millis(5);
const FPS: f64 = 200.0;
const HYSTERESIS_S: f64 = 0.2;
/// C: slabs per lane.
const SLABS: u32 = 48;

/// One slow encoder at `r` times the camera rate among twelve lanes, in
/// max-frame mode with `frames` frames per camera.
fn t8_isolation(r: f64, frames: i64) {
    let serials: Vec<String> = RigSpec::production(CAMERAS, frames, SLABS, FPS).serials;
    let unit = PACE.div_f64(r);
    let backend = MockBackend::new(MockEncoderConfig::default(), MockStore::in_memory())
        .with_lane_config(&serials[SLOW], slow_config(unit));
    let video = Video::new(backend, SegmentOptions::default());
    let mut spec = RigSpec::production(CAMERAS, frames, SLABS, FPS);
    spec.params = params(HYSTERESIS_S);
    let mut rig = Rig::new(&video, spec);

    let started = Instant::now();
    for cam in 0..CAMERAS {
        let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, PACE);
        rig.start(cam, stream);
    }
    let mut healthy_done = Duration::ZERO;
    for cam in (0..CAMERAS).filter(|&c| c != SLOW) {
        assert_eq!(rig.join_grab(cam, LONG).exit, GrabExit::MaxFrames, "camera {cam}");
        healthy_done = healthy_done.max(started.elapsed());
    }
    assert_eq!(rig.join_grab(SLOW, LONG).exit, GrabExit::MaxFrames);
    let slow_grab_done = started.elapsed();
    let reports = finish_lanes(&mut rig);
    assert_eq!(reports.len(), CAMERAS);

    // The other eleven: no refusal, no gap, no loss, never blocked.
    for cam in (0..CAMERAS).filter(|&c| c != SLOW) {
        assert_untouched(&rig, &video, cam, &reports[cam], frames as u64);
    }
    // They ran at the camera rate: nothing made them wait for the slow lane.
    let nominal = PACE * frames as u32;
    assert!(healthy_done < nominal * 2 + Duration::from_secs(1), "healthy cameras took {healthy_done:?}");

    // The slow lane: it loses frames only by refusal at admission, in bounded
    // runs; its grab thread never waits; it is neither failed nor stuck, and
    // its video has one frame per metadata item (I3).
    let lane = &reports[SLOW];
    let rust = rig.rust_counters(SLOW);
    let python = rig.python_counters(SLOW);
    assert_eq!(lane.outcome, LaneOutcome::Clean, "r = {r}: the slow lane is never failed, shed or wedged");
    assert_eq!((rust.send_waits, lane.counters.full_waits), (0, 0), "r = {r}: grab-thread blocked time is 0");
    assert_eq!(rust.lane_bypassed, 0);
    assert!(lane.counters.pushed_equals_popped(), "{:?}", lane.counters);
    // K3 (replicated): when recovery fills a gap up to `max_frames`, the
    // frame that revealed the gap is still recorded, so a trial with gaps can
    // end one frame over.
    assert!(
        python.total_acquired == frames as u64 || python.total_acquired == frames as u64 + 1,
        "r = {r}: total_acquired {}",
        python.total_acquired
    );
    let ids = video.frame_ids(&serials[SLOW]);
    assert_eq!(ids.len() as u64, python.total_acquired, "r = {r}: decoded frames = total_acquired");
    let real: Vec<u64> = ids.iter().flatten().copied().collect();
    assert!(real.windows(2).all(|w| w[0] < w[1]), "r = {r}: real frames are in order");
    let placeholders = ids.iter().filter(|id| id.is_none()).count() as u64;
    assert_eq!(placeholders, lane.counters.pushed_placeholders);
    assert!(placeholders <= python.frame_id_gaps, "placeholders stand for missing ids");
    assert_eq!(lane.ladder.recorder_overflow_drops, rust.recorder_overflow_drops);
    let runs = rig.drop_runs(SLOW);
    // Row stalls are bounded: a run lasts at most hysteresis_s, plus one
    // frame period, plus scheduling slack (QA §6.2 T8, Q28).
    let limit = Duration::from_secs_f64(HYSTERESIS_S) + PACE + Duration::from_millis(100);
    for run in &runs {
        let lasted = Duration::from_nanos(run.until_ns - run.since_ns);
        assert!(lasted <= limit, "r = {r}: a refusal run lasted {lasted:?} (limit {limit:?}): {run:?}");
    }
    assert_eq!(runs.iter().map(|run| run.count).sum::<u64>(), rust.recorder_overflow_drops);
    if r <= 0.5 {
        // Structurally slow: the arena must have overflowed.
        assert!(rust.recorder_overflow_drops > 0 && !runs.is_empty(), "r = {r}: {rust:?}");
        assert!(lane.ladder.l3_entries >= 1);
        assert!(python.frame_id_gaps >= rust.recorder_overflow_drops, "every refusal shows as a gap");
        let file = video.files(&serials[SLOW]).pop().unwrap();
        assert_eq!(file.tag(TAG_RECORDER_DROPS), Some(rust.recorder_overflow_drops.to_string().as_str()));
    }
    eprintln!(
        "T8 r = {r}: healthy cameras done in {healthy_done:?} (nominal {nominal:?}), slow grab in {slow_grab_done:?}; \
         slow lane: {} refused in {} runs, {} placeholders, {} real frames; {}",
        rust.recorder_overflow_drops,
        runs.len(),
        placeholders,
        real.len(),
        lane.run_log_line(),
    );
}

#[test]
fn t8_isolation_r_0_9() {
    t8_isolation(0.9, 300);
}

#[test]
fn t8_isolation_r_0_5() {
    t8_isolation(0.5, 300);
}

#[test]
fn t8_isolation_r_0_1() {
    // Fewer frames: the slow lane needs 50 ms per frame to drain.
    t8_isolation(0.1, 120);
}

/// r = 0: one encoder never returns from its encode call. First-pass
/// expectation (X4): the other lanes are untouched, the grab thread of the
/// stalled lane never blocks (it refuses at admission), and the lane ends as
/// stuck, which asks for a process restart. Wedge detection, the DV27 bypass
/// and GPU quarantine are deferred.
#[test]
fn t8_isolation_r_0_stalled_encoder() {
    const FRAMES: i64 = 300;
    let serials: Vec<String> = RigSpec::production(CAMERAS, FRAMES, SLABS, FPS).serials;
    let video = Video::with_config(MockEncoderConfig::default());
    let control = video.factory.backend().control(&serials[SLOW]);
    control.stall();
    let mut spec = RigSpec::production(CAMERAS, FRAMES, SLABS, FPS);
    // A short shutdown bound: 0.3 s + 2 × backlog / max(fps, 1), capped at
    // 1 s (the production cap is 120 s).
    spec.params = Params { hysteresis_s: HYSTERESIS_S, drain_base_s: 0.3, max_drain_s: 1.0, ..Params::default() };
    spec.abort_grace = Duration::from_millis(300);
    let mut rig = Rig::new(&video, spec);
    for cam in 0..CAMERAS {
        let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, PACE);
        rig.start(cam, stream);
    }
    for cam in (0..CAMERAS).filter(|&c| c != SLOW) {
        assert_eq!(rig.join_grab(cam, LONG).exit, GrabExit::MaxFrames, "camera {cam}");
    }
    // The stalled lane's camera keeps delivering and keeps being refused; it
    // is stopped like a camera whose stop never completes (camera abort).
    wait_for("refusals on the stalled lane", LONG, || rig.rust_counters(SLOW).recorder_overflow_drops > 0);
    assert!(!rig.lanes[SLOW].stats().failed());
    rig.abort(SLOW);
    assert_eq!(rig.join_grab(SLOW, LONG).exit, GrabExit::Aborted);
    let rust = rig.rust_counters(SLOW);
    assert_eq!(rust.send_waits, 0, "the grab thread of the stalled lane never waited");

    let started = Instant::now();
    let reports = finish_lanes(&mut rig);
    let joined = started.elapsed();
    for cam in (0..CAMERAS).filter(|&c| c != SLOW) {
        assert_untouched(&rig, &video, cam, &reports[cam], FRAMES as u64);
    }
    assert_eq!(reports[SLOW].outcome, LaneOutcome::Stuck);
    assert!(rig.lanes[SLOW].needs_restart());
    assert!(rig.lanes.iter().enumerate().all(|(cam, lane)| cam == SLOW || !lane.needs_restart()));
    assert_eq!(reports[SLOW].bound, Duration::from_secs(1), "backlog over a stalled encoder: the cap applies");
    // Bound (1 s) plus grace (0.3 s) for the one stuck lane; the join is
    // parallel, so the healthy lanes add nothing.
    assert!(joined < Duration::from_secs(5), "{joined:?}");
    eprintln!("T8 r = 0: stalled lane refused {} frames, join took {joined:?}", rust.recorder_overflow_drops);
    control.resume();
}

// ---------------------------------------------------------------------------
// T10
// ---------------------------------------------------------------------------

/// Two cameras; the mux writes of camera 0 are faulted.
fn t10_rig(video: &Video, frames: i64, pace: Duration) -> Rig {
    let mut spec = RigSpec::production(2, frames, 32, 500.0);
    spec.params = params(0.1);
    let mut rig = Rig::new(video, spec);
    for cam in 0..2 {
        let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, pace);
        rig.start(cam, stream);
    }
    rig
}

#[test]
fn t10_short_disk_stall_is_absorbed_by_the_packet_ring() {
    const FRAMES: i64 = 400;
    let serials = RigSpec::production(2, FRAMES, 32, 500.0).serials;
    // One write of camera 0 takes 300 ms: 150 frame periods, far more than
    // the 32 slabs of the arena could hold as raw frames.
    let faults = ScriptedIoFaults::new([FaultRule {
        path_contains: Some(format!(".{}.", serials[0])),
        at: FaultAt::Write(20),
        action: FaultAction::Delay(Duration::from_millis(300)),
        times: Some(1),
    }]);
    let options = SegmentOptions { io_faults: Some(faults.clone()), ..SegmentOptions::default() };
    let video = Video::new(MockBackend::new(MockEncoderConfig::default(), MockStore::in_memory()), options);
    let mut rig = t10_rig(&video, FRAMES, Duration::from_millis(2));
    for cam in 0..2 {
        assert_eq!(rig.join_grab(cam, LONG).exit, GrabExit::MaxFrames);
    }
    let reports = finish_lanes(&mut rig);
    assert_eq!(faults.hits(), vec![1], "the stall happened");
    // Compressed backlog, never raw backlog: no refusal on either lane.
    for (cam, report) in reports.iter().enumerate() {
        assert_untouched(&rig, &video, cam, report, FRAMES as u64);
    }
}

#[test]
fn t10_long_disk_stall_refuses_only_after_ring_and_arena_are_full_and_recovers() {
    const FRAMES: i64 = 600;
    let serials = RigSpec::production(2, FRAMES, 32, 500.0).serials;
    let faults = ScriptedIoFaults::new([FaultRule {
        path_contains: Some(format!(".{}.", serials[0])),
        at: FaultAt::Write(20),
        action: FaultAction::Block,
        times: Some(1),
    }]);
    // A small packet ring, so that the stall outlasts it quickly.
    let options = SegmentOptions {
        io_faults: Some(faults.clone()),
        ring: RingBudget { bytes: 16 * 1024, items: 16 },
        ..SegmentOptions::default()
    };
    let video = Video::new(MockBackend::new(MockEncoderConfig::default(), MockStore::in_memory()), options);
    let mut rig = t10_rig(&video, FRAMES, Duration::from_millis(2));

    wait_for("the mux of camera 0 to block", LONG, || faults.blocked() == 1);
    // Refusals start only once the ring and then the arena are full.
    wait_for("the first refusal on camera 0", LONG, || rig.rust_counters(0).recorder_overflow_drops > 0);
    let at_first_refusal = rig.lanes[0].stats().counters();
    assert_eq!(rig.pools[0].current().lane_in_use(), 32, "the arena was full when the lane refused");
    assert!(at_first_refusal.encoded_frames >= 20 + 16, "the ring filled first: {at_first_refusal:?}");
    // Downstream back-pressure is not a lane failure, a wedge or a shed lane.
    std::thread::sleep(Duration::from_millis(300));
    assert!(!rig.lanes[0].stats().failed());
    assert_eq!(rig.rust_counters(0).send_waits, 0, "the grab thread never waits on the disk");
    assert_eq!(rig.rust_counters(1).recorder_overflow_drops, 0);
    let refused_during_stall = rig.rust_counters(0).recorder_overflow_drops;

    // The disk comes back: full recovery.
    faults.release();
    for cam in 0..2 {
        assert_eq!(rig.join_grab(cam, LONG).exit, GrabExit::MaxFrames);
    }
    let reports = finish_lanes(&mut rig);
    assert_untouched(&rig, &video, 1, &reports[1], FRAMES as u64);
    let lane = &reports[0];
    assert_eq!(lane.outcome, LaneOutcome::Clean, "no wedge, no shed, no truncation");
    assert!(!rig.lanes[0].needs_restart());
    let python = rig.python_counters(0);
    let rust = rig.rust_counters(0);
    assert_eq!(python.total_acquired, FRAMES as u64);
    let ids = video.frame_ids(&serials[0]);
    assert_eq!(ids.len(), FRAMES as usize, "decoded frames = total_acquired");
    assert!(rust.recorder_overflow_drops >= refused_during_stall);
    // Real frames were recorded again after the stall.
    let last_gap = ids.iter().rposition(Option::is_none).expect("the stall left placeholders");
    assert!(ids[last_gap + 1..].iter().all(Option::is_some));
    assert!(ids.len() - last_gap > 1, "frames after the stall are in the video");
    assert!(video.files(&serials[0]).iter().all(|f| f.finalize_calls == 1));
    eprintln!(
        "T10 long stall: {} refused during the stall, {} in total in {} runs; {}",
        refused_during_stall,
        rust.recorder_overflow_drops,
        rig.drop_runs(0).len(),
        lane.run_log_line()
    );
}

// ---------------------------------------------------------------------------
// T12b (Rust side)
// ---------------------------------------------------------------------------

/// Continuous mode with one slow camera for the whole trial. In Python the
/// slow writer blocks its camera and, once the queues fill, every camera; here
/// no grab thread waits, the healthy cameras lose nothing and their videos
/// are complete.
#[test]
fn t12b_continuous_with_a_slow_camera_does_not_couple_the_lanes() {
    const SEGMENT: i64 = 100;
    // The configured rate is 50 fps, so a segment advances the file name by
    // 2 s and every segment gets its own file; the fake cameras deliver five
    // times faster to keep the test short.
    const FPS: f64 = 50.0;
    let pace = Duration::from_millis(4);
    let serials = RigSpec::production(4, SEGMENT, 32, FPS).serials;
    let backend = MockBackend::new(MockEncoderConfig::default(), MockStore::in_memory())
        .with_lane_config(&serials[2], slow_config(pace.div_f64(0.3)));
    let video = Video::new(backend, SegmentOptions::default());
    let mut spec = RigSpec::production(4, SEGMENT, 32, FPS);
    spec.continuous = true;
    spec.params = params(0.2);
    let mut rig = Rig::new(&video, spec);
    for cam in 0..4 {
        let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, pace);
        rig.start(cam, stream);
    }
    // 2 s: several segments and several refusal runs on the slow lane.
    std::thread::sleep(Duration::from_secs(2));
    for cam in 0..4 {
        rig.abort(cam);
    }
    for cam in 0..4 {
        assert_eq!(rig.join_grab(cam, LONG).exit, GrabExit::Aborted);
    }
    let reports = finish_lanes(&mut rig);
    for cam in [0, 1, 3] {
        let frames = rig.python_counters(cam).total_acquired;
        assert!(frames > 2 * SEGMENT as u64, "camera {cam} recorded {frames} frames");
        assert_untouched(&rig, &video, cam, &reports[cam], frames);
        assert!(video.files(&serials[cam]).len() >= 2, "camera {cam} rolled over");
    }
    let rust = rig.rust_counters(2);
    let python = rig.python_counters(2);
    assert_eq!(reports[2].outcome, LaneOutcome::Clean);
    assert_eq!(rust.send_waits, 0, "grab-thread blocked time = 0");
    assert!(rust.recorder_overflow_drops > 0);
    assert_eq!(video.frame_ids(&serials[2]).len() as u64, python.total_acquired);
    assert!(video.files(&serials[2]).iter().all(|f| f.finalize_calls == 1));
    eprintln!("T12b: slow camera refused {} frames; {}", rust.recorder_overflow_drops, reports[2].run_log_line());
}

// ---------------------------------------------------------------------------
// T17
// ---------------------------------------------------------------------------

/// A preview client that always holds the latest frame of every camera.
#[derive(Default)]
struct HoldingPreview {
    slot: Mutex<Option<PreviewLease>>,
}

impl PreviewTap for HoldingPreview {
    fn active(&self) -> bool {
        true
    }

    fn store(&self, _cam: CamIdx, frame: PreviewLease, _meta: &FrameMeta) {
        *self.slot.lock() = Some(frame);
    }
}

/// Continuous mode with tiny and ordinary segments and a connected preview
/// client, under an encoder at a third of the camera rate: the lane keeps
/// leaving its refusal runs (no livelock in Dropping), the exit threshold is
/// at least ⌈C / 2⌉, and the preview's lease is not counted as lane-owned.
///
/// The arena is smaller than H = ⌈hysteresis_s × fps⌉ (the situation of
/// Q32), so `C − H` is negative and the ⌈C / 2⌉ floor is the exit rule; the
/// wall-time exit is far away, so a run can only end through the occupancy
/// rule. The configured rate is 1 fps, which makes every segment a new file
/// name (a rollover every 2 or 3 frames).
#[test]
fn t17_continuous_segment_lengths_with_a_preview_client() {
    const C: u32 = 16;
    let pace = Duration::from_millis(2);
    for segment in [2i64, 3, 150] {
        let serials = RigSpec::production(1, segment, C, 1.0).serials;
        let backend = MockBackend::new(MockEncoderConfig::default(), MockStore::in_memory())
            .with_lane_config(&serials[0], slow_config(pace.div_f64(0.33)));
        let video = Video::new(backend, SegmentOptions::default());
        let preview = Arc::new(HoldingPreview::default());
        let mut spec = RigSpec::production(1, segment, C, 1.0);
        spec.continuous = true;
        spec.params = params(100.0);
        spec.preview = Some(preview.clone());
        let policy = overflow::refusal_policy(C, 1.0, &spec.params);
        assert_eq!(policy.exit_lane_in_use, C.div_ceil(2), "the exit threshold is the ⌈C / 2⌉ floor");
        let mut rig = Rig::new(&video, spec);
        let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, pace);
        rig.start(0, stream);
        std::thread::sleep(Duration::from_millis(1500));
        rig.abort(0);
        assert_eq!(rig.join_grab(0, LONG).exit, GrabExit::Aborted, "segment {segment}");
        let reports = finish_lanes(&mut rig);
        let lane = &reports[0];
        let rust = rig.rust_counters(0);
        let python = rig.python_counters(0);
        let runs = rig.drop_runs(0);
        assert_eq!(lane.outcome, LaneOutcome::Clean, "segment {segment}");
        // No livelock: the lane overflowed, left Dropping and admitted again,
        // several times.
        assert!(runs.len() >= 3, "segment {segment}: only {} refusal runs", runs.len());
        assert!(lane.counters.pushed_frames > u64::from(C) * 3, "segment {segment}: {:?}", lane.counters);
        // Every run ended through the occupancy rule, long before the 100 s
        // wall-time exit.
        for run in &runs {
            let lasted = Duration::from_nanos(run.until_ns - run.since_ns);
            assert!(lasted < Duration::from_secs(5), "segment {segment}: a refusal run lasted {lasted:?}");
        }
        if segment < 150 {
            assert!(video.files(&serials[0]).len() > 10, "segment {segment}: a file per segment");
        }
        assert_eq!(rust.send_waits, 0, "segment {segment}");
        assert_eq!(video.frame_ids(&serials[0]).len() as u64, python.total_acquired, "segment {segment}");
        assert!(video.files(&serials[0]).iter().all(|f| f.finalize_calls == 1), "segment {segment}");
        // The preview still shows a frame; that slab is not lane-owned.
        let arena = rig.pools[0].current();
        assert!(preview.slot.lock().is_some(), "segment {segment}");
        assert_eq!((arena.lane_in_use(), arena.in_use()), (0, 1), "segment {segment}");
        eprintln!(
            "T17 segment {segment}: {} refused in {} runs, {} frames admitted, {} files",
            rust.recorder_overflow_drops,
            runs.len(),
            lane.counters.pushed_frames,
            video.files(&serials[0]).len()
        );
    }
}
