//! Admission in production mode on real threads (WP22; queue architecture
//! §4.4 step B-33a, §4.7 level L3, DV22): the fixed arena as the only bound,
//! refusal runs with their two exits, the first-admitted rule, the suspension
//! once the stop frame is set, and the gap accounting of what was refused.
//!
//! The test plays the encoder: it holds the lane's receiver and frees slabs
//! by taking items. Refusal-run timing uses a manual clock, so the wall-time
//! exit is exact; the tests that need a real wait use the system clock.

#[path = "grab_common.rs"]
mod common;

use std::sync::Arc;
use std::time::Duration;

use chrono::NaiveDate;
use crossbeam_channel::Receiver;
use parking_lot::Mutex;

use acquisition_core::buffers::PreviewLease;
use acquisition_core::clock::{Clock, ManualClock, SystemClock};
use acquisition_core::grab::{
    GrabConfig, GrabExit, GrabRecording, NoChunkNodes, NoFaults, PreviewTap, ARENA_WAIT_STEP,
};
use acquisition_core::sched::{CamIdx, Sched};
use acquisition_core::skip::{DropRun, OverflowPolicy};
use acquisition_core::types::{Arena, BufferMode, FrameMeta, LaneItem, LanePool, MetaItem};
use spin_api::GrabTimeout;

use common::{is_stamped, join_within, wait_for, FakeStream, Harness, Step, StreamStats, Trial};

const SERIAL: &str = "24000001";
const FRAME_LEN: usize = 512;
/// C: slabs of the lane's arena.
const SLABS: u32 = 16;
/// The run exit `max(C - H, ceil(C / 2))` with H = ceil(0.2 s * 30 fps) = 6.
const EXIT_IN_USE: u32 = 10;
const HYSTERESIS: Duration = Duration::from_millis(200);
const GRAB_WAIT: Duration = Duration::from_millis(20);
const SOON: Duration = Duration::from_secs(5);

fn manual_clock() -> Arc<ManualClock> {
    let wall = NaiveDate::from_ymd_opt(2026, 1, 1).unwrap().and_hms_opt(12, 0, 0).unwrap();
    Arc::new(ManualClock::new(Duration::from_secs(1000), wall, wall))
}

fn config(max_frames: i64) -> GrabConfig {
    let mut cfg = GrabConfig::new(CamIdx(0), SERIAL, max_frames);
    cfg.mode = BufferMode::Production;
    cfg.continuous = true;
    cfg.recording = Some(GrabRecording::from_recording_path("/data/rust-acq-test/rec/trial_20260101_120000"));
    cfg.acquisition_frame_rate = 30.0;
    cfg.overflow = OverflowPolicy::new(SLABS, 30.0, HYSTERESIS.as_secs_f64());
    cfg.grab_timeout = GrabTimeout::After(GRAB_WAIT);
    cfg
}

/// One production lane with its grab thread running.
struct Rig {
    harness: Arc<Harness>,
    pool: Arc<LanePool>,
    feed: crossbeam_channel::Sender<Step>,
    stats: Arc<StreamStats>,
    lane: Receiver<LaneItem>,
    handle: Option<std::thread::JoinHandle<acquisition_core::grab::GrabReport>>,
}

impl Rig {
    fn start(clock: Arc<dyn Clock>, preview: Option<Arc<dyn PreviewTap>>, cfg: GrabConfig) -> Self {
        Self::start_with(clock, preview, cfg, |_| {})
    }

    /// `before` runs after the trial began and before the grab thread starts.
    fn start_with(
        clock: Arc<dyn Clock>,
        preview: Option<Arc<dyn PreviewTap>>,
        cfg: GrabConfig,
        before: impl FnOnce(&Harness),
    ) -> Self {
        assert_eq!(cfg.overflow.exit_lane_in_use, EXIT_IN_USE);
        let pool = Arc::new(LanePool::new(Arena::new(FRAME_LEN, SLABS).expect("arena")));
        let harness = Harness::new(&[SERIAL], vec![Some(Arc::clone(&pool))], clock, preview);
        harness.begin_trial(&Trial { mode: cfg.mode, ..Trial::default() });
        before(&harness);
        let (stream, feed, stats) = FakeStream::fed(FRAME_LEN);
        let (lane_tx, lane) = crossbeam_channel::bounded(256);
        let handle = Some(harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults));
        Self { harness, pool, feed, stats, lane, handle }
    }

    fn feed(&self, ids: std::ops::RangeInclusive<u64>) {
        for id in ids {
            self.feed.send(Step::frame(id)).unwrap();
        }
    }

    /// Wait until the grab loop has taken `n` images from the camera and is
    /// done with each of them (it is back in `GetNextImage`).
    fn taken(&self, n: u64) {
        let stats = &self.stats;
        wait_for(&format!("{n} images taken"), SOON, || {
            stats.completed.load(std::sync::atomic::Ordering::Relaxed) == n
                && stats.released.load(std::sync::atomic::Ordering::Relaxed) == n
                && stats.timeouts.load(std::sync::atomic::Ordering::Relaxed) > 0
        });
        // A further expired wait: everything behind the release has run.
        let seen = stats.timeouts.load(std::sync::atomic::Ordering::Relaxed);
        wait_for("the next wait to expire", SOON, || {
            stats.timeouts.load(std::sync::atomic::Ordering::Relaxed) >= seen + 2
        });
        assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), n);
    }

    fn drops(&self) -> u64 {
        self.harness.shared.cam(CamIdx(0)).counters.rust().recorder_overflow_drops
    }

    fn acquired(&self) -> u64 {
        self.harness.shared.cam(CamIdx(0)).counters.python().total_acquired
    }

    fn lane_in_use(&self) -> u32 {
        self.pool.current().lane_in_use()
    }

    /// The encoder takes `n` items; what they were.
    fn encode(&self, n: usize) -> Vec<Lane> {
        (0..n).map(|_| Lane::of(self.lane.try_recv().expect("an item in the lane"))).collect()
    }

    fn encode_all(&self) -> Vec<Lane> {
        self.lane.try_iter().map(Lane::of).collect()
    }

    fn abort(&mut self) -> acquisition_core::grab::GrabReport {
        self.harness.aborts[0].set(self.harness.epoch.current());
        self.join()
    }

    fn join(&mut self) -> acquisition_core::grab::GrabReport {
        join_within(self.handle.take().expect("joined once"), SOON)
    }

    fn drop_runs(&self) -> Vec<DropRun> {
        self.harness.shared.cam(CamIdx(0)).drops.runs()
    }
}

/// A lane item as the encoder sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lane {
    Frame(u64),
    Zero { count: u32, first_fid: i64 },
}

impl Lane {
    fn of(item: LaneItem) -> Self {
        match item {
            LaneItem::Frame { slab, ts, .. } => {
                let id = u64::try_from(ts / 1000).unwrap();
                assert!(is_stamped(slab.as_slice(), id), "frame {id} holds other pixels");
                Self::Frame(id)
            }
            LaneItem::Zero { count, first_fid, .. } => Self::Zero { count, first_fid },
        }
    }
}

fn frames(ids: std::ops::RangeInclusive<u64>) -> Vec<Lane> {
    ids.map(Lane::Frame).collect()
}

/// `(frame_id, skipped)` of every metadata item; no `End` expected.
fn metas(items: &[MetaItem]) -> Vec<(i64, bool)> {
    items
        .iter()
        .map(|item| match item {
            MetaItem::Frame(meta) => (meta.frame_id, meta.skipped),
            MetaItem::End => panic!("unexpected End"),
        })
        .collect()
}

/// The arena is the only bound; a full arena starts a refusal run; the run
/// ends when the lane's occupancy falls to the exit threshold, not before;
/// what was refused becomes one skip event and one run of placeholders.
#[test]
fn a_refusal_run_ends_at_the_occupancy_threshold() {
    let clock = manual_clock();
    let mut rig = Rig::start(clock, None, config(1000));

    rig.feed(1..=16);
    rig.taken(16);
    assert_eq!((rig.acquired(), rig.drops(), rig.lane_in_use()), (16, 0, SLABS));

    // The free list is empty: frames 17 and 18 are refused.
    rig.feed(17..=18);
    rig.taken(18);
    assert_eq!((rig.acquired(), rig.drops()), (16, 2));

    // The encoder catches up a little: 13 slabs in use is above the exit of
    // 10, so the run goes on although slabs are free.
    assert_eq!(rig.encode(3), frames(1..=3));
    assert_eq!(rig.lane_in_use(), 13);
    rig.feed(19..=20);
    rig.taken(20);
    assert_eq!((rig.acquired(), rig.drops()), (16, 4));
    assert_eq!(rig.pool.current().in_use(), 13, "a refusal does not touch the arena");

    // One above the exit: still refusing.
    assert_eq!(rig.encode(2), frames(4..=5));
    assert_eq!(rig.lane_in_use(), EXIT_IN_USE + 1);
    rig.feed(21..=21);
    rig.taken(21);
    assert_eq!((rig.acquired(), rig.drops()), (16, 5));

    // At the exit: the next frame is admitted.
    assert_eq!(rig.encode(1), frames(6..=6));
    assert_eq!(rig.lane_in_use(), EXIT_IN_USE);
    rig.feed(22..=23);
    rig.taken(23);
    assert_eq!(rig.drops(), 5);
    // 16 frames, 5 placeholders (17..=21), frames 22 and 23.
    assert_eq!(rig.acquired(), 23);

    let counters = rig.harness.shared.cam(CamIdx(0)).counters.python();
    assert_eq!((counters.frame_id_gaps, counters.exceptions, counters.incomplete_frames), (5, 0, 0));
    let events = rig.harness.shared.skip_events().snapshot();
    assert_eq!(events.len(), 1, "one skip event per refusal run: {events:?}");
    let event = events[0];
    assert_eq!(
        (event.frame_idx, event.expected_frame_id, event.actual_frame_id, event.gap_size, event.recovered),
        (16, 17, 22, 5, true)
    );

    let mut expected = frames(7..=16);
    expected.push(Lane::Zero { count: 5, first_fid: 17 });
    expected.extend(frames(22..=23));
    assert_eq!(rig.encode_all(), expected);

    let meta = metas(&rig.harness.drain_meta(0));
    let mut expected: Vec<(i64, bool)> = (1..=16).map(|id| (id, false)).collect();
    expected.extend((17..=21).map(|id| (id, true)));
    expected.extend([(22, false), (23, false)]);
    assert_eq!(meta, expected);

    let runs = rig.drop_runs();
    assert_eq!(runs.len(), 1);
    assert_eq!(
        (runs[0].frame_idx, runs[0].first_frame_id, runs[0].last_frame_id, runs[0].count),
        (16, Some(17), Some(21), 5)
    );
    assert_eq!(rig.harness.shared.recorder_overflow_drops(), 5);
    let report = rig.harness.shared.drop_report();
    assert_eq!(report.len(), 1);
    assert!(
        report[0].starts_with("24000001: recorder overflow dropped 5 frame(s) at frame_idx 16 (frame ids 17..21"),
        "{report:?}"
    );

    let report = rig.abort();
    assert_eq!(report.exit, GrabExit::Aborted);
    assert!(report.first_admitted);
    assert_eq!(rig.pool.current().in_use(), 0);
}

/// The other exit: after `hysteresis` of wall time the loop tries the arena
/// again whatever the occupancy, and a failed try keeps the run going.
#[test]
fn a_refusal_run_ends_after_the_hysteresis_time() {
    let clock = manual_clock();
    let mut rig = Rig::start(clock.clone(), None, config(1000));
    rig.feed(1..=16);
    rig.taken(16);
    rig.feed(17..=17);
    rig.taken(17);
    assert_eq!(rig.drops(), 1);

    // One slab free, occupancy far above the exit, 199 ms into the run.
    assert_eq!(rig.encode(1), frames(1..=1));
    clock.advance(HYSTERESIS - Duration::from_millis(1));
    rig.feed(18..=18);
    rig.taken(18);
    assert_eq!((rig.drops(), rig.acquired()), (2, 16));

    // 200 ms: the try succeeds and the run is over.
    clock.advance(Duration::from_millis(1));
    rig.feed(19..=19);
    rig.taken(19);
    assert_eq!(rig.drops(), 2);
    assert_eq!(rig.acquired(), 19, "placeholders 17 and 18, frame 19");
    assert_eq!(rig.lane_in_use(), SLABS);

    // Full again: a second run. After the hysteresis the try fails, which
    // refuses the frame and keeps the same run.
    rig.feed(20..=20);
    rig.taken(20);
    clock.advance(HYSTERESIS * 3);
    rig.feed(21..=21);
    rig.taken(21);
    assert_eq!((rig.drops(), rig.acquired()), (4, 19));
    assert_eq!(rig.encode(1), frames(2..=2));
    rig.feed(22..=22);
    rig.taken(22);
    assert_eq!((rig.drops(), rig.acquired()), (4, 22));

    let runs = rig.drop_runs();
    assert_eq!(
        runs.iter().map(|r| (r.first_frame_id, r.last_frame_id, r.count)).collect::<Vec<_>>(),
        [(Some(17), Some(18), 2), (Some(20), Some(21), 2)]
    );
    assert_eq!(runs[0].until_ns - runs[0].since_ns, 199_000_000);
    let events = rig.harness.shared.skip_events().snapshot();
    assert_eq!(
        events.iter().map(|e| (e.expected_frame_id, e.actual_frame_id, e.gap_size)).collect::<Vec<_>>(),
        [(17, 19, 2), (20, 22, 2)]
    );
    assert_eq!(rig.harness.shared.drop_report().len(), 2);
    rig.abort();
}

/// The overflow policy is not applied before the trial's first admitted
/// frame: with no free slab the loop waits, it does not refuse.
#[test]
fn nothing_is_refused_before_the_first_admitted_frame() {
    let mut rig = Rig::start(Arc::new(SystemClock), None, config(1000));
    // Every slab is held elsewhere (a previous trial's encoder, say).
    let mut held: Vec<_> = (0..SLABS).map(|_| rig.pool.try_acquire().expect("a free slab")).collect();
    rig.feed(1..=1);
    let stats = Arc::clone(&rig.stats);
    wait_for("the image to be taken", SOON, || stats.completed.load(std::sync::atomic::Ordering::Relaxed) == 1);
    std::thread::sleep(ARENA_WAIT_STEP * 8);
    assert_eq!((rig.drops(), rig.acquired()), (0, 0), "the loop waits for a slab");
    assert_eq!(stats.outstanding.load(std::sync::atomic::Ordering::Relaxed), 1, "it holds the image meanwhile");

    held.pop();
    rig.taken(1);
    assert_eq!((rig.drops(), rig.acquired()), (0, 1));
    assert_eq!(rig.encode_all(), frames(1..=1));

    // After the first admitted frame the policy applies: 15 slabs are still
    // held, the 16th is free again, so frame 2 is admitted and frame 3 is not.
    rig.feed(2..=3);
    rig.taken(3);
    assert_eq!((rig.drops(), rig.acquired()), (1, 2));
    let events = rig.harness.shared.skip_events().snapshot();
    assert!(events.is_empty(), "a refusal alone is not a gap; the next admitted frame reports it");
    drop(held);
    let report = rig.abort();
    assert!(report.first_admitted);
}

/// Waiting for the first slab ends on the camera abort and on the stop.
#[test]
fn the_wait_for_the_first_slab_can_be_ended() {
    // Abort.
    let mut rig = Rig::start(Arc::new(SystemClock), None, config(1000));
    let held: Vec<_> = (0..SLABS).map(|_| rig.pool.try_acquire().expect("a free slab")).collect();
    rig.feed(1..=1);
    let stats = Arc::clone(&rig.stats);
    wait_for("the image to be taken", SOON, || stats.completed.load(std::sync::atomic::Ordering::Relaxed) == 1);
    let report = rig.abort();
    assert_eq!((report.exit, report.first_admitted, report.frame_idx), (GrabExit::Aborted, false, 0));
    assert_eq!(stats.outstanding.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert!(rig.harness.drain_meta(0).is_empty());
    drop(held);

    // Stop: `End` is sent, as on every stop exit.
    let mut rig = Rig::start(Arc::new(SystemClock), None, config(1000));
    let held: Vec<_> = (0..SLABS).map(|_| rig.pool.try_acquire().expect("a free slab")).collect();
    rig.feed(1..=1);
    let stats = Arc::clone(&rig.stats);
    wait_for("the image to be taken", SOON, || stats.completed.load(std::sync::atomic::Ordering::Relaxed) == 1);
    rig.harness.sched.set_stop_frame(0, 0);
    let report = rig.join();
    assert_eq!((report.exit, report.first_admitted, report.frame_idx), (GrabExit::Stop, false, 0));
    assert_eq!(rig.harness.drain_meta(0), [MetaItem::End]);
    assert_eq!((rig.drops(), rig.acquired()), (0, 0));
    drop(held);
}

/// Once the stop frame is set every camera must reach it (Q28): a refusal
/// run ends at once, and from then on only an empty free list refuses.
#[test]
fn refusal_runs_are_suspended_once_the_stop_frame_is_set() {
    let clock = manual_clock();
    let mut rig = Rig::start(clock, None, config(1000));
    rig.feed(1..=16);
    rig.taken(16);
    rig.feed(17..=18);
    rig.taken(18);
    assert_eq!(rig.encode(1), frames(1..=1));
    rig.feed(19..=19);
    rig.taken(19);
    assert_eq!((rig.drops(), rig.acquired(), rig.lane_in_use()), (3, 16, 15), "a run is in progress");

    rig.harness.sched.set_stop_frame(16, 30);
    // The loop reads the latch once per iteration, before its image wait
    // (the observation the oracle's trace records): let a wait expire.
    rig.taken(19);
    rig.feed(20..=20);
    rig.taken(20);
    assert_eq!(rig.drops(), 3, "the run ended with the stop frame, far above the exit occupancy");
    assert_eq!(rig.acquired(), 20, "placeholders 17..=19 and frame 20");
    assert_eq!(rig.lane_in_use(), SLABS);

    // A completely empty free list still refuses (L3) ...
    rig.feed(21..=21);
    rig.taken(21);
    assert_eq!((rig.drops(), rig.acquired()), (4, 20));
    // ... but starts no run: one free slab is enough for the next frame.
    assert_eq!(rig.encode(1), frames(2..=2));
    assert_eq!(rig.lane_in_use(), 15);
    rig.feed(22..=22);
    rig.taken(22);
    assert_eq!((rig.drops(), rig.acquired()), (4, 22));

    // The encoder keeps up from here; the camera reaches its stop frame.
    let mut seen = rig.encode_all();
    rig.feed(23..=40);
    let report = rig.join();
    assert_eq!((report.exit, report.frame_idx), (GrabExit::Stop, 30));
    seen.extend(rig.encode_all());
    let mut expected = frames(3..=16);
    expected.push(Lane::Zero { count: 3, first_fid: 17 });
    expected.push(Lane::Frame(20));
    expected.push(Lane::Zero { count: 1, first_fid: 21 });
    expected.extend(frames(22..=30));
    assert_eq!(seen, expected);
    assert_eq!(rig.stats.completed.load(std::sync::atomic::Ordering::Relaxed), 30);

    let items = rig.harness.drain_meta(0);
    assert_eq!(items.last(), Some(&MetaItem::End));
    let meta = metas(&items[..items.len() - 1]);
    assert_eq!(meta.len(), 30);
    assert_eq!(meta.iter().map(|m| m.0).collect::<Vec<_>>(), (1..=30).collect::<Vec<i64>>());
    assert_eq!(
        meta.iter().filter(|m| m.1).map(|m| m.0).collect::<Vec<_>>(),
        [17, 18, 19, 21],
        "exactly the refused frames are placeholders"
    );
    let events = rig.harness.shared.skip_events().snapshot();
    assert_eq!(events.iter().map(|e| e.gap_size).collect::<Vec<_>>(), [3, 1]);
    assert_eq!(rig.drop_runs().iter().map(|r| r.count).collect::<Vec<_>>(), [3, 1]);
    assert_eq!(rig.pool.current().in_use(), 0);
}

/// A sustained overload: an encoder at a third of the camera's rate. The
/// arena bounds memory, frames are dropped in runs (not one by one), and
/// every frame id of the trial is either in the video or a placeholder.
#[test]
fn an_overloaded_lane_drops_in_runs_and_accounts_for_every_frame() {
    let mut cfg = config(1000);
    cfg.overflow = OverflowPolicy::new(SLABS, 30.0, HYSTERESIS.as_secs_f64());
    let pool = Arc::new(LanePool::new(Arena::new(FRAME_LEN, SLABS).expect("arena")));
    let harness = Harness::new(&[SERIAL], vec![Some(Arc::clone(&pool))], Arc::new(SystemClock), None);
    harness.begin_trial(&Trial::default());
    let (stream, _stats) = FakeStream::endless(FRAME_LEN, 1, Duration::from_micros(500));
    let (lane_tx, lane_rx) = crossbeam_channel::bounded::<LaneItem>(256);
    let handle = harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults);

    // The slow encoder: one item every 1.5 ms, until the lane ends.
    let encoder = std::thread::spawn({
        let pool = Arc::clone(&pool);
        move || {
            let (mut real, mut zero, mut max_in_use) = (Vec::new(), 0u64, 0);
            for item in lane_rx {
                max_in_use = max_in_use.max(pool.current().in_use());
                match Lane::of(item) {
                    Lane::Frame(id) => real.push(id),
                    Lane::Zero { count, .. } => zero += u64::from(count),
                }
                std::thread::sleep(Duration::from_micros(1500));
            }
            (real, zero, max_in_use)
        }
    });
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    wait_for("three refusal runs", Duration::from_secs(20), || harness.shared.cam(CamIdx(0)).drops.runs().len() >= 3);
    let stop_frame = counters.python().total_acquired + 20;
    harness.sched.set_stop_frame(0, stop_frame);
    let report = join_within(handle, Duration::from_secs(20));
    assert_eq!(report.exit, GrabExit::Stop);
    let (real, zero, max_in_use) = encoder.join().unwrap();

    let drops = counters.rust().recorder_overflow_drops;
    let runs = harness.shared.cam(CamIdx(0)).drops.runs();
    assert!(drops > 0 && max_in_use <= SLABS);
    assert_eq!(runs.iter().map(|r| r.count).sum::<u64>(), drops);
    // Hysteresis: a run drops until the lane has drained to the exit, so the
    // runs before the stop are several frames long, not single frames.
    let longest = runs.iter().map(|r| r.count).max().unwrap();
    assert!(longest >= u64::from(SLABS - EXIT_IN_USE), "runs: {runs:?}");

    // Every frame id up to the last admitted one is a frame or a placeholder.
    assert!(real.windows(2).all(|w| w[0] < w[1]), "frames reach the encoder in order");
    let last = *real.last().unwrap();
    assert_eq!(real.len() as u64 + zero, last, "frames + placeholders == ids 1..={last}");
    let python = counters.python();
    assert_eq!(python.total_acquired, last);
    assert_eq!(python.frame_id_gaps, zero);
    // Refused frames after the last admitted one are not gaps (yet).
    assert!(drops >= zero, "drops {drops}, placeholders {zero}");
    let events = harness.shared.skip_events().snapshot();
    assert_eq!(events.iter().map(|e| e.gap_size).sum::<i64>(), i64::try_from(zero).unwrap());
    assert!(events.iter().all(|e| e.recovered && e.gap_size > 0));
    let items = harness.drain_meta(0);
    assert_eq!(items.last(), Some(&MetaItem::End));
    assert_eq!(items.len() as u64, last + 1);
    assert_eq!(pool.current().in_use(), 0);
}

/// Parity never refuses: a bound arena makes the loop wait (it cannot bind
/// when sized by the rule; this is the backstop).
#[test]
fn parity_waits_and_never_refuses() {
    let mut cfg = config(1000);
    cfg.mode = BufferMode::Parity;
    let mut rig = Rig::start(Arc::new(SystemClock), None, cfg);
    rig.feed(1..=20);
    let stats = Arc::clone(&rig.stats);
    wait_for("17 images taken", SOON, || stats.completed.load(std::sync::atomic::Ordering::Relaxed) == 17);
    std::thread::sleep(ARENA_WAIT_STEP * 5);
    assert_eq!((rig.acquired(), rig.drops()), (16, 0));
    assert_eq!(stats.completed.load(std::sync::atomic::Ordering::Relaxed), 17, "the 17th waits for a slab");
    assert_eq!(rig.encode(4), frames(1..=4));
    rig.taken(20);
    assert_eq!((rig.acquired(), rig.drops()), (20, 0));
    assert_eq!(rig.encode_all(), frames(5..=20));
    assert!(rig.harness.shared.skip_events().is_empty());
    assert!(rig.drop_runs().is_empty());
    rig.abort();
}

/// The preview's two slots.
#[derive(Default)]
struct Slots {
    active: std::sync::atomic::AtomicBool,
    latest: Mutex<Option<(PreviewLease, FrameMeta)>>,
    stored: std::sync::atomic::AtomicU64,
}

impl PreviewTap for Slots {
    fn active(&self) -> bool {
        self.active.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn store(&self, _cam: CamIdx, frame: PreviewLease, meta: &FrameMeta) {
        self.stored.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        *self.latest.lock() = Some((frame, *meta));
    }
}

/// Q32: a slab that only the preview still holds is not lane occupancy, so a
/// frame held on screen cannot keep a lane in a refusal run; and the preview
/// reads the frame's own pixels without a second copy.
#[test]
fn a_preview_lease_is_not_lane_occupancy() {
    let slots = Arc::new(Slots::default());
    slots.active.store(true, std::sync::atomic::Ordering::Relaxed);
    let clock = manual_clock();
    let mut rig = Rig::start(clock, Some(slots.clone() as Arc<dyn PreviewTap>), config(1000));
    rig.feed(1..=16);
    rig.taken(16);
    assert_eq!(slots.stored.load(std::sync::atomic::Ordering::Relaxed), 16);
    rig.feed(17..=17);
    rig.taken(17);
    assert_eq!(rig.drops(), 1);
    {
        let latest = slots.latest.lock();
        let (lease, meta) = latest.as_ref().expect("a preview frame");
        assert_eq!(meta.frame_id, 16);
        assert!(is_stamped(lease.as_slice(), 16));
    }

    // The encoder takes everything. Frame 16's slab stays leased by the
    // preview, but the lane owns nothing.
    assert_eq!(rig.encode_all(), frames(1..=16));
    assert_eq!((rig.pool.current().in_use(), rig.lane_in_use()), (1, 0));
    rig.feed(18..=18);
    rig.taken(18);
    assert_eq!((rig.drops(), rig.acquired()), (1, 18));
    {
        let latest = slots.latest.lock();
        let (lease, meta) = latest.as_ref().expect("a preview frame");
        assert_eq!((meta.frame_id, meta.skipped), (18, false), "placeholders are not previewed (DV13)");
        assert!(is_stamped(lease.as_slice(), 18));
    }
    assert_eq!(slots.stored.load(std::sync::atomic::Ordering::Relaxed), 17);

    // With no preview consumer no lease is taken.
    slots.active.store(false, std::sync::atomic::Ordering::Relaxed);
    rig.feed(19..=19);
    rig.taken(19);
    assert_eq!(slots.stored.load(std::sync::atomic::Ordering::Relaxed), 17);
    rig.abort();
    *slots.latest.lock() = None;
    drop(rig.encode_all());
    assert_eq!(rig.pool.current().in_use(), 0);
}
