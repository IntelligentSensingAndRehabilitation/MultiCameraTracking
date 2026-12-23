//! The lane overflow policy as pure functions and a pure state machine (WP26;
//! queue architecture §4.7, §4.10, §4.14).
//!
//! Nothing here touches a thread, a clock or a channel: the lane runtime
//! ([`crate::lane`]) and the grab loop ([`crate::grab`], [`crate::skip`]) feed
//! observations in and act on what comes out. That keeps the rules testable
//! without a camera or an encoder.
//!
//! # First-pass scope (plan §14.2 X2, D21 provisional)
//!
//! The ladder has two levels:
//!
//! * **L0** normal: every frame is admitted.
//! * **L3** overflow: the lane's fixed arena is exhausted and the grab thread
//!   refuses frames at admission (`drop_as_gap`, DV22) in runs bounded by
//!   `hysteresis_s` of wall time or by the exit threshold
//!   `max(C − H, ⌈C / 2⌉)`. The run state itself lives in
//!   [`crate::skip::RefusalRun`], next to the gap rule it interacts with;
//!   [`refusal_policy`] derives its parameters.
//!
//! Not built: L1/L2 elastic growth, the L3+ alarm, L4s shedding and L4 (the
//! wedge watchdog). [`Level`] is `#[non_exhaustive]` and [`Policy::observe`]
//! receives the lane lag on every observation, so the later pass adds those
//! levels here without changing the callers.
//!
//! # Definitions (normative, QA §4.7)
//!
//! * `work_backlog` = frames in the lane + Σ `cost(Zero{k})` over the
//!   placeholder runs in the lane, with `cost = c_ph × k` (no skip-run
//!   injection in the first pass; [`Params::placeholder_cost`]).
//! * `lag_s = work_backlog / camera_fps`.
//! * Shutdown bound of one lane (QA §4.10 step 8, also the SIGTERM bound):
//!   `5 s + 2 × work_backlog / max(measured_encode_fps, 1)`, capped at
//!   `shutdown.max_drain_s`.

use std::time::Duration;

use crate::skip::OverflowPolicy;
use crate::types::BufferMode;

/// The tunables of the overflow policy with their production defaults
/// (QA §4.14).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// `overflow.hysteresis_s`: the wall-time bound of one refusal run.
    pub hysteresis_s: f64,
    /// `c_ph`: the encoder cost of one placeholder in units of a real frame.
    /// 1.0 is what the configure-time capacity check charges; libx265
    /// measures 0.63 to 0.87 (QA §3.8).
    pub placeholder_cost: f64,
    /// The fixed part of a lane's shutdown bound.
    pub drain_base_s: f64,
    /// `shutdown.max_drain_s`: the cap of a lane's shutdown bound.
    pub max_drain_s: f64,
    /// `placeholder_gap_max_s` without skip-run injection: the longest gap
    /// the lane-capacity formula provides for.
    pub placeholder_gap_max_s: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            hysteresis_s: 2.0,
            placeholder_cost: 1.0,
            drain_base_s: 5.0,
            max_drain_s: 120.0,
            placeholder_gap_max_s: 10.0,
        }
    }
}

/// The refusal-run parameters of a lane with `arena_capacity` slabs (C) at
/// `fps`: exit threshold `max(C − H, ⌈C / 2⌉)` with `H = ⌈hysteresis_s × fps⌉`
/// (59 at 29.08 fps), and the wall-time bound.
pub fn refusal_policy(arena_capacity: u32, fps: f64, params: &Params) -> OverflowPolicy {
    OverflowPolicy::new(arena_capacity, fps, params.hysteresis_s)
}

/// `placeholder_gap_max_frames = ⌈placeholder_gap_max_s × fps⌉`.
pub fn placeholder_gap_max_frames(fps: f64, params: &Params) -> u64 {
    let frames = (params.placeholder_gap_max_s * fps).ceil();
    if frames.is_finite() && frames > 0.0 {
        frames.min(u64::MAX as f64) as u64
    } else {
        0
    }
}

/// How many items the lane channel of one camera holds (QA §4.3).
///
/// * **Parity:** `max_frames` items, Python's `Queue(max_frames)`; every
///   placeholder is its own item, so occupancy counts exactly as the image
///   queue does. (A bound of 0 is treated as 1; Python's `Queue(0)` is
///   unbounded, but a trial with `max_frames == 0` never puts anything.)
/// * **Production:** `2 × C + 2 × ⌈placeholder_gap_max_frames /
///   video_segment_len⌉ + 8`. The channel cannot fill by construction: at
///   most one `Frame` per in-flight slab and at most one `Zero` run per gap
///   event per segment piece. A push that still finds it full is a broken
///   invariant, and the lane fails with reason `ring_invariant`.
pub fn lane_capacity(
    mode: BufferMode,
    arena_capacity: u32,
    max_frames: u64,
    video_segment_len: u64,
    gap_max_frames: u64,
) -> usize {
    match mode {
        BufferMode::Parity => usize::try_from(max_frames.max(1)).unwrap_or(usize::MAX),
        BufferMode::Production => {
            let pieces = gap_max_frames.div_ceil(video_segment_len.max(1));
            let items = 2 * u64::from(arena_capacity) + 2 * pieces + 8;
            usize::try_from(items).unwrap_or(usize::MAX)
        }
    }
}

/// `work_backlog` in units of one encoded real frame.
pub fn work_backlog(frames: u64, placeholder_frames: u64, params: &Params) -> f64 {
    frames as f64 + params.placeholder_cost * placeholder_frames as f64
}

/// `lag_s = work_backlog / camera_fps`; 0 when the rate is not positive.
pub fn lag_s(work_backlog: f64, camera_fps: f64) -> f64 {
    if camera_fps > 0.0 && work_backlog.is_finite() {
        work_backlog / camera_fps
    } else {
        0.0
    }
}

/// The single shutdown bound of one lane:
/// `drain_base_s + 2 × work_backlog / max(measured_encode_fps, 1)`, capped at
/// `max_drain_s`. A lane past it has its `abort_finalize` set, finalizes what
/// it has and is tagged `MCT_TRUNCATED`.
pub fn shutdown_bound(work_backlog: f64, measured_encode_fps: f64, params: &Params) -> Duration {
    let fps = if measured_encode_fps.is_finite() { measured_encode_fps.max(1.0) } else { 1.0 };
    let backlog = if work_backlog.is_finite() { work_backlog.max(0.0) } else { 0.0 };
    let seconds = (params.drain_base_s + 2.0 * backlog / fps).min(params.max_drain_s).max(0.0);
    Duration::try_from_secs_f64(seconds).unwrap_or(Duration::ZERO)
}

/// The ladder level of one lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Level {
    /// Normal: every frame is admitted.
    #[default]
    L0,
    /// Overflow: the grab thread is refusing frames (`drop_as_gap`).
    L3,
}

impl Level {
    /// The metric label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L0 => "L0",
            Self::L3 => "L3",
        }
    }
}

/// One observation of a lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    /// Monotonic nanoseconds.
    pub now_ns: u64,
    /// The lane's `recorder_overflow_drops` so far in this trial (refusals at
    /// admission; monotone within a trial).
    pub recorder_overflow_drops: u64,
    /// `lag_s` of the lane at this moment.
    pub lag_s: f64,
}

/// What an observation changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transition {
    /// The level is unchanged.
    Stay(Level),
    /// The lane started refusing frames since the previous observation.
    EnteredL3 {
        /// Frames refused since the previous observation.
        new_drops: u64,
    },
    /// An observation without new refusals after L3: the run is over.
    LeftL3 {
        /// Nanoseconds between the observation that entered L3 and this one.
        spent_ns: u64,
    },
}

/// The ladder metrics of one lane (exported outside the JSON, QA §5).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LadderMetrics {
    pub level: Level,
    /// Times the lane entered L3.
    pub l3_entries: u64,
    /// Nanoseconds observed in L3 (completed stays only).
    pub l3_ns: u64,
    /// The last `recorder_overflow_drops` seen.
    pub recorder_overflow_drops: u64,
    /// The last and the largest `lag_s` seen.
    pub lag_s: f64,
    pub lag_s_max: f64,
}

/// The L0/L3 ladder of one lane for one trial: a pure state machine over
/// [`Observation`]s.
///
/// The lane is in L3 while its refusal count grows from one observation to the
/// next, and back in L0 at the first observation without a new refusal. The
/// machine only classifies and counts; the decision to refuse is the grab
/// thread's ([`crate::skip::RefusalRun`]), which never waits for an observer.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Policy {
    metrics: LadderMetrics,
    l3_since_ns: Option<u64>,
}

impl Policy {
    /// A lane in L0 with no refusals.
    pub fn new() -> Self {
        Self::default()
    }

    /// The current level.
    pub fn level(&self) -> Level {
        self.metrics.level
    }

    /// The metrics so far.
    pub fn metrics(&self) -> LadderMetrics {
        self.metrics
    }

    /// Feed one observation. Observations must be in time order; a refusal
    /// count that goes backwards (a new trial without a new `Policy`) is taken
    /// as a restart from that count.
    pub fn observe(&mut self, obs: Observation) -> Transition {
        let lag = if obs.lag_s.is_finite() { obs.lag_s.max(0.0) } else { 0.0 };
        self.metrics.lag_s = lag;
        self.metrics.lag_s_max = self.metrics.lag_s_max.max(lag);
        let new_drops = obs.recorder_overflow_drops.saturating_sub(self.metrics.recorder_overflow_drops);
        self.metrics.recorder_overflow_drops = obs.recorder_overflow_drops;
        match (self.metrics.level, new_drops > 0) {
            (Level::L0, true) => {
                self.metrics.level = Level::L3;
                self.metrics.l3_entries += 1;
                self.l3_since_ns = Some(obs.now_ns);
                Transition::EnteredL3 { new_drops }
            }
            (Level::L3, false) => {
                let spent_ns = obs.now_ns.saturating_sub(self.l3_since_ns.take().unwrap_or(obs.now_ns));
                self.metrics.level = Level::L0;
                self.metrics.l3_ns += spent_ns;
                Transition::LeftL3 { spent_ns }
            }
            (level, _) => Transition::Stay(level),
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn refusal_policy_uses_the_exit_threshold_of_the_design() {
        let p = Params::default();
        // C = 291 (10 s at 29.08 fps + 4... any C), H = ceil(2 * 29.08) = 59.
        let policy = refusal_policy(291, 29.08, &p);
        assert_eq!(policy.exit_lane_in_use, 291 - 59);
        assert_eq!(policy.hysteresis, Duration::from_secs(2));
        // Small arenas: the threshold never drops below ceil(C / 2) (T17).
        for c in [1u32, 2, 3, 59, 60, 117, 118, 119] {
            let policy = refusal_policy(c, 29.08, &p);
            assert!(policy.exit_lane_in_use >= c.div_ceil(2), "C = {c}");
            assert!(policy.exit_lane_in_use <= c, "C = {c}");
        }
        assert_eq!(refusal_policy(100, 29.08, &p).exit_lane_in_use, 50);
        assert_eq!(refusal_policy(119, 29.08, &p).exit_lane_in_use, 60);
    }

    #[test]
    fn lane_capacity_follows_both_formulas() {
        let p = Params::default();
        let gap = placeholder_gap_max_frames(29.08, &p);
        assert_eq!(gap, 291);
        // Parity: Python's Queue(max_frames).
        assert_eq!(lane_capacity(BufferMode::Parity, 9999, 1000, 1000, gap), 1000);
        assert_eq!(lane_capacity(BufferMode::Parity, 9999, 0, 1000, gap), 1);
        // Production: 2C + 2 * ceil(gap_max / segment_len) + 8.
        assert_eq!(lane_capacity(BufferMode::Production, 291, 1000, 1000, gap), 2 * 291 + 2 + 8);
        assert_eq!(lane_capacity(BufferMode::Production, 291, 2, 2, gap), 2 * 291 + 2 * 146 + 8);
        assert_eq!(lane_capacity(BufferMode::Production, 16, 0, 0, gap), 2 * 16 + 2 * 291 + 8);
        assert_eq!(placeholder_gap_max_frames(f64::NAN, &p), 0);
        assert_eq!(placeholder_gap_max_frames(-3.0, &p), 0);
    }

    #[test]
    fn backlog_lag_and_shutdown_bound() {
        let mut p = Params::default();
        assert_eq!(work_backlog(10, 4, &p), 14.0);
        p.placeholder_cost = 0.5;
        assert_eq!(work_backlog(10, 4, &p), 12.0);
        assert_eq!(lag_s(60.0, 30.0), 2.0);
        assert_eq!(lag_s(60.0, 0.0), 0.0);
        assert_eq!(lag_s(f64::NAN, 30.0), 0.0);

        // 5 s + 2 * backlog / max(fps, 1), capped at 120 s.
        assert_eq!(shutdown_bound(0.0, 100.0, &p), Duration::from_secs(5));
        assert_eq!(shutdown_bound(300.0, 60.0, &p), Duration::from_secs(15));
        assert_eq!(shutdown_bound(300.0, 0.25, &p), Duration::from_secs(120));
        assert_eq!(shutdown_bound(30.0, 0.0, &p), Duration::from_secs(65));
        assert_eq!(shutdown_bound(1e12, 30.0, &p), Duration::from_secs(120));
        assert_eq!(shutdown_bound(f64::NAN, f64::NAN, &p), Duration::from_secs(5));
        assert_eq!(shutdown_bound(-4.0, 30.0, &p), Duration::from_secs(5));
    }

    fn obs(now_ms: u64, drops: u64, lag: f64) -> Observation {
        Observation { now_ns: now_ms * 1_000_000, recorder_overflow_drops: drops, lag_s: lag }
    }

    #[test]
    fn ladder_is_l0_until_a_refusal_and_l0_again_after_a_quiet_observation() {
        let mut policy = Policy::new();
        assert_eq!(policy.level(), Level::L0);
        assert_eq!(policy.observe(obs(0, 0, 0.1)), Transition::Stay(Level::L0));
        assert_eq!(policy.observe(obs(100, 0, 9.5)), Transition::Stay(Level::L0));
        // Lag alone never leaves L0 in the first pass (no L1/L2/L4s).
        assert_eq!(policy.observe(obs(200, 0, 500.0)), Transition::Stay(Level::L0));
        assert_eq!(policy.observe(obs(300, 7, 10.0)), Transition::EnteredL3 { new_drops: 7 });
        assert_eq!(policy.observe(obs(400, 30, 10.0)), Transition::Stay(Level::L3));
        assert_eq!(policy.observe(obs(2300, 58, 9.0)), Transition::Stay(Level::L3));
        assert_eq!(policy.observe(obs(2400, 58, 8.0)), Transition::LeftL3 { spent_ns: 2_100_000_000 });
        assert_eq!(policy.observe(obs(2500, 58, 7.0)), Transition::Stay(Level::L0));
        assert_eq!(policy.observe(obs(9000, 59, 10.0)), Transition::EnteredL3 { new_drops: 1 });

        let m = policy.metrics();
        assert_eq!((m.level, m.l3_entries, m.l3_ns), (Level::L3, 2, 2_100_000_000));
        assert_eq!(m.recorder_overflow_drops, 59);
        assert_eq!((m.lag_s, m.lag_s_max), (10.0, 500.0));
        assert_eq!((Level::L0.as_str(), Level::L3.as_str()), ("L0", "L3"));
    }

    #[test]
    fn ladder_tolerates_bad_input() {
        let mut policy = Policy::new();
        assert_eq!(policy.observe(obs(10, 5, f64::NAN)), Transition::EnteredL3 { new_drops: 5 });
        assert_eq!(policy.metrics().lag_s, 0.0);
        // A count that went backwards is a restart, not a refusal.
        assert_eq!(policy.observe(obs(5, 2, -1.0)), Transition::LeftL3 { spent_ns: 0 });
        assert_eq!(policy.observe(obs(20, 3, 0.0)), Transition::EnteredL3 { new_drops: 1 });
    }
}
