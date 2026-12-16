//! Frame-skip recovery and admission: the pure rules of the grab loop (WP22).
//!
//! [`crate::grab`] owns the loop and its side effects. This module holds the
//! decisions the loop makes, as small state machines that can be tested
//! without a camera:
//!
//! * the **gap rule** (B-29): when a frame id is a gap, the skip event, and how
//!   many placeholders recovery inserts ([`gap_between`], [`skip_event`],
//!   [`placeholder_piece`]; quirks K3, K4, K9 and K12 are documented where they
//!   are decided);
//! * **admission** (B-33a): whether a grabbed frame gets a slab, with the
//!   bounded refusal runs of the production overflow policy
//!   ([`RefusalRun`], [`OverflowPolicy`]);
//! * the **drop log**: which frame ids a lane refused ([`DropLog`]).
//!
//! # First-pass scope (plan §14.2)
//!
//! The overflow ladder is L0 (admit) and L3 (`drop_as_gap`) only. A refused
//! frame is released and counted; the next admitted frame then shows the
//! ordinary frame-id gap, so the sidecar's semantics are those of a camera
//! drop (DV22). Placeholders follow Python in both buffer modes, including the
//! K4/K44 break in continuous mode.
//!
//! Extension points for the later pass: the DV24 continuous-mode fill is one
//! more arm in [`placeholder_piece`] (it lifts the `to_max_frames` bound for a
//! timestamp-consistent gap); lag-based ladder steps act on [`RefusalRun`]
//! from outside through [`RefusalRun::force_dropping`].

use std::time::Duration;

use parking_lot::Mutex;

use crate::sched::CamIdx;
use crate::sidecar::FrameSkipEvent;
use crate::types::BufferMode;

// ---------------------------------------------------------------------------
// Gap rule (B-29, B-30)
// ---------------------------------------------------------------------------

/// What lets the gap rule look at a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapGuard {
    /// Python's `prev_frame_id != 0` (`fra:1802`). Replicated quirk: after a
    /// frame id of 0 (a wrapped counter) the next frame is never a gap.
    PrevNonZero,
    /// The trial has admitted a frame (`first_admitted`). Production keys the
    /// guard on this, so a frame-id wrap cannot hide a refused frame (DV22).
    FirstAdmitted,
}

impl GapGuard {
    /// The guard of a buffer mode.
    pub const fn for_mode(mode: BufferMode) -> Self {
        match mode {
            BufferMode::Parity => Self::PrevNonZero,
            BufferMode::Production => Self::FirstAdmitted,
        }
    }

    /// `true` if the rule applies to a frame that follows `prev_frame_id`.
    pub const fn open(self, prev_frame_id: i64, first_admitted: bool) -> bool {
        match self {
            Self::PrevNonZero => prev_frame_id != 0,
            Self::FirstAdmitted => first_admitted,
        }
    }
}

/// Python's `gap = frame_id - prev_frame_id - 1` when
/// `frame_id != prev_frame_id + 1` and the guard is open; `None` when the
/// frame is the expected one or the guard is closed. The gap is negative when
/// the id went backwards.
///
/// Frame ids are Python integers; the arithmetic here wraps at the `i64`
/// range, which no camera counter reaches (GEV block ids are 64-bit unsigned,
/// read as their two's complement).
pub fn gap_between(prev_frame_id: i64, frame_id: i64, guard_open: bool) -> Option<i64> {
    if !guard_open || frame_id == prev_frame_id.wrapping_add(1) {
        return None;
    }
    Some(frame_id.wrapping_sub(prev_frame_id).wrapping_sub(1))
}

/// `frame_id_gaps += abs(gap)`.
pub fn gap_magnitude(gap: i64) -> u64 {
    gap.unsigned_abs()
}

/// The entry Python appends to `frame_skip_events` (`fra:1799-1808`).
/// `recovered` is `frame_skip_recovery and gap > 0`, whether or not any
/// placeholder was actually inserted (K12).
pub fn skip_event(
    cam: CamIdx,
    frame_idx: i64,
    prev_frame_id: i64,
    frame_id: i64,
    gap: i64,
    recovery: bool,
) -> FrameSkipEvent {
    FrameSkipEvent {
        frame_idx,
        cam,
        expected_frame_id: prev_frame_id.wrapping_add(1),
        actual_frame_id: frame_id,
        gap_size: gap,
        recovered: recovery && gap > 0,
    }
}

/// `gap > 10`: Python prints the gap warning before inserting placeholders.
pub const WARN_GAP_ABOVE: i64 = 10;

/// `true` if recovery inserts placeholders for this gap at all: recovery is
/// on, the gap is positive, the trial records and the camera's frame shape is
/// known (K12: no placeholders when not recording or before the first frame
/// of the trial was converted; `frame_idx` does not advance either).
pub const fn inserts_placeholders(recovery: bool, gap: i64, recording: bool, shape_known: bool) -> bool {
    recovery && gap > 0 && recording && shape_known
}

/// How many placeholders the loop inserts before it has to look at the
/// segment or trial boundary again: the longest run that stays within
/// `remaining` missing ids, within the current segment and, where Python
/// breaks at `frame_idx >= max_frames` (K3; in continuous mode K4/K44, because
/// there `max_frames` is the segment length), within the trial.
///
/// Returns at least 1 when `remaining > 0`: Python always inserts the first
/// placeholder of a loop pass before it checks either boundary, even when
/// `frame_idx` already stands on one.
///
/// `video_segment_len` must not be 0 (Python's loop top divides by it first).
pub fn placeholder_piece(remaining: u64, frame_idx: i64, video_segment_len: i64, max_frames: i64) -> u64 {
    if remaining == 0 {
        return 0;
    }
    let to_segment_end = if video_segment_len == 0 {
        1
    } else {
        let len = video_segment_len.unsigned_abs();
        len - frame_idx.rem_euclid(video_segment_len.abs()).unsigned_abs()
    };
    let to_max_frames = u64::try_from(max_frames.saturating_sub(frame_idx)).unwrap_or(0);
    remaining.min(to_segment_end).min(to_max_frames).max(1)
}

// ---------------------------------------------------------------------------
// Admission (B-33a)
// ---------------------------------------------------------------------------

/// The parameters of the refusal-run rule for one lane (QA §4.4, §4.7 L3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverflowPolicy {
    /// A run ends once the lane owns at most this many slabs:
    /// `max(C - H, ceil(C / 2))`.
    pub exit_lane_in_use: u32,
    /// A run ends after this much wall time (`overflow.hysteresis_s`).
    pub hysteresis: Duration,
}

impl OverflowPolicy {
    /// The policy of a lane with `capacity` slabs (C) at `fps`:
    /// `H = ceil(hysteresis_s * fps)` (59 at 29.08 fps and 2 s).
    pub fn new(capacity: u32, fps: f64, hysteresis_s: f64) -> Self {
        let frames = (hysteresis_s * fps).ceil();
        let h = if frames.is_finite() && frames > 0.0 { frames.min(f64::from(u32::MAX)) as u32 } else { 0 };
        Self {
            exit_lane_in_use: capacity.saturating_sub(h).max(capacity.div_ceil(2)),
            hysteresis: Duration::try_from_secs_f64(hysteresis_s).unwrap_or(Duration::ZERO),
        }
    }
}

/// What the refusal-run state lets the grab loop do with the frame it just
/// grabbed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStep {
    /// Try to acquire a slab; report the result with
    /// [`RefusalRun::acquired`].
    Try,
    /// Refuse without touching the arena: a refusal run is in progress.
    Refuse,
}

/// The `Admitting` / `Dropping{since}` state of one lane for one trial.
///
/// The rule only exists in production; parity always admits. It never refuses
/// before the trial's first admitted frame and is suspended once the stop
/// frame is set (every camera must reach its `stop_frame`, Q28); the grab loop
/// passes both facts in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefusalRun {
    policy: OverflowPolicy,
    /// `Some(start)` while dropping; monotonic nanoseconds.
    dropping_since: Option<u64>,
    /// Refusal runs entered so far.
    runs: u64,
}

impl RefusalRun {
    /// A lane that is admitting.
    pub const fn new(policy: OverflowPolicy) -> Self {
        Self { policy, dropping_since: None, runs: 0 }
    }

    /// `true` while a refusal run is in progress.
    pub const fn is_dropping(&self) -> bool {
        self.dropping_since.is_some()
    }

    /// Refusal runs entered so far.
    pub const fn runs(&self) -> u64 {
        self.runs
    }

    /// Decide what to do with the next grabbed frame. `now_ns` is monotonic;
    /// `lane_in_use` is the lane-owned slab count of the arena.
    pub fn step(&mut self, now_ns: u64, lane_in_use: u32, stop_frame_set: bool) -> RunStep {
        if stop_frame_set {
            // Leave Dropping at once; from here on only a completely empty
            // free list refuses.
            self.dropping_since = None;
            return RunStep::Try;
        }
        match self.dropping_since {
            None => RunStep::Try,
            Some(since) => {
                let waited = Duration::from_nanos(now_ns.saturating_sub(since));
                if lane_in_use <= self.policy.exit_lane_in_use || waited >= self.policy.hysteresis {
                    RunStep::Try
                } else {
                    RunStep::Refuse
                }
            }
        }
    }

    /// Report the result of the `try_acquire` that followed
    /// [`RunStep::Try`]. Success ends a run; failure starts one, or keeps the
    /// current one with its start time unchanged. With the stop frame set no
    /// run is started.
    pub fn acquired(&mut self, success: bool, now_ns: u64, stop_frame_set: bool) {
        if success {
            self.dropping_since = None;
        } else if !stop_frame_set && self.dropping_since.is_none() {
            self.dropping_since = Some(now_ns);
            self.runs += 1;
        }
    }

    /// Extension point for the lag ladder (deferred): put the lane into a
    /// refusal run from outside.
    pub fn force_dropping(&mut self, now_ns: u64) {
        if self.dropping_since.is_none() {
            self.dropping_since = Some(now_ns);
            self.runs += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Drop log
// ---------------------------------------------------------------------------

/// One run of consecutive refused frames of one lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DropRun {
    /// `frame_idx` of the grab loop while the run lasted (refusals do not
    /// advance it).
    pub frame_idx: i64,
    /// The first and last refused frame id; `None` when the id could not be
    /// read.
    pub first_frame_id: Option<i64>,
    pub last_frame_id: Option<i64>,
    /// Refused frames in the run.
    pub count: u64,
    /// Monotonic nanoseconds of the first and the last refusal.
    pub since_ns: u64,
    pub until_ns: u64,
}

#[derive(Debug)]
struct DropLogInner {
    runs: Vec<DropRun>,
    /// Refusals that are part of `runs`.
    logged: u64,
    /// Refusals that found the log full.
    unlogged: u64,
    /// `true` while the last entry may still be extended.
    open: bool,
}

/// The pre-allocated record of what a lane refused (`recorder_overflow_drops`
/// attribution, D22): one entry per refusal run, written by the grab thread
/// with no allocation and no I/O, read at teardown for the run log.
#[derive(Debug)]
pub struct DropLog {
    inner: Mutex<DropLogInner>,
}

/// Entries a [`DropLog`] holds by default. A run lasts up to `hysteresis_s`,
/// so this covers more than half an hour of back-to-back runs.
pub const DROP_LOG_RUNS: usize = 1024;

impl DropLog {
    /// A log with room for `capacity` runs.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(DropLogInner {
                runs: Vec::with_capacity(capacity),
                logged: 0,
                unlogged: 0,
                open: false,
            }),
        }
    }

    /// Record one refused frame. Consecutive refusals extend the current run.
    pub fn refused(&self, frame_idx: i64, frame_id: Option<i64>, now_ns: u64) {
        let mut inner = self.inner.lock();
        if inner.open {
            if let Some(run) = inner.runs.last_mut() {
                run.count += 1;
                run.last_frame_id = frame_id;
                run.until_ns = now_ns;
                inner.logged += 1;
                return;
            }
        }
        if inner.runs.len() == inner.runs.capacity() {
            // Never allocate on the grab thread.
            inner.unlogged += 1;
            return;
        }
        inner.runs.push(DropRun {
            frame_idx,
            first_frame_id: frame_id,
            last_frame_id: frame_id,
            count: 1,
            since_ns: now_ns,
            until_ns: now_ns,
        });
        inner.logged += 1;
        inner.open = true;
    }

    /// An admitted frame ends the current run.
    pub fn admitted(&self) {
        self.inner.lock().open = false;
    }

    /// The runs recorded so far.
    pub fn runs(&self) -> Vec<DropRun> {
        self.inner.lock().runs.clone()
    }

    /// Refused frames in total: those in [`DropLog::runs`] plus those that
    /// found the log full.
    pub fn total(&self) -> u64 {
        let inner = self.inner.lock();
        inner.logged + inner.unlogged
    }

    /// Refusals that found the log full and are only counted.
    pub fn unlogged(&self) -> u64 {
        self.inner.lock().unlogged
    }

    /// Forget everything and keep the allocation (trial start).
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.runs.clear();
        inner.logged = 0;
        inner.unlogged = 0;
        inner.open = false;
    }

    /// The run-log lines for this lane (written off the grab thread, at
    /// teardown): one per run.
    pub fn report_lines(&self, serial: &str) -> Vec<String> {
        let inner = self.inner.lock();
        let id = |v: Option<i64>| v.map_or_else(|| "?".to_owned(), |v| v.to_string());
        let mut lines: Vec<String> = inner
            .runs
            .iter()
            .map(|run| {
                format!(
                    "{serial}: recorder overflow dropped {} frame(s) at frame_idx {} (frame ids {}..{}, {:.3} s)",
                    run.count,
                    run.frame_idx,
                    id(run.first_frame_id),
                    id(run.last_frame_id),
                    Duration::from_nanos(run.until_ns.saturating_sub(run.since_ns)).as_secs_f64(),
                )
            })
            .collect();
        if inner.unlogged > 0 {
            lines.push(format!(
                "{serial}: recorder overflow dropped {} more frame(s) after the drop log filled",
                inner.unlogged
            ));
        }
        lines
    }
}

impl Default for DropLog {
    fn default() -> Self {
        Self::with_capacity(DROP_LOG_RUNS)
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn gap_rule_matches_python() {
        // The expected frame, and the first frame of a trial, are no gap.
        assert_eq!(gap_between(4, 5, true), None);
        assert_eq!(gap_between(0, 7, GapGuard::PrevNonZero.open(0, false)), None);
        // Ids 5, 6, 7 are missing.
        assert_eq!(gap_between(4, 8, true), Some(3));
        // A repeated id and an id that went backwards are negative gaps.
        assert_eq!(gap_between(4, 4, true), Some(-1));
        assert_eq!(gap_between(9, 3, true), Some(-7));
        assert_eq!(gap_magnitude(-7), 7);
        assert_eq!(gap_magnitude(3), 3);
    }

    #[test]
    fn a_frame_id_wrap_hides_the_next_drop_in_parity_only() {
        // B-29 wrap case: 65535 -> 0 is a gap of -65536 ...
        assert_eq!(gap_between(65535, 0, true), Some(-65536));
        // ... and with prev == 0 Python skips the rule for the next frame,
        // which hides a dropped id 1.
        assert!(!GapGuard::for_mode(BufferMode::Parity).open(0, true));
        assert_eq!(gap_between(0, 2, GapGuard::PrevNonZero.open(0, true)), None);
        // Production keys the guard on first_admitted and sees the drop.
        assert!(GapGuard::for_mode(BufferMode::Production).open(0, true));
        assert_eq!(gap_between(0, 2, GapGuard::FirstAdmitted.open(0, true)), Some(1));
        // Before the first admitted frame neither mode applies the rule.
        assert!(!GapGuard::FirstAdmitted.open(0, false));
        assert!(GapGuard::PrevNonZero.open(3, false));
    }

    #[test]
    fn skip_event_fields() {
        let event = skip_event(CamIdx(1), 4, 4, 8, 3, true);
        assert_eq!(
            event,
            FrameSkipEvent {
                frame_idx: 4,
                cam: CamIdx(1),
                expected_frame_id: 5,
                actual_frame_id: 8,
                gap_size: 3,
                recovered: true
            }
        );
        assert!(!skip_event(CamIdx(0), 4, 4, 8, 3, false).recovered);
        assert!(!skip_event(CamIdx(0), 4, 9, 3, -7, true).recovered);
    }

    #[test]
    fn k12_no_placeholders_without_recording_or_shape() {
        assert!(inserts_placeholders(true, 3, true, true));
        assert!(!inserts_placeholders(true, 3, false, true));
        assert!(!inserts_placeholders(true, 3, true, false));
        assert!(!inserts_placeholders(false, 3, true, true));
        assert!(!inserts_placeholders(true, -1, true, true));
        assert!(!inserts_placeholders(true, 0, true, true));
    }

    /// Python's placeholder loop, reduced to `frame_idx` and the segment
    /// index: the reference for [`placeholder_piece`].
    fn python_loop(gap: u64, mut frame_idx: i64, seg_len: i64, max_frames: i64) -> Vec<(i64, u32)> {
        let mut out = Vec::new();
        let mut seg = 0;
        for _ in 0..gap {
            out.push((frame_idx, seg));
            frame_idx += 1;
            if frame_idx % seg_len == 0 && frame_idx != 0 {
                seg += 1;
            }
            if frame_idx >= max_frames {
                break;
            }
        }
        out
    }

    #[test]
    fn pieces_reproduce_pythons_loop() {
        for (gap, start, seg_len, max_frames) in [
            (3, 4, 30, 30),   // inside a trial
            (15, 4, 30, 30),  // gap-15
            (5, 28, 30, 30),  // K3: stops at max_frames
            (7, 8, 10, 10),   // K4: continuous, stops at the segment end
            (4, 10, 10, 10),  // on a boundary: one placeholder, then the break
            (9, 25, 10, 10),  // past max_frames already (continuous, later segment)
            (6, 2, 4, 1000),  // crosses segment boundaries without a trial end
            (1, 0, 1, 1),
        ] {
            let want = python_loop(gap, start, seg_len, max_frames);
            let mut got = Vec::new();
            let (mut remaining, mut frame_idx, mut seg) = (gap, start, 0u32);
            while remaining > 0 {
                let piece = placeholder_piece(remaining, frame_idx, seg_len, max_frames);
                assert!(piece >= 1 && piece <= remaining);
                for _ in 0..piece {
                    got.push((frame_idx, seg));
                    frame_idx += 1;
                    remaining -= 1;
                    if frame_idx % seg_len == 0 && frame_idx != 0 {
                        seg += 1;
                    }
                }
                if frame_idx >= max_frames {
                    break;
                }
            }
            assert_eq!(got, want, "gap={gap} start={start} seg_len={seg_len} max_frames={max_frames}");
        }
        assert_eq!(placeholder_piece(0, 3, 10, 10), 0);
    }

    #[test]
    fn overflow_policy_thresholds() {
        // QA §4.7: C = 295, H = ceil(2 * 29.08) = 59 -> leave at 236.
        let policy = OverflowPolicy::new(295, 29.08, 2.0);
        assert_eq!(policy.exit_lane_in_use, 236);
        assert_eq!(policy.hysteresis, Duration::from_secs(2));
        // A small arena never waits for less than half of itself.
        assert_eq!(OverflowPolicy::new(64, 29.08, 2.0).exit_lane_in_use, 32);
        assert_eq!(OverflowPolicy::new(5, 29.08, 2.0).exit_lane_in_use, 3);
        assert_eq!(OverflowPolicy::new(100, f64::NAN, 2.0).exit_lane_in_use, 100);
    }

    #[test]
    fn a_refusal_run_ends_by_occupancy_or_by_time() {
        const S: u64 = 1_000_000_000;
        let policy = OverflowPolicy { exit_lane_in_use: 6, hysteresis: Duration::from_secs(2) };
        let mut run = RefusalRun::new(policy);
        assert_eq!(run.step(0, 10, false), RunStep::Try);
        run.acquired(true, 0, false);
        assert!(!run.is_dropping());
        // The arena is exhausted: the run starts.
        assert_eq!(run.step(S, 10, false), RunStep::Try);
        run.acquired(false, S, false);
        assert!(run.is_dropping());
        assert_eq!(run.runs(), 1);
        // Refused while the lane still owns more than the threshold.
        assert_eq!(run.step(S + 1, 10, false), RunStep::Refuse);
        assert_eq!(run.step(S + S, 7, false), RunStep::Refuse);
        // Occupancy fell to the threshold: try again, and admit.
        assert_eq!(run.step(S + S + 1, 6, false), RunStep::Try);
        run.acquired(true, S + S + 1, false);
        assert!(!run.is_dropping());

        // A second run that the encoder never relieves ends by wall time.
        run.acquired(false, 10 * S, false);
        assert_eq!(run.runs(), 2);
        assert_eq!(run.step(12 * S - 1, 10, false), RunStep::Refuse);
        assert_eq!(run.step(12 * S, 10, false), RunStep::Try);
        // The retry fails: still dropping, and `since` is unchanged, so every
        // later frame retries.
        run.acquired(false, 12 * S, false);
        assert_eq!(run.runs(), 2);
        assert_eq!(run.step(12 * S + 5, 10, false), RunStep::Try);
    }

    #[test]
    fn the_stop_frame_suspends_refusal_runs() {
        let policy = OverflowPolicy { exit_lane_in_use: 6, hysteresis: Duration::from_secs(2) };
        let mut run = RefusalRun::new(policy);
        run.acquired(false, 0, false);
        assert_eq!(run.step(1, 10, false), RunStep::Refuse);
        // stop_frame_set: leave Dropping at once and try every frame.
        assert_eq!(run.step(2, 10, true), RunStep::Try);
        assert!(!run.is_dropping());
        // A failed acquire refuses that frame but starts no run.
        run.acquired(false, 2, true);
        assert!(!run.is_dropping());
        assert_eq!(run.runs(), 1);
        run.force_dropping(3);
        assert!(run.is_dropping());
        assert_eq!(run.runs(), 2);
    }

    #[test]
    fn drop_log_groups_runs_and_never_grows() {
        let log = DropLog::with_capacity(2);
        log.refused(7, Some(100), 10);
        log.refused(7, Some(101), 20);
        log.refused(7, None, 30);
        log.admitted();
        log.refused(8, Some(110), 40);
        log.admitted();
        // The log is full: counted, not stored, and no reallocation.
        log.refused(9, Some(120), 50);
        log.refused(9, Some(121), 60);
        let runs = log.runs();
        assert_eq!(runs.len(), 2);
        assert_eq!(
            runs[0],
            DropRun {
                frame_idx: 7,
                first_frame_id: Some(100),
                last_frame_id: None,
                count: 3,
                since_ns: 10,
                until_ns: 30
            }
        );
        assert_eq!((runs[1].count, runs[1].first_frame_id), (1, Some(110)));
        assert_eq!((log.total(), log.unlogged()), (6, 2));
        assert_eq!(log.inner.lock().runs.capacity(), 2);
        let lines = log.report_lines("24000001");
        assert_eq!(lines.len(), 3);
        assert_eq!(
            lines[0],
            "24000001: recorder overflow dropped 3 frame(s) at frame_idx 7 (frame ids 100..?, 0.000 s)"
        );
        assert!(lines[2].contains("2 more frame(s)"));
        log.clear();
        assert_eq!((log.total(), log.runs().len()), (0, 0));
    }
}
