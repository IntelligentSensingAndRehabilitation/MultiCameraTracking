//! Trial teardown (WP24; plan §7.7, queue architecture §4.10): the bounded
//! joins of a trial's threads, the per-camera stop sequence and the
//! `config_metadata` keys teardown attaches.
//!
//! The order is Python's (`fra:2153-2241`):
//!
//! 1. the grab threads and the aligner end ([`wait_for_trial`]);
//! 2. the preview gets its end marker, the stop latches are cleared and
//!    `Finished recording` is printed (engine);
//! 3. `camera_stream_stats`, and at diagnostics level >= 1 `ptp_offset_end`,
//!    `camera_temperature_end`, `system_snapshots`, `timespread_alerts` and
//!    `sync_timeout_events` are attached ([`LateValues`]);
//! 4. per camera: `ExposureTime`, `BinningHorizontal`, `DeviceSerialNumber`,
//!    the Line2 writes, `stop()` ([`stop_cameras`]);
//! 5. when recording: the lanes get end of stream and are joined
//!    ([`join_lanes`]), then the JSON writer;
//! 6. status `Idle`.
//!
//! # Deviations from Python (plan Appendix DV)
//!
//! * **DV14b (K32, D12 provisional).** Step 4 is guarded per camera: a
//!   camera whose read or write fails is skipped, its `stop()` included, and
//!   the trial still writes its sidecar and records. Python propagates the
//!   first error and leaves the writers blocked. The WP05 expectation
//!   (`fixtures/engine/teardown-dead-camera/rust_expect.json`) encodes DV14b;
//!   the plan's WP24 row names DV14a. The discrepancy is D12's to resolve.
//! * **Bounded joins (QA §4.10).** Python joins without a bound. Here a
//!   thread that should be ending (its camera abort is set, or a stop was
//!   requested and the aligner is gone) has `grab timeout + cleanup frames +
//!   100 ms`; past that its camera abort is set, and past a second bound the
//!   process-wide [`NeedsRestart`] latch is set and the thread is left
//!   behind. Quarantine of its camera handle is deferred (plan §14).
//! * **Lane joins** run in parallel with the single per-lane bound
//!   `5 s + 2 x backlog / max(encode fps, 1)`, capped at 120 s. A lane past
//!   its bound is told to truncate; one that still does not end sets
//!   [`NeedsRestart`].
//! * **DV28 (Rust-only): the tally light after a failed start.** With
//!   `line2: 3V3_Enable`, step 7 of the start turns the Line2 3.3 V output
//!   on per camera (`fra:1672`). Python only turns it off in step 4 above,
//!   so any exception between the two (a later camera's start reads, the
//!   timestamp latch or action command, the arenas, the streams, the
//!   aligner spawn) leaves the light on and the lit cameras acquiring. The
//!   engine records which cameras it lit; a trial that leaves `run_trial`
//!   with an error or a panic before step 4 runs
//!   [`lights_off_after_failure`] on exactly those cameras (Python's stop
//!   order: `LineSelector`, `V3_3Enable = False`, `LineMode = Output`,
//!   `stop()`), guarded per camera and logged through
//!   [`crate::diag::log_rust_only`]. The error or panic is then passed on
//!   unchanged. A trial that reaches step 4 makes exactly Python's calls;
//!   one that fails before lighting any camera touches none.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use pycompat::pyjson::PyValue;
use spin_api::{NodeValue, SimpleCamOps, SpinError, SpinResult};

use crate::aligner::{AlignerReport, AlignerState, CLEANUP_FRAMES};
use crate::camera_status::read_serial;
use crate::grab::GrabReport;
use crate::sched::LateKey;
use crate::status::NeedsRestart;
use crate::types::{CamAbort, HardAbort, TrialEpoch};

/// How often a bounded wait looks at its threads.
const POLL: Duration = Duration::from_millis(1);

// ---------------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------------

/// The join bounds of one trial.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoinBounds {
    /// A grab thread that should be ending: the image wait, the cleanup
    /// frames after a stop, and 100 ms.
    pub grab: Duration,
    /// The aligner after a stop request: the stop-liveness window (DV25)
    /// plus the grab bound.
    pub aligner: Duration,
    /// The constant part of a lane's bound.
    pub lane_base: Duration,
    /// The cap of a lane's bound (`shutdown.max_drain_s`).
    pub lane_cap: Duration,
    /// How long a lane told to truncate may still take.
    pub lane_truncate: Duration,
    /// How long the arenas may take to become idle before they are swapped
    /// (QA §4.12).
    pub arena_wait: Duration,
}

impl JoinBounds {
    /// The bounds for cameras at `fps`, an image wait of `grab_timeout` and
    /// the aligner's `stop_liveness`.
    pub fn for_trial(fps: f64, grab_timeout: Duration, stop_liveness: Duration) -> Self {
        let frame = if fps.is_finite() && fps > 0.0 {
            Duration::try_from_secs_f64(1.0 / fps).unwrap_or(Duration::from_secs(1))
        } else {
            Duration::from_secs(1)
        };
        let frames = u32::try_from(CLEANUP_FRAMES + 1).unwrap_or(u32::MAX);
        let grab = grab_timeout + frame.saturating_mul(frames) + Duration::from_millis(100);
        Self {
            grab,
            aligner: stop_liveness + grab,
            lane_base: Duration::from_secs(5),
            lane_cap: Duration::from_secs(120),
            lane_truncate: Duration::from_secs(2),
            arena_wait: Duration::from_secs(2),
        }
    }

    /// The bound of one lane: `lane_base + 2 x backlog / max(fps, 1)`, capped.
    pub fn lane(&self, backlog: u64, encode_fps: f64) -> Duration {
        let fps = if encode_fps.is_finite() { encode_fps.max(1.0) } else { 1.0 };
        // Frame counts are far below 2^53.
        #[allow(clippy::cast_precision_loss)]
        let drain = Duration::try_from_secs_f64(2.0 * backlog as f64 / fps).unwrap_or(self.lane_cap);
        (self.lane_base + drain).min(self.lane_cap)
    }
}

// ---------------------------------------------------------------------------
// Grab threads and aligner
// ---------------------------------------------------------------------------

/// What the engine shares with [`wait_for_trial`].
pub struct TrialWatch<'a> {
    /// A stop was requested for this trial (`stop_acquisition`, shutdown).
    pub stop_requested: &'a AtomicBool,
    /// The trial's camera aborts, in `cam_serials` order.
    pub cam_abort: &'a [Arc<CamAbort>],
    /// The engine's trial epoch.
    pub epoch: &'a TrialEpoch,
    /// The process-level abort.
    pub hard_abort: &'a HardAbort,
    /// The aligner's published state.
    pub aligner_state: &'a AlignerState,
    /// The latch a breached bound sets.
    pub needs_restart: &'a NeedsRestart,
    /// The serials, for messages.
    pub cam_serials: &'a [String],
    /// The trial's bounds.
    pub bounds: JoinBounds,
}

/// How the trial's threads ended.
#[derive(Debug)]
pub struct TrialThreads {
    /// The aligner's report; `None` if it unwound or was left behind.
    pub aligner: Option<AlignerReport>,
    /// The aligner unwound.
    pub aligner_panicked: bool,
    /// One report per camera; `None` for a thread left behind.
    pub grabs: Vec<Option<GrabReport>>,
    /// Threads left behind past their bound (each set [`NeedsRestart`]).
    pub detached: Vec<String>,
}

/// Join `handle` if it has finished.
fn try_join<T>(slot: &mut Option<JoinHandle<T>>) -> Option<std::thread::Result<T>> {
    if slot.as_ref().is_some_and(JoinHandle::is_finished) {
        slot.take().map(JoinHandle::join)
    } else {
        None
    }
}

/// Wait for the aligner and the grab threads of a trial (teardown step 1).
///
/// A trial that nobody stops is waited for without a bound, as in Python.
/// Once a stop was requested the aligner has [`JoinBounds::aligner`]; past
/// that every camera abort is set and [`NeedsRestart`] latches. A grab thread
/// has [`JoinBounds::grab`] from the moment it should be ending (its abort is
/// active, the hard abort is set, or a stop was requested and the aligner is
/// gone); past that its abort is set, and past a second bound it is left
/// behind and [`NeedsRestart`] latches.
///
/// `on_aligner_exit` runs once, when the aligner has ended and before the
/// grab threads are waited for (the engine's DV2 hook).
pub fn wait_for_trial(
    aligner: JoinHandle<AlignerReport>,
    grabs: Vec<JoinHandle<GrabReport>>,
    watch: &TrialWatch<'_>,
    on_aligner_exit: &mut dyn FnMut(),
) -> TrialThreads {
    let epoch = watch.epoch.current();
    let mut out = TrialThreads {
        aligner: None,
        aligner_panicked: false,
        grabs: grabs.iter().map(|_| None).collect(),
        detached: Vec::new(),
    };

    // The aligner.
    let mut aligner = Some(aligner);
    let mut stop_seen: Option<Instant> = None;
    loop {
        if let Some(result) = try_join(&mut aligner) {
            match result {
                Ok(report) => out.aligner = Some(report),
                Err(_) => out.aligner_panicked = true,
            }
            break;
        }
        let stopping = watch.stop_requested.load(Ordering::Acquire) || watch.hard_abort.is_set();
        if stopping {
            let since = *stop_seen.get_or_insert_with(Instant::now);
            if since.elapsed() > watch.bounds.aligner {
                for abort in watch.cam_abort {
                    abort.set(epoch);
                }
                watch.needs_restart.set(format!(
                    "the aligner did not exit within {:.1} s of the stop",
                    watch.bounds.aligner.as_secs_f64()
                ));
                out.detached.push("aligner".to_owned());
                break;
            }
        }
        std::thread::sleep(POLL);
    }
    on_aligner_exit();

    // The grab threads.
    let mut handles: Vec<Option<JoinHandle<GrabReport>>> = grabs.into_iter().map(Some).collect();
    let mut ending_since: Vec<Option<Instant>> = vec![None; handles.len()];
    let mut escalated = vec![false; handles.len()];
    loop {
        let mut pending = false;
        for cam in 0..handles.len() {
            if handles[cam].is_none() {
                continue;
            }
            if let Some(result) = try_join(&mut handles[cam]) {
                out.grabs[cam] = result.ok();
                continue;
            }
            pending = true;
            let should_end = watch.cam_abort[cam].is_active(watch.epoch)
                || watch.hard_abort.is_set()
                // The aligner is gone by now (or was given up on), so a
                // requested stop can only still reach this thread through
                // the stop frame (K5, DV2) or its abort.
                || watch.stop_requested.load(Ordering::Acquire);
            if !should_end {
                continue;
            }
            let since = *ending_since[cam].get_or_insert_with(Instant::now);
            if since.elapsed() <= watch.bounds.grab {
                continue;
            }
            if !escalated[cam] {
                // First breach: the camera abort ends the loop at its next
                // check, whatever the stop frame says.
                watch.cam_abort[cam].set(epoch);
                escalated[cam] = true;
                ending_since[cam] = Some(Instant::now());
            } else {
                let serial = &watch.cam_serials[cam];
                watch.needs_restart.set(format!(
                    "grab thread of camera {serial} did not exit within {:.1} s",
                    watch.bounds.grab.as_secs_f64()
                ));
                out.detached.push(format!("grab-{serial}"));
                // Left behind: the handle is dropped, never joined.
                handles[cam] = None;
            }
        }
        if !pending {
            break;
        }
        std::thread::sleep(POLL);
    }
    out
}

// ---------------------------------------------------------------------------
// Lanes
// ---------------------------------------------------------------------------

/// What a lane thread publishes about its progress.
#[derive(Debug, Default)]
pub struct LaneProgress {
    /// Frames handed to the encoder (a placeholder run counts its frames).
    pub frames_done: AtomicU64,
    /// Items waiting in the lane when the thread last looked.
    pub backlog: AtomicU64,
    /// Nanoseconds spent inside the encoder sink.
    pub busy_ns: AtomicU64,
    /// Set by teardown: finalize what is written and stop (`MCT_TRUNCATED`).
    pub truncate: AtomicBool,
}

impl LaneProgress {
    /// Frames per second of sink time so far; 0 before the first frame.
    pub fn encode_fps(&self) -> f64 {
        let busy = self.busy_ns.load(Ordering::Relaxed);
        let done = self.frames_done.load(Ordering::Relaxed);
        if busy == 0 {
            return 0.0;
        }
        // Both far below 2^53.
        #[allow(clippy::cast_precision_loss)]
        {
            done as f64 * 1e9 / busy as f64
        }
    }
}

/// One lane thread at teardown.
pub struct LaneJoin<T> {
    /// The camera's serial, for messages.
    pub serial: String,
    /// The thread.
    pub handle: JoinHandle<T>,
    /// Its progress counters.
    pub progress: Arc<LaneProgress>,
}

/// Join every lane in parallel (teardown step 5). Each lane has its own
/// deadline from [`JoinBounds::lane`]; past it the lane is told to truncate
/// and gets [`JoinBounds::lane_truncate`] more; past that it is left behind
/// and [`NeedsRestart`] latches. Returns one result per lane, in order;
/// `None` for a lane that was left behind or whose thread unwound.
pub fn join_lanes<T>(
    lanes: Vec<LaneJoin<T>>,
    bounds: &JoinBounds,
    needs_restart: &NeedsRestart,
) -> Vec<Option<T>> {
    let start = Instant::now();
    let mut results: Vec<Option<T>> = lanes.iter().map(|_| None).collect();
    let mut deadlines: Vec<Instant> = lanes
        .iter()
        .map(|lane| {
            let backlog = lane.progress.backlog.load(Ordering::Relaxed);
            start + bounds.lane(backlog, lane.progress.encode_fps())
        })
        .collect();
    let mut truncated = vec![false; lanes.len()];
    let mut slots: Vec<Option<LaneJoin<T>>> = lanes.into_iter().map(Some).collect();
    loop {
        let mut pending = false;
        for (index, slot) in slots.iter_mut().enumerate() {
            let Some(lane) = slot.as_ref() else { continue };
            if lane.handle.is_finished() {
                if let Some(lane) = slot.take() {
                    results[index] = lane.handle.join().ok();
                }
                continue;
            }
            pending = true;
            if Instant::now() < deadlines[index] {
                continue;
            }
            if truncated[index] {
                needs_restart.set(format!(
                    "encoder lane of camera {} did not finalize within its bound",
                    lane.serial
                ));
                // Left behind: never joined.
                *slot = None;
            } else {
                lane.progress.truncate.store(true, Ordering::Release);
                truncated[index] = true;
                deadlines[index] = Instant::now() + bounds.lane_truncate;
            }
        }
        if !pending {
            break;
        }
        std::thread::sleep(POLL);
    }
    results
}

// ---------------------------------------------------------------------------
// Cameras
// ---------------------------------------------------------------------------

/// A camera that teardown could not stop, with the first error (DV14b).
#[derive(Debug, Clone, PartialEq)]
pub struct StopFailure {
    /// Index into `self.cams`.
    pub cam: usize,
    /// What failed.
    pub error: SpinError,
}

/// Teardown step 4 for every camera in `self.cams` order: the reads Python
/// performs although it does not use their values (`ExposureTime`,
/// `BinningHorizontal`, `DeviceSerialNumber`), with `line2 == "3V3_Enable"`
/// the three Line2 writes, then `stop()` (`EndAcquisition` if running).
///
/// DV14b: each camera is guarded on its own. A camera that fails is reported
/// and skipped, its `stop()` included; the others are stopped as usual.
pub fn stop_cameras<C: SimpleCamOps>(cams: &mut [C], line2_3v3: bool) -> Vec<StopFailure> {
    let mut failures = Vec::new();
    for (index, cam) in cams.iter_mut().enumerate() {
        let stopped = (|| -> SpinResult<()> {
            cam.get("ExposureTime")?;
            cam.get("BinningHorizontal")?;
            read_serial(cam)?;
            if line2_3v3 {
                cam.set("LineSelector", NodeValue::from("Line2"))?;
                cam.set("V3_3Enable", NodeValue::from(false))?;
                cam.set("LineMode", NodeValue::from("Output"))?;
            }
            cam.stop()
        })();
        if let Err(error) = stopped {
            failures.push(StopFailure { cam: index, error });
        }
    }
    failures
}

/// DV28 (Rust-only): the recovery of a trial start that turned the Line2
/// 3.3 V output (the recording tally light) on and then failed or panicked
/// before teardown step 4. For every camera in `lit`, in that order: the
/// Line2 writes of Python's stop (`LineSelector = Line2`,
/// `V3_3Enable = False`, `LineMode = Output`), then `stop()`
/// (`EndAcquisition` if running). Cameras not in `lit` are not touched.
///
/// Each camera is guarded on its own, panics included: a failing write
/// skips that camera's remaining Line2 writes (with the wrong line selected
/// they could hit another line) but its `stop()` is still tried, and the
/// other cameras get the full sequence. Returns one entry per camera that
/// did not complete, with its first error; an index outside `cams` is
/// reported, not touched.
pub fn lights_off_after_failure<C: SimpleCamOps>(cams: &mut [C], lit: &[usize]) -> Vec<StopFailure> {
    let mut failures = Vec::new();
    for &index in lit {
        let Some(cam) = cams.get_mut(index) else {
            failures.push(StopFailure {
                cam: index,
                error: SpinError::Camera("camera handle was deleted".to_owned()),
            });
            continue;
        };
        let guarded = |f: &mut dyn FnMut() -> SpinResult<()>| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                .unwrap_or_else(|_| Err(SpinError::Camera("a camera call panicked".to_owned())))
        };
        let line2 = guarded(&mut || {
            cam.set("LineSelector", NodeValue::from("Line2"))?;
            cam.set("V3_3Enable", NodeValue::from(false))?;
            cam.set("LineMode", NodeValue::from("Output"))
        });
        let stopped = guarded(&mut || cam.stop());
        if let Err(error) = line2.and(stopped) {
            failures.push(StopFailure { cam: index, error });
        }
    }
    failures
}

/// The two `c.DeviceSerialNumber` reads per camera of the writer shutdown
/// (`image_queue_dict[c.DeviceSerialNumber].put(None)` and `.join()`),
/// guarded as the rest of teardown (DV14b). Returns the cameras that did not
/// answer.
pub fn lane_end_reads<C: SimpleCamOps>(cams: &[C]) -> Vec<usize> {
    let mut dead = Vec::new();
    for (index, cam) in cams.iter().enumerate() {
        if read_serial(cam).and_then(|_| read_serial(cam)).is_err() {
            dead.push(index);
        }
    }
    dead
}

// ---------------------------------------------------------------------------
// The keys teardown attaches to `config_metadata`
// ---------------------------------------------------------------------------

/// The `config_metadata` keys that exist only once teardown attached them
/// (plan Appendix A.1, rows 21-28). The JSON writer reads them through
/// [`crate::sidecar::LiveState::late_value`]; a file written before teardown
/// (an earlier segment of a continuous trial) does not have them, as in
/// Python.
#[derive(Debug, Default)]
pub struct LateValues {
    values: Mutex<Vec<(LateKey, PyValue)>>,
}

impl LateValues {
    /// No key attached.
    pub fn new() -> Self {
        Self::default()
    }

    /// `config_metadata[key] = value`.
    pub fn attach(&self, key: LateKey, value: PyValue) {
        let mut values = self.values.lock();
        match values.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => values.push((key, value)),
        }
    }

    /// `config_metadata.get(key)`.
    pub fn get(&self, key: LateKey) -> Option<PyValue> {
        self.values.lock().iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_bound_follows_the_formula_and_its_cap() {
        let bounds = JoinBounds::for_trial(30.0, Duration::from_secs(1), Duration::from_secs(5));
        assert_eq!(bounds.lane(0, 30.0), Duration::from_secs(5));
        // 5 s + 2 * 300 / 30.
        assert_eq!(bounds.lane(300, 30.0), Duration::from_secs(25));
        // max(fps, 1).
        assert_eq!(bounds.lane(10, 0.0), Duration::from_secs(25));
        assert_eq!(bounds.lane(1_000_000, 1.0), Duration::from_secs(120));
        assert_eq!(bounds.lane(10, f64::NAN), Duration::from_secs(25));
    }

    #[test]
    fn grab_bound_is_wait_plus_cleanup_frames_plus_100_ms() {
        let bounds = JoinBounds::for_trial(10.0, Duration::from_secs(1), Duration::from_secs(5));
        let frames = u32::try_from(CLEANUP_FRAMES + 1).unwrap();
        assert_eq!(
            bounds.grab,
            Duration::from_secs(1) + Duration::from_millis(100) * frames + Duration::from_millis(100)
        );
        assert_eq!(bounds.aligner, Duration::from_secs(5) + bounds.grab);
        // A nonsensical rate falls back to one frame per second.
        let slow = JoinBounds::for_trial(0.0, Duration::from_secs(1), Duration::ZERO);
        assert_eq!(slow.grab, Duration::from_secs(1) + Duration::from_secs(u64::from(frames)) + Duration::from_millis(100));
    }

    #[test]
    fn a_lane_past_its_bound_is_truncated_then_left_behind() {
        let bounds = JoinBounds {
            grab: Duration::ZERO,
            aligner: Duration::ZERO,
            lane_base: Duration::from_millis(20),
            lane_cap: Duration::from_millis(20),
            lane_truncate: Duration::from_millis(20),
            arena_wait: Duration::ZERO,
        };
        let needs_restart = NeedsRestart::new();

        // A lane that honours the truncate request.
        let progress = Arc::new(LaneProgress::default());
        let seen = Arc::clone(&progress);
        let handle = std::thread::spawn(move || {
            while !seen.truncate.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            7
        });
        let lanes = vec![LaneJoin { serial: "1".to_owned(), handle, progress }];
        assert_eq!(join_lanes(lanes, &bounds, &needs_restart), vec![Some(7)]);
        assert!(!needs_restart.is_set());

        // A lane that ignores it.
        let release = Arc::new(AtomicBool::new(false));
        let gate = Arc::clone(&release);
        let handle = std::thread::spawn(move || {
            while !gate.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            1
        });
        let lanes =
            vec![LaneJoin { serial: "2".to_owned(), handle, progress: Arc::new(LaneProgress::default()) }];
        assert_eq!(join_lanes(lanes, &bounds, &needs_restart), vec![None]);
        assert!(needs_restart.reason().unwrap().contains("camera 2"));
        release.store(true, Ordering::Release);
    }

    #[test]
    fn late_values_replace_and_keep_order() {
        let late = LateValues::new();
        assert_eq!(late.get(LateKey::PtpOffsetEnd), None);
        late.attach(LateKey::PtpOffsetEnd, PyValue::from(1_i64));
        late.attach(LateKey::PtpOffsetEnd, PyValue::from(2_i64));
        assert_eq!(late.get(LateKey::PtpOffsetEnd), Some(PyValue::from(2_i64)));
    }

    /// A camera that records every call; a write of `fail_on` fails, a
    /// write of `panic_on` panics.
    #[derive(Default)]
    struct MockCam {
        calls: Vec<String>,
        running: bool,
        fail_on: Option<&'static str>,
        panic_on: Option<&'static str>,
    }

    impl MockCam {
        fn running() -> Self {
            Self { running: true, ..Self::default() }
        }
    }

    impl SimpleCamOps for MockCam {
        type Raw = crate::scripted::ScriptedCamera;

        fn init(&mut self) -> SpinResult<()> {
            self.calls.push("init".to_owned());
            Ok(())
        }
        fn start(&mut self) -> SpinResult<()> {
            self.calls.push("start".to_owned());
            self.running = true;
            Ok(())
        }
        fn stop(&mut self) -> SpinResult<()> {
            if self.running {
                self.calls.push("EndAcquisition".to_owned());
                self.running = false;
            }
            Ok(())
        }
        fn close(&mut self) -> SpinResult<()> {
            self.calls.push("close".to_owned());
            Ok(())
        }
        fn is_running(&self) -> bool {
            self.running
        }
        fn get(&self, name: &str) -> SpinResult<NodeValue> {
            Err(SpinError::Attribute(name.to_owned()))
        }
        fn set(&mut self, name: &str, value: NodeValue) -> SpinResult<()> {
            self.calls.push(format!("{name}={value:?}"));
            assert!(self.panic_on != Some(name), "injected panic writing {name}");
            if self.fail_on == Some(name) {
                return Err(SpinError::Camera(format!("cannot write {name}")));
            }
            Ok(())
        }
        fn call(&mut self, name: &str) -> SpinResult<()> {
            self.calls.push(format!("{name}()"));
            Ok(())
        }
        fn raw(&self) -> Option<&Self::Raw> {
            None
        }
        fn raw_mut(&mut self) -> Option<&mut Self::Raw> {
            None
        }
    }

    /// Python's stop order for Line2, then `EndAcquisition`.
    fn full_sequence() -> Vec<String> {
        vec![
            format!("LineSelector={:?}", NodeValue::from("Line2")),
            format!("V3_3Enable={:?}", NodeValue::from(false)),
            format!("LineMode={:?}", NodeValue::from("Output")),
            "EndAcquisition".to_owned(),
        ]
    }

    #[test]
    fn lights_off_after_failure_runs_pythons_stop_order_on_lit_cameras_only() {
        let mut cams: Vec<MockCam> = (0..4).map(|_| MockCam::running()).collect();
        let failures = lights_off_after_failure(&mut cams, &[0, 2]);
        assert!(failures.is_empty(), "{failures:?}");
        assert_eq!(cams[0].calls, full_sequence());
        assert_eq!(cams[2].calls, full_sequence());
        // Unlit cameras are not touched, their stop included.
        assert!(cams[1].calls.is_empty(), "{:?}", cams[1].calls);
        assert!(cams[3].calls.is_empty(), "{:?}", cams[3].calls);
        assert!(cams[1].running && cams[3].running);
        // Nothing lit: nothing touched.
        let mut cams: Vec<MockCam> = (0..2).map(|_| MockCam::running()).collect();
        assert!(lights_off_after_failure(&mut cams, &[]).is_empty());
        assert!(cams.iter().all(|cam| cam.calls.is_empty()));
    }

    #[test]
    fn lights_off_after_failure_guards_each_camera() {
        let mut cams: Vec<MockCam> = (0..4).map(|_| MockCam::running()).collect();
        cams[0].fail_on = Some("LineSelector");
        cams[1].panic_on = Some("V3_3Enable");
        cams[2].fail_on = Some("LineMode");
        let failures = lights_off_after_failure(&mut cams, &[0, 1, 2, 3, 7]);
        let failed: Vec<usize> = failures.iter().map(|failure| failure.cam).collect();
        assert_eq!(failed, vec![0, 1, 2, 7], "{failures:?}");
        assert_eq!(failures[0].error, SpinError::Camera("cannot write LineSelector".to_owned()));
        // A failed LineSelector write: no further Line2 write (the selector
        // may name another line), but the camera is still stopped.
        let selector = format!("LineSelector={:?}", NodeValue::from("Line2"));
        assert_eq!(cams[0].calls, vec![selector.clone(), "EndAcquisition".to_owned()]);
        // A panic is contained to its camera, which is still stopped.
        assert_eq!(
            cams[1].calls,
            vec![selector, format!("V3_3Enable={:?}", NodeValue::from(false)), "EndAcquisition".to_owned()]
        );
        assert_eq!(cams[2].calls, full_sequence());
        // The remaining camera gets the full sequence.
        assert_eq!(cams[3].calls, full_sequence());
        assert!(cams.iter().all(|cam| !cam.running));
    }
}
