//! Host-side measurements of one `rs_engine` run: the quantities the WP70
//! gates read from `REPORT.json` (`harness/run_diff.py`, `harness/bench.py`;
//! plan §8 L-D H3/H4/H4m, queue architecture §6.3).
//!
//! The engine is not changed and reports none of these, so they are taken
//! where `rs_engine` already stands: in the backend wrapper the engine runs
//! on ([`crate::rig::RunSpin`]), in the wrapper of its encoder sinks
//! ([`crate::sinks::RunSinks`]) and on its status bus. Nothing here makes a
//! camera call of its own except reads of **TL-stream** nodes, which the
//! SDK answers from host memory (no GVCP traffic), so a recorded run makes
//! exactly the camera traffic it would make unmeasured (plan §9.3 Watchdog).
//!
//! | REPORT field | how it is measured |
//! |---|---|
//! | `grab_start_delay_ns` | per camera: the first `GetNextImage` *call* after the last `ActionCommand`, minus the instant just before that command: the time the camera streamed with no grab thread draining its stream buffers. Rust-only; it must stay far below `StreamBufferCount` frame periods plus the 250 ms action delay |
//! | `first_frame_latency_ns` | per camera: the first `GetNextImage` return after the last `ActionCommand`, minus the instant just before that command was executed (as `pyspin_guard.first_frame_latency_ns`) |
//! | `tl_stream_delta` | per camera: TL-stream counters right after `BeginAcquisition` and at the first camera access after the camera's grab thread ended (where the engine reads its own `camera_stream_stats`), else just before `EndAcquisition` |
//! | `discovery_calls_during_recording` | updating camera-list calls that reached the real backend while any camera was streaming |
//! | `metrics.grab_service_ms` | `GetNextImage` return to `Release`, per frame |
//! | `metrics.grab_gap_periods` | interval between consecutive `GetNextImage` returns of a camera, in frame periods of its lane |
//! | `metrics.lane_lag_s` | `Release` of a complete frame to its `push_frame` at the encoder sink, paired in order |
//! | `metrics.aligner_row_latency_ms` | the last `Release` among the frames of a row to the row's progress update, paired in order |
//! | `metrics.recorder_overflow_drops` | complete frames grabbed that never reached the lane's sink, minus the engine's `sink_dropped` |
//!
//! The two "paired in order" figures assume that the lane and the aligner
//! see every complete frame once and in order. A trial with refused frames
//! or placeholder rows makes them too large, never too small; such a trial
//! fails its gates on the drop counters anyway.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use serde_json::{json, Map, Value};

/// The TL-stream counters sampled around a trial (host-side reads).
pub const TL_STREAM_COUNTERS: [&str; 6] = [
    "StreamMissedPacketCount",
    "StreamLostFrameCount",
    "StreamDroppedFrameCount",
    "StreamIncompleteFrameCount",
    "StreamPacketResendRequestCount",
    "StreamPacketResendRequestedPacketCount",
];
/// The TL-stream nodes recorded once per trial (`stream_buffer`).
pub const STREAM_BUFFER_NODES: [&str; 4] =
    ["StreamBufferCountMode", "StreamBufferCountManual", "StreamBufferCountResult", "StreamBufferHandlingMode"];
/// The camera-nodemap counter of `bench.TL_ZERO` that this module does not
/// read (it would be a GVCP read): its delta is the engine's own, copied
/// from the sidecar's `camera_stream_stats` ([`Meter::merge_sidecar_stats`]).
pub const SIDECAR_COUNTERS: [&str; 2] = ["TransferQueueOverflowCount", "StreamDroppedFrameCount"];
/// The counter behind `packet_resend_delta`.
pub const RESEND_COUNTER: &str = "StreamPacketResendRequestCount";

/// Samples kept per series (about 10 h of one camera at 29 fps).
const SERIES_CAP: usize = 1 << 20;
/// Pending pairings kept per camera.
const FIFO_CAP: usize = 1 << 14;

/// A series of durations, in units of 100 ns.
#[derive(Debug, Default, Clone)]
struct Series {
    samples: Vec<u32>,
    /// Samples not kept because the series was full.
    overflow: u64,
}

impl Series {
    fn push_ns(&mut self, ns: u128) {
        if self.samples.len() >= SERIES_CAP {
            self.overflow += 1;
            return;
        }
        self.samples.push(u32::try_from(ns / 100).unwrap_or(u32::MAX));
    }
}

/// Nearest-rank quantile of sorted samples, in units of 100 ns.
fn quantile(sorted: &[u32], q: f64) -> Option<u32> {
    if sorted.is_empty() {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let rank = (q * sorted.len() as f64).ceil() as usize;
    Some(sorted[rank.clamp(1, sorted.len()) - 1])
}

/// `{n, p50, p99, p999, max}` of `samples` (units of 100 ns) scaled by
/// `unit_per_100ns`; `null` values when there is no sample.
fn summary(samples: &mut [u32], unit_per_100ns: f64) -> Value {
    samples.sort_unstable();
    let scaled = |value: Option<u32>| value.map(|v| f64::from(v) * unit_per_100ns);
    json!({
        "n": samples.len(),
        "p50": scaled(quantile(samples, 0.5)),
        "p99": scaled(quantile(samples, 0.99)),
        "p999": scaled(quantile(samples, 0.999)),
        "max": scaled(samples.last().copied()),
    })
}

/// What the capacity check assigned to a lane, and its geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneInfo {
    /// `nvenc:<gpu>` or `cpu`: the encoder the capacity check assigned.
    pub assigned_encoder: String,
    /// The codec.
    pub codec: String,
    /// The lane's frame rate (the camera's `AcquisitionFrameRate`).
    pub fps: f64,
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// The GenICam pixel format.
    pub pixel_format: String,
}

#[derive(Default)]
struct CamState {
    streaming: bool,
    tl_begin: BTreeMap<String, i64>,
    tl_end: Option<BTreeMap<String, i64>>,
    /// Where the end sample was taken: `grab_end` or `end_acquisition`.
    tl_end_at: Option<&'static str>,
    grab_ended: Option<Instant>,
    /// Grab end to end sample.
    end_sample_delay_ns: Option<u128>,
    stream_buffer: Map<String, Value>,
    first_frame_ns: Option<u64>,
    /// The last `ActionCommand` to the first `GetNextImage` *call*.
    grab_start_ns: Option<u64>,
    last_return: Option<Instant>,
    returned: u64,
    complete: u64,
    incomplete: u64,
    service: Series,
    gap: Series,
    lag: Series,
    row_fifo: VecDeque<Instant>,
    lane_fifo: VecDeque<Instant>,
    fifo_overflow: u64,
    lane: Option<LaneInfo>,
    sink_frames: u64,
    sink_placeholders: u64,
}

impl CamState {
    fn reset_trial(&mut self) {
        let lane = self.lane.take();
        *self = Self { lane, ..Self::default() };
    }
}

/// The measurements of one camera.
pub struct CamMeter {
    serial: String,
    synthetic: bool,
    /// The grab thread ended and the TL-stream end sample is still to take.
    end_due: AtomicBool,
    state: Mutex<CamState>,
}

impl std::fmt::Debug for CamMeter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CamMeter").field("serial", &self.serial).field("synthetic", &self.synthetic).finish()
    }
}

fn push_capped(fifo: &mut VecDeque<Instant>, at: Instant, overflow: &mut u64) {
    if fifo.len() >= FIFO_CAP {
        fifo.pop_front();
        *overflow += 1;
    }
    fifo.push_back(at);
}

impl CamMeter {
    /// The camera's serial.
    pub fn serial(&self) -> &str {
        &self.serial
    }

    /// A SynthSpin lane, not a camera.
    pub fn synthetic(&self) -> bool {
        self.synthetic
    }

    /// The grab thread is about to call `GetNextImage`. Only the first call
    /// after the last action command is kept: how long the camera streamed
    /// into its stream buffers with nobody draining them (the start stall).
    pub fn called(&self, action_ns: u64, now_ns: u64) {
        let mut state = self.state.lock();
        if state.grab_start_ns.is_none() && action_ns != 0 {
            state.grab_start_ns = Some(now_ns.saturating_sub(action_ns));
        }
    }

    /// `GetNextImage` returned an image at `now`. `action_ns` is the meter's
    /// last action instant (0: none), `now_ns` the same clock at `now`.
    pub fn returned(&self, now: Instant, action_ns: u64, now_ns: u64) {
        let mut state = self.state.lock();
        if let Some(last) = state.last_return {
            state.gap.push_ns(now.saturating_duration_since(last).as_nanos());
        }
        state.last_return = Some(now);
        state.returned += 1;
        if state.first_frame_ns.is_none() && action_ns != 0 {
            state.first_frame_ns = Some(now_ns.saturating_sub(action_ns));
        }
    }

    /// The image returned at `returned_at` was released at `now`.
    /// `complete` is what the engine's `IsIncomplete()` said (`None`: not
    /// asked).
    pub fn released(&self, returned_at: Instant, now: Instant, complete: Option<bool>) {
        let mut guard = self.state.lock();
        let state = &mut *guard;
        state.service.push_ns(now.saturating_duration_since(returned_at).as_nanos());
        if complete == Some(false) {
            state.incomplete += 1;
            return;
        }
        state.complete += 1;
        push_capped(&mut state.row_fifo, now, &mut state.fifo_overflow);
        push_capped(&mut state.lane_fifo, now, &mut state.fifo_overflow);
    }

    /// The camera's grab thread dropped its stream handle.
    pub fn grab_ended(&self) {
        let mut state = self.state.lock();
        if state.streaming && state.tl_end.is_none() {
            state.grab_ended = Some(Instant::now());
            self.end_due.store(true, Ordering::Release);
        }
    }

    /// Whether the end sample is due; clears the flag.
    pub fn take_end_due(&self) -> bool {
        self.end_due.load(Ordering::Relaxed) && self.end_due.swap(false, Ordering::AcqRel)
    }

    /// Whether the end sample of this acquisition is still missing.
    pub fn needs_end_sample(&self) -> bool {
        let state = self.state.lock();
        state.streaming && state.tl_end.is_none()
    }

    /// Store the TL-stream end sample taken at `at` (`grab_end` or
    /// `end_acquisition`).
    pub fn end_sample(&self, counters: BTreeMap<String, i64>, at: &'static str) {
        let mut state = self.state.lock();
        if state.tl_end.is_some() {
            return;
        }
        state.end_sample_delay_ns = state.grab_ended.map(|ended| ended.elapsed().as_nanos());
        state.tl_end = Some(counters);
        state.tl_end_at = Some(at);
        self.end_due.store(false, Ordering::Release);
    }

    /// The lane's sink was opened.
    pub fn set_lane(&self, lane: LaneInfo) {
        self.state.lock().lane = Some(lane);
    }

    /// The sink's `begin_trial`: the pairing queue of the lane starts empty.
    pub fn sink_begin(&self) {
        let mut state = self.state.lock();
        state.sink_frames = 0;
        state.sink_placeholders = 0;
    }

    /// A real frame reached the sink.
    pub fn sink_frame(&self, now: Instant) {
        let mut state = self.state.lock();
        state.sink_frames += 1;
        if let Some(released) = state.lane_fifo.pop_front() {
            state.lag.push_ns(now.saturating_duration_since(released).as_nanos());
        }
    }

    /// Placeholders reached the sink.
    pub fn sink_placeholders(&self, count: u32) {
        self.state.lock().sink_placeholders += u64::from(count);
    }
}

#[derive(Default)]
struct RowState {
    latency: Series,
    rows: u64,
}

/// The measurements of one run. Cheap to share; every method takes `&self`.
pub struct Meter {
    epoch: Instant,
    cams: Mutex<BTreeMap<String, Arc<CamMeter>>>,
    synth: Mutex<std::collections::BTreeSet<String>>,
    /// Serializes the 0 → 1 transition of `streaming`.
    trial: Mutex<()>,
    streaming: AtomicUsize,
    trials: AtomicU64,
    /// Nanoseconds since `epoch` just before the last `ActionCommand`; 0: none.
    action_ns: AtomicU64,
    discovery_total: AtomicU64,
    discovery_during: AtomicU64,
    rows: Mutex<RowState>,
    affinity_due: AtomicBool,
    task_affinity: Mutex<Option<Value>>,
    sessions_opened: AtomicU64,
    sidecar_stats: Mutex<BTreeMap<String, BTreeMap<String, i64>>>,
}

impl std::fmt::Debug for Meter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Meter").field("streaming", &self.streaming.load(Ordering::Relaxed)).finish_non_exhaustive()
    }
}

impl Default for Meter {
    fn default() -> Self {
        Self {
            epoch: Instant::now(),
            cams: Mutex::default(),
            synth: Mutex::default(),
            trial: Mutex::default(),
            streaming: AtomicUsize::new(0),
            trials: AtomicU64::new(0),
            action_ns: AtomicU64::new(0),
            discovery_total: AtomicU64::new(0),
            discovery_during: AtomicU64::new(0),
            rows: Mutex::default(),
            affinity_due: AtomicBool::new(false),
            task_affinity: Mutex::default(),
            sessions_opened: AtomicU64::new(0),
            sidecar_stats: Mutex::default(),
        }
    }
}

impl Meter {
    /// A meter with no measurements.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Declare the serials of the SynthSpin lanes.
    pub fn set_synthetic<I, S>(&self, serials: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        *self.synth.lock() = serials.into_iter().map(Into::into).collect();
    }

    /// The meter of the camera `serial`.
    pub fn cam(&self, serial: &str) -> Arc<CamMeter> {
        let mut cams = self.cams.lock();
        if let Some(cam) = cams.get(serial) {
            return Arc::clone(cam);
        }
        let cam = Arc::new(CamMeter {
            serial: serial.to_owned(),
            synthetic: self.synth.lock().contains(serial),
            end_due: AtomicBool::new(false),
            state: Mutex::default(),
        });
        cams.insert(serial.to_owned(), Arc::clone(&cam));
        cam
    }

    /// The serials measured so far, sorted.
    pub fn serials(&self) -> Vec<String> {
        self.cams.lock().keys().cloned().collect()
    }

    fn now_ns(&self, now: Instant) -> u64 {
        // 0 means "no action yet", so the clock starts at 1.
        u64::try_from(now.saturating_duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX).max(1)
    }

    /// `(action instant, now)` on the meter's clock, for [`CamMeter::returned`].
    pub fn clock(&self, now: Instant) -> (u64, u64) {
        (self.action_ns.load(Ordering::Acquire), self.now_ns(now))
    }

    /// `BeginAcquisition` succeeded on `cam`: its trial state starts from the
    /// TL-stream baseline `counters`. The first camera of a trial also resets
    /// the run-wide trial state.
    pub fn begin_acquisition(&self, cam: &CamMeter, counters: BTreeMap<String, i64>, buffer: Map<String, Value>) {
        {
            let _first = self.trial.lock();
            if self.streaming.fetch_add(1, Ordering::AcqRel) == 0 {
                self.trials.fetch_add(1, Ordering::AcqRel);
                self.action_ns.store(0, Ordering::Release);
                self.discovery_during.store(0, Ordering::Release);
                *self.rows.lock() = RowState::default();
                self.sidecar_stats.lock().clear();
                *self.task_affinity.lock() = None;
                self.affinity_due.store(true, Ordering::Release);
                // A camera of an earlier trial that is not part of this one
                // must not report that trial's figures.
                for other in self.cams.lock().values() {
                    let mut state = other.state.lock();
                    if !state.streaming {
                        state.reset_trial();
                    }
                }
            }
        }
        cam.end_due.store(false, Ordering::Release);
        let mut state = cam.state.lock();
        state.reset_trial();
        state.streaming = true;
        state.tl_begin = counters;
        state.stream_buffer = buffer;
    }

    /// `EndAcquisition` was called on `cam`.
    pub fn end_acquisition(&self, cam: &CamMeter) {
        let mut state = cam.state.lock();
        if state.streaming {
            state.streaming = false;
            drop(state);
            // Paired with the `fetch_add` of the `begin_acquisition` that set the flag.
            self.streaming.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// The interface's `ActionCommand` is about to be executed.
    pub fn action(&self) {
        self.action_ns.store(self.now_ns(Instant::now()), Ordering::Release);
        for cam in self.cams.lock().values() {
            let mut state = cam.state.lock();
            state.first_frame_ns = None;
            state.grab_start_ns = None;
        }
    }

    /// A camera-list call reached the real backend. `updating`: it was a
    /// discovery (an update flag was set).
    pub fn discovery(&self, updating: bool) {
        if !updating {
            return;
        }
        self.discovery_total.fetch_add(1, Ordering::AcqRel);
        if self.streaming.load(Ordering::Acquire) > 0 {
            self.discovery_during.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// A synchronised row was published (one progress update per row).
    pub fn row(&self) {
        let now = Instant::now();
        let cams: Vec<Arc<CamMeter>> = self.cams.lock().values().cloned().collect();
        let last = cams.iter().filter_map(|cam| cam.state.lock().row_fifo.pop_front()).max();
        let mut rows = self.rows.lock();
        rows.rows += 1;
        if let Some(last) = last {
            rows.latency.push_ns(now.saturating_duration_since(last).as_nanos());
        }
    }

    /// The encoder sessions the pool reported as newly held by a lane open.
    pub fn sessions_opened(&self, count: u32) {
        self.sessions_opened.fetch_add(u64::from(count), Ordering::AcqRel);
    }

    /// Sample the CPU affinity of every thread of this process once per
    /// trial, from a thread that is not on a hot path (the runner's stop
    /// watch calls this on every poll). It waits for the first row, so that
    /// every thread of the trial exists.
    pub fn poll(&self) {
        if self.rows.lock().rows == 0 || !self.affinity_due.swap(false, Ordering::AcqRel) {
            return;
        }
        *self.task_affinity.lock() = Some(task_affinity());
    }

    /// Copy the engine's own stream-stat deltas from the final sidecar of the
    /// trial (`camera_stream_stats`), for the counters this module does not
    /// read ([`SIDECAR_COUNTERS`]).
    pub fn merge_sidecar_stats(&self, sidecar: &Value) {
        let Some(stats) = sidecar.get("camera_stream_stats").and_then(Value::as_object) else { return };
        let mut merged = self.sidecar_stats.lock();
        for (serial, counters) in stats {
            for name in SIDECAR_COUNTERS {
                if let Some(value) = counters.get(name).and_then(Value::as_i64) {
                    merged.entry(serial.clone()).or_default().insert(name.to_owned(), value);
                }
            }
        }
    }

    /// The fields of `REPORT.json` for the trial that just ended.
    ///
    /// * `trial_serials`: the cameras of the trial, in the engine's order;
    /// * `sink_dropped`: the engine's per-lane count of frames dropped after
    ///   the lane's video stopped (same order);
    /// * `recorded`: the trial had encoder lanes (a recording, also with
    ///   `--video none`); without lanes the lane figures are `null`;
    /// * `sessions_held`: encoder sessions the pool holds now.
    pub fn report(&self, trial_serials: &[String], sink_dropped: &[u64], recorded: bool, sessions_held: u32) -> Value {
        let cams = self.cams.lock().clone();
        let sidecar = self.sidecar_stats.lock().clone();
        let mut latency = Map::new();
        let mut grab_start = Map::new();
        let mut tl_delta = Map::new();
        let mut tl_sampling = Map::new();
        let mut stream_buffer = Map::new();
        let mut lanes = Vec::new();
        let mut per_camera = Map::new();
        let (mut service, mut gaps, mut lag) = (Vec::new(), Vec::new(), Vec::new());
        let (mut overflow_drops, mut resend_total, mut resend_known) = (0_u64, 0_i64, true);
        let mut resend = Map::new();
        let mut sample_overflow = 0_u64;
        for (index, serial) in trial_serials.iter().enumerate() {
            let Some(cam) = cams.get(serial) else { continue };
            let state = cam.state.lock();
            if let Some(ns) = state.first_frame_ns {
                latency.insert(serial.clone(), json!(ns));
            }
            if let Some(ns) = state.grab_start_ns {
                grab_start.insert(serial.clone(), json!(ns));
            }
            // TL-stream deltas (real cameras and SynthSpin lanes alike; a
            // SynthSpin lane's scripted counters do not follow its pool).
            let mut delta = Map::new();
            if let Some(end) = &state.tl_end {
                for (name, last) in end {
                    if let Some(first) = state.tl_begin.get(name) {
                        delta.insert(name.clone(), json!(last - first));
                    }
                }
            }
            for (name, value) in sidecar.get(serial).into_iter().flatten() {
                delta.entry(name.clone()).or_insert_with(|| json!(value));
            }
            match delta.get(RESEND_COUNTER).and_then(Value::as_i64) {
                Some(value) => {
                    resend_total += value;
                    resend.insert(serial.clone(), json!(value));
                }
                None if cam.synthetic => {}
                None => resend_known = false,
            }
            tl_sampling.insert(
                serial.clone(),
                json!({
                    "end_sample_at": state.tl_end_at,
                    "grab_end_to_end_sample_ms": state.end_sample_delay_ns.map(|ns| ns as f64 / 1e6),
                    "from_sidecar": sidecar.get(serial).map(|m| m.keys().cloned().collect::<Vec<_>>()),
                }),
            );
            tl_delta.insert(serial.clone(), Value::Object(delta));
            stream_buffer.insert(serial.clone(), Value::Object(state.stream_buffer.clone()));

            // Frames that never reached the sink.
            let dropped_after_stop = sink_dropped.get(index).copied().unwrap_or(0);
            let refused =
                recorded.then(|| state.complete.saturating_sub(state.sink_frames).saturating_sub(dropped_after_stop));
            overflow_drops += refused.unwrap_or(0);

            let period_100ns = state.lane.as_ref().filter(|lane| lane.fps > 0.0).map(|lane| 1e7 / lane.fps);
            let mut cam_service = state.service.samples.clone();
            let mut cam_gap = state.gap.samples.clone();
            let mut cam_lag = state.lag.samples.clone();
            sample_overflow += state.service.overflow + state.gap.overflow + state.lag.overflow + state.fifo_overflow;
            per_camera.insert(
                serial.clone(),
                json!({
                    "synthetic": cam.synthetic,
                    "frames_returned": state.returned,
                    "frames_complete": state.complete,
                    "frames_incomplete": state.incomplete,
                    "sink_frames": recorded.then_some(state.sink_frames),
                    "sink_placeholders": recorded.then_some(state.sink_placeholders),
                    "recorder_overflow_drops": refused,
                    "grab_service_ms": summary(&mut cam_service, 1e-4),
                    "grab_gap_ms": summary(&mut cam_gap, 1e-4),
                    "lane_lag_s": summary(&mut cam_lag, 1e-7),
                }),
            );
            service.extend_from_slice(&cam_service);
            lag.extend_from_slice(&cam_lag);
            if let Some(period) = period_100ns {
                // Gaps in thousandths of a frame period of this lane.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                gaps.extend(cam_gap.iter().map(|gap| (f64::from(*gap) / period * 1000.0).round() as u32));
            }
            lanes.push(json!({
                "serial": serial,
                "synthetic": cam.synthetic,
                "assigned_encoder": state.lane.as_ref().map(|l| l.assigned_encoder.clone()),
                "codec": state.lane.as_ref().map(|l| l.codec.clone()),
                "fps": state.lane.as_ref().map(|l| l.fps),
                "width": state.lane.as_ref().map(|l| l.width),
                "height": state.lane.as_ref().map(|l| l.height),
                "pixel_format": state.lane.as_ref().map(|l| l.pixel_format.clone()),
            }));
        }
        let mut row_latency = self.rows.lock().latency.samples.clone();
        let opened = self.sessions_opened.load(Ordering::Acquire);
        let closed = opened.saturating_sub(u64::from(sessions_held));
        let mut gap_summary = summary(&mut gaps, 1e-3);
        gap_summary["unit"] = json!("frame periods of the camera's lane");
        json!({
            "first_frame_latency_ns": latency,
            "grab_start_delay_ns": grab_start,
            "tl_stream_delta": tl_delta,
            "tl_stream_sampling": tl_sampling,
            "discovery_calls_during_recording": self.discovery_during.load(Ordering::Acquire),
            "discovery_calls_total": self.discovery_total.load(Ordering::Acquire),
            "recorder_overflow_drops": recorded.then_some(overflow_drops),
            "packet_resend_delta": resend_known.then_some(resend_total),
            "packet_resend_delta_by_camera": resend,
            "nvenc_sessions": {"opened": opened, "closed": closed},
            "lane_count": recorded.then_some(trial_serials.len()),
            "lanes": if recorded { Value::Array(lanes) } else { Value::Null },
            "stream_buffer": stream_buffer,
            "task_affinity": *self.task_affinity.lock(),
            "metrics": {
                "recorder_overflow_drops": recorded.then_some(overflow_drops),
                "grab_service_ms": summary(&mut service, 1e-4),
                "grab_gap_periods": gap_summary,
                "lane_lag_s": if recorded { summary(&mut lag, 1e-7) } else { Value::Null },
                "aligner_row_latency_ms": summary(&mut row_latency, 1e-4),
                "rows": self.rows.lock().rows,
                "samples_not_kept": sample_overflow,
                "per_camera": per_camera,
            },
        })
    }
}

/// `{thread name: [{tid, cpus_allowed}]}` of this process, from
/// `/proc/self/task` (recorded, not gated: QA §6.4).
pub fn task_affinity() -> Value {
    let mut by_name: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for entry in std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten() {
        let path = entry.path();
        let tid = entry.file_name().to_string_lossy().into_owned();
        let name = std::fs::read_to_string(path.join("comm")).map(|s| s.trim().to_owned()).unwrap_or_default();
        let cpus = std::fs::read_to_string(path.join("status")).ok().and_then(|status| {
            status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:").map(|v| v.trim().to_owned()))
        });
        by_name.entry(name).or_default().push(json!({"tid": tid, "cpus_allowed": cpus}));
    }
    json!(by_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn counters(value: i64) -> BTreeMap<String, i64> {
        TL_STREAM_COUNTERS.iter().map(|name| ((*name).to_owned(), value)).collect()
    }

    #[test]
    fn quantiles_are_nearest_rank() {
        let sorted: Vec<u32> = (1..=100).collect();
        assert_eq!(quantile(&sorted, 0.5), Some(50));
        assert_eq!(quantile(&sorted, 0.99), Some(99));
        assert_eq!(quantile(&sorted, 0.999), Some(100));
        assert_eq!(quantile(&sorted, 0.0), Some(1));
        assert_eq!(quantile(&[], 0.5), None);
        let mut one = vec![70_000_u32];
        let s = summary(&mut one, 1e-4);
        assert_eq!((s["n"].as_u64(), s["p99"].as_f64(), s["max"].as_f64()), (Some(1), Some(7.0), Some(7.0)));
        assert!(summary(&mut [], 1.0)["p99"].is_null());
    }

    #[test]
    fn a_trial_is_measured_from_begin_to_end() {
        let meter = Meter::new();
        meter.set_synthetic(["24100001"]);
        let (a, s) = (meter.cam("24000001"), meter.cam("24100001"));
        assert!(s.synthetic() && !a.synthetic());
        assert!(Arc::ptr_eq(&a, &meter.cam("24000001")));
        a.set_lane(LaneInfo {
            assigned_encoder: "cpu".into(),
            codec: "h265".into(),
            fps: 100.0,
            width: 8,
            height: 4,
            pixel_format: "BayerRG8".into(),
        });

        meter.discovery(true); // before the trial: counted in the total only
        meter.begin_acquisition(&a, counters(5), Map::new());
        meter.begin_acquisition(&s, BTreeMap::new(), Map::new());
        let t0 = Instant::now();
        // A frame before the action command is no start latency.
        let (action, now) = meter.clock(t0);
        a.returned(t0, action, now);
        a.released(t0, t0 + Duration::from_micros(200), Some(true));
        meter.action();
        meter.discovery(true);
        meter.discovery(false);
        let t1 = Instant::now() + Duration::from_millis(10);
        let (action, now) = meter.clock(t1);
        assert_ne!(action, 0);
        a.returned(t1, action, now);
        a.released(t1, t1 + Duration::from_micros(300), Some(true));
        s.returned(t1, action, now);
        s.released(t1, t1, Some(false)); // an incomplete image is not a frame of a row
        a.sink_begin();
        a.sink_frame(t1 + Duration::from_millis(40));
        meter.row();
        meter.poll();

        // The end sample is due once the grab thread is gone, and only once.
        assert!(!a.take_end_due());
        a.grab_ended();
        assert!(a.take_end_due() && !a.take_end_due());
        let mut end = counters(5);
        end.insert("StreamLostFrameCount".into(), 7);
        end.insert(RESEND_COUNTER.into(), 9);
        a.end_sample(end, "grab_end");
        a.end_sample(counters(99), "end_acquisition"); // the first sample stands
        assert!(!a.needs_end_sample());
        meter.end_acquisition(&a);
        meter.end_acquisition(&s);
        meter.end_acquisition(&s); // not counted twice
        meter.discovery(true); // after the trial

        meter.merge_sidecar_stats(&json!({"camera_stream_stats": {"24000001": {"TransferQueueOverflowCount": 0}}}));
        let serials = ["24000001".to_owned(), "24100001".to_owned()];
        let report = meter.report(&serials, &[0, 0], true, 0);
        assert_eq!(report["discovery_calls_during_recording"], 1, "{report:#}");
        assert_eq!(report["discovery_calls_total"], 3);
        let latency = report["first_frame_latency_ns"]["24000001"].as_u64().unwrap();
        assert!(latency >= 9_000_000, "{latency}");
        let delta = &report["tl_stream_delta"]["24000001"];
        assert_eq!(delta["StreamLostFrameCount"], 2);
        assert_eq!(delta["StreamMissedPacketCount"], 0);
        assert_eq!(delta["TransferQueueOverflowCount"], 0, "copied from the sidecar");
        assert_eq!(report["tl_stream_sampling"]["24000001"]["end_sample_at"], "grab_end");
        assert_eq!(report["packet_resend_delta"], 4);
        assert_eq!(report["lane_count"], 2);
        assert_eq!(report["nvenc_sessions"], json!({"opened": 0, "closed": 0}));
        // Two complete frames, one reached the sink: one refused.
        assert_eq!(report["recorder_overflow_drops"], 1);
        assert_eq!(report["metrics"]["per_camera"]["24100001"]["frames_incomplete"], 1);
        let metrics = &report["metrics"];
        assert_eq!(metrics["grab_service_ms"]["n"], 3);
        assert!((metrics["grab_service_ms"]["max"].as_f64().unwrap() - 0.3).abs() < 1e-9);
        // One gap of camera A, about one 10 ms period of its 100 fps lane.
        assert_eq!(metrics["grab_gap_periods"]["n"], 1);
        assert!(metrics["grab_gap_periods"]["max"].as_f64().unwrap() >= 1.0);
        assert_eq!(metrics["lane_lag_s"]["n"], 1);
        assert_eq!(metrics["aligner_row_latency_ms"]["n"], 1);
        assert_eq!(metrics["rows"], 1);
        assert!(report["task_affinity"].is_object(), "sampled by poll() after the first row");

        // Without lanes the lane figures are null, not zero.
        let bare = meter.report(&serials, &[], false, 0);
        assert!(bare["recorder_overflow_drops"].is_null() && bare["lane_count"].is_null());

        // The next trial starts clean.
        meter.begin_acquisition(&a, counters(0), Map::new());
        let again = meter.report(&serials[..1], &[0], true, 0);
        assert!(again["first_frame_latency_ns"].as_object().unwrap().is_empty());
        assert_eq!(again["discovery_calls_during_recording"], 0);
        assert_eq!(again["metrics"]["grab_service_ms"]["n"], 0);
        assert_eq!(again["lanes"][0]["codec"], "h265", "the lane assignment outlives a trial");
    }

    #[test]
    fn nvenc_sessions_balance_against_the_pool() {
        let meter = Meter::new();
        meter.sessions_opened(3);
        let report = meter.report(&[], &[], true, 1);
        assert_eq!(report["nvenc_sessions"], json!({"opened": 3, "closed": 2}));
    }
}
