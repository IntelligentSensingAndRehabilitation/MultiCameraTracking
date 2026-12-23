//! The acquisition engine (WP24): `FlirRecorder` as one object behind
//! [`EngineHandle`], orchestrating configure ([`crate::configure`]), the grab
//! loops ([`crate::grab`]), the aligner ([`crate::aligner`]), the JSON writer
//! ([`crate::sidecar`]), the encoder lanes (`encoder::EncoderSink`), teardown
//! ([`crate::teardown`]) and the maintenance flows ([`crate::maintenance`]).
//!
//! # A trial (`start_acquisition`, plan §4.2 / §7.5 / §7.7, `start_order=python`)
//!
//! [`Engine::run_trial`] performs Python's statements in Python's order
//! (`fra:1508-2241`), so the node-op sub-log of a start and a teardown equals
//! the oracle's:
//!
//! 1. clear the stop latches (K31 fix), status `Recording`, clear the
//!    diagnostics de-duplication;
//! 2. drop dead camera handles (`camera_handle_invalid`); none left is a
//!    `RuntimeError`;
//! 3. config metadata and the `[config_hash]` line; `max_frames` becomes
//!    `video_segment_len`;
//! 4. `trial_epoch += 1`; the arenas are made idle; the metadata and JSON
//!    channels get the buffer mode's capacity;
//! 5. the per-camera reads of the queue dicts and, when recording, of the
//!    writer threads (`DeviceSerialNumber`, `PixelFormat`,
//!    `AcquisitionFrameRate`); one encoder lane per camera;
//! 6. `BeginAcquisition` on every camera in parallel;
//! 7. the rate prints, the Line2 / serial-queue setup, the timestamp latch
//!    and the scheduled action command;
//! 8. the stream-stats baseline and, at diagnostics level >= 1, the PTP
//!    offsets, temperatures and the system monitor;
//! 9. one `grab-{serial}` thread per camera, the `aligner` thread, the
//!    `json-writer` thread and one `enc-{serial}` thread per lane;
//! 10. teardown (module docs of [`crate::teardown`]), status `Idle`.
//!
//! # Deviations from Python, by ledger id
//!
//! * **DV1**: zero synced rows give no sidecar and `records = []`.
//! * **DV2**: in continuous mode, when a stop arrives and the aligner has
//!   already exited (K6/K46), the stop handler performs `set_stop_frame(10)`
//!   itself with the aligner's final `frame_counter`
//!   ([`Engine::stop_acquisition`]). Healthy cameras are never stopped early.
//! * **DV14b** (D12 provisional): teardown on a dead camera is guarded.
//! * **DV19** (D16 provisional): a sidecar I/O error ends the JSON writer,
//!   the trial still tears down and reaches `Idle`, and the error is the
//!   trial's failure ([`TrialOutcome::failure`]) next to the records that
//!   were complete. A video I/O or encoder error stops that lane's video
//!   only.
//! * **DV23**: `records` is unbounded.
//! * **DV25**: a stop with a silent camera ends through the aligner's
//!   stop-liveness window and that camera's abort.
//!
//! # Seams
//!
//! Everything the engine does not own is injected through [`EngineDeps`]:
//! the SDK ([`spin_api::SpinApi`], through a factory because `close` and
//! `reset_cameras` take new system references), the scheduling seam
//! ([`SchedSource`]: [`crate::sched::LiveSched`] in production, a trace
//! replay in tests), the encoder ([`encoder::sink::SinkFactory`]), the
//! clock, the console, the status bus, the memory probe, the system monitor
//! ([`MonitorFactory`]) and the host network ([`NetEnv`]).
//!
//! # First-pass scope (plan §14)
//!
//! Not built here, with the extension point named: thread affinity (X8:
//! threads are named and niced only), quarantine of a camera whose grab
//! thread was left behind ([`crate::types::Quarantine`]; the engine only
//! latches [`NeedsRestart`]), the lane runtime of WP26 (the private
//! `run_lane` consumer is the seam: one bounded channel per camera feeding an
//! `EncoderSink`), `start_order=early`, and the post-`Idle` `fdatasync` (X9).

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use encoder::capacity::Host;
use encoder::sink::{
    EncoderSink, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkFactory, TrialEnd,
};
use parking_lot::{Mutex, RwLock};
use pycompat::pyjson::PyValue;
use spin_api::policy::{Activity, SafetyPolicy};
use spin_api::{
    Discover, GrabTimeout, InterfaceOps, Node, NodeMap, NodeValue, RawCamera, SimpleCamOps,
    SpinApi, SpinError, SpinResult,
};

use crate::aligner::{
    self, Aligner, AlignerConfig, AlignerDeps, AlignerEnd, AlignerState, BusProgress,
    NoPreviewSlots, PreviewSlots, SlotPreview, SnapshotSource, TimespreadAlerts, CLEANUP_FRAMES,
    DEFAULT_STOP_LIVENESS,
};
use crate::buffers::{BufferParams, MemoryProbe, RigBuffers};
use crate::camera_status::{
    self, offsets_to_py, read_float, read_int, read_serial, read_str, stream_stats_delta,
    temperatures_to_py,
};
use crate::clock::Clock;
use crate::config::{new_salt, AcquisitionSettings, CameraConfig};
use crate::config_meta::{prepare_config_metadata, MetadataInputs, SystemInfo};
use crate::configure::{configure_cameras, ConfigureContext, RigState};
use crate::console::{line, Console};
use crate::diag::{log_rust_only, DiagnosticsOnce, UNKNOWN_SERIAL};
use crate::engine_handle::{
    CameraStatus, ConfigureRequest, DiagLevel, EngineError, EngineHandle, ForceIpOutcome,
    ForceIpRequest, PreviewSink, StatusBus, SyncValidation, TrialRecord, TrialRequest,
};
use crate::errors;
use crate::grab::{
    self, run_grab, spawn_grab, GrabConfig, GrabCtx, GrabExit, GrabFaults, GrabParts,
    GrabRecording, GrabReport, TrialShared,
};
use crate::maintenance::{self, NetEnv};
use crate::sched::{
    meta_capacity, CamIdx, ErrorCounters, JsonChannel, JsonItem, LateKey, LiveSched, MetaChannel,
    RecordOptions, Sched, SchedValue, StopClearSite, Trace, TrialSetup,
};
use crate::sidecar::{
    FrameSkipEvent, LiveState, PtpJumpEvent, SegmentNames, SidecarConfig, Writer,
};
use crate::status::{EngineStatus, NeedsRestart, StatusReporter, StatusRollbackGuard};
use crate::teardown::{
    join_lanes, lane_end_reads, lights_off_after_failure, stop_cameras, wait_for_trial, JoinBounds,
    LaneJoin, LaneProgress, LateValues, TrialWatch,
};
use crate::types::{BufferMode, CamAbort, HardAbort, LaneItem, RawPixelFormat, SegTag, TrialEpoch};

/// How long one attempt to put the end marker on the JSON channel waits.
const JSON_END_POLL: Duration = Duration::from_millis(100);

/// How often an idle lane thread looks at its truncate flag.
const LANE_POLL: Duration = Duration::from_millis(100);

// ---------------------------------------------------------------------------
// Seams
// ---------------------------------------------------------------------------

/// Where the engine gets the scheduling seam of a trial.
///
/// Production uses [`LiveSchedSource`]. A replay test hands out a
/// [`crate::sched::ReplaySched`] built from an oracle trace, so the whole
/// engine consumes the recorded interleaving.
pub trait SchedSource: Send + Sync {
    /// Clear the stop latches (`stop_frame_set`, `stop_recording`).
    fn stop_clear(&self, site: StopClearSite);

    /// `stop_recording.set()`. Valid with and without a trial (K31: a stop
    /// without a trial is cleared by the next start).
    fn stop_request(&self);

    /// Install the channels of a new trial and return its scheduler. Called
    /// before any thread of the trial exists.
    fn begin_trial(&self, setup: TrialSetup) -> Arc<dyn Sched>;

    /// Remove the trial's channels. Called after every thread of the trial
    /// was joined or given up on.
    fn end_trial(&self);

    /// Whether a stop request is latched, read without recording anything.
    /// A replay source keeps the default (`false`): its stops come from the
    /// trace.
    fn stop_pending(&self) -> bool {
        false
    }
}

/// [`SchedSource`] over one [`LiveSched`], whose stop latches persist across
/// trials as Python's `threading.Event`s do.
pub struct LiveSchedSource {
    sched: Arc<LiveSched>,
    record: Mutex<Option<RecordOptions>>,
    last_trace: Mutex<Option<Trace>>,
}

impl LiveSchedSource {
    /// A source on a new [`LiveSched`] that reads time from `clock`.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            sched: Arc::new(LiveSched::new(clock)),
            record: Mutex::new(None),
            last_trace: Mutex::new(None),
        }
    }

    /// Record a [`Trace`] of every following trial (self-replay); `None`
    /// turns recording off.
    pub fn set_recording(&self, options: Option<RecordOptions>) {
        *self.record.lock() = options;
    }

    /// The trace of the last recorded trial.
    pub fn take_trace(&self) -> Option<Trace> {
        self.last_trace.lock().take()
    }
}

impl std::fmt::Debug for LiveSchedSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveSchedSource").finish_non_exhaustive()
    }
}

impl SchedSource for LiveSchedSource {
    fn stop_clear(&self, site: StopClearSite) {
        self.sched.stop_clear(site);
    }

    fn stop_request(&self) {
        self.sched.stop_request();
    }

    fn stop_pending(&self) -> bool {
        self.sched.stop_pending()
    }

    fn begin_trial(&self, mut setup: TrialSetup) -> Arc<dyn Sched> {
        setup.record = self.record.lock().clone();
        self.sched.begin_trial(setup);
        Arc::clone(&self.sched) as Arc<dyn Sched>
    }

    fn end_trial(&self) {
        if let Some(trace) = self.sched.end_trial() {
            *self.last_trace.lock() = Some(trace);
        }
    }
}

/// The system monitor of one trial (`SystemMonitor`, diagnostics level >= 1).
pub trait TrialMonitor: Send + Sync {
    /// `get_latest_snapshot()`.
    fn latest_snapshot(&self) -> Option<SchedValue>;

    /// `stop()` then `get_snapshots()`.
    fn stop(&self) -> Vec<SchedValue>;
}

/// Starts the system monitor of a trial.
pub trait MonitorFactory: Send + Sync {
    /// `iface = nic_interface or detect_network_interface()`; with an
    /// interface, a started monitor (interval 10 s); without one, `None`.
    fn start(
        &self,
        nic_interface: Option<&str>,
        disk_device: Option<&str>,
    ) -> Option<Arc<dyn TrialMonitor>>;
}

/// No system monitor: trials have no `system_snapshots`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoMonitors;

impl MonitorFactory for NoMonitors {
    fn start(&self, _nic: Option<&str>, _disk: Option<&str>) -> Option<Arc<dyn TrialMonitor>> {
        None
    }
}

/// The host's monitor (`sysmon::monitor::SystemMonitor`): NIC, CPU and disk
/// counters sampled every 10 s on its own thread.
pub struct SysmonMonitors {
    clock: Arc<dyn Clock>,
}

impl SysmonMonitors {
    /// Monitors that read the monotonic clock from `clock`.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self { clock }
    }
}

impl std::fmt::Debug for SysmonMonitors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SysmonMonitors").finish_non_exhaustive()
    }
}

struct SysmonTrialMonitor(Mutex<sysmon::monitor::SystemMonitor>);

/// A monitor value as a trace value. Counters beyond `i64` saturate; no
/// kernel counter of a recording session reaches that.
fn sysmon_value(value: &sysmon::monitor::Value) -> SchedValue {
    use sysmon::monitor::Value;
    match value {
        Value::Float(v) => SchedValue::Float(*v),
        Value::Int(v) => SchedValue::Int(v.to_i128().map_or(i64::MAX, |wide| {
            i64::try_from(wide).unwrap_or(if wide < 0 { i64::MIN } else { i64::MAX })
        })),
        Value::Dict(items) => SchedValue::Dict(
            items.iter().map(|(key, value)| ((*key).to_owned(), sysmon_value(value))).collect(),
        ),
    }
}

impl TrialMonitor for SysmonTrialMonitor {
    fn latest_snapshot(&self) -> Option<SchedValue> {
        self.0.lock().latest_snapshot().map(|snapshot| sysmon_value(&snapshot.to_value()))
    }

    fn stop(&self) -> Vec<SchedValue> {
        let mut monitor = self.0.lock();
        monitor.stop();
        monitor.snapshots().iter().map(|snapshot| sysmon_value(&snapshot.to_value())).collect()
    }
}

impl MonitorFactory for SysmonMonitors {
    fn start(
        &self,
        nic_interface: Option<&str>,
        disk_device: Option<&str>,
    ) -> Option<Arc<dyn TrialMonitor>> {
        use sysmon::detect::{select_interface, NicSelection};
        use sysmon::monitor::{HostClock, MonitorConfig, RealFs, SystemMonitor};

        let selection = match nic_interface.filter(|name| !name.is_empty()) {
            Some(name) => NicSelection::Configured(name.to_owned()),
            None => NicSelection::Autodetect,
        };
        let interface = match select_interface(&selection, &RealFs, Path::new("/sys/class/net")) {
            Ok(Some(interface)) => interface,
            Ok(None) => return None,
            Err(error) => {
                log_rust_only(DiagLevel::Warn, "system_monitor_detect", None, &error.to_string());
                return None;
            }
        };
        let mut config = MonitorConfig::new(interface);
        config.disk_device = disk_device.map(str::to_owned);
        let clock = Arc::clone(&self.clock);
        let mut monitor = SystemMonitor::new(config, Arc::new(HostClock::new(move || clock.monotonic())));
        if let Err(error) = monitor.start() {
            log_rust_only(DiagLevel::Warn, "system_monitor_start", None, &error.to_string());
            return None;
        }
        Some(Arc::new(SysmonTrialMonitor(Mutex::new(monitor))))
    }
}

struct MonitorSnapshots(Arc<dyn TrialMonitor>);

impl SnapshotSource for MonitorSnapshots {
    fn latest_snapshot(&self) -> Option<SchedValue> {
        self.0.latest_snapshot()
    }
}

/// The preview slots of the server (DV13): the grab threads store the latest
/// frame of each camera through `tap`, the aligner reads them through
/// `slots`. Without a bridge a preview trial runs but shows nothing.
#[derive(Clone)]
pub struct PreviewBridge {
    /// The grab threads' side.
    pub tap: Arc<dyn grab::PreviewTap>,
    /// The aligner's side.
    pub slots: Arc<dyn PreviewSlots>,
}

/// Fault injection into the grab threads of the following trials (the
/// oracle harness's `acq_put_raise` and `release_raise`, and injected panics
/// of the exit-path tests). Production has none.
pub trait GrabFaultPlan: Send + Sync {
    /// The faults of one camera's grab thread, or `None` for none.
    fn faults(&self, cam: CamIdx, serial: &str) -> Option<Box<dyn GrabFaults>>;
}

struct PlannedFaults(Option<Box<dyn GrabFaults>>);

impl GrabFaults for PlannedFaults {
    fn before_meta_send(&mut self, frame_id: i64) -> Result<(), String> {
        self.0.as_mut().map_or(Ok(()), |faults| faults.before_meta_send(frame_id))
    }

    fn after_release(&mut self, frame_id: Option<i64>) -> Option<String> {
        self.0.as_mut().and_then(|faults| faults.after_release(frame_id))
    }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/// Tunables of the engine. The defaults are the production values.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    /// `buffers.mode` (plan §4.4).
    pub buffer_mode: BufferMode,
    /// The arena sizing parameters.
    pub buffer_params: BufferParams,
    /// `meta_capacity_s`: the production metadata-channel capacity (DV26).
    pub meta_capacity_s: f64,
    /// The aligner's stop-liveness window (DV25).
    pub stop_liveness: Duration,
    /// The image wait of the grab loops (DV3).
    pub grab_timeout: GrabTimeout,
    /// `system_info` of the sidecar; `None` reads the running host.
    pub system_info: Option<SystemInfo>,
    /// The pause of `reset_cameras` between the resets and the reconfigure.
    pub reset_settle: Duration,
    /// The pause of `reset_cameras` after the `Resetting` status.
    pub reset_status_pause: Duration,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            buffer_mode: BufferMode::default(),
            buffer_params: BufferParams::default(),
            meta_capacity_s: 3600.0,
            stop_liveness: DEFAULT_STOP_LIVENESS,
            grab_timeout: GrabTimeout::ENGINE,
            system_info: None,
            reset_settle: Duration::from_secs(15),
            reset_status_pause: Duration::from_millis(100),
        }
    }
}

/// A new reference to the SDK's system singleton
/// (`PySpin.System.GetInstance()`).
pub type SpinFactory<S> = Arc<dyn Fn() -> SpinResult<S> + Send + Sync>;

/// Everything the engine is given.
pub struct EngineDeps<S: SpinApi> {
    /// Takes a system reference.
    pub spin: SpinFactory<S>,
    /// Status and diagnostics out.
    pub bus: Arc<dyn StatusBus>,
    /// Python's stdout.
    pub console: Arc<dyn Console>,
    /// Time and sleeping.
    pub clock: Arc<dyn Clock>,
    /// The scheduling seam.
    pub sched: Arc<dyn SchedSource>,
    /// Opens encoder lanes.
    pub sinks: Arc<dyn SinkFactory>,
    /// The encoder capacity of this host (configure's capacity check).
    pub encoder_host: Host,
    /// Available memory, for the arenas.
    pub memory: Arc<dyn MemoryProbe>,
    /// The system monitor.
    pub monitors: Arc<dyn MonitorFactory>,
    /// The host network, for `force_camera_ip`.
    pub net: Arc<dyn NetEnv>,
    /// The safety policy whose activity guards the maintenance flows enter
    /// and whose rig set follows the configured cameras.
    pub policy: Option<Arc<SafetyPolicy>>,
    /// Tunables.
    pub options: EngineOptions,
}

/// What one trial produced.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialOutcome {
    /// `records`: one per sidecar written.
    pub records: Vec<TrialRecord>,
    /// DV19: the sidecar error that ended the JSON writer, as the trial's
    /// failure (`trial_failed`). The records completed before it are in
    /// `records`.
    pub failure: Option<EngineError>,
    /// `_timespread_alerts` at the end of the trial.
    pub timespread_alerts: TimespreadAlerts,
    /// `cam_serials` of the trial.
    pub cam_serials: Vec<String>,
    /// How each grab thread ended; `None` for a thread left behind.
    pub grab_exits: Vec<Option<GrabExit>>,
    /// How the aligner ended; `None` if it unwound or was left behind.
    pub aligner_end: Option<AlignerEnd>,
    /// The cameras whose abort the aligner set (DV25).
    pub aborted_cameras: Vec<String>,
    /// Per lane, what the encoder sink reported; `None` when the trial did
    /// not record, the lane failed, or it was left behind.
    pub lanes: Vec<Option<LaneSummary>>,
    /// Frames each lane dropped after its video stopped (DV19 video outcome).
    pub sink_dropped: Vec<u64>,
    /// The cameras teardown could not stop (DV14b), with the error text.
    pub stop_failures: Vec<(String, String)>,
}

/// DV28 (Rust-only; [`crate::teardown`] module docs): the cameras whose
/// Line2 3.3 V output (the tally light) a trial start turned on. If
/// `run_trial` leaves with an error or a panic while it is armed, dropping it
/// turns their light off and stops them ([`lights_off_after_failure`]).
/// Teardown disarms it once [`stop_cameras`] has run, so a trial that
/// reaches teardown makes Python's calls only.
///
/// It is declared before the rig guard of `run_trial`, so it drops after
/// that guard and can take the rig lock itself.
struct LitCameras<'a, S: SpinApi> {
    inner: &'a Inner<S>,
    /// Index into `rig.cams` and serial, in the order they were lit.
    lit: Vec<(usize, String)>,
    /// `rig.cams.len()` when they were lit: a rig that changed since (a
    /// `close` while the rig was not held) is not touched.
    cams: usize,
    armed: bool,
}

impl<'a, S: SpinApi> LitCameras<'a, S> {
    /// How long the recovery waits for the rig lock (a camera call stuck in
    /// a thread that holds it must not hang the error or the panic).
    const RIG_WAIT: Duration = Duration::from_secs(5);

    fn new(inner: &'a Inner<S>) -> Self {
        Self { inner, lit: Vec::new(), cams: 0, armed: true }
    }

    /// The camera at `index` of `cams` cameras is about to be lit.
    fn lighting(&mut self, index: usize, serial: &str, cams: usize) {
        self.cams = cams;
        self.lit.push((index, serial.to_owned()));
    }

    /// Teardown step 4 has run: the normal path turned the lights off.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<S: SpinApi> Drop for LitCameras<'_, S> {
    fn drop(&mut self) {
        if !self.armed || self.lit.is_empty() {
            return;
        }
        let how = if std::thread::panicking() { "panicked" } else { "failed" };
        let serials: Vec<&str> = self.lit.iter().map(|(_, serial)| serial.as_str()).collect();
        log_rust_only(
            DiagLevel::Warn,
            "line2_lights_off_after_failure",
            None,
            &format!(
                "the trial start {how} after turning the Line2 3.3 V output on; turning it off and \
                 stopping {}",
                serials.join(", ")
            ),
        );
        // A trial whose threads already run: end them through their aborts.
        if let Some(trial) = self.inner.trial.try_lock_for(Self::RIG_WAIT).and_then(|t| t.clone()) {
            for abort in &trial.cam_abort {
                abort.set(trial.epoch);
            }
        }
        let Some(mut rig) = self.inner.rig.try_lock_for(Self::RIG_WAIT) else {
            log_rust_only(
                DiagLevel::Error,
                "line2_lights_off_after_failure",
                None,
                "the rig lock was not free; the Line2 3.3 V output may still be on",
            );
            return;
        };
        if rig.cams.len() != self.cams {
            log_rust_only(
                DiagLevel::Error,
                "line2_lights_off_after_failure",
                None,
                "the cameras were released or replaced; the Line2 3.3 V output may still be on",
            );
            return;
        }
        let indices: Vec<usize> = self.lit.iter().map(|(index, _)| *index).collect();
        for failure in lights_off_after_failure(&mut rig.cams, &indices) {
            let serial = self.lit.iter().find(|(index, _)| *index == failure.cam).map(|(_, s)| s.as_str());
            log_rust_only(DiagLevel::Error, "line2_lights_off_failed", serial, &failure.error.to_string());
        }
    }
}

/// The state of the running trial that the stop handler needs.
struct ActiveTrial {
    sched: Arc<dyn Sched>,
    aligner_state: Arc<AlignerState>,
    continuous: bool,
    stop_requested: Arc<AtomicBool>,
    /// DV2 was performed.
    stop_frame_forced: AtomicBool,
    cam_abort: Vec<Arc<CamAbort>>,
    epoch: u64,
}

/// An opened encoder lane, kept between trials while its spec is unchanged.
struct CachedLane {
    spec: LaneSpec,
    sink: Box<dyn EncoderSink>,
}

struct Inner<S: SpinApi> {
    deps: EngineDeps<S>,
    /// The system reference; `None` after `close`.
    spin: RwLock<Option<Arc<S>>>,
    /// `self.cams`, `self.iface`, the loaded config: everything configure
    /// writes. Also the lock under which any camera is touched.
    rig: Mutex<RigState<S>>,
    status: StatusReporter,
    diagnostics: Arc<DiagnosticsOnce>,
    needs_restart: NeedsRestart,
    epoch: Arc<TrialEpoch>,
    hard_abort: Arc<HardAbort>,
    /// Set by [`Engine::shutdown`]: no trial may start any more.
    shutting_down: AtomicBool,
    salt: Mutex<String>,
    excluded: Mutex<BTreeSet<String>>,
    /// Serializes trials.
    trial_gate: Mutex<()>,
    trial: Mutex<Option<Arc<ActiveTrial>>>,
    lanes: Mutex<Vec<CachedLane>>,
    buffers: Mutex<Option<(BufferKey, Arc<RigBuffers>)>>,
    preview_bridge: Mutex<Option<PreviewBridge>>,
    fault_plan: Mutex<Option<Arc<dyn GrabFaultPlan>>>,
    last_alerts: Mutex<TimespreadAlerts>,
    last_outcome: Mutex<Option<TrialOutcome>>,
    /// The stage durations of the last trial start (see [`StartStage`]).
    last_start: Mutex<Vec<StartStage>>,
}

/// What the cached arenas were built for.
#[derive(Debug, Clone, PartialEq)]
struct BufferKey {
    mode: BufferMode,
    geometries: Vec<crate::types::CameraGeometry>,
    max_frames: u64,
    fps_bits: u64,
}

/// The acquisition engine. Cloning shares the engine.
pub struct Engine<S: SpinApi + 'static> {
    inner: Arc<Inner<S>>,
}

impl<S: SpinApi + 'static> Clone for Engine<S> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

impl<S: SpinApi + 'static> std::fmt::Debug for Engine<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("status", &self.inner.status.status())
            .field("needs_restart", &self.inner.needs_restart.is_set())
            .finish_non_exhaustive()
    }
}

/// Python's `AttributeError` for a call on `self.system` after `close()`.
fn system_released(attribute: &str) -> EngineError {
    EngineError::new(
        "AttributeError",
        format!("'NoneType' object has no attribute '{attribute}'"),
    )
}

impl<S: SpinApi + 'static> Engine<S> {
    /// `FlirRecorder.__init__` (B-1): take a system reference, enumerate the
    /// cameras once, publish `Uninitialized`.
    ///
    /// # Errors
    ///
    /// The SDK error of `GetInstance` or of the enumeration.
    pub fn new(deps: EngineDeps<S>) -> Result<Self, EngineError> {
        let status = StatusReporter::new(Arc::clone(&deps.bus), Arc::clone(&deps.console));
        let diagnostics =
            Arc::new(DiagnosticsOnce::new(Arc::clone(&deps.bus), Arc::clone(&deps.console)));
        let spin = Self::take_system(&deps)?;
        let inner = Inner {
            deps,
            spin: RwLock::new(Some(spin)),
            rig: Mutex::new(RigState::new()),
            status,
            diagnostics,
            needs_restart: NeedsRestart::new(),
            epoch: Arc::new(TrialEpoch::new()),
            hard_abort: Arc::new(HardAbort::new()),
            shutting_down: AtomicBool::new(false),
            salt: Mutex::new(String::new()),
            excluded: Mutex::new(BTreeSet::new()),
            trial_gate: Mutex::new(()),
            trial: Mutex::new(None),
            lanes: Mutex::new(Vec::new()),
            buffers: Mutex::new(None),
            preview_bridge: Mutex::new(None),
            fault_plan: Mutex::new(None),
            last_alerts: Mutex::new(TimespreadAlerts::default()),
            last_outcome: Mutex::new(None),
            last_start: Mutex::new(Vec::new()),
        };
        // `StatusReporter::new` published `Uninitialized`.
        Ok(Self { inner: Arc::new(inner) })
    }

    /// `_get_pyspin_system()`: a system reference and one enumeration, whose
    /// list is dropped at once (Python keeps it; nothing observes it).
    fn take_system(deps: &EngineDeps<S>) -> Result<Arc<S>, EngineError> {
        let spin = (deps.spin)()?;
        drop(spin.cameras(Discover::PYSPIN_SYSTEM)?);
        Ok(Arc::new(spin))
    }

    fn spin(&self, attribute: &str) -> Result<Arc<S>, EngineError> {
        self.inner.spin.read().clone().ok_or_else(|| system_released(attribute))
    }

    fn console(&self) -> &dyn Console {
        self.inner.deps.console.as_ref()
    }

    /// The process-level abort (plan §4.6). Setting it makes every running
    /// trial finalize what it has; no new trial can start afterwards.
    pub fn hard_abort(&self) -> &Arc<HardAbort> {
        &self.inner.hard_abort
    }

    /// The current trial epoch (incremented at every trial start).
    pub fn trial_epoch(&self) -> u64 {
        self.inner.epoch.current()
    }

    /// Install or remove the server's preview slots.
    pub fn set_preview_bridge(&self, bridge: Option<PreviewBridge>) {
        *self.inner.preview_bridge.lock() = bridge;
    }

    /// Install or remove grab-thread fault injection (tests).
    pub fn set_grab_fault_plan(&self, plan: Option<Arc<dyn GrabFaultPlan>>) {
        *self.inner.fault_plan.lock() = plan;
    }

    /// The outcome of the last finished trial, with what
    /// [`EngineHandle::start_acquisition`] cannot return: the records of a
    /// trial that failed (DV19), the thread exits and the lane summaries.
    pub fn last_trial_outcome(&self) -> Option<TrialOutcome> {
        self.inner.last_outcome.lock().clone()
    }

    /// The stage durations of the last trial start, in order. The stages
    /// named in [`STAGES_AFTER_ACTION`] run after the action command, while
    /// the cameras stream with no grab thread draining them; mapping the
    /// arenas (`arenas`) and opening the encoder sinks (`lane_sinks`) come
    /// before `BeginAcquisition`.
    pub fn last_start_timeline(&self) -> Vec<StartStage> {
        self.inner.last_start.lock().clone()
    }

    /// Why the engine needs a process restart, if it does.
    pub fn needs_restart_reason(&self) -> Option<String> {
        self.inner.needs_restart.reason()
    }

    // -----------------------------------------------------------------------
    // Stop (R6) and shutdown (R13, simplified)
    // -----------------------------------------------------------------------

    /// DV2: when the aligner of a continuous trial has exited without
    /// handling the stop, set the stop frame on its behalf, once.
    fn force_stop_frame(&self, trial: &ActiveTrial) {
        if !trial.continuous || !trial.stop_requested.load(Ordering::Acquire) {
            return;
        }
        let Some(exit) = trial.aligner_state.exit() else { return };
        // An aligner that ended at its own stop frame, or through the
        // stop-liveness window, already handled the stop.
        if !matches!(exit.end, AlignerEnd::EndItem | AlignerEnd::Died(_) | AlignerEnd::Panic) {
            return;
        }
        if trial.stop_frame_forced.swap(true, Ordering::AcqRel) {
            return;
        }
        let stop_frame = exit.frame_counter + CLEANUP_FRAMES;
        trial.sched.set_stop_frame(exit.frame_counter, stop_frame);
        self.console().line(&line::stop_frame(i64::try_from(stop_frame).ok()));
    }

    /// Graceful shutdown (plan §4.6, simplified for the first pass): refuse
    /// every later trial start, request a stop, give the running trial
    /// `grace` to tear down, then set every camera abort of the trial and
    /// wait `grace` again, then set the hard abort. Returns `true` if no
    /// trial is running at the end. The caller then calls
    /// [`EngineHandle::close`].
    ///
    /// A trial start that races the shutdown either is refused or, if it had
    /// already passed the check, is stopped as soon as its threads exist
    /// (T16).
    pub fn shutdown(&self, grace: Duration) -> bool {
        self.inner.shutting_down.store(true, Ordering::SeqCst);
        self.stop_acquisition();
        let idle = |limit: Duration| {
            let deadline = Instant::now() + limit;
            loop {
                if self.inner.trial_gate.try_lock().is_some() && self.inner.trial.lock().is_none() {
                    return true;
                }
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        if idle(grace) {
            return true;
        }
        if let Some(trial) = self.inner.trial.lock().clone() {
            for abort in &trial.cam_abort {
                abort.set(trial.epoch);
            }
        }
        if idle(grace) {
            return true;
        }
        self.inner.hard_abort.set();
        idle(grace)
    }

    // -----------------------------------------------------------------------
    // A trial
    // -----------------------------------------------------------------------

    /// `start_acquisition`: run one trial to its end (module docs).
    ///
    /// # Errors
    ///
    /// What Python raises before the threads start: no live camera, a camera
    /// error in the start reads, an arena that does not fit. A trial that ran
    /// returns `Ok`; its failure, if any, is [`TrialOutcome::failure`].
    pub fn run_trial(
        &self,
        request: &TrialRequest,
        preview: Option<Arc<dyn PreviewSink>>,
    ) -> Result<TrialOutcome, EngineError> {
        let inner = &self.inner;
        let deps = &inner.deps;
        let console = self.console();
        let Some(_gate) = inner.trial_gate.try_lock() else {
            return Err(EngineError::runtime(
                "A trial is already running; stop it before starting another.",
            ));
        };
        if inner.hard_abort.is_set() || inner.shutting_down.load(Ordering::SeqCst) {
            return Err(EngineError::runtime(
                "The acquisition server is shutting down; no new trial can start.",
            ));
        }

        // 1. B-15: the K31 fix, the status, the diagnostics de-duplication.
        deps.sched.stop_clear(StopClearSite::Start);
        inner.status.set_status("Recording");
        // capture-system#148: whatever way this returns (an early `?`, an
        // error, a panic), a status still busy goes back to Idle. Declared
        // before the lights and the rig guard, so it drops after both.
        let _recording_status = StatusRollbackGuard::with_fallback(&inner.status, EngineStatus::Idle);
        inner.diagnostics.clear();

        // DV28: declared before the rig guard, so it drops after it.
        let mut lights = LitCameras::new(inner);
        let mut rig = inner.rig.lock();

        // 2. B-16: dead handles.
        let mut live = Vec::with_capacity(rig.cams.len());
        for (index, cam) in rig.cams.iter().enumerate() {
            match read_serial(cam) {
                Ok(_) => live.push(index),
                Err(error) => {
                    inner
                        .diagnostics
                        .fire(UNKNOWN_SERIAL, errors::camera_handle_dead_at_start(&error.to_string()));
                }
            }
        }
        if live.is_empty() {
            return Err(EngineError::runtime(
                "No live camera handles at start of trial \u{2014} every configured camera \
                 appears disconnected.",
            ));
        }
        if live.len() != rig.cams.len() {
            // `self.cams = live_cams`: the dead handles are gone for good.
            let keep = |index: usize| live.contains(&index);
            let mut index = 0;
            rig.cams.retain(|_| {
                index += 1;
                keep(index - 1)
            });
            if rig.cameras.len() >= index {
                let mut index = 0;
                rig.cameras.retain(|_| {
                    index += 1;
                    keep(index - 1)
                });
            }
        }
        let n = rig.cams.len();
        *inner.last_alerts.lock() = TimespreadAlerts::default();

        // 3. B-17/B-18: names and config metadata.
        let recording_path = request
            .recording_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned());
        let recording = recording_path.as_deref().map(GrabRecording::from_recording_path);
        let settings = rig.settings.clone().unwrap_or_else(AcquisitionSettings::no_config);
        let camera_config = rig.camera_config.clone().unwrap_or_else(CameraConfig::no_config);
        let mut no_config_serials = Vec::new();
        if !camera_config.is_configured() {
            for cam in &rig.cams {
                no_config_serials.push(read_serial(cam)?);
            }
        }
        let salt = inner.salt.lock().clone();
        let system_info = deps.options.system_info.clone().unwrap_or_else(SystemInfo::current);
        let metadata = prepare_config_metadata(MetadataInputs::new(
            &camera_config,
            &settings,
            &salt,
            request.max_frames,
            &no_config_serials,
            system_info,
        ))
        .map_err(|error| EngineError::new(error.python_exception().unwrap_or("ValueError"), error.to_string()))?;
        console.line(&line::trial_config_hash(metadata.camera_config_hash.as_deref(), !salt.is_empty()));
        let max_frames = metadata
            .segment_len()
            .map_err(|error| EngineError::new("TypeError", error.to_string()))?;
        let continuous = metadata.is_continuous();

        // 4. The epoch, the queue dict reads, the arenas, the channels.
        let epoch = inner.epoch.begin_trial();
        let mut cam_serials = Vec::with_capacity(n);
        for cam in &rig.cams {
            // `image_queue_dict`.
            cam_serials.push(read_serial(cam)?);
        }
        for cam in &rig.cams {
            // `acquisition_queue`.
            read_serial(cam)?;
        }

        // 5. The writer-thread arguments.
        let mut lane_specs: Vec<Option<LaneSpec>> = vec![None; n];
        if recording.is_some() {
            for (index, cam) in rig.cams.iter().enumerate() {
                let serial = read_serial(cam)?;
                let pixel_format = read_str(cam, "PixelFormat")?;
                let fps = read_float(cam, "AcquisitionFrameRate")?;
                let geometry = rig.cameras.get(index).map(|camera| camera.geometry);
                lane_specs[index] = geometry.map(|geometry| LaneSpec {
                    serial,
                    width: geometry.width,
                    height: geometry.height,
                    pixel_format: RawPixelFormat::parse(&pixel_format).unwrap_or(geometry.pixel_format),
                    fps,
                });
            }
        }

        // Rust-only, before any camera streams: everything slow that the
        // trial needs. Once `BeginAcquisition` and the scheduled action
        // command are out, each camera fills its `StreamBufferCount` (10)
        // stream buffers from the action time on and loses frames after
        // that, so nothing between the action command and the grab threads'
        // first `GetNextImage` may take long. Mapping and pre-faulting the
        // production arenas (~0.93 GB per camera) and opening the encoder
        // sinks used to sit there and cost ~0.1 s per camera: with four
        // cameras the grab threads started ~0.45 s after the action time and
        // every camera lost the same 4-7 frames at row 10.
        let mut start_trace = StartTrace::new();
        let bridge = if preview.is_some() { inner.preview_bridge.lock().clone() } else { None };
        let geometries: Vec<_> = rig.cameras.iter().map(|camera| camera.geometry).collect();
        let wants_pools = (recording.is_some() || bridge.is_some()) && geometries.len() == n;
        // The trial's rate is the last camera's `AcquisitionFrameRate` (K10),
        // which Python reads after `BeginAcquisition`; a recorded trial has
        // already read it for the lane specs. A preview-only trial has not
        // (the read would not be in Python's call order): its arenas are
        // built at the old place unless the cached ones fit.
        let early_rate = lane_specs.last().and_then(|spec| spec.as_ref().map(|spec| spec.fps));
        let early_pools = match early_rate {
            Some(rate) if wants_pools => Some((rate, self.buffers_for(&geometries, max_frames, rate)?)),
            _ => None,
        };
        start_trace.mark("arenas");
        let assignments: Vec<_> = rig.cameras.iter().map(|camera| camera.lane.clone()).collect();
        let mut lane_sinks: Vec<Option<Box<dyn EncoderSink>>> = lane_specs
            .iter()
            .enumerate()
            .map(|(index, spec)| spec.as_ref().and_then(|spec| self.open_lane(spec, assignments.get(index))))
            .collect();
        start_trace.mark("lane_sinks");

        // 6. B-20: BeginAcquisition, in parallel.
        let started: Vec<SpinResult<()>> = std::thread::scope(|scope| {
            let workers: Vec<_> =
                rig.cams.iter_mut().map(|cam| scope.spawn(move || cam.start())).collect();
            workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(SpinError::Camera("the start worker panicked".to_owned())))
                })
                .collect()
        });
        for result in started {
            result?;
        }
        start_trace.mark("begin_acquisition");

        // 7. B-21/B-22: the rate prints and the per-camera setup.
        console.line(&line::rates_header());
        let line2_3v3 = settings.gpio_line("line2").and_then(PyValue::as_str) == Some("3V3_Enable");
        let line3 = settings.gpio_line("line3").and_then(PyValue::as_str).unwrap_or("Off").to_owned();
        let mut acquisition_frame_rate = 30.0;
        let mut trial_serials = Vec::with_capacity(n);
        let cams = rig.cams.len();
        for (index, cam) in rig.cams.iter_mut().enumerate() {
            // K10: the last camera's rate is the trial's.
            acquisition_frame_rate = read_float(cam, "AcquisitionFrameRate")?;
            let serial = read_serial(cam)?;
            let resulting = read_float(cam, "AcquisitionResultingFrameRate")?;
            let exposure = read_float(cam, "ExposureTime")?;
            let throughput = read_int(cam, "DeviceLinkThroughputLimit")?;
            console.line(&line::camera_rates(&serial, acquisition_frame_rate, resulting, exposure, throughput));
            console.line(&line::frame_size(read_int(cam, "Width")?, read_int(cam, "Height")?));
            console
                .line(&line::packet_size(read_int(cam, "GevSCPSPacketSize")?, read_int(cam, "GevSCPD")?));
            if line2_3v3 {
                // DV28: from the first Line2 write on, a failure turns it off.
                lights.lighting(index, &serial, cams);
                cam.set("LineSelector", NodeValue::from("Line2"))?;
                cam.set("LineMode", NodeValue::from("Input"))?;
                cam.set("V3_3Enable", NodeValue::from(true))?;
            }
            if line3 == "SerialOn" {
                console.line(&line::serial_queue_count(read_int(
                    cam,
                    "SerialReceiveQueueCurrentCharacterCount",
                )?));
                console
                    .line(&line::serial_queue_count(read_int(cam, "SerialReceiveQueueMaxCharacterCount")?));
                cam.call("SerialReceiveQueueClear")?;
                console.line(&line::serial_queue_count(read_int(
                    cam,
                    "SerialReceiveQueueCurrentCharacterCount",
                )?));
            }
            // The five per-camera dicts and `cam_serials.append`.
            for _ in 0..5 {
                read_serial(cam)?;
            }
            trial_serials.push(read_serial(cam)?);
        }
        let cam_serials = if trial_serials.len() == cam_serials.len() { trial_serials } else { cam_serials };

        // B-23: the timestamp latch and the scheduled action command.
        {
            let first = rig.cams.first_mut().unwrap_or_else(|| unreachable!("at least one live camera"));
            first.call("TimestampLatch")?;
            let value = read_int(first, "TimestampLatchValue")?;
            // `int(value + 0.250 * 1e9)`: float arithmetic, then truncation.
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let latch = (value as f64 + 0.250 * 1e9) as i64;
            let iface = rig.iface.as_ref().ok_or_else(|| system_released("TLInterface"))?;
            let map = iface.tl_node_map()?;
            let write = |name: &str, value: i64| -> SpinResult<()> {
                map.node(name)?
                    .ok_or_else(|| SpinError::Attribute(name.to_owned()))?
                    .set_value(&NodeValue::Int(value), true)
            };
            write("GevActionTime", latch)?;
            write("GevActionGroupKey", 1)?;
            write("GevActionGroupMask", 1)?;
            write("GevActionDeviceKey", 0)?;
            map.node("ActionCommand")?
                .ok_or_else(|| SpinError::Attribute("ActionCommand".to_owned()))?
                .execute()?;
        }
        start_trace.mark("action_command");

        // 8. B-24: baselines and diagnostics.
        let stats_baseline = camera_status::read_camera_stats(&rig.cams);
        let diagnostics_on = request.diagnostics_level >= 1;
        let mut ptp_offset_start = None;
        let mut camera_temperature_start = None;
        let mut monitor = None;
        if diagnostics_on {
            ptp_offset_start = Some(offsets_to_py(&camera_status::read_ptp_offsets(&mut rig.cams)));
            camera_temperature_start =
                Some(temperatures_to_py(&camera_status::read_camera_temperatures(&rig.cams)));
        }

        start_trace.mark("baselines");

        // The arenas (QA §4.12): built before `BeginAcquisition` (above).
        // Only a rate that changed across `BeginAcquisition`, or a
        // preview-only trial, maps them here.
        let pools = match early_pools {
            Some((rate, pools)) if rate.to_bits() == acquisition_frame_rate.to_bits() => Some(pools),
            _ if wants_pools => {
                log_rust_only(
                    DiagLevel::Warn,
                    "arenas_built_after_start",
                    None,
                    "the pixel arenas are mapped while the cameras stream; frames may be lost at the start",
                );
                Some(self.buffers_for(&geometries, max_frames, acquisition_frame_rate)?)
            }
            _ => None,
        };
        start_trace.mark("arenas_late");

        // The streams, taken while the rig is held.
        let mut streams = Vec::with_capacity(n);
        for cam in &rig.cams {
            let raw = cam.raw().ok_or_else(|| SpinError::Camera("camera handle was deleted".to_owned()))?;
            streams.push(raw.stream()?);
        }
        drop(rig);
        // The monitor makes no camera call, so it starts once nothing can
        // fail any more.
        if diagnostics_on {
            monitor = deps.monitors.start(request.nic_interface.as_deref(), request.disk_device.as_deref());
        }
        start_trace.mark("streams_monitor");

        // 9. The trial's shared state and its threads.
        let chunk_data = settings.chunk_enabled();
        let serial_enabled = settings.serial_enabled;
        let capacity = meta_capacity(
            deps.options.buffer_mode,
            usize::try_from(max_frames).unwrap_or(0),
            acquisition_frame_rate,
            deps.options.meta_capacity_s,
        );
        let sched = deps.sched.begin_trial(TrialSetup {
            cam_serials: cam_serials.clone(),
            meta: (0..n).map(|_| MetaChannel::bounded(capacity)).collect(),
            json: JsonChannel::bounded(capacity),
            recording: recording.is_some(),
            chunk_data,
            serial_enabled,
            buffer_mode: deps.options.buffer_mode,
            record: None,
        });
        let shared = Arc::new(TrialShared::new(&cam_serials));
        shared.begin_trial();
        let aligner_state = Arc::new(AlignerState::new());
        let cam_abort: Vec<Arc<CamAbort>> = (0..n).map(|_| Arc::new(CamAbort::new())).collect();
        let stop_requested = Arc::new(AtomicBool::new(false));
        let late = Arc::new(LateValues::new());
        let active = Arc::new(ActiveTrial {
            sched: Arc::clone(&sched),
            aligner_state: Arc::clone(&aligner_state),
            continuous,
            stop_requested: Arc::clone(&stop_requested),
            stop_frame_forced: AtomicBool::new(false),
            cam_abort: cam_abort.clone(),
            epoch,
        });
        *inner.trial.lock() = Some(Arc::clone(&active));
        // capture-system#148: a stop that arrived after the start cleared the
        // latch but before this trial was published only reached the
        // scheduler; carry it into the trial so teardown's bounds see it.
        if deps.sched.stop_pending() {
            stop_requested.store(true, Ordering::Release);
        }
        if inner.shutting_down.load(Ordering::SeqCst) {
            // A shutdown began after this start passed its check; its stop
            // request was cleared above, so it is made again.
            deps.sched.stop_request();
            stop_requested.store(true, Ordering::Release);
        }

        // Lanes: one channel per camera; its receiver end is an `enc-` thread
        // when the camera has a sink, and dropped otherwise (the grab thread
        // then bypasses the lane).
        let mut lane_tx: Vec<Sender<LaneItem>> = Vec::with_capacity(n);
        let mut lane_threads: Vec<Option<LaneJoin<LaneEnd>>> = Vec::with_capacity(n);
        for index in 0..n {
            let (tx, rx) = match (deps.options.buffer_mode, pools.as_ref()) {
                (BufferMode::Production, Some(pools)) => {
                    crossbeam_channel::bounded(pools.pool(index).current().capacity() as usize)
                }
                // Parity: Python's `Queue(max_frames)`. The parity arena has
                // more slabs than this bound, so a grab thread waits on the
                // lane, as Python's blocks in `put`, and never on the arena.
                _ => crossbeam_channel::bounded(usize::try_from(max_frames).unwrap_or(0).max(1)),
            };
            lane_tx.push(tx);
            let lane = lane_specs[index].take().and_then(|spec| {
                let sink = lane_sinks[index].take()?;
                let progress = Arc::new(LaneProgress::default());
                let ctx = LaneCtx {
                    cam: CamIdx(u16::try_from(index).unwrap_or(u16::MAX)),
                    shared: Arc::clone(&shared),
                    progress: Arc::clone(&progress),
                };
                let serial = spec.serial.clone();
                let spawned = std::thread::Builder::new()
                    .name(format!("enc-{serial}"))
                    .spawn(move || run_lane(spec, sink, rx, &ctx));
                match spawned {
                    Ok(handle) => Some(LaneJoin { serial, handle, progress }),
                    Err(error) => {
                        log_rust_only(DiagLevel::Error, "lane_spawn", Some(&serial), &error.to_string());
                        None
                    }
                }
            });
            lane_threads.push(lane);
        }

        // The JSON writer.
        let writer = recording.as_ref().map(|rec| {
            let mut config = SidecarConfig::no_config(rec.first_filename.clone(), cam_serials.clone());
            config.chunk_data = chunk_data;
            config.serial_enabled = serial_enabled;
            config.camera_config_hash.clone_from(&metadata.camera_config_hash);
            config.camera_info = metadata.camera_info.clone();
            config.meta_info = metadata.meta_info.clone();
            config.system_info = metadata.system_info.to_pyvalue();
            config.ptp_offset_start = ptp_offset_start.clone();
            config.camera_temperature_start = camera_temperature_start.clone();
            let last = CamIdx(u16::try_from(n - 1).unwrap_or(u16::MAX));
            let names_shared = Arc::clone(&shared);
            let names: Arc<dyn SegmentNames> =
                Arc::new(move |tag: SegTag| names_shared.segment_name(last, tag));
            let live: Arc<dyn LiveState> = Arc::new(TrialLive {
                shared: Arc::clone(&shared),
                aligner: Arc::clone(&aligner_state),
                late: Arc::clone(&late),
            });
            let writer = Writer::new(config, names, live, Arc::clone(&deps.console));
            let sched = Arc::clone(&sched);
            let hard_abort = Arc::clone(&inner.hard_abort);
            std::thread::Builder::new()
                .name("json-writer".to_owned())
                .spawn(move || writer.run(sched.as_ref(), &hard_abort))
        });
        let writer = match writer {
            Some(Ok(handle)) => Some(handle),
            Some(Err(error)) => {
                log_rust_only(DiagLevel::Error, "json_writer_spawn", None, &error.to_string());
                None
            }
            None => None,
        };

        // The grab threads.
        let fault_plan = inner.fault_plan.lock().clone();
        let mut grab_handles = Vec::with_capacity(n);
        for (index, (stream, lane)) in streams.into_iter().zip(lane_tx).enumerate() {
            let cam = CamIdx(u16::try_from(index).unwrap_or(u16::MAX));
            let serial = cam_serials[index].clone();
            let mut cfg = GrabConfig::new(cam, serial.clone(), max_frames);
            cfg.mode = deps.options.buffer_mode;
            cfg.continuous = continuous;
            cfg.recording.clone_from(&recording);
            cfg.acquisition_frame_rate = acquisition_frame_rate;
            cfg.chunk_data = chunk_data;
            cfg.line3.clone_from(&line3);
            cfg.frame_skip_recovery = request.frame_skip_recovery;
            cfg.grab_timeout = deps.options.grab_timeout;
            let faults = PlannedFaults(fault_plan.as_ref().and_then(|plan| plan.faults(cam, &serial)));
            let engine = Arc::clone(inner);
            let sched = Arc::clone(&sched);
            let shared = Arc::clone(&shared);
            let abort = Arc::clone(&cam_abort[index]);
            let pool = pools.as_ref().map(|pools| Arc::clone(pools.pool(index)));
            let tap = bridge.as_ref().map(|bridge| Arc::clone(&bridge.tap));
            let body = move || {
                // `get_camera_image` reads the serial and the pixel format on
                // its own thread before the loop; a failure ends the thread
                // without an end marker, as the uncaught exception does.
                let preamble = {
                    let rig = engine.rig.lock();
                    rig.cams.get(index).map_or_else(
                        || Err(SpinError::Camera("camera handle was deleted".to_owned())),
                        |cam| read_serial(cam).and_then(|_| read_str(cam, "PixelFormat")),
                    )
                };
                if let Err(error) = preamble {
                    return GrabReport {
                        exit: GrabExit::Crashed(error.to_string()),
                        frame_idx: 0,
                        meta_closed: false,
                        first_admitted: false,
                    };
                }
                let nodes_engine = Arc::clone(&engine);
                let nodes = move |name: &str| -> SpinResult<NodeValue> {
                    let rig = nodes_engine.rig.lock();
                    match rig.cams.get(index) {
                        Some(cam) => cam.get(name),
                        None => Err(SpinError::Camera("camera handle was deleted".to_owned())),
                    }
                };
                let ctx = GrabCtx {
                    sched: sched.as_ref(),
                    clock: engine.deps.clock.as_ref(),
                    console: engine.deps.console.as_ref(),
                    diagnostics: engine.diagnostics.as_ref(),
                    shared: shared.as_ref(),
                    pool: pool.as_deref(),
                    cam_abort: abort.as_ref(),
                    epoch: engine.epoch.as_ref(),
                    preview: tap.as_deref(),
                };
                run_grab(&cfg, &ctx, GrabParts { stream, nodes, lane, faults })
            };
            match spawn_grab(&serial, body) {
                Ok(handle) => grab_handles.push(handle),
                Err(error) => {
                    // No thread: the camera is silent for this trial.
                    log_rust_only(DiagLevel::Error, "grab_spawn", Some(&serial), &error.to_string());
                    grab_handles.push(std::thread::spawn(move || GrabReport {
                        exit: GrabExit::Crashed(error.to_string()),
                        frame_idx: 0,
                        meta_closed: false,
                        first_admitted: false,
                    }));
                }
            }
        }

        start_trace.mark("grab_threads");
        *inner.last_start.lock() = start_trace.finish();

        // The aligner.
        let slots: Arc<dyn PreviewSlots> =
            bridge.as_ref().map_or_else(|| Arc::new(NoPreviewSlots) as Arc<dyn PreviewSlots>, |b| Arc::clone(&b.slots));
        let aligner_preview = preview.as_ref().map(|sink| {
            Arc::new(SlotPreview::new(Arc::clone(&slots), Arc::clone(sink))) as Arc<dyn aligner::PreviewTap>
        });
        let aligner_config = AlignerConfig {
            cam_count: n,
            max_frames,
            continuous,
            recording: recording.is_some(),
            chunk_data,
            serial_enabled,
            diagnostics_level: request.diagnostics_level,
            sync_timeout_s: request.sync_timeout_s,
            timespread_alert_threshold_ms: request.timespread_alert_threshold_ms,
            acquisition_frame_rate,
            stop_liveness: deps.options.stop_liveness,
        };
        let aligner_deps = AlignerDeps {
            sched: Arc::clone(&sched),
            clock: Arc::clone(&deps.clock),
            console: Arc::clone(&deps.console),
            progress: Arc::new(BusProgress::new(Arc::clone(&deps.bus), "Recording")),
            monitor: monitor
                .as_ref()
                .map(|m| Arc::new(MonitorSnapshots(Arc::clone(m))) as Arc<dyn SnapshotSource>),
            preview: aligner_preview,
            slots,
            cam_abort: cam_abort.clone(),
            epoch,
            hard_abort: Arc::clone(&inner.hard_abort),
            state: Arc::clone(&aligner_state),
        };
        let aligner_handle = match Aligner::new(aligner_config, aligner_deps) {
            Ok(aligner) => std::thread::Builder::new()
                .name("aligner".to_owned())
                .spawn(move || aligner.run())
                .map_err(|error| EngineError::runtime(format!("could not start the aligner: {error}"))),
            Err(error) => Err(EngineError::runtime(error.to_string())),
        };
        let aligner_handle = match aligner_handle {
            Ok(handle) => handle,
            Err(error) => {
                // Without an aligner the trial cannot run: end the grab
                // threads through their aborts and report the error.
                for abort in &cam_abort {
                    abort.set(epoch);
                }
                for handle in grab_handles {
                    let _ = handle.join();
                }
                *inner.trial.lock() = None;
                deps.sched.end_trial();
                return Err(error);
            }
        };

        // 10. Teardown.
        let bounds = JoinBounds::for_trial(
            acquisition_frame_rate,
            match deps.options.grab_timeout {
                GrabTimeout::After(wait) => wait,
                GrabTimeout::Infinite => Duration::from_secs(1),
            },
            deps.options.stop_liveness,
        );
        let watch = TrialWatch {
            stop_requested: stop_requested.as_ref(),
            cam_abort: &cam_abort,
            epoch: inner.epoch.as_ref(),
            hard_abort: inner.hard_abort.as_ref(),
            aligner_state: aligner_state.as_ref(),
            needs_restart: &inner.needs_restart,
            cam_serials: &cam_serials,
            bounds,
        };
        let threads =
            wait_for_trial(aligner_handle, grab_handles, &watch, &mut || self.force_stop_frame(&active));

        if let Some(sink) = &preview {
            sink.on_end();
        }
        *inner.trial.lock() = None;
        deps.sched.stop_clear(StopClearSite::Teardown);
        console.line(&line::finished_recording());

        let mut rig = inner.rig.lock();
        let stats_end = camera_status::read_camera_stats(&rig.cams);
        late.attach(
            LateKey::CameraStreamStats,
            stream_stats_delta(&cam_serials, &stats_baseline, &stats_end),
        );
        let alerts = aligner_state.timespread_alerts();
        if diagnostics_on {
            late.attach(
                LateKey::PtpOffsetEnd,
                offsets_to_py(&camera_status::read_ptp_offsets(&mut rig.cams)),
            );
            late.attach(
                LateKey::CameraTemperatureEnd,
                temperatures_to_py(&camera_status::read_camera_temperatures(&rig.cams)),
            );
            if let Some(monitor) = monitor.take() {
                let snapshots = sched.monitor_snapshots(monitor.stop());
                late.attach(
                    LateKey::SystemSnapshots,
                    PyValue::List(snapshots.iter().map(aligner::sched_value_to_py).collect()),
                );
            }
            for key in [LateKey::TimespreadAlerts, LateKey::SyncTimeoutEvents] {
                if let Some(value) = aligner_state.late_value(key, &cam_serials) {
                    late.attach(key, value);
                }
            }
        }
        *inner.last_alerts.lock() = alerts;

        let stop_failures: Vec<(String, String)> = stop_cameras(&mut rig.cams, line2_3v3)
            .into_iter()
            .map(|failure| {
                let serial = cam_serials.get(failure.cam).cloned().unwrap_or_else(|| "?".to_owned());
                log_rust_only(
                    DiagLevel::Warn,
                    "teardown_dead_camera",
                    Some(&serial),
                    &failure.error.to_string(),
                );
                (serial, failure.error.to_string())
            })
            .collect();
        // DV28: step 4 ran; the normal path turned the lights off.
        lights.disarm();

        let mut records = Vec::new();
        let mut failure = None;
        let mut lanes: Vec<Option<LaneSummary>> = vec![None; n];
        let mut sink_dropped = vec![0; n];
        if recording.is_some() {
            lane_end_reads(&rig.cams);
            drop(rig);

            // The lanes got their end of stream when their grab thread
            // dropped its sender; join them in parallel.
            let mut joining = Vec::new();
            let mut joined_index = Vec::new();
            for (index, lane) in lane_threads.into_iter().enumerate() {
                if let Some(lane) = lane {
                    joining.push(lane);
                    joined_index.push(index);
                }
            }
            for (index, end) in joined_index.into_iter().zip(join_lanes(joining, &bounds, &inner.needs_restart)) {
                let Some(end) = end else { continue };
                sink_dropped[index] = end.sink_dropped;
                lanes[index] = end.summary;
                if let Some(cached) = end.cached {
                    inner.lanes.lock().push(cached);
                }
            }

            // The JSON writer: the end marker, then its outcome.
            if let Some(writer) = writer {
                let mut item = JsonItem::End;
                loop {
                    match sched.json_put(item, JSON_END_POLL) {
                        Ok(()) => break,
                        Err(back) => item = back,
                    }
                    if writer.is_finished() || inner.hard_abort.is_set() {
                        break;
                    }
                }
                match writer.join() {
                    Ok(outcome) => {
                        failure = outcome.error.as_ref().map(crate::sidecar::SidecarError::to_engine_error);
                        records = outcome.records();
                    }
                    Err(_) => {
                        failure = Some(EngineError::runtime("the JSON writer thread panicked"));
                    }
                }
            }
        } else {
            drop(rig);
        }

        if let Some(pools) = &pools {
            match pools.end_trial(bounds.arena_wait) {
                Ok(swapped) => {
                    for report in swapped {
                        log_rust_only(
                            DiagLevel::Warn,
                            "arena_swapped",
                            cam_serials.get(report.lane).map(String::as_str),
                            &format!("{} slabs were still leased at the end of the trial", report.leaked),
                        );
                    }
                }
                Err(error) => {
                    *inner.buffers.lock() = None;
                    log_rust_only(DiagLevel::Error, "arena_swap", None, &error.to_string());
                }
            }
        }
        deps.sched.end_trial();
        inner.status.set_status("Idle");

        let outcome = TrialOutcome {
            records,
            failure,
            timespread_alerts: alerts,
            aborted_cameras: threads
                .aligner
                .as_ref()
                .map(|report| {
                    report.aborted.iter().filter_map(|cam| cam_serials.get(cam.index()).cloned()).collect()
                })
                .unwrap_or_default(),
            aligner_end: threads.aligner.as_ref().map(|report| report.end).or(threads
                .aligner_panicked
                .then_some(AlignerEnd::Panic)),
            grab_exits: threads.grabs.into_iter().map(|report| report.map(|r| r.exit)).collect(),
            cam_serials,
            lanes,
            sink_dropped,
            stop_failures,
        };
        *inner.last_outcome.lock() = Some(outcome.clone());
        Ok(outcome)
    }

    /// The arenas of a trial: the cached ones if they fit, made idle; new
    /// ones otherwise.
    fn buffers_for(
        &self,
        geometries: &[crate::types::CameraGeometry],
        max_frames: i64,
        fps: f64,
    ) -> Result<Arc<RigBuffers>, EngineError> {
        let options = &self.inner.deps.options;
        let max_frames = u64::try_from(max_frames).unwrap_or(0);
        let key = BufferKey {
            mode: options.buffer_mode,
            geometries: geometries.to_vec(),
            max_frames: if options.buffer_mode == BufferMode::Parity { max_frames } else { 0 },
            fps_bits: if options.buffer_mode == BufferMode::Production { fps.to_bits() } else { 0 },
        };
        let refuse = |error: crate::buffers::BufferError| EngineError::runtime(error.to_string());
        let mut cached = self.inner.buffers.lock();
        if let Some((have, buffers)) = cached.as_ref() {
            // Production arenas are built at configure for the YAML
            // `frame_rate` (`warm_buffers`); the camera's own rate is only
            // read at trial start. They serve the trial as long as they hold
            // the reservation for that rate and stay within its lag cap.
            let sized_for_another_rate = options.buffer_mode == BufferMode::Production
                && have.mode == key.mode
                && have.geometries == key.geometries
                && buffers
                    .slab_counts()
                    .iter()
                    .all(|slabs| crate::buffers::production_reusable(&options.buffer_params, *slabs, fps));
            if *have == key || sized_for_another_rate {
                buffers.ensure_idle().map_err(refuse)?;
                return Ok(Arc::clone(buffers));
            }
        }
        // Release the old arenas before mapping the new ones.
        *cached = None;
        let buffers = match options.buffer_mode {
            BufferMode::Parity => RigBuffers::parity(
                geometries,
                max_frames,
                &options.buffer_params,
                Arc::clone(&self.inner.deps.memory),
            ),
            BufferMode::Production => RigBuffers::production(
                geometries,
                fps,
                &options.buffer_params,
                self.inner.deps.memory.as_ref(),
            ),
        }
        .map_err(refuse)?;
        let buffers = Arc::new(buffers);
        *cached = Some((key, Arc::clone(&buffers)));
        Ok(buffers)
    }

    /// Rust-only, at the end of a successful configure (plan §14.2 R9/X9):
    /// map and pre-fault the production arenas now, sized for the YAML
    /// `frame_rate`, so that the first trial does not pay for them.
    ///
    /// Python has nothing slow between the caller naming a trial
    /// (`<name>_<YYYYmmdd_HHMMSS>`) and the first frame (~0.7-1.0 s with ten
    /// cameras). Building the arenas at trial start put ~0.2 s per camera
    /// there, and 5.9 s with ten cameras (9.3 GB) on the 2026-12-09 hardware
    /// run: the first `real_times` row was 6.8 s after the file-name time.
    ///
    /// A failure is not configure's (Python's configure cannot fail here):
    /// the trial start builds the arenas itself and reports it.
    fn warm_buffers(&self, cameras: &[crate::configure::ConfiguredCamera]) {
        if self.inner.deps.options.buffer_mode != BufferMode::Production {
            return;
        }
        let Some(fps) = cameras.last().map(|camera| camera.demand_fps) else { return };
        let geometries: Vec<_> = cameras.iter().map(|camera| camera.geometry).collect();
        if let Err(error) = self.buffers_for(&geometries, 0, fps) {
            log_rust_only(DiagLevel::Warn, "arenas_not_built_at_configure", None, &error.to_string());
        }
    }

    /// The sink of one lane: the cached one if its spec is unchanged, a new
    /// one otherwise. A lane that cannot be opened has no video this trial
    /// (the DV19 video outcome: logged, no status change).
    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: Option<&encoder::capacity::LaneAssignment>,
    ) -> Option<Box<dyn EncoderSink>> {
        {
            let mut cache = self.inner.lanes.lock();
            if let Some(at) = cache.iter().position(|lane| lane.spec == *spec) {
                return Some(cache.swap_remove(at).sink);
            }
            // A sink of the same camera with another geometry or rate is stale.
            cache.retain(|lane| lane.spec.serial != spec.serial);
        }
        let Some(assignment) = assignment else {
            log_rust_only(DiagLevel::Error, "lane_unassigned", Some(&spec.serial), "no encoder assignment");
            return None;
        };
        match self.inner.deps.sinks.open_lane(spec, assignment) {
            Ok(sink) => Some(sink),
            Err(error) => {
                log_rust_only(DiagLevel::Error, "lane_open", Some(&spec.serial), &error.to_string());
                None
            }
        }
    }

    /// Forget everything that belongs to the previous camera set.
    fn drop_rig_caches(&self) {
        self.inner.lanes.lock().clear();
        *self.inner.buffers.lock() = None;
    }

    /// `close()` without the trial gate (used by `reset_cameras` too).
    fn close_locked(&self, rig: &mut RigState<S>) -> Result<(), EngineError> {
        let cams = std::mem::take(&mut rig.cams);
        maintenance::close_cameras(cams, self.console());
        rig.cameras.clear();
        rig.iface = None;
        self.drop_rig_caches();
        if let Some(policy) = &self.inner.deps.policy {
            policy.clear_rig();
        }
        let spin = self.inner.spin.write().take().ok_or_else(|| system_released("ReleaseInstance"))?;
        spin.release_instance()?;
        drop(spin);
        rig.config_file = None;
        self.console().line(&line::pyspin_system_released());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The start timeline
// ---------------------------------------------------------------------------

/// One stage of a trial start: its name and how long it took.
pub type StartStage = (&'static str, Duration);

/// The stages of a trial start that run after the scheduled action command
/// was executed, while the cameras already fill their stream buffers: their
/// sum is the start stall of the grab path.
pub const STAGES_AFTER_ACTION: [&str; 4] = ["baselines", "arenas_late", "streams_monitor", "grab_threads"];

struct StartTrace {
    last: Instant,
    stages: Vec<(&'static str, Duration)>,
}

impl StartTrace {
    fn new() -> Self {
        Self { last: Instant::now(), stages: Vec::with_capacity(8) }
    }

    fn mark(&mut self, stage: &'static str) {
        let now = Instant::now();
        self.stages.push((stage, now.saturating_duration_since(self.last)));
        self.last = now;
    }

    fn finish(self) -> Vec<StartStage> {
        if std::env::var_os("MCT_START_TRACE").is_some() {
            let line: Vec<String> =
                self.stages.iter().map(|(stage, took)| format!("{stage}={:.1}ms", took.as_secs_f64() * 1e3)).collect();
            eprintln!("rs_engine: start timeline: {}", line.join(" "));
        }
        self.stages
    }
}

// ---------------------------------------------------------------------------
// The lane consumer (the seam of WP26's lane runtime)
// ---------------------------------------------------------------------------

struct LaneCtx {
    cam: CamIdx,
    shared: Arc<TrialShared>,
    progress: Arc<LaneProgress>,
}

/// What an `enc-{serial}` thread returns.
struct LaneEnd {
    /// The sink, to be reused by the next trial; `None` after an error.
    cached: Option<CachedLane>,
    /// The sink's summary of the trial.
    summary: Option<LaneSummary>,
    /// Frames received after the video stopped.
    sink_dropped: u64,
}

/// One camera's lane consumer: frames and placeholder runs from the grab
/// thread into the encoder sink, in order, until end of stream (the grab
/// thread dropped its sender) or a truncate request. An encoder or I/O error
/// stops the video of this camera only: its later frames are dropped and the
/// grab thread keeps feeding the aligner (DV19).
fn run_lane(
    spec: LaneSpec,
    mut sink: Box<dyn EncoderSink>,
    rx: Receiver<LaneItem>,
    ctx: &LaneCtx,
) -> LaneEnd {
    let serial = spec.serial.clone();
    let fail = |what: &str, error: &dyn std::fmt::Display| {
        log_rust_only(DiagLevel::Error, "lane_video_stopped", Some(&serial), &format!("{what}: {error}"));
    };
    if let Err(error) = sink.begin_trial() {
        fail("begin_trial", &error);
        return LaneEnd { cached: None, summary: None, sink_dropped: 0 };
    }
    let mut failed = false;
    let mut truncated = false;
    let mut name: Option<(SegTag, String)> = None;
    loop {
        if ctx.progress.truncate.load(Ordering::Acquire) {
            truncated = true;
            break;
        }
        let item = match rx.recv_timeout(LANE_POLL) {
            Ok(item) => item,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        ctx.progress.backlog.store(rx.len() as u64, Ordering::Relaxed);
        let tag = item.seg_tag();
        if name.as_ref().map(|(have, _)| *have) != Some(tag) {
            match ctx.shared.segment_name(ctx.cam, tag) {
                Some(base) => name = Some((tag, base)),
                None => {
                    fail("segment", &format!("segment {} was never announced", tag.0));
                    failed = true;
                    break;
                }
            }
        }
        let base = name.as_ref().map_or("", |(_, base)| base.as_str());
        let segment = SegmentRef { tag, base_filename: Path::new(base) };
        let frames = item.frame_count();
        let begun = Instant::now();
        let pushed = match &item {
            LaneItem::Frame { slab, .. } => {
                sink.push_frame(segment, RawFrame { data: slab.as_slice(), stride: spec.width })
            }
            LaneItem::Zero { count, .. } => sink.push_placeholders(segment, *count),
        };
        // The slab goes back to the arena before the next wait.
        drop(item);
        let spent = u64::try_from(begun.elapsed().as_nanos()).unwrap_or(u64::MAX);
        ctx.progress.busy_ns.fetch_add(spent, Ordering::Relaxed);
        if let Err(error) = pushed {
            fail("push", &error);
            failed = true;
            break;
        }
        ctx.progress.frames_done.fetch_add(frames, Ordering::Relaxed);
    }
    // After a failure the lane keeps taking items and drops them, so the
    // camera's slabs return to the arena and its grab thread goes on as if
    // the video were written (Python's grab thread keeps filling the queue
    // of a dead writer thread; here the frames are counted and released).
    let mut sink_dropped = 0;
    if failed {
        loop {
            if ctx.progress.truncate.load(Ordering::Acquire) {
                truncated = true;
                break;
            }
            match rx.recv_timeout(LANE_POLL) {
                Ok(item) => sink_dropped += item.frame_count(),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
    }
    drop(rx);
    let end = if truncated { TrialEnd::Truncate } else { TrialEnd::Eos };
    match sink.end_trial(end) {
        Ok(summary) => LaneEnd {
            cached: (!failed).then(|| CachedLane { spec, sink }),
            summary: Some(summary),
            sink_dropped,
        },
        Err(error) => {
            fail("finalize", &error);
            LaneEnd { cached: None, summary: None, sink_dropped }
        }
    }
}

// ---------------------------------------------------------------------------
// The JSON writer's view of the trial
// ---------------------------------------------------------------------------

struct TrialLive {
    shared: Arc<TrialShared>,
    aligner: Arc<AlignerState>,
    late: Arc<LateValues>,
}

impl LiveState for TrialLive {
    fn error_counters(&self, out: &mut [ErrorCounters]) {
        self.shared.error_counters(out);
    }

    fn frame_skip_events_since(&self, start: usize, out: &mut Vec<FrameSkipEvent>) {
        self.shared.frame_skip_events_since(start, out);
    }

    fn ptp_jump_events_since(&self, start: usize, out: &mut Vec<PtpJumpEvent>) {
        self.aligner.ptp_jump_events_since(start, out);
    }

    fn late_value(&self, key: LateKey) -> Option<PyValue> {
        self.late.get(key)
    }
}

// ---------------------------------------------------------------------------
// EngineHandle
// ---------------------------------------------------------------------------

impl<S: SpinApi + 'static> EngineHandle for Engine<S> {
    fn status(&self) -> String {
        self.inner.status.status()
    }

    fn set_status(&self, status: &str) {
        self.inner.status.set_status(status);
    }

    fn camera_serials(&self) -> Vec<String> {
        self.inner.rig.lock().serials()
    }

    /// `configure_cameras`. The returned list is built from what configure
    /// stored, without further node reads (Python returns nothing; a status
    /// poll is [`EngineHandle::camera_status`]).
    fn configure(&self, request: &ConfigureRequest) -> Result<Vec<CameraStatus>, EngineError> {
        let inner = &self.inner;
        let spin = self.spin("GetInterfaces")?;
        let excluded = inner.excluded.lock().clone();
        let mut rig = inner.rig.lock();
        self.drop_rig_caches();
        let ctx = ConfigureContext {
            status: &inner.status,
            diagnostics: inner.diagnostics.as_ref(),
            console: self.console(),
            clock: inner.deps.clock.as_ref(),
            encoder_host: &inner.deps.encoder_host,
            needs_restart: &inner.needs_restart,
        };
        let result = configure_cameras(spin.as_ref(), &mut rig, request, &excluded, &ctx);
        if let Some(policy) = &inner.deps.policy {
            policy.set_rig(rig.serials());
        }
        result?;
        self.warm_buffers(&rig.cameras);
        let binning = rig.settings.as_ref().map_or(1, |settings| settings.binning);
        Ok(rig
            .cameras
            .iter()
            .map(|camera| CameraStatus {
                serial_number: camera.serial.clone(),
                status: "Initialized".to_owned(),
                pixel_format: camera.geometry.pixel_format.as_str().to_owned(),
                binning_horizontal: binning,
                binning_vertical: binning,
                width: i64::from(camera.geometry.width),
                height: i64::from(camera.geometry.height),
                sync_offset: 0.0,
            })
            .collect())
    }

    fn camera_status(&self) -> Result<Vec<CameraStatus>, EngineError> {
        let mut rig = self.inner.rig.lock();
        Ok(camera_status::get_camera_status(&mut rig.cams, self.inner.diagnostics.as_ref()))
    }

    /// `start_acquisition`. A trial whose JSON writer failed (DV19) returns
    /// that failure here; its records are in [`Engine::last_trial_outcome`].
    fn start_acquisition(
        &self,
        request: &TrialRequest,
        preview: Option<Arc<dyn PreviewSink>>,
    ) -> Result<Vec<TrialRecord>, EngineError> {
        let outcome = self.run_trial(request, preview)?;
        match outcome.failure {
            Some(failure) => Err(failure),
            None => Ok(outcome.records),
        }
    }

    fn validate_sync(
        &self,
        n_frames: i64,
        timespread_threshold_ms: f64,
    ) -> Result<SyncValidation, EngineError> {
        crate::validate::validate_sync(self, n_frames, timespread_threshold_ms)
    }

    fn stop_acquisition(&self) {
        self.inner.deps.sched.stop_request();
        let trial = self.inner.trial.lock().clone();
        if let Some(trial) = trial {
            trial.stop_requested.store(true, Ordering::Release);
            self.force_stop_frame(&trial);
        }
    }

    fn set_excluded_serials(&self, serials: &BTreeSet<String>) {
        *self.inner.excluded.lock() = serials.clone();
    }

    fn restore_camera_defaults(&self, serial: &str) -> Result<(), EngineError> {
        let _activity =
            self.inner.deps.policy.as_ref().map(|policy| policy.enter(Activity::RestoreDefaults));
        let rig = self.inner.rig.lock();
        maintenance::restore_camera_defaults(&rig.cams, serial, self.console())
    }

    fn force_camera_ip(&self, request: &ForceIpRequest) -> Result<ForceIpOutcome, EngineError> {
        let _activity = self.inner.deps.policy.as_ref().map(|policy| policy.enter(Activity::ForceIp));
        // The arguments are checked before `self.system` is touched.
        maintenance::mac_str_to_int(&request.mac)?;
        let spin = match self.inner.spin.read().clone() {
            Some(spin) => spin,
            None => return Err(system_released("GetInterfaces")),
        };
        maintenance::force_camera_ip(
            spin.as_ref(),
            request,
            self.inner.deps.net.as_ref(),
            self.inner.deps.clock.as_ref(),
        )
    }

    /// `reset_cameras` (B-62): `Resetting`, close, `DeviceReset` on every
    /// camera the system sees (K25), `Reset complete. Waiting to
    /// reconfigure.`, the settle pause, a new system reference and, if a
    /// config file was loaded, a reconfigure with it.
    fn reset_cameras(&self) -> Result<(), EngineError> {
        let inner = &self.inner;
        let options = &inner.deps.options;
        let _activity = inner.deps.policy.as_ref().map(|policy| policy.enter(Activity::ResetCameras));
        inner.status.set_status("Resetting");
        // capture-system#148: a failed reset (or panic) must not strand
        // "Resetting" / "Reset complete. Waiting to reconfigure.". The handles
        // are closed by then, so the fallback is Uninitialized. The
        // reconfigure below has its own guard.
        let rollback = StatusRollbackGuard::new(&inner.status);
        inner.deps.clock.sleep(options.reset_status_pause);

        let config_file = {
            let mut rig = inner.rig.lock();
            let config_file = rig.config_file.clone();
            self.close_locked(&mut rig)?;
            config_file
        };

        self.console().line(&line::reopening_and_resetting());
        // A Get/Release pair of its own.
        let spin = (inner.deps.spin)()?;
        let reset = maintenance::reset_all_cameras(&spin, self.console());
        let released = spin.release_instance();
        drop(spin);
        reset?;
        released?;

        inner.status.set_status("Reset complete. Waiting to reconfigure.");
        inner.deps.clock.sleep(options.reset_settle);

        *inner.spin.write() = Some(Self::take_system(&inner.deps)?);
        rollback.disarm();
        match config_file.filter(|path| !path.as_os_str().is_empty()) {
            Some(config_file) => self
                .configure(&ConfigureRequest { config_file: Some(config_file), num_cams: None, trigger: true })
                .map(|_| ()),
            None => {
                // Nothing to reconfigure with: no camera is held, so the
                // status is Uninitialized, not the busy "Reset complete"
                // (capture-system#148).
                inner.status.set(EngineStatus::Uninitialized);
                Ok(())
            }
        }
    }

    fn reset(&self) -> Result<(), EngineError> {
        // Every handle is released, failed or not: the status says so
        // (capture-system#148; Python's reset() sets none).
        let closed = self.close();
        self.inner.status.set(EngineStatus::Uninitialized);
        closed?;
        *self.inner.spin.write() = Some(Self::take_system(&self.inner.deps)?);
        Ok(())
    }

    fn close(&self) -> Result<(), EngineError> {
        let mut rig = self.inner.rig.lock();
        self.close_locked(&mut rig)
    }

    fn salt(&self) -> String {
        self.inner.salt.lock().clone()
    }

    fn set_salt(&self, salt: &str) {
        salt.clone_into(&mut self.inner.salt.lock());
    }

    fn bump_config_hash(&self, reason: Option<&str>) -> String {
        let salt = new_salt();
        self.inner.salt.lock().clone_from(&salt);
        let new_hash = {
            let rig = self.inner.rig.lock();
            rig.camera_config
                .as_ref()
                .filter(|config| config.is_configured())
                .and_then(|config| config.hash(&salt).ok())
                .unwrap_or_else(|| "?".to_owned())
        };
        self.console().line(&line::config_hash_bumped(reason, &new_hash));
        new_hash
    }

    fn needs_restart(&self) -> bool {
        self.inner.needs_restart.is_set()
    }
}

impl<S: SpinApi + 'static> Engine<S> {
    /// `_read_ptp_offsets()` and `_read_camera_temperatures()` on the open
    /// cameras (the first two statements of `validate_sync`).
    pub(crate) fn read_sync_baseline(&self) -> (Vec<(String, i64)>, Vec<(String, f64)>) {
        let mut rig = self.inner.rig.lock();
        let offsets = camera_status::read_ptp_offsets(&mut rig.cams);
        let temperatures = camera_status::read_camera_temperatures(&rig.cams);
        (offsets, temperatures)
    }
}
