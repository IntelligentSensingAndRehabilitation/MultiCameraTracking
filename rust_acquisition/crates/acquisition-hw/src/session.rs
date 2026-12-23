//! The engine wiring and the commands of `rs_engine`, generic over the
//! backend so that they are tested on `ScriptedSpin` without an SDK.
//!
//! The engine is `acquisition_core::engine::Engine` (WP24), unchanged: this
//! module only builds its [`EngineDeps`] the way the production server does
//! (system clock, live scheduler, host memory, the host's system monitor)
//! and drives it through [`EngineHandle`] the way the two Python diagnostics
//! scripts drive `FlirRecorder`:
//!
//! * [`validate_sync`] mirrors `tests/acquisition/validate_sync.py`;
//! * [`diag_recording`] mirrors `tests/acquisition/diag_recording.py`;
//! * [`record`] is one recorded trial under a given base name (the Rust arm
//!   of `harness/settings_diff.py`).
//!
//! The lines the Python scripts print are printed with the same text, so the
//! Makefile targets can switch with `ENGINE=rust` (plan §5.3).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::buffers::ProcMemory;
use acquisition_core::console::{pyfmt, Console};
use acquisition_core::engine::{
    Engine, EngineDeps, EngineOptions, LiveSchedSource, MonitorFactory, SpinFactory, SysmonMonitors,
    TrialOutcome,
};
use acquisition_core::engine_handle::{
    CameraStatus, ConfigureRequest, DiagnosticEnvelope, EngineError, EngineHandle, RecordingStatusBus,
    StatusBus, StatusEvent, SyncValidation, TrialRequest,
};
use acquisition_core::maintenance::HostNet;
use acquisition_core::{Clock, SystemClock};
use encoder::capacity::{CpuCapacity, Host, LaneAssignment};
use encoder::sink::{
    Codec, EncoderSetting, EncoderSink, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkError,
    SinkFactory, TrialEnd,
};
use spin_api::policy::SafetyPolicy;
use spin_api::{Discover, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SpinApi, SpinResult};

use crate::meter::Meter;
use crate::spin_real::read_named;
use crate::watch::PtpReading;
use crate::write_log::WriteLog;

// ---------------------------------------------------------------------------
// `--video none`
// ---------------------------------------------------------------------------

/// A sink that counts frames and writes nothing (`--video none`): for
/// `validate-sync`, the write-log runs of H1 and builds without FFmpeg.
struct NullSink {
    spec: LaneSpec,
    pushed: u64,
}

impl EncoderSink for NullSink {
    fn lane(&self) -> &LaneSpec {
        &self.spec
    }
    fn begin_trial(&mut self) -> Result<(), SinkError> {
        self.pushed = 0;
        Ok(())
    }
    fn push_frame(&mut self, _segment: SegmentRef<'_>, _frame: RawFrame<'_>) -> Result<(), SinkError> {
        self.pushed += 1;
        Ok(())
    }
    fn push_placeholders(&mut self, _segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        self.pushed += u64::from(count);
        Ok(())
    }
    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
        Ok(LaneSummary {
            frames_pushed: self.pushed,
            frames_written: 0,
            files: Vec::new(),
            truncated: end == TrialEnd::Truncate,
        })
    }
}

/// Opens sinks that discard every frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullSinks;

impl SinkFactory for NullSinks {
    fn open_lane(
        &self,
        spec: &LaneSpec,
        _assignment: &LaneAssignment,
    ) -> Result<Box<dyn EncoderSink>, SinkError> {
        Ok(Box::new(NullSink { spec: spec.clone(), pushed: 0 }))
    }
}

/// The encoder "host" of [`NullSinks`]: CPU only, with a capacity no rig
/// exceeds, so that configure's capacity check never refuses a run that
/// encodes nothing.
pub fn null_host() -> Host {
    Host {
        encoder: EncoderSetting::Cpu,
        codec: Codec::H265,
        nvenc: None,
        vaapi_fps: None,
        cpu: CpuCapacity { h265: 1.0e9, h264: 1.0e9, mp4v: 1.0e9 },
        headroom: 1.0,
    }
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

/// What [`build_engine`] needs besides the backend.
pub struct EngineSetup {
    /// Opens the encoder lanes.
    pub sinks: Arc<dyn SinkFactory>,
    /// The encoder capacity of this host.
    pub encoder_host: Host,
    /// Python's stdout.
    pub console: Arc<dyn Console>,
    /// The system monitor; `None` is the host's (`SysmonMonitors`).
    pub monitors: Option<Arc<dyn MonitorFactory>>,
    /// Time; `None` is the system clock.
    pub clock: Option<Arc<dyn Clock>>,
    /// Tunables.
    pub options: EngineOptions,
    /// `--stop-after-frames`: raise a flag after this many synchronised rows.
    pub row_stop: Option<Arc<RowStop>>,
    /// The run's meter: told of every synchronised row (aligner row latency).
    pub meter: Option<Arc<Meter>>,
}

/// `--stop-after-frames N` (`harness/run_diff.py: Wp70PythonArm`): counts the
/// progress updates of a trial, one per synchronised row, and raises its flag
/// at the `after`-th. The stop watch forwards the flag as
/// `stop_acquisition()` within its 10 ms poll; the stop is a planned one, not
/// an abort.
#[derive(Debug)]
pub struct RowStop {
    after: u64,
    rows: AtomicU64,
    requested_at: AtomicU64,
    flag: AtomicBool,
}

impl RowStop {
    /// Stop after `after` rows (at least 1).
    pub fn new(after: u64) -> Arc<Self> {
        Arc::new(Self {
            after: after.max(1),
            rows: AtomicU64::new(0),
            requested_at: AtomicU64::new(0),
            flag: AtomicBool::new(false),
        })
    }

    fn row(&self) {
        let rows = self.rows.fetch_add(1, Ordering::AcqRel) + 1;
        if rows >= self.after && !self.flag.swap(true, Ordering::AcqRel) {
            self.requested_at.store(rows, Ordering::Release);
        }
    }

    /// Whether the stop was requested.
    pub fn requested(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// The rows seen so far.
    pub fn rows_seen(&self) -> u64 {
        self.rows.load(Ordering::Acquire)
    }

    /// The row count at which the stop was requested.
    pub fn requested_at(&self) -> Option<u64> {
        self.requested().then(|| self.requested_at.load(Ordering::Acquire))
    }
}

/// The bus of a session: records everything, and counts rows for a
/// [`RowStop`].
struct SessionBus {
    record: Arc<RecordingStatusBus>,
    row_stop: Option<Arc<RowStop>>,
    meter: Option<Arc<Meter>>,
}

impl StatusBus for SessionBus {
    fn publish_status(&self, event: StatusEvent) {
        if event.progress.is_some() {
            // One progress update per synchronised row.
            if let Some(meter) = &self.meter {
                meter.row();
            }
            if let Some(stop) = &self.row_stop {
                stop.row();
            }
        }
        self.record.publish_status(event);
    }
    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        self.record.publish_diagnostic(envelope);
    }
}

/// An engine and the bus that records what it published.
pub struct Session<S: SpinApi + 'static> {
    /// The engine.
    pub engine: Engine<S>,
    /// Every status and diagnostic, in publication order.
    pub bus: Arc<RecordingStatusBus>,
}

/// `FlirRecorder()`: build the engine on `spin` with the production seams.
///
/// # Errors
///
/// The engine's construction error (the SDK instance or the first
/// enumeration failed).
pub fn build_engine<S: SpinApi + 'static>(
    spin: SpinFactory<S>,
    policy: Option<Arc<SafetyPolicy>>,
    setup: EngineSetup,
) -> Result<Session<S>, EngineError> {
    let clock: Arc<dyn Clock> = setup.clock.unwrap_or_else(|| Arc::new(SystemClock));
    let bus = Arc::new(RecordingStatusBus::new());
    let monitors: Arc<dyn MonitorFactory> = setup
        .monitors
        .unwrap_or_else(|| Arc::new(SysmonMonitors::new(Arc::clone(&clock))));
    let session_bus =
        Arc::new(SessionBus { record: Arc::clone(&bus), row_stop: setup.row_stop, meter: setup.meter });
    let engine = Engine::new(EngineDeps {
        spin,
        bus: session_bus,
        console: setup.console,
        sched: Arc::new(LiveSchedSource::new(Arc::clone(&clock))),
        clock,
        sinks: setup.sinks,
        encoder_host: setup.encoder_host,
        memory: Arc::new(ProcMemory::new()),
        monitors,
        net: Arc::new(HostNet),
        policy,
        options: setup.options,
    })?;
    Ok(Session { engine, bus })
}

// ---------------------------------------------------------------------------
// Stop
// ---------------------------------------------------------------------------

/// How often a [`StopWatch`] polls.
pub const STOP_POLL: Duration = Duration::from_millis(10);

/// Turns an external stop request into `stop_acquisition()`: `requested` is
/// polled every [`STOP_POLL`] on its own thread until the watch is dropped
/// (the signal flag of `rs_engine`, a stop file, the abort latch, a
/// [`RowStop`]).
///
/// The forwarding is **level-triggered**: while `requested` holds,
/// `stop_acquisition()` is called on every poll. The engine drops a stop that
/// arrives while no trial is active (start clears the latch, D13), so a
/// request made during configure, or a second signal, must still reach the
/// trial that starts afterwards. `stop_acquisition()` only sets latches.
pub struct StopWatch {
    done: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl StopWatch {
    /// Watch `requested` for `engine`: a planned stop.
    pub fn spawn<S: SpinApi + 'static>(
        engine: &Engine<S>,
        requested: impl Fn() -> bool + Send + 'static,
    ) -> Self {
        Self::spawn_with_abort(engine, requested, || false, Duration::ZERO)
    }

    /// Watch a planned stop and an abort. When `abort` first holds,
    /// `Engine::shutdown(grace)` is called: every later trial start is
    /// refused, a running trial is asked to stop, and after `grace` its
    /// cameras are aborted, so a trial whose cameras deliver nothing ends
    /// too. The caller then closes the engine.
    pub fn spawn_with_abort<S: SpinApi + 'static>(
        engine: &Engine<S>,
        planned: impl Fn() -> bool + Send + 'static,
        abort: impl Fn() -> bool + Send + 'static,
        grace: Duration,
    ) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let (engine, finished) = (engine.clone(), Arc::clone(&done));
        let thread = std::thread::Builder::new()
            .name("stop-watch".to_owned())
            .spawn(move || {
                let (mut announced, mut shut_down) = (false, false);
                while !finished.load(Ordering::Acquire) {
                    if !shut_down && abort() {
                        shut_down = true;
                        eprintln!("rs_engine: abort: no trial starts; stopping");
                        let idle = engine.shutdown(grace);
                        if !idle {
                            eprintln!("rs_engine: the trial did not end within the abort bound");
                        }
                    } else if planned() {
                        if !announced {
                            announced = true;
                            eprintln!("rs_engine: stop requested");
                        }
                        engine.stop_acquisition();
                    }
                    std::thread::sleep(STOP_POLL);
                }
            })
            .ok();
        Self { done, thread }
    }

    /// Whether the watch thread could be started. Without it nothing
    /// forwards a stop, so a run must not start.
    pub fn running(&self) -> bool {
        self.thread.is_some()
    }
}

impl Drop for StopWatch {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

// ---------------------------------------------------------------------------
// The commands
// ---------------------------------------------------------------------------

/// The write-log phases of `harness/run_python_engine.py`.
fn phase(log: Option<&Arc<WriteLog>>, phase: &str, after_action: Option<&str>) {
    if let Some(log) = log {
        log.set_phase_then(phase, after_action);
    }
}

fn io_error(error: std::io::Error) -> EngineError {
    EngineError::new("OSError", error.to_string())
}

/// `await recorder.configure_cameras(config_file=config)`, with the script's
/// line before it.
///
/// # Errors
///
/// What configure raises.
pub fn configure<S: SpinApi + 'static>(
    engine: &Engine<S>,
    config: &Path,
    log: Option<&Arc<WriteLog>>,
    out: &mut dyn Write,
) -> Result<Vec<CameraStatus>, EngineError> {
    writeln!(out, "Configuring cameras from {}", config.display()).map_err(io_error)?;
    phase(log, "configure", None);
    let request = ConfigureRequest { config_file: Some(config.to_path_buf()), ..ConfigureRequest::default() };
    let status = engine.configure(&request);
    phase(log, "idle", None);
    status
}

fn json_float(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value.is_infinite() {
        if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned()
    } else {
        pyfmt::py_float(value)
    }
}

fn json_dict(items: &[(String, String)]) -> String {
    if items.is_empty() {
        return "{}".to_owned();
    }
    let body: Vec<String> = items
        .iter()
        .map(|(key, value)| format!("    {}: {value}", serde_json::Value::from(key.as_str())))
        .collect();
    format!("{{\n{}\n  }}", body.join(",\n"))
}

/// `json.dumps(result, indent=2)` of the dict `validate_sync` returns.
pub fn sync_validation_json(result: &SyncValidation) -> String {
    let offsets: Vec<(String, String)> =
        result.ptp_offsets.iter().map(|(serial, offset)| (serial.clone(), offset.to_string())).collect();
    let temperatures: Vec<(String, String)> = result
        .camera_temperatures
        .iter()
        .map(|(serial, temperature)| (serial.clone(), json_float(*temperature)))
        .collect();
    format!(
        "{{\n  \"passed\": {},\n  \"n_frames\": {},\n  \"max_timespread_ms\": {},\n  \
         \"timespread_alert_count\": {},\n  \"ptp_offsets\": {},\n  \"camera_temperatures\": {}\n}}",
        result.passed,
        result.n_frames,
        json_float(result.max_timespread_ms),
        result.timespread_alert_count,
        json_dict(&offsets),
        json_dict(&temperatures),
    )
}

/// `validate_sync.py` after configure: the burst, the JSON and the verdict
/// lines. The cameras must be configured.
///
/// # Errors
///
/// What `validate_sync` raises.
pub fn validate_sync<S: SpinApi + 'static>(
    engine: &Engine<S>,
    frames: i64,
    threshold_ms: f64,
    log: Option<&Arc<WriteLog>>,
    out: &mut dyn Write,
) -> Result<SyncValidation, EngineError> {
    writeln!(out, "Running sync validation ({frames} frames)...").map_err(io_error)?;
    phase(log, "start", Some("run"));
    let result = EngineHandle::validate_sync(engine, frames, threshold_ms);
    phase(log, "idle", None);
    let result = result?;
    writeln!(out, "\n{}", sync_validation_json(&result)).map_err(io_error)?;
    if result.passed {
        writeln!(out, "\nPASSED: Sync quality is good, safe to record.").map_err(io_error)?;
    } else {
        writeln!(out, "\nFAILED: {} frames exceeded threshold.", result.timespread_alert_count)
            .map_err(io_error)?;
        writeln!(out, "  Max timespread: {:.3} ms", result.max_timespread_ms).map_err(io_error)?;
    }
    Ok(result)
}

/// One recorded trial of `frames` frames under the base name `base`
/// (`start_acquisition(recording_path=base, max_frames=frames,
/// diagnostics_level=1)`). Returns the trial's outcome, including the
/// records of a trial that failed (DV19).
///
/// # Errors
///
/// What `start_acquisition` raises before its threads start.
pub fn record<S: SpinApi + 'static>(
    engine: &Engine<S>,
    base: &Path,
    frames: i64,
    nic: Option<&str>,
    log: Option<&Arc<WriteLog>>,
) -> Result<TrialOutcome, EngineError> {
    let request = TrialRequest {
        recording_path: Some(base.to_path_buf()),
        max_frames: frames,
        diagnostics_level: 1,
        nic_interface: nic.map(str::to_owned),
        ..TrialRequest::default()
    };
    phase(log, "start", Some("run"));
    let outcome = engine.run_trial(&request, None);
    phase(log, "idle", None);
    outcome
}

/// The recording base name of `diag_recording.py`:
/// `<output_dir>/diagnostics/<YYYYmmdd>/diag_test_<YYYYmmdd_HHMMSS>` in local
/// time. Returns the directory and the base path.
pub fn diag_paths(output_dir: &Path, clock: &dyn Clock) -> (PathBuf, PathBuf) {
    let now = clock.local_now();
    let dir = output_dir.join("diagnostics").join(now.format("%Y%m%d").to_string());
    let base = dir.join(format!("diag_test_{}", now.format("%Y%m%d_%H%M%S")));
    (dir, base)
}

/// `diag_recording.py` after configure: a recorded trial with diagnostics
/// level 1 under `output_dir`, with the script's lines.
///
/// # Errors
///
/// What `start_acquisition` raises, or the trial's own failure.
pub fn diag_recording<S: SpinApi + 'static>(
    engine: &Engine<S>,
    output_dir: &Path,
    frames: i64,
    nic: Option<&str>,
    log: Option<&Arc<WriteLog>>,
    out: &mut dyn Write,
) -> Result<TrialOutcome, EngineError> {
    let (dir, base) = diag_paths(output_dir, &SystemClock);
    std::fs::create_dir_all(&dir).map_err(io_error)?;
    writeln!(out, "Recording {frames} frames with diagnostics_level=1").map_err(io_error)?;
    writeln!(out, "Output: {}", base.display()).map_err(io_error)?;
    let outcome = record(engine, &base, frames, nic, log)?;
    if let Some(failure) = &outcome.failure {
        return Err(failure.clone());
    }
    writeln!(out, "\nRecording complete. {} segment(s).", outcome.records.len()).map_err(io_error)?;
    for record in &outcome.records {
        writeln!(out, "  {}: spread={:.3} ms", record.filename, record.timestamp_spread)
            .map_err(io_error)?;
    }
    writeln!(out, "\nAnalyze with: make diag-analyze DATA={}", dir.display()).map_err(io_error)?;
    Ok(outcome)
}

/// The between-run PTP sample of `rs_engine status` (plan §9.3 Watchdog (a)),
/// for cameras no engine holds: per allowlisted serial, `Init` (through the
/// gate of a [`crate::spin_real::GatedSpin`]), read `GevIEEE1588Status`,
/// execute `GevIEEE1588DataSetLatch`, read
/// `GevIEEE1588OffsetFromMasterLatched`, `DeInit`. These are the accesses of
/// `harness/watchdog.py: read_ptp`; nothing else is written. A camera that is
/// not visible, is refused by the gate or cannot be read yields a reading
/// with `None` fields and its error in the second map.
///
/// # Errors
///
/// The enumeration failed.
pub fn ptp_status<S: SpinApi>(
    spin: &S,
    serials: &BTreeSet<String>,
) -> SpinResult<(BTreeMap<String, PtpReading>, BTreeMap<String, String>)> {
    let mut readings = BTreeMap::new();
    let mut errors = BTreeMap::new();
    for serial in serials {
        let mut reading = PtpReading { status: None, offset_ns: None };
        match spin.camera_by_serial(Discover::PYSPIN_SYSTEM, serial)? {
            None => {
                errors.insert(serial.clone(), "the camera is not enumerated".to_owned());
            }
            Some(mut camera) => match camera.init() {
                Err(error) => {
                    errors.insert(serial.clone(), error.to_string());
                }
                Ok(()) => {
                    let read = (|| -> SpinResult<()> {
                        let map = camera.node_map(NodeMapKind::Camera)?;
                        reading.status = match read_named(&map, "GevIEEE1588Status") {
                            Some(NodeValue::Str(status)) => Some(status),
                            _ => None,
                        };
                        if let Some(latch) = map.node("GevIEEE1588DataSetLatch")? {
                            latch.execute()?;
                            reading.offset_ns = read_named(&map, "GevIEEE1588OffsetFromMasterLatched")
                                .and_then(|value| value.as_int());
                        }
                        Ok(())
                    })();
                    if let Err(error) = read {
                        errors.insert(serial.clone(), error.to_string());
                    }
                    if let Err(error) = camera.deinit() {
                        errors.insert(serial.clone(), format!("DeInit: {error}"));
                    }
                }
            },
        }
        readings.insert(serial.clone(), reading);
    }
    Ok((readings, errors))
}

/// `recorder.close()`: `DeInit` every camera (the gated backend restores the
/// found values first) and release the system.
///
/// # Errors
///
/// What `close` raises.
pub fn close<S: SpinApi + 'static>(
    engine: &Engine<S>,
    log: Option<&Arc<WriteLog>>,
) -> Result<(), EngineError> {
    phase(log, "close", None);
    engine.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_validation_json_is_pythons_indent_2() {
        let result = SyncValidation {
            passed: false,
            n_frames: 100,
            max_timespread_ms: 7.25,
            timespread_alert_count: 3,
            ptp_offsets: vec![("24000001".into(), -12), ("24000002".into(), 40)],
            camera_temperatures: vec![("24000001".into(), 41.5)],
        };
        // python3 -c 'import json; print(json.dumps({...}, indent=2))'
        let expected = "{\n  \"passed\": false,\n  \"n_frames\": 100,\n  \"max_timespread_ms\": 7.25,\n  \
                        \"timespread_alert_count\": 3,\n  \"ptp_offsets\": {\n    \"24000001\": -12,\n    \
                        \"24000002\": 40\n  },\n  \"camera_temperatures\": {\n    \"24000001\": 41.5\n  }\n}";
        assert_eq!(sync_validation_json(&result), expected);

        let empty = SyncValidation {
            passed: true,
            n_frames: 5,
            max_timespread_ms: 0.0,
            timespread_alert_count: 0,
            ptp_offsets: vec![],
            camera_temperatures: vec![],
        };
        let text = sync_validation_json(&empty);
        assert!(text.contains("\"max_timespread_ms\": 0.0,"), "{text}");
        assert!(text.ends_with("\"ptp_offsets\": {},\n  \"camera_temperatures\": {}\n}"), "{text}");
        assert_eq!(json_float(f64::NAN), "NaN");
        assert_eq!(json_float(f64::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn diag_paths_follow_the_python_script() {
        let (dir, base) = diag_paths(Path::new("/data/rust_acq_tests/run1"), &SystemClock);
        let day = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(day.len(), 8);
        assert!(dir.starts_with("/data/rust_acq_tests/run1/diagnostics"));
        let name = base.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(&format!("diag_test_{day}_")) && name.len() == "diag_test_".len() + 15);
    }

    #[test]
    fn null_sinks_count_and_write_nothing() {
        let spec = LaneSpec {
            serial: "1".into(),
            width: 4,
            height: 2,
            pixel_format: encoder::sink::RawPixelFormat::BayerRG8,
            fps: 30.0,
        };
        let assignment = LaneAssignment {
            serial: "1".into(),
            encoder: encoder::capacity::LaneEncoder::Cpu,
            codec: Codec::H265,
        };
        let mut sink = NullSinks.open_lane(&spec, &assignment).unwrap();
        sink.begin_trial().unwrap();
        let segment = SegmentRef { tag: encoder::sink::SegTag(0), base_filename: Path::new("/x/base") };
        sink.push_placeholders(segment, 3).unwrap();
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (3, 0));
        assert!(summary.files.is_empty() && !summary.truncated);
        assert!(null_host().nvenc.is_none());
    }
}
