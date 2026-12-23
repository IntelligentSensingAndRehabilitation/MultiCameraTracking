//! [`EngineHandle`]: the server's view of the acquisition engine, and
//! [`StatusBus`], the engine's view of the server. Frozen by WP00.
//!
//! `EngineHandle` is the set of `FlirRecorder` methods that
//! `multi_camera/backend/fastapi.py` calls. Two implementations exist: the real
//! engine (`crate::engine`, WP24) and the API server's `MockEngine` (WP43),
//! whose behaviour comes only from the oracle's stub scenarios. WP00 freezes
//! the trait and its value types and ships **no** mock behaviour.
//!
//! # Calling convention
//!
//! Every method is **blocking**. The server calls them from
//! `tokio::task::spawn_blocking` while holding its control lock where plan §4.2
//! says so, never from a reactor thread. `start_acquisition` returns when the
//! trial is over. [`EngineHandle::stop_acquisition`] and the status getters are
//! safe to call from any thread at any time.
//!
//! # Errors
//!
//! Python reports failures by exception type and text: a `ValueError` from
//! `restore_camera_defaults` becomes a 404 with `str(e)`, anything unhandled a
//! 500, and a failed trial a `trial_failed` envelope carrying
//! `type(e).__name__` and `str(e)` (plan §7.10). [`EngineError`] therefore
//! carries exactly those two strings.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::NaiveDateTime;
use spin_api::SpinError;

use crate::types::{RawPixelFormat, SlabRef};

/// The status strings in which the system is busy (`_BUSY_PYSPIN_STATES`,
/// `fa:1386-1396`, mirrored in the frontend's `api.js`). Guarded routes answer
/// 409 while the status is one of these (plan §4.5).
pub const BUSY_STATES: [&str; 7] = [
    "Configuring",
    "Synchronizing",
    "Synchronized",
    "Starting",
    "Recording",
    "Resetting",
    "Reset complete. Waiting to reconfigure.",
];

/// `true` if `status` is in [`BUSY_STATES`].
pub fn is_busy_state(status: &str) -> bool {
    BUSY_STATES.contains(&status)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A failure of an engine operation: the Python exception it corresponds to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    /// `type(e).__name__`: `RuntimeError`, `ValueError`, `AttributeError`,
    /// `KeyError`, `SpinnakerException`, `CameraError`, ...
    pub exception_type: Cow<'static, str>,
    /// `str(e)`, verbatim.
    pub message: String,
}

impl EngineError {
    /// An error with an arbitrary Python exception type name.
    pub fn new(exception_type: impl Into<Cow<'static, str>>, message: impl Into<String>) -> Self {
        Self { exception_type: exception_type.into(), message: message.into() }
    }

    /// Python `RuntimeError(message)`.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new("RuntimeError", message)
    }

    /// Python `ValueError(message)`.
    pub fn value(message: impl Into<String>) -> Self {
        Self::new("ValueError", message)
    }

    /// `true` if the exception type name is exactly `name`.
    pub fn is_type(&self, name: &str) -> bool {
        self.exception_type == name
    }
}

impl fmt::Display for EngineError {
    /// `str(e)`: the message only, as Python prints it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

impl From<SpinError> for EngineError {
    fn from(err: SpinError) -> Self {
        Self::new(err.python_type_name(), err.to_string())
    }
}

// ---------------------------------------------------------------------------
// Status and diagnostics (engine → server)
// ---------------------------------------------------------------------------

/// One call of the Python status callback: `set_status(s)` passes the status
/// alone, `set_progress(p)` passes `(status, progress=p)` (B-2).
#[derive(Debug, Clone, PartialEq)]
pub struct StatusEvent {
    pub status: String,
    /// `Some` for a progress update; the `/ws` message then has both keys.
    pub progress: Option<f64>,
}

/// The `level` of a diagnostic envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagLevel {
    Ok,
    Info,
    Warn,
    Error,
}

impl DiagLevel {
    /// The wire spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }
}

/// A JSON-like value inside a diagnostic envelope's `details`. Dicts keep
/// insertion order, as Python's do.
#[derive(Debug, Clone, PartialEq)]
pub enum DiagValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<DiagValue>),
    Dict(Vec<(String, DiagValue)>),
}

impl From<&str> for DiagValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}
impl From<String> for DiagValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}
impl From<i64> for DiagValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}
impl From<bool> for DiagValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

/// The envelope `_fire_diagnostic_once` passes to the diagnostics callback
/// (B-3, plan Appendix C.2):
/// `{"level", "code", "message", "details": {"serial": s, **details}}` plus
/// `"remediation"` only when the list is non-empty.
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticEnvelope {
    pub level: DiagLevel,
    pub code: String,
    pub message: String,
    /// The camera serial, or `"?"` when none is known. It is the first key of
    /// the wire `details`.
    pub serial: String,
    /// The remaining `details` entries, in insertion order.
    pub details: Vec<(String, DiagValue)>,
    /// Remediation steps; omitted from the wire envelope when empty.
    pub remediation: Vec<String>,
}

/// Where the engine publishes status, progress and diagnostics.
///
/// The server implements it with one **ordered, unbounded** channel per
/// WebSocket hub, so `Recording → progress… → Idle` cannot be reordered and a
/// producer never blocks (plan §4.2 rule 7). Implementations must not block,
/// must not call back into the engine, and must not panic: Python prints and
/// swallows callback exceptions, and the engine relies on the same.
pub trait StatusBus: Send + Sync {
    /// The status callback.
    fn publish_status(&self, event: StatusEvent);
    /// The diagnostics callback. Deduplication (`(serial, code)` once per
    /// trial) happens in the engine before this is called.
    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope);
}

/// A bus that discards everything (`status_callback=None`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NullStatusBus;

impl StatusBus for NullStatusBus {
    fn publish_status(&self, _event: StatusEvent) {}
    fn publish_diagnostic(&self, _envelope: DiagnosticEnvelope) {}
}

/// A bus that records everything in publication order, for tests that compare
/// status and diagnostic sequences with the oracle.
#[derive(Debug, Default)]
pub struct RecordingStatusBus {
    events: parking_lot::Mutex<Vec<BusEvent>>,
}

/// One recorded publication of a [`RecordingStatusBus`].
#[derive(Debug, Clone, PartialEq)]
pub enum BusEvent {
    Status(StatusEvent),
    Diagnostic(DiagnosticEnvelope),
}

impl RecordingStatusBus {
    /// An empty recorder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Everything published so far, in order.
    pub fn events(&self) -> Vec<BusEvent> {
        self.events.lock().clone()
    }

    /// The non-progress status strings published so far, in order.
    pub fn statuses(&self) -> Vec<String> {
        self.events
            .lock()
            .iter()
            .filter_map(|e| match e {
                BusEvent::Status(s) if s.progress.is_none() => Some(s.status.clone()),
                _ => None,
            })
            .collect()
    }
}

impl StatusBus for RecordingStatusBus {
    fn publish_status(&self, event: StatusEvent) {
        self.events.lock().push(BusEvent::Status(event));
    }
    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        self.events.lock().push(BusEvent::Diagnostic(envelope));
    }
}

// ---------------------------------------------------------------------------
// Preview (engine → server)
// ---------------------------------------------------------------------------

/// One camera's contribution to a preview row.
#[derive(Debug, Clone)]
pub struct PreviewFrame {
    /// Index of the camera in `cam_serials` order.
    pub camera_index: u16,
    pub pixel_format: RawPixelFormat,
    pub width: u32,
    pub height: u32,
    /// The raw pixels, shared with the encoder lane. Holding the lease keeps
    /// one slab out of the lane's arena, so a sink keeps at most the newest row.
    pub slab: SlabRef,
}

/// The preview callback of `start_acquisition`.
///
/// Called on the aligner thread, so implementations only store the frames
/// (and wake their renderer); rendering happens elsewhere (plan §4.2).
pub trait PreviewSink: Send + Sync {
    /// A synchronized row was formed. `frames` holds the non-placeholder
    /// cameras only (DV13). The engine does not call this for a row in which
    /// every camera is a placeholder (K34).
    fn on_row(&self, frames: &[PreviewFrame]);
    /// The trial ended (`preview_callback(None)` at teardown). The sink drops
    /// every frame it still holds.
    fn on_end(&self);
}

// ---------------------------------------------------------------------------
// Requests and results (server → engine)
// ---------------------------------------------------------------------------

/// `CameraStatus` (`fra:25-35`): one entry of `GET /camera_status`. Field docs
/// give the Python (wire) names.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraStatus {
    /// `SerialNumber`.
    pub serial_number: String,
    /// `Status`, default `"Not Initialized"`.
    pub status: String,
    /// `PixelFormat`, default `""`.
    pub pixel_format: String,
    /// `BinningHorizontal`.
    pub binning_horizontal: i64,
    /// `BinningVertical`.
    pub binning_vertical: i64,
    /// `Width`.
    pub width: i64,
    /// `Height`.
    pub height: i64,
    /// `SyncOffset`: a float on the wire even when integral (`123.0`).
    pub sync_offset: f64,
}

impl CameraStatus {
    /// The model defaults for a serial.
    pub fn not_initialized(serial_number: impl Into<String>) -> Self {
        Self {
            serial_number: serial_number.into(),
            status: "Not Initialized".to_owned(),
            pixel_format: String::new(),
            binning_horizontal: 0,
            binning_vertical: 0,
            width: 0,
            height: 0,
            sync_offset: 0.0,
        }
    }
}

/// Arguments of `configure_cameras(config_file=None, num_cams=None, trigger=True)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigureRequest {
    /// Path of the YAML camera config; `None` is the no-config path.
    pub config_file: Option<PathBuf>,
    /// Number of cameras to open by index on the no-config path.
    pub num_cams: Option<u32>,
    /// Enable network-synchronized triggering.
    pub trigger: bool,
}

impl Default for ConfigureRequest {
    fn default() -> Self {
        Self { config_file: None, num_cams: None, trigger: true }
    }
}

/// Arguments of `start_acquisition` (`fra:1509-1519`), with Python's defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialRequest {
    /// `recording_path`: the base file name of the trial; `None` records
    /// nothing (preview, `validate_sync`).
    pub recording_path: Option<PathBuf>,
    /// `max_frames`.
    pub max_frames: i64,
    /// `diagnostics_level`.
    pub diagnostics_level: i64,
    /// `timespread_alert_threshold_ms`.
    pub timespread_alert_threshold_ms: f64,
    /// `sync_timeout_s`.
    pub sync_timeout_s: f64,
    /// `nic_interface`: `None` autodetects.
    pub nic_interface: Option<String>,
    /// `disk_device`: the backend passes `None`.
    pub disk_device: Option<String>,
    /// `frame_skip_recovery`.
    pub frame_skip_recovery: bool,
}

impl Default for TrialRequest {
    fn default() -> Self {
        Self {
            recording_path: None,
            max_frames: 1000,
            diagnostics_level: 1,
            timespread_alert_threshold_ms: 5.0,
            sync_timeout_s: 5.0,
            nic_interface: None,
            disk_device: None,
            frame_skip_recovery: true,
        }
    }
}

/// One element of the list `start_acquisition` returns: one written sidecar
/// file (`fra:806-815`, `882-891`). The server inserts one `Recording` row per
/// record.
#[derive(Debug, Clone, PartialEq)]
pub struct TrialRecord {
    /// `filename`: the segment's base file name.
    pub filename: String,
    /// `timestamp_spread`: `calculate_timespread_drift` of the segment.
    pub timestamp_spread: f64,
    /// `recording_timestamp`: local time of the segment's first row.
    pub recording_timestamp: NaiveDateTime,
    /// `duration`: seconds between the first and last row of the segment.
    pub duration: f64,
    /// `frame_skip_count`.
    pub frame_skip_count: i64,
}

/// The dict `validate_sync` returns (B-59).
#[derive(Debug, Clone, PartialEq)]
pub struct SyncValidation {
    pub passed: bool,
    pub n_frames: i64,
    pub max_timespread_ms: f64,
    pub timespread_alert_count: i64,
    /// `ptp_offsets`: `(serial, latched offset)` per readable camera, in
    /// camera order.
    pub ptp_offsets: Vec<(String, i64)>,
    /// `camera_temperatures`: `(serial, temperature)` per readable camera.
    pub camera_temperatures: Vec<(String, f64)>,
}

/// Arguments of `force_camera_ip` (`fra:2361-2368`), with Python's defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceIpRequest {
    pub mac: String,
    /// `None` auto-selects a free address on the camera interface's subnet.
    pub ip: Option<String>,
    pub mask: Option<String>,
    pub gateway: String,
    pub settle_seconds: f64,
    pub start_octet: u8,
}

impl ForceIpRequest {
    /// A request for `mac` with Python's defaults for everything else.
    pub fn new(mac: impl Into<String>) -> Self {
        Self {
            mac: mac.into(),
            ip: None,
            mask: None,
            gateway: "0.0.0.0".to_owned(),
            settle_seconds: 5.0,
            start_octet: 240,
        }
    }
}

/// The dict `force_camera_ip` returns: `{"mac", "ip"}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForceIpOutcome {
    pub mac: String,
    pub ip: String,
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

/// The acquisition engine as the server uses it. See the module docs for the
/// calling convention.
pub trait EngineHandle: Send + Sync {
    /// `get_acquisition_status()`: the current status string.
    fn status(&self) -> String;

    /// `set_status(status)`: store the status and publish it. The server uses
    /// it to force `Idle` after a failed trial.
    fn set_status(&self, status: &str);

    /// Serials of the cameras the engine currently holds, in `cam_serials`
    /// order; empty before configure and after `reset`/`close`.
    fn camera_serials(&self) -> Vec<String>;

    /// `configure_cameras(...)`: returns the per-camera status list.
    fn configure(&self, request: &ConfigureRequest) -> Result<Vec<CameraStatus>, EngineError>;

    /// `get_camera_status()`: live node reads, sorted by serial (B-57).
    fn camera_status(&self) -> Result<Vec<CameraStatus>, EngineError>;

    /// `start_acquisition(...)`: run one trial to completion and return its
    /// records. `preview` is the preview callback.
    fn start_acquisition(
        &self,
        request: &TrialRequest,
        preview: Option<Arc<dyn PreviewSink>>,
    ) -> Result<Vec<TrialRecord>, EngineError>;

    /// `validate_sync(n_frames, timespread_threshold_ms)`.
    fn validate_sync(
        &self,
        n_frames: i64,
        timespread_threshold_ms: f64,
    ) -> Result<SyncValidation, EngineError>;

    /// `stop_acquisition()`: set the stop latch. Never blocks and never fails;
    /// a stop with no trial running is a no-op for the next trial (K31 fixed:
    /// start clears the latch).
    fn stop_acquisition(&self);

    /// `set_excluded_serials(serials)`.
    fn set_excluded_serials(&self, serials: &BTreeSet<String>);

    /// `restore_camera_defaults(serial)` (B-60). An unknown serial is a
    /// `ValueError`.
    fn restore_camera_defaults(&self, serial: &str) -> Result<(), EngineError>;

    /// `force_camera_ip(...)`.
    fn force_camera_ip(&self, request: &ForceIpRequest) -> Result<ForceIpOutcome, EngineError>;

    /// `reset_cameras()`: hardware-reset the cameras (K25; scoped in test mode).
    fn reset_cameras(&self) -> Result<(), EngineError>;

    /// `reset()`: release every camera handle; sets no status.
    fn reset(&self) -> Result<(), EngineError>;

    /// `close()`: `DeInit` every camera and release the system instance.
    fn close(&self) -> Result<(), EngineError>;

    /// `get_salt()`.
    fn salt(&self) -> String;

    /// `set_salt(salt)`.
    fn set_salt(&self, salt: &str);

    /// `bump_config_hash(reason)`: returns the new hash, or `"?"` with no
    /// config (B-4).
    fn bump_config_hash(&self, reason: Option<&str>) -> String;

    /// First-pass lane-failure rule (plan §14.2 X4): `true` once a thread join
    /// exceeded its bound. Configure then refuses until the process restarts.
    fn needs_restart(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;
    use spin_api::SpinErrorCode;

    #[test]
    fn busy_states_match_python() {
        assert_eq!(BUSY_STATES.len(), 7);
        for s in ["Configuring", "Starting", "Recording", "Reset complete. Waiting to reconfigure."]
        {
            assert!(is_busy_state(s), "{s}");
        }
        for s in ["Idle", "Uninitialized", "", "recording"] {
            assert!(!is_busy_state(s), "{s}");
        }
    }

    #[test]
    fn engine_error_carries_python_type_and_str() {
        let e = EngineError::value("Camera 123 not found in self.cams (have: [])");
        assert!(e.is_type("ValueError"));
        assert_eq!(e.to_string(), "Camera 123 not found in self.cams (have: [])");

        let spin = SpinError::spinnaker(SpinErrorCode::NOT_INITIALIZED, "Camera is not initialized");
        let e = EngineError::from(spin);
        assert_eq!(e.exception_type, "SpinnakerException");
        assert_eq!(e.message, "Spinnaker: Camera is not initialized [-1002]");

        let e = EngineError::from(SpinError::not_readable("DeviceSerialNumber"));
        assert_eq!(e.exception_type, "CameraError");
    }

    #[test]
    fn python_defaults() {
        let t = TrialRequest::default();
        assert_eq!((t.max_frames, t.diagnostics_level), (1000, 1));
        assert_eq!((t.timespread_alert_threshold_ms, t.sync_timeout_s), (5.0, 5.0));
        assert!(t.frame_skip_recovery && t.recording_path.is_none());
        assert!(ConfigureRequest::default().trigger);
        let f = ForceIpRequest::new("00:11:22:33:44:55");
        assert_eq!((f.gateway.as_str(), f.settle_seconds, f.start_octet), ("0.0.0.0", 5.0, 240));
        let c = CameraStatus::not_initialized("21219799");
        assert_eq!((c.status.as_str(), c.sync_offset), ("Not Initialized", 0.0));
    }

    #[test]
    fn recording_bus_keeps_publication_order() {
        let bus = RecordingStatusBus::new();
        let shared: &dyn StatusBus = &bus;
        shared.publish_status(StatusEvent { status: "Recording".into(), progress: None });
        shared.publish_status(StatusEvent { status: "Recording".into(), progress: Some(0.5) });
        shared.publish_diagnostic(DiagnosticEnvelope {
            level: DiagLevel::Warn,
            code: "camera_grab_error".into(),
            message: "Camera 1 failed to deliver a frame: x".into(),
            serial: "1".into(),
            details: vec![("spinnaker_error".into(), "x".into())],
            remediation: vec![],
        });
        shared.publish_status(StatusEvent { status: "Idle".into(), progress: None });
        assert_eq!(bus.statuses(), ["Recording", "Idle"]);
        let events = bus.events();
        assert_eq!(events.len(), 4);
        assert!(matches!(&events[2], BusEvent::Diagnostic(d) if d.level.as_str() == "warn"));
        NullStatusBus.publish_status(StatusEvent { status: "Idle".into(), progress: None });
    }

    /// The server stores the engine as `Arc<dyn EngineHandle>`.
    #[test]
    fn traits_are_object_safe() {
        fn assert_object_safe(_: Option<&dyn EngineHandle>, _: Option<&dyn PreviewSink>) {}
        assert_object_safe(None, None);
    }
}
