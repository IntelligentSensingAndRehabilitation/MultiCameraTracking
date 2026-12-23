//! [`AppState`]: the state shared by every route, the Rust counterpart of
//! `GlobalState` and the module-level singletons of `fastapi.py`
//! (`fa:149-163`, `manager`, `diagnostics_manager`).
//!
//! | Python | Rust |
//! |---|---|
//! | `state.acquisition` (`FlirRecorder`) | [`AppState::recorder`] (an [`Recorder`]: the frozen `EngineHandle` plus the three attributes the server reads) |
//! | `state.recording_status`, `receive_status` | [`AppState::recording_status`], [`AppState::set_status`], [`ServerBus`] |
//! | `manager`, `diagnostics_manager`, `preview_queue` | [`AppState::ws`] ([`crate::ws::Hubs`]) |
//! | `broadcast_event` | [`AppState::broadcast_event`] |
//! | `state.current_session`, `selected_camera`, `last_session_insights` | the fields of the same names |
//! | `AppStatus.should_exit` | [`AppState::shutdown`] |
//! | the control lock (no Python counterpart, plan §4.2) | [`AppState::ctl`] |
//!
//! Collaborators owned by other packages (the SQLite handle, the health cache
//! and poller, the preview renderer, the DJ-bridge client) are not fields:
//! their packages register them as *services* ([`AppState::insert_service`],
//! [`AppState::service`]) keyed by type, so this file does not change when
//! they land.

use std::any::{Any, TypeId};
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use acquisition_core::{
    CameraStatus, Clock, ConfigureRequest, DiagValue, DiagnosticEnvelope, EngineError,
    EngineHandle, ForceIpOutcome, ForceIpRequest, PreviewSink, StatusBus, StatusEvent,
    SyncValidation, SystemClock, TrialRecord, TrialRequest,
};
use chrono::NaiveDate;
use parking_lot::{Mutex, RwLock};
use pycompat::pyjson::{PyInt, PyValue};
use tokio_util::sync::CancellationToken;

use crate::ctl::ControlPlane;
use crate::shutdown::InFlight;
use crate::preview_h264::PreviewH264Backend;
use crate::wire::{self, Profile};
use crate::ws::{Hubs, Keepalive};

/// The acquisition backend as the server sees it: the frozen
/// [`EngineHandle`] plus the three recorder attributes `fastapi.py` reads
/// directly (`acquisition.config_file`, `camera_config` for the expected
/// serials of the health checks, and the exclusion set echoed by the
/// exclude/include routes).
///
/// Implemented by [`crate::mock_engine::MockEngine`] and, through the engine
/// bridge (WP45b), by the real engine.
pub trait Recorder: EngineHandle {
    /// `acquisition.config_file`: the path given to the last configure, or
    /// `None` before any configure and after `reset()`/`close()`.
    fn config_file(&self) -> Option<String>;

    /// `acquisition.camera_config`: the loaded YAML document, if any. It
    /// survives `reset()`/`close()`, as in Python.
    fn camera_config(&self) -> Option<PyValue>;

    /// The serials currently excluded from configure (K16).
    fn excluded_serials(&self) -> BTreeSet<String>;
}

/// The recorder of a server with no acquisition backend attached: it holds
/// no cameras, and every operation that needs an engine fails as an unhandled
/// `RuntimeError` (a text 500). Status handling works, so read routes do.
#[derive(Debug)]
pub struct NullRecorder {
    status: Mutex<String>,
    salt: Mutex<String>,
}

impl NullRecorder {
    /// A recorder in the `Uninitialized` state.
    pub fn new() -> Self {
        Self {
            status: Mutex::new("Uninitialized".to_owned()),
            salt: Mutex::new(String::new()),
        }
    }

    fn unavailable<T>() -> Result<T, EngineError> {
        Err(EngineError::runtime(
            "no acquisition backend is attached to this server",
        ))
    }
}

impl Default for NullRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineHandle for NullRecorder {
    fn status(&self) -> String {
        self.status.lock().clone()
    }
    fn set_status(&self, status: &str) {
        *self.status.lock() = status.to_owned();
    }
    fn camera_serials(&self) -> Vec<String> {
        Vec::new()
    }
    fn configure(&self, _request: &ConfigureRequest) -> Result<Vec<CameraStatus>, EngineError> {
        Self::unavailable()
    }
    fn camera_status(&self) -> Result<Vec<CameraStatus>, EngineError> {
        Ok(Vec::new())
    }
    fn start_acquisition(
        &self,
        _request: &TrialRequest,
        _preview: Option<Arc<dyn PreviewSink>>,
    ) -> Result<Vec<TrialRecord>, EngineError> {
        Self::unavailable()
    }
    fn validate_sync(
        &self,
        _n_frames: i64,
        _threshold_ms: f64,
    ) -> Result<SyncValidation, EngineError> {
        Self::unavailable()
    }
    fn stop_acquisition(&self) {}
    fn set_excluded_serials(&self, _serials: &BTreeSet<String>) {}
    fn restore_camera_defaults(&self, _serial: &str) -> Result<(), EngineError> {
        Self::unavailable()
    }
    fn force_camera_ip(&self, _request: &ForceIpRequest) -> Result<ForceIpOutcome, EngineError> {
        Self::unavailable()
    }
    fn reset_cameras(&self) -> Result<(), EngineError> {
        Self::unavailable()
    }
    fn reset(&self) -> Result<(), EngineError> {
        Ok(())
    }
    fn close(&self) -> Result<(), EngineError> {
        Ok(())
    }
    fn salt(&self) -> String {
        self.salt.lock().clone()
    }
    fn set_salt(&self, salt: &str) {
        *self.salt.lock() = salt.to_owned();
    }
    fn bump_config_hash(&self, _reason: Option<&str>) -> String {
        "?".to_owned()
    }
    fn needs_restart(&self) -> bool {
        false
    }
}

impl Recorder for NullRecorder {
    fn config_file(&self) -> Option<String> {
        None
    }
    fn camera_config(&self) -> Option<PyValue> {
        None
    }
    fn excluded_serials(&self) -> BTreeSet<String> {
        BTreeSet::new()
    }
}

/// `Session` (`fa:` model): the participant session recordings go into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Session {
    /// Participant name (after ID normalisation).
    pub participant_name: String,
    /// The session's date (local date at creation).
    pub session_date: NaiveDate,
    /// `data/{participant}/{YYYYMMDD}`.
    pub recording_path: String,
}

/// Settings fixed at startup. The defaults are the Python module constants.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    /// `CONFIG_PATH` (`/configs/`). Overridable for tests only.
    pub config_path: PathBuf,
    /// `RECORDING_BASE` (`data`), relative to the working directory.
    pub recording_base: PathBuf,
    /// `DATA_VOLUME` (default `/data`): the filesystem whose free space
    /// `/status` reports.
    pub data_volume: PathBuf,
    /// `DISK_SPACE_WARNING_THRESHOLD_GB` (default 50).
    pub disk_space_warning_threshold_gb: f64,
    /// `true` only with `MCT_PRODUCTION=1`. Everything else is test mode
    /// (plan §9): port 8001, scoped camera resets (DV9).
    pub production: bool,
    /// WebSocket keepalive (20 s / 20 s, plan §7.10).
    pub keepalive: Keepalive,
    /// `MCT_PREVIEW_H264_ENCODER`: the encoder of the
    /// `/video_ws?codec=h264|auto` preview (DV29), `None` for none. Default
    /// libx264; used only in builds with `ffmpeg-nvenc`.
    pub preview_h264: Option<PreviewH264Backend>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            config_path: PathBuf::from("/configs/"),
            recording_base: PathBuf::from("data"),
            data_volume: PathBuf::from("/data"),
            disk_space_warning_threshold_gb: 50.0,
            production: false,
            keepalive: Keepalive::default(),
            preview_h264: Some(PreviewH264Backend::Cpu),
        }
    }
}

impl ServerConfig {
    /// The configuration from the process environment, with Python's
    /// defaults. `MCT_CONFIG_PATH` overrides `/configs/` in test mode only.
    pub fn from_env() -> Self {
        let production = crate::app::is_production(std::env::var("MCT_PRODUCTION").ok().as_deref());
        let mut config = Self {
            production,
            ..Self::default()
        };
        if let Ok(volume) = std::env::var("DATA_VOLUME") {
            config.data_volume = PathBuf::from(volume);
        }
        // Python: float(os.environ.get(..., "50")); an unparsable value is a
        // startup error there, the default here.
        if let Some(threshold) = std::env::var("DISK_SPACE_WARNING_THRESHOLD_GB")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
        {
            config.disk_space_warning_threshold_gb = threshold;
        }
        let setting = std::env::var("MCT_PREVIEW_H264_ENCODER").ok();
        match PreviewH264Backend::from_setting(setting.as_deref()) {
            Ok(backend) => config.preview_h264 = backend,
            Err(value) => tracing::warn!(
                "MCT_PREVIEW_H264_ENCODER={value:?} is not libx264, h264_nvenc or off; using libx264"
            ),
        }
        if !production {
            if let Ok(path) = std::env::var("MCT_CONFIG_PATH") {
                config.config_path = PathBuf::from(path);
            }
        }
        config
    }
}

type ServiceMap = HashMap<TypeId, Arc<dyn Any + Send + Sync>>;

/// Shared server state. Cheap to clone; clones share everything.
#[derive(Clone)]
pub struct AppState {
    /// The control lock and the camera-status cache (plan §4.2).
    pub ctl: ControlPlane,
    /// Startup settings.
    pub config: Arc<ServerConfig>,
    /// Wall and monotonic clocks (frozen in tests).
    pub clock: Arc<dyn Clock>,
    /// The WebSocket hubs and the preview mailbox.
    pub ws: Hubs,
    /// Cancelled when the process is shutting down (`AppStatus.should_exit`).
    pub shutdown: CancellationToken,
    /// HTTP requests being handled right now (graceful shutdown waits for
    /// them, plan §4.6 step 1).
    pub in_flight: InFlight,
    /// `state.current_session`.
    pub current_session: Arc<RwLock<Option<Session>>>,
    /// `state.selected_camera`. An arbitrary-precision int: Python echoes
    /// whatever integer the client sent.
    pub selected_camera: Arc<RwLock<Option<PyInt>>>,
    /// `state.last_session_insights`: the insight messages already broadcast
    /// for the current session (reset by `POST /session`).
    pub last_session_insights: Arc<Mutex<BTreeSet<String>>>,
    recorder: Arc<RwLock<Arc<dyn Recorder>>>,
    recording_status: Arc<Mutex<String>>,
    services: Arc<RwLock<ServiceMap>>,
}

impl fmt::Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("recording_status", &*self.recording_status.lock())
            .field("ctl_held", &self.ctl.is_held())
            .field("config", &self.config)
            .field("current_session", &*self.current_session.read())
            .finish_non_exhaustive()
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::with_config(ServerConfig::default())
    }
}

impl AppState {
    /// State with a free control lock, no session, no backend
    /// ([`NullRecorder`]), the system clock and Python's default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// As [`AppState::new`], with explicit settings.
    pub fn with_config(config: ServerConfig) -> Self {
        Self {
            ctl: ControlPlane::new(),
            ws: Hubs::new(config.keepalive)
                .with_h264_factory(crate::preview_h264::default_factory(config.preview_h264)),
            config: Arc::new(config),
            clock: Arc::new(SystemClock),
            shutdown: CancellationToken::new(),
            in_flight: InFlight::default(),
            current_session: Arc::default(),
            selected_camera: Arc::default(),
            last_session_insights: Arc::default(),
            recorder: Arc::new(RwLock::new(Arc::new(NullRecorder::new()))),
            // `GlobalState.recording_status` starts as "" (`fa:152`); the
            // recorder's constructor then publishes "Uninitialized".
            recording_status: Arc::default(),
            services: Arc::default(),
        }
    }

    /// Replace the clock (tests: a frozen clock).
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    // -- recorder ---------------------------------------------------------

    /// The acquisition backend (`state.acquisition`).
    pub fn recorder(&self) -> Arc<dyn Recorder> {
        Arc::clone(&self.recorder.read())
    }

    /// Install the acquisition backend (startup, and the test-control
    /// `/__test/recorder` hook).
    pub fn set_recorder(&self, recorder: Arc<dyn Recorder>) {
        *self.recorder.write() = recorder;
    }

    /// The bus an engine publishes to: status changes go to
    /// [`AppState::set_status`], diagnostics to `/ws/diagnostics`.
    pub fn bus(&self) -> Arc<ServerBus> {
        Arc::new(ServerBus {
            state: self.clone(),
        })
    }

    // -- status -----------------------------------------------------------

    /// `state.recording_status` (`""` until the first status).
    pub fn recording_status(&self) -> String {
        self.recording_status.lock().clone()
    }

    /// `true` if the status is in `_BUSY_PYSPIN_STATES`.
    pub fn is_busy(&self) -> bool {
        acquisition_core::BUSY_STATES.contains(&self.recording_status.lock().as_str())
    }

    /// `receive_status(status, progress)` (`fa:415-433`): store the status
    /// and broadcast `{"status": s}` or `{"status": s, "progress": p}` on
    /// `/ws`. Callable from any thread; never blocks.
    ///
    /// The store and the enqueue happen under one lock, so two producers on
    /// different threads cannot be observed in one order by
    /// `/recording_status` and in the other by `/ws` (plan §4.2 rule 7).
    pub fn set_status(&self, status: &str, progress: Option<PyValue>) {
        let mut current = self.recording_status.lock();
        status.clone_into(&mut current);
        let mut pairs = vec![(PyValue::str("status"), PyValue::str(status))];
        match progress {
            Some(progress) => pairs.push((PyValue::str("progress"), progress)),
            None => tracing::info!("Status: {status}"),
        }
        self.ws.status.publish_json(&PyValue::Dict(pairs));
    }

    /// Register a `/ws` client with `{"status": <current>}` queued first
    /// (capture-system#148), unless no status was ever set (`""`). The read
    /// and the registration happen under the status lock, so a concurrent
    /// [`AppState::set_status`] is either the greeting or the next frame,
    /// never lost and never reordered.
    pub fn register_status_client(&self) -> crate::ws::Registration {
        let current = self.recording_status.lock();
        let initial = if current.is_empty() {
            None
        } else {
            let message = PyValue::dict([("status", PyValue::str(current.as_str()))]);
            wire::dumps(&message, Profile::Ws).ok().map(Arc::<str>::from)
        };
        self.ws.status.register_with(initial)
    }

    /// Set `state.recording_status` **without** a `/ws` message: the silent
    /// `Starting` of `/new_trial` (K18) and the test-control state hook.
    pub fn set_status_silently(&self, status: &str) {
        status.clone_into(&mut self.recording_status.lock());
    }

    // -- diagnostics ------------------------------------------------------

    /// `broadcast_event(event_type, level, code, message, details)`
    /// (`fa:334-355`): the envelope
    /// `{"type","level","code","message","details","ts"}` on
    /// `/ws/diagnostics`, with `ts = utcnow().isoformat() + "Z"` (K38). A
    /// `None` or empty `details` is `{}`. Never dedupes (Appendix C.1 layer 2).
    pub fn broadcast_event(
        &self,
        event_type: &str,
        level: &str,
        code: &str,
        message: &str,
        details: Option<PyValue>,
    ) {
        let details = match details {
            Some(PyValue::Dict(pairs)) if !pairs.is_empty() => PyValue::Dict(pairs),
            _ => PyValue::Dict(Vec::new()),
        };
        let ts = pycompat::isoformat::isoformat_z(&self.clock.utc_now());
        let envelope = PyValue::dict([
            ("type", PyValue::str(event_type)),
            ("level", PyValue::str(level)),
            ("code", PyValue::str(code)),
            ("message", PyValue::str(message)),
            ("details", details),
            ("ts", PyValue::str(ts)),
        ]);
        self.ws.diagnostics.publish_json(&envelope);
    }

    // -- services ---------------------------------------------------------

    /// Register a collaborator (database handle, health cache, bridge client,
    /// …), replacing any earlier one of the same type.
    pub fn insert_service<T: Any + Send + Sync>(&self, service: Arc<T>) {
        self.services.write().insert(TypeId::of::<T>(), service);
    }

    /// The registered collaborator of type `T`, if any.
    pub fn service<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        let entry = self.services.read().get(&TypeId::of::<T>()).cloned()?;
        entry.downcast::<T>().ok()
    }
}

/// The engine's view of the server: [`StatusBus`] over an [`AppState`].
#[derive(Debug, Clone)]
pub struct ServerBus {
    state: AppState,
}

impl ServerBus {
    /// `set_status`/`set_progress` with a progress value of any JSON type.
    /// The real engine publishes floats; the mock engine replays whatever a
    /// scenario scripted (an `int` progress is written `1`, not `1.0`).
    pub fn publish_status_value(&self, status: &str, progress: Option<PyValue>) {
        self.state.set_status(status, progress);
    }
}

impl StatusBus for ServerBus {
    fn publish_status(&self, event: StatusEvent) {
        self.state
            .set_status(&event.status, event.progress.map(PyValue::Float));
    }

    /// `_on_acquisition_diagnostic` (`fa:283-303`): a `session_insight`
    /// envelope whose details are `{"serial": s, **details}` plus
    /// `remediation` when the list is non-empty.
    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        let mut details = vec![(PyValue::str("serial"), PyValue::str(envelope.serial))];
        for (key, value) in envelope.details {
            let value = diag_to_py(value);
            match details
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some(key.as_str()))
            {
                Some(slot) => slot.1 = value,
                None => details.push((PyValue::str(key), value)),
            }
        }
        if !envelope.remediation.is_empty() {
            let steps = PyValue::List(envelope.remediation.into_iter().map(PyValue::str).collect());
            match details
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some("remediation"))
            {
                Some(slot) => slot.1 = steps,
                None => details.push((PyValue::str("remediation"), steps)),
            }
        }
        self.state.broadcast_event(
            "session_insight",
            envelope.level.as_str(),
            &envelope.code,
            &envelope.message,
            Some(PyValue::Dict(details)),
        );
    }
}

/// A diagnostic detail value as a JSON-shaped Python value.
pub fn diag_to_py(value: DiagValue) -> PyValue {
    match value {
        DiagValue::Null => PyValue::None,
        DiagValue::Bool(b) => PyValue::Bool(b),
        DiagValue::Int(i) => PyValue::from(i),
        DiagValue::Float(x) => PyValue::Float(x),
        DiagValue::Str(s) => PyValue::str(s),
        DiagValue::List(items) => PyValue::List(items.into_iter().map(diag_to_py).collect()),
        DiagValue::Dict(pairs) => PyValue::Dict(
            pairs
                .into_iter()
                .map(|(k, v)| (PyValue::str(k), diag_to_py(v)))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use acquisition_core::{DiagLevel, ManualClock};

    fn frozen() -> Arc<ManualClock> {
        let t = NaiveDate::from_ymd_opt(2026, 3, 7)
            .unwrap()
            .and_hms_micro_opt(14, 5, 9, 123_456)
            .unwrap();
        Arc::new(ManualClock::new(std::time::Duration::ZERO, t, t))
    }

    #[test]
    fn defaults_match_the_python_module_constants() {
        let state = AppState::new();
        assert_eq!(state.recording_status(), "");
        assert!(!state.is_busy());
        assert!(state.current_session.read().is_none());
        assert!(state.selected_camera.read().is_none());
        assert_eq!(state.config.config_path, PathBuf::from("/configs/"));
        assert_eq!(state.config.recording_base, PathBuf::from("data"));
        assert!(!state.config.production);
        assert_eq!(state.recorder().status(), "Uninitialized");
        assert!(state.recorder().camera_status().unwrap().is_empty());
        assert_eq!(state.recorder().bump_config_hash(None), "?");
    }

    #[test]
    fn status_is_stored_and_broadcast() {
        let state = AppState::new();
        let mut conn = state.ws.status.register();
        state.set_status("Recording", None);
        state.set_status("Recording", Some(PyValue::Float(1.0 / 18000.0)));
        state.set_status("Recording", Some(PyValue::from(1_i64)));
        state.set_status_silently("Starting");
        assert_eq!(state.recording_status(), "Starting");
        assert!(state.is_busy());
        assert_eq!(
            conn.drain(),
            [
                r#"{"status":"Recording"}"#,
                r#"{"status":"Recording","progress":5.555555555555556e-05}"#,
                r#"{"status":"Recording","progress":1}"#,
            ]
        );
    }

    #[test]
    fn bus_forwards_engine_events() {
        let state = AppState::new().with_clock(frozen());
        let mut status = state.ws.status.register();
        let mut diag = state.ws.diagnostics.register();
        let bus = state.bus();
        bus.publish_status(StatusEvent {
            status: "Idle".into(),
            progress: None,
        });
        bus.publish_status(StatusEvent {
            status: "Recording".into(),
            progress: Some(1.0),
        });
        bus.publish_diagnostic(DiagnosticEnvelope {
            level: DiagLevel::Warn,
            code: "camera_grab_error".into(),
            message:
                "Camera 20000002 failed to deliver a frame: Spinnaker: Image incomplete [-1011]"
                    .into(),
            serial: "20000002".into(),
            details: vec![(
                "spinnaker_error".into(),
                DiagValue::from("Spinnaker: Image incomplete [-1011]"),
            )],
            remediation: Vec::new(),
        });
        bus.publish_diagnostic(DiagnosticEnvelope {
            level: DiagLevel::Error,
            code: "ptp_node_not_writable".into(),
            message: "m".into(),
            serial: "?".into(),
            details: Vec::new(),
            remediation: vec!["step 1".into(), "step 2".into()],
        });
        assert_eq!(state.recording_status(), "Recording");
        assert_eq!(
            status.drain(),
            [
                r#"{"status":"Idle"}"#,
                r#"{"status":"Recording","progress":1.0}"#
            ]
        );
        // Byte-identical to the ws_sequences transcript (frozen clock).
        assert_eq!(
            diag.drain(),
            [
                "{\"type\":\"session_insight\",\"level\":\"warn\",\"code\":\"camera_grab_error\",\"message\":\"Camera 20000002 \
                 failed to deliver a frame: Spinnaker: Image incomplete [-1011]\",\"details\":{\"serial\":\"20000002\",\
                 \"spinnaker_error\":\"Spinnaker: Image incomplete [-1011]\"},\"ts\":\"2026-03-07T14:05:09.123456Z\"}",
                "{\"type\":\"session_insight\",\"level\":\"error\",\"code\":\"ptp_node_not_writable\",\"message\":\"m\",\
                 \"details\":{\"serial\":\"?\",\"remediation\":[\"step 1\",\"step 2\"]},\"ts\":\"2026-03-07T14:05:09.123456Z\"}",
            ]
        );
    }

    #[test]
    fn broadcast_event_defaults_details_to_an_empty_object() {
        let state = AppState::new().with_clock(frozen());
        let mut diag = state.ws.diagnostics.register();
        state.broadcast_event(
            "health_report",
            "error",
            "dhcp_service_down",
            "The camera IP server is not running.",
            None,
        );
        assert_eq!(
            diag.drain(),
            ["{\"type\":\"health_report\",\"level\":\"error\",\"code\":\"dhcp_service_down\",\"message\":\"The camera IP \
              server is not running.\",\"details\":{},\"ts\":\"2026-03-07T14:05:09.123456Z\"}"]
        );
    }

    #[test]
    fn services_are_keyed_by_type() {
        #[derive(Debug, PartialEq)]
        struct Db(u32);
        struct Other;
        let state = AppState::new();
        assert!(state.service::<Db>().is_none());
        state.insert_service(Arc::new(Db(7)));
        assert_eq!(*state.clone().service::<Db>().unwrap(), Db(7));
        assert!(state.service::<Other>().is_none());
        state.insert_service(Arc::new(Db(8)));
        assert_eq!(state.service::<Db>().unwrap().0, 8);
    }
}
