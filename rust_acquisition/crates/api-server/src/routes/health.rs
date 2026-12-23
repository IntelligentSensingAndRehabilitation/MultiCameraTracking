//! `health` routes (plan Appendix B, §7.11): `/health*`,
//! `/health/session_summary` and the `/ws/diagnostics` WebSocket.
//! Implemented by WP45a.
//!
//! | Route | Python | Body |
//! |---|---|---|
//! | `GET /api/v1/health` | `get_health` (`fa:654`) | `HealthCheckReport` |
//! | `GET /api/v1/health/dhcp` | `fa:660` | `DhcpServerStatus` |
//! | `GET /api/v1/health/cameras` | `fa:666` | `CameraReachabilityReport` |
//! | `GET /api/v1/health/host_network` | `fa:672` | `HostNetworkStatus` |
//! | `POST /api/v1/health/refresh` | `fa:678` | `HealthCheckReport`, bypassing the cache |
//! | `GET /api/v1/health/session_summary` | `fa:798` | `SessionSummaryReport` from the DJ bridge; 404 `No current session` |
//! | WS `/api/v1/ws/diagnostics` | `fa:1825` | diagnostic envelopes (Appendix C) |
//!
//! The checks, the TTL cache and the idle poller are the `health` crate
//! (WP41). This module owns their wiring to the server:
//!
//! * [`HealthService`] - the configuration, the cache (on the server's
//!   monotonic clock), the data sources and the poller. One per server,
//!   created on first use from the process environment, or registered by a
//!   test with scripted sources.
//! * [`health_report`] - `_get_health_report` (`fa:616-651`). It runs on a
//!   blocking thread and never takes the control lock (plan §4.2 rule 5);
//!   camera enumeration is skipped while the status is BUSY.
//! * [`refresh_after_configure`] - `_refresh_health_after_configure`
//!   (`fa:1405-1421`), used by every route that reconfigures cameras.
//! * [`start_poller`] - the idle poller, started by the first successful
//!   non-empty `POST /current_config`; its stop-and-join is registered with
//!   the shutdown sequence (plan §4.6 step 3).

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use chrono::{TimeZone, Utc};
use health::cache::HealthCache;
use health::cameras::{check_camera_reachability, CameraCheck, RecorderView};
use health::config::HealthConfig;
use health::host_network::HostRoots;
use health::models::{CameraReachabilityReport, HealthCheckReport, ToJson};
use health::poller::{poll_broadcast, HealthIdlePoller};
use health::run::{
    no_cameras_to_enumerate, run_health_check, should_skip_camera_enumeration, CheckRequest,
    HealthSources,
};
use http::StatusCode;
use parking_lot::{Mutex, RwLock};
use pycompat::pyjson::PyValue;
use spin_api::NodeValue;

use crate::app::RouteInfo;
use crate::errors::{bytes_response, internal_server_error, ApiError};
use crate::mock_engine::MockEngine;
use crate::routes::db::{blocking, service_or_insert_with};
use crate::routes::dj_proxy;
use crate::shutdown::ShutdownHooks;
use crate::state::{AppState, Recorder};
use crate::ws;

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/api/v1/health", any(get_health))
        .route("/api/v1/health/dhcp", any(get_health_dhcp))
        .route("/api/v1/health/cameras", any(get_health_cameras))
        .route("/api/v1/health/host_network", any(get_health_host_network))
        .route("/api/v1/health/refresh", any(refresh_health))
        .route("/api/v1/health/session_summary", any(get_session_summary))
        .route("/api/v1/ws/diagnostics", any(ws::endpoints::diagnostics))
}

// ---------------------------------------------------------------------------
// The service
// ---------------------------------------------------------------------------

/// The health collaborators of one server (`state.health_config`,
/// `state._health_cache`, `state._health_poller` in Python).
pub struct HealthService {
    /// `HealthConfig.from_env()`. Behind a lock because the test-control
    /// surface changes the deployment mode at run time.
    pub config: RwLock<HealthConfig>,
    /// The TTL cache behind the `/health*` routes.
    pub cache: HealthCache,
    /// The data sources of the checks.
    pub sources: Arc<HealthSources>,
    poller: Mutex<Option<Arc<HealthIdlePoller>>>,
}

impl std::fmt::Debug for HealthService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HealthService")
            .field("config", &*self.config.read())
            .field("poller_started", &self.poller_started())
            .finish_non_exhaustive()
    }
}

impl HealthService {
    /// A service over `sources`, with its cache on the server's monotonic
    /// clock (`time.monotonic()` in Python, frozen in tests).
    pub fn new(state: &AppState, config: HealthConfig, sources: HealthSources) -> Self {
        let clock = Arc::clone(&state.clock);
        Self {
            config: RwLock::new(config),
            cache: HealthCache::with_clock(Box::new(move || clock.monotonic().as_secs_f64())),
            sources: Arc::new(sources),
            poller: Mutex::new(None),
        }
    }

    /// The production service: configuration from the process environment
    /// and the host readers. Camera enumeration needs a Spinnaker backend,
    /// which the hardware packages add; without one both enumerators find
    /// nothing, as Python does when PySpin cannot be imported.
    pub fn from_env(state: &AppState) -> Self {
        Self::new(
            state,
            HealthConfig::from_process_env(),
            HealthSources::host(HostRoots::default()),
        )
    }

    /// `true` once [`start_poller`] attached a poll thread.
    pub fn poller_started(&self) -> bool {
        self.poller
            .lock()
            .as_ref()
            .is_some_and(|poller| poller.is_started())
    }

    /// Stop the poller and wait for its thread (lifespan exit, `fa:514`).
    pub fn stop_poller(&self) {
        if let Some(poller) = self.poller.lock().take() {
            poller.stop();
        }
    }
}

/// The server's [`HealthService`], created from the environment on first use.
///
/// A test-control server (one prepared with
/// [`crate::test_control::prepare`]) never reads the host: its sources are
/// the fields of `POST /__test/health`, as the oracle harness replaces
/// Python's readers with the scenario's `health` section.
pub fn health_service(state: &AppState) -> Arc<HealthService> {
    service_or_insert_with(state, || {
        #[cfg(feature = "test-control")]
        if let Some(overrides) = state.service::<crate::test_control::TestOverrides>() {
            let lookup =
                move |key: &str| crate::test_control::TestOverrides::lookup(&overrides.health, key);
            return HealthService::new(
                state,
                HealthConfig::from_process_env(),
                scripted::sources(Arc::new(lookup)),
            );
        }
        HealthService::from_env(state)
    })
}

// ---------------------------------------------------------------------------
// Scripted sources (tests and the test-control surface)
// ---------------------------------------------------------------------------

/// Health data sources that read a scenario's `health` fields (plan §7.11
/// "injectable roots"; `OracleHarness._install_health_sources` in the
/// oracle) instead of the host. Used by the in-process replay and by
/// `POST /__test/health`.
#[cfg(any(test, feature = "test-control"))]
pub mod scripted {
    use std::sync::Arc;

    use health::host_network::{HostRoots, Ipv4Network, LinkState};
    use health::models::{DetectedCamera, WrongSubnetCamera};
    use health::run::HealthSources;
    use pycompat::pyjson::PyValue;

    /// The current value of one `health` field (`ip_addr`, `host_subnet`,
    /// `enumerated`, `wrong_subnet`, `link_state`, `rmem_max`, `power`), or
    /// `None` when the script does not set it.
    pub type Lookup = dyn Fn(&str) -> Option<PyValue> + Send + Sync;

    fn text_of(value: &PyValue) -> String {
        value
            .as_str()
            .map_or_else(|| crate::wire::py_repr(value), str::to_owned)
    }

    /// `str(make_exception(spec))` of a `{raise: {class, text}}` field.
    fn raise_text(value: &PyValue) -> Option<String> {
        let raise = value.get("raise")?;
        Some(raise.get("text").map(text_of).unwrap_or_default())
    }

    fn opt_str(value: Option<&PyValue>) -> Option<String> {
        value.filter(|v| !v.is_none()).map(text_of)
    }

    fn opt_int(value: Option<&PyValue>) -> Option<i64> {
        value.and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|x| x as i64)))
    }

    /// Sources that ask `lookup` at every check and never read the host: an
    /// absent field is the oracle's default (no address, no interface, no
    /// cameras, no power information).
    pub fn sources(lookup: Arc<Lookup>) -> HealthSources {
        // The host constructor only supplies the struct; every reader is replaced.
        let mut sources = HealthSources::host(HostRoots::default());
        let l = Arc::clone(&lookup);
        sources.ip_addr_runner = Arc::new(move |_| match l("ip_addr") {
            Some(value) => match raise_text(&value) {
                Some(text) => Err(text),
                None if value.is_none() => Ok(String::new()),
                None => Ok(text_of(&value)),
            },
            None => Ok(String::new()),
        });
        let l = Arc::clone(&lookup);
        sources.camera_enumerator = Arc::new(move || {
            let Some(found) = l("enumerated") else {
                return Ok(Vec::new());
            };
            if let Some(text) = raise_text(&found) {
                return Err(text);
            }
            Ok(found
                .as_list()
                .unwrap_or(&[])
                .iter()
                .map(|cam| DetectedCamera {
                    serial: cam.get("serial").map(text_of).unwrap_or_default(),
                    ip: opt_str(cam.get("ip")),
                    link_speed_mbps: opt_int(cam.get("link_speed_mbps")),
                    link_throughput_bytes_per_sec: None,
                })
                .collect())
        });
        let l = Arc::clone(&lookup);
        sources.wrong_subnet_enumerator = Arc::new(move || {
            let Some(found) = l("wrong_subnet") else {
                return Ok(Vec::new());
            };
            if let Some(text) = raise_text(&found) {
                return Err(text);
            }
            Ok(found
                .as_list()
                .unwrap_or(&[])
                .iter()
                .map(|cam| WrongSubnetCamera {
                    mac: cam.get("mac").map(text_of).unwrap_or_default(),
                    current_ip: opt_str(cam.get("current_ip")),
                    model: opt_str(cam.get("model")),
                })
                .collect())
        });
        let l = Arc::clone(&lookup);
        sources.host_interface_network = Arc::new(move |_| {
            let cidr = opt_str(l("host_subnet").as_ref())?;
            let (address, prefix) = cidr.split_once('/')?;
            Ipv4Network::new(address.parse().ok()?, prefix.parse().ok()?)
        });
        let l = Arc::clone(&lookup);
        sources.link_state = Arc::new(move |_| {
            let Some(link) = l("link_state") else {
                return LinkState::ABSENT;
            };
            LinkState {
                present: link.get("present").is_some_and(PyValue::is_truthy),
                carrier: link.get("carrier").and_then(PyValue::as_bool),
                mtu: opt_int(link.get("mtu")),
            }
        });
        let l = Arc::clone(&lookup);
        sources.sysctl_int = Arc::new(move |key| {
            (key == "net.core.rmem_max")
                .then(|| opt_int(l("rmem_max").as_ref()))
                .flatten()
        });
        let l = Arc::clone(&lookup);
        sources.ac_online = Arc::new(move || {
            l("power").and_then(|p| p.get("ac_online").and_then(PyValue::as_bool))
        });
        let l = Arc::clone(&lookup);
        sources.battery_percent =
            Arc::new(move || l("power").and_then(|p| opt_int(p.get("battery_percent"))));
        let l = Arc::clone(&lookup);
        sources.power_profile =
            Arc::new(move || l("power").and_then(|p| opt_str(p.get("power_profile"))));
        sources
    }
}

// ---------------------------------------------------------------------------
// The recorder as the health checks see it
// ---------------------------------------------------------------------------

/// A [`RecorderView`] registered by the package that owns the engine (the
/// engine bridge reads nodes under the per-camera control lock, plan §4.3)
/// or by a test.
pub struct RecorderViewService(pub Arc<dyn RecorderView>);

impl std::fmt::Debug for RecorderViewService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RecorderViewService(..)")
    }
}

/// The view of a recorder that exposes only what [`Recorder`] exposes: the
/// number of held cameras, their serials and the exclusion set. Every other
/// attribute reads as "unreadable", which the checks tolerate.
struct SerialsOnlyView(Arc<dyn Recorder>);

impl RecorderView for SerialsOnlyView {
    fn camera_count(&self) -> usize {
        self.0.camera_serials().len()
    }

    fn read_camera_attribute(&self, index: usize, attr: &str) -> Option<NodeValue> {
        if attr != "DeviceSerialNumber" {
            return None;
        }
        self.0
            .camera_serials()
            .into_iter()
            .nth(index)
            .map(NodeValue::Str)
    }

    fn excluded_serials(&self) -> Option<BTreeSet<String>> {
        Some(self.0.excluded_serials())
    }
}

/// The view of a [`MockEngine`]: the scripted camera attributes, read as
/// `_read_camera_attribute` reads a `FakeCam` (any failure is `None`).
#[derive(Debug)]
pub struct MockRecorderView(pub Arc<MockEngine>);

/// `"192.168.1.51"` as the integer `GevCurrentIPAddress` holds.
fn dotted_quad_to_int(text: &str) -> Option<i64> {
    let mut value: i64 = 0;
    let mut parts = 0;
    for part in text.split('.') {
        value = (value << 8) | i64::from(part.parse::<u8>().ok()?);
        parts += 1;
    }
    (parts == 4).then_some(value)
}

impl RecorderView for MockRecorderView {
    fn camera_count(&self) -> usize {
        self.0.camera_specs().len()
    }

    fn read_camera_attribute(&self, index: usize, attr: &str) -> Option<NodeValue> {
        let specs = self.0.camera_specs();
        let value = crate::mock_engine::read_camera_attribute(specs.get(index)?, attr).ok()?;
        match value {
            PyValue::Bool(flag) => Some(NodeValue::Bool(flag)),
            PyValue::Int(int) => int.to_i64().map(NodeValue::Int),
            PyValue::Float(x) => Some(NodeValue::Float(x)),
            PyValue::Str(text) => {
                let text = text.to_string_lossy();
                if attr == "GevCurrentIPAddress" {
                    if let Some(address) = dotted_quad_to_int(&text) {
                        return Some(NodeValue::Int(address));
                    }
                }
                Some(NodeValue::Str(text))
            }
            _ => None,
        }
    }

    fn excluded_serials(&self) -> Option<BTreeSet<String>> {
        Some(Recorder::excluded_serials(&*self.0))
    }
}

/// The recorder view of this server: the registered one, else (test-control
/// builds) the installed mock's, else the serials-only view of the recorder.
pub fn recorder_view(state: &AppState) -> Arc<dyn RecorderView> {
    if let Some(view) = state.service::<RecorderViewService>() {
        return Arc::clone(&view.0);
    }
    #[cfg(feature = "test-control")]
    if let Some(engine) = state
        .service::<crate::test_control::TestOverrides>()
        .and_then(|overrides| overrides.engine.lock().clone())
    {
        return Arc::new(MockRecorderView(engine));
    }
    Arc::new(SerialsOnlyView(state.recorder()))
}

/// `str(key)` of a YAML mapping key.
fn py_key_str(key: &PyValue) -> String {
    match key {
        PyValue::Str(text) => text.to_string_lossy(),
        PyValue::None => "None".to_owned(),
        PyValue::Bool(true) => "True".to_owned(),
        PyValue::Bool(false) => "False".to_owned(),
        other => crate::wire::py_repr(other),
    }
}

/// `_expected_serials(recorder)` (`fa:436-442`): the keys of the loaded
/// config's `camera-info`, as strings, in config order.
pub fn expected_serials(recorder: &dyn Recorder) -> Vec<String> {
    recorder
        .camera_config()
        .as_ref()
        .and_then(|config| config.get("camera-info"))
        .and_then(PyValue::as_dict)
        .map(|pairs| pairs.iter().map(|(key, _)| py_key_str(key)).collect())
        .unwrap_or_default()
}

/// The request `_get_health_report` and the poller build from the server's
/// current state (`fa:482-497`, `fa:632-648`), stamped with the server clock.
fn check_request(state: &AppState) -> CheckRequest {
    let expected = expected_serials(&*state.recorder());
    let view = recorder_view(state);
    let status = state.recording_status();
    let skip = should_skip_camera_enumeration(Some(status.as_str()))
        || no_cameras_to_enumerate(&expected, Some(&*view));
    CheckRequest {
        expected_serials: expected,
        recorder: Some(view),
        recording_state: if status.is_empty() {
            "Idle".to_owned()
        } else {
            status
        },
        include_unexpected_cameras: false,
        skip_camera_enumeration: skip,
        now: Some(Utc.from_utc_datetime(&state.clock.utc_now())),
    }
}

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

/// `_get_health_report(force_refresh)`, blocking. The state is read after
/// the cache lock is taken, so a caller that waited for a check in flight
/// does not act on a stale status.
fn health_report_blocking(
    state: &AppState,
    force_refresh: bool,
) -> Result<Arc<HealthCheckReport>, ApiError> {
    let service = health_service(state);
    let config = service.config.read().clone();
    service
        .cache
        .get_or_compute(config.cache_ttl_s, force_refresh, || {
            run_health_check(&config, &check_request(state), &service.sources)
        })
        .map_err(|error| ApiError::Internal(format!("health check failed: {error}")))
}

/// `_get_health_report(force_refresh)` (`fa:616-651`): the cached report, or
/// a fresh check. Runs off the reactor; concurrent callers share one check.
///
/// # Errors
///
/// [`ApiError::Internal`] when a check could not produce a report (Python
/// propagates the worker's exception: the K20 500).
pub async fn health_report(
    state: &AppState,
    force_refresh: bool,
) -> Result<Arc<HealthCheckReport>, ApiError> {
    let state = state.clone();
    blocking(move || health_report_blocking(&state, force_refresh)).await
}

/// `_refresh_health_after_configure` (`fa:1405-1421`): force a fresh report
/// and tell the GUI to refetch it. A failing check is logged and nothing is
/// broadcast.
pub async fn refresh_after_configure(state: &AppState) {
    match health_report(state, true).await {
        Ok(report) => state.broadcast_event(
            "health_report",
            report.overall.as_str(),
            "post_configure_refresh",
            "Health report updated after camera reconfigure.",
            None,
        ),
        Err(error) => tracing::warn!("Post-configure health refresh failed: {error}"),
    }
}

/// The reachability preflight of `/new_trial` (`fa:1087-1093`):
/// `check_camera_reachability(expected_serials=expected, recorder=recorder)`
/// with that function's defaults. Blocking.
pub fn preflight_reachability(state: &AppState, expected: &[String]) -> CameraReachabilityReport {
    let service = health_service(state);
    let view = recorder_view(state);
    let excluded = view.excluded_serials();
    check_camera_reachability(&CameraCheck {
        expected_serials: expected,
        recorder: Some(&*view),
        minimum_link_speed_mbps: 1000,
        include_unexpected: false,
        enumerator: &*service.sources.camera_enumerator,
        excluded_serials: excluded.as_ref(),
        host_interface_subnet: None,
        wrong_subnet_enumerator: None,
    })
}

/// `_health_poller.start()` (`fa:1474`): build the idle poller on first use
/// and start it. Idempotent. Each poll checks the server's current state
/// (no discovery while BUSY) and broadcasts a `health_report` envelope only
/// when the overall severity changed (`_on_idle_health_poll`, `fa:306-331`).
pub fn start_poller(state: &AppState) {
    let service = health_service(state);
    let mut slot = service.poller.lock();
    let poller = slot.get_or_insert_with(|| {
        let config = service.config.read().clone();
        let (check_state, check_service) = (state.clone(), Arc::clone(&service));
        let broadcast_state = state.clone();
        let poller = Arc::new(HealthIdlePoller::new(
            &config,
            Box::new(move || {
                let config = check_service.config.read().clone();
                run_health_check(
                    &config,
                    &check_request(&check_state),
                    &check_service.sources,
                )
                .map_err(|error| error.to_string())
            }),
            Box::new(move |report, previous| {
                let Some(event) = poll_broadcast(report, previous.map(|p| &**p)) else {
                    return;
                };
                let details = PyValue::dict([
                    ("overall", PyValue::str(event.overall.as_str())),
                    (
                        "missing_cameras",
                        PyValue::list(
                            event
                                .missing_cameras
                                .iter()
                                .map(|s| PyValue::str(s.as_str())),
                        ),
                    ),
                    ("dhcp_applicable", PyValue::Bool(event.dhcp_applicable)),
                    (
                        "dhcp_service_active",
                        event
                            .dhcp_service_active
                            .map_or(PyValue::None, PyValue::Bool),
                    ),
                ]);
                broadcast_state.broadcast_event(
                    "health_report",
                    event.overall.as_str(),
                    &event.code,
                    &event.message,
                    Some(details),
                );
            }),
        ));
        // Plan §4.6 step 3: the shutdown sequence stops and joins it.
        let hooks = service_or_insert_with(state, ShutdownHooks::new);
        let stopper = Arc::clone(&service);
        hooks.set_health_poller(move || stopper.stop_poller());
        poller
    });
    poller.start();
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// A pydantic `model_dump_json()` body.
fn model_response(json: String) -> Response {
    bytes_response(StatusCode::OK, "application/json", json.into_bytes())
}

/// `GET /health` (`fa:654`).
async fn get_health(State(state): State<AppState>) -> Result<Response, ApiError> {
    Ok(model_response(
        health_report(&state, false).await?.to_json(),
    ))
}

/// `GET /health/dhcp` (`fa:660`).
async fn get_health_dhcp(State(state): State<AppState>) -> Result<Response, ApiError> {
    Ok(model_response(
        health_report(&state, false).await?.dhcp.to_json(),
    ))
}

/// `GET /health/cameras` (`fa:666`).
async fn get_health_cameras(State(state): State<AppState>) -> Result<Response, ApiError> {
    Ok(model_response(
        health_report(&state, false).await?.cameras.to_json(),
    ))
}

/// `GET /health/host_network` (`fa:672`).
async fn get_health_host_network(State(state): State<AppState>) -> Result<Response, ApiError> {
    Ok(model_response(
        health_report(&state, false).await?.host_network.to_json(),
    ))
}

/// `POST /health/refresh` (`fa:678`): a fresh check, bypassing the cache.
async fn refresh_health(State(state): State<AppState>) -> Result<Response, ApiError> {
    Ok(model_response(health_report(&state, true).await?.to_json()))
}

/// `GET /health/session_summary` (`fa:798`): the json_parser detectors over
/// the current session's sidecars, run by the DJ bridge (plan §5.3), which
/// serializes the `SessionSummaryReport` exactly as Python does. The report
/// is stamped with this server's clock.
async fn get_session_summary(
    State(state): State<AppState>,
    Extension(_route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let Some(session) = state.current_session.read().clone() else {
        return Err(ApiError::not_found("No current session"));
    };
    let stamp = format!(
        "{}+00:00",
        pycompat::isoformat::isoformat(&state.clock.utc_now())
    );
    match dj_proxy::session_summary(&state, &session.recording_path, Some(&stamp)).await {
        Ok(answer) => Ok(answer.into_response()),
        Err(error) => {
            tracing::error!("GET /health/session_summary: {error} (500)");
            Ok(internal_server_error())
        }
    }
}

#[cfg(test)]
mod tests {
    //! The health scenarios, replayed in full (E0). See [`crate::routes::trial::replay`].

    use crate::routes::trial::replay::run;

    macro_rules! replay_tests {
        ($($name:ident),* $(,)?) => {$(
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn $name() {
                let compared = run(stringify!($name)).await;
                assert!(compared.http + compared.ws > 0, "{compared:?}");
            }
        )*};
    }

    use std::sync::Arc;

    use health::config::HealthConfig;
    use health::host_network::HostRoots;
    use health::run::HealthSources;

    use super::{
        dotted_quad_to_int, expected_serials, health_service, start_poller, HealthService,
    };
    use crate::mock_engine::MockEngine;
    use crate::routes::db::test_support::scenario;
    use crate::shutdown::ShutdownHooks;
    use crate::state::AppState;

    /// Sources that read nothing from this host.
    fn inert_sources() -> HealthSources {
        let scratch = std::env::temp_dir().join("mct-wp45a-no-such-root");
        let mut sources = HealthSources::host(HostRoots {
            sys_class_net: scratch.join("net"),
            proc_sys: scratch.join("sys"),
            power_supply: scratch.join("power"),
            ip_program: "/nonexistent/ip".to_owned(),
            powerprofilesctl_program: "/nonexistent/powerprofilesctl".to_owned(),
        });
        sources.ip_addr_runner = Arc::new(|_| Ok(String::new()));
        sources.host_interface_network = Arc::new(|_| None);
        sources
    }

    /// `_health_poller.start()` is idempotent, and the shutdown sequence
    /// gets the poller's stop-and-join (plan §4.6 step 3).
    #[test]
    fn the_poller_starts_once_and_registers_its_shutdown_hook() {
        let state = AppState::new();
        state.insert_service(Arc::new(HealthService::new(
            &state,
            HealthConfig::default(),
            inert_sources(),
        )));
        let service = health_service(&state);
        assert!(!service.poller_started());
        assert!(state.service::<ShutdownHooks>().is_none());
        start_poller(&state);
        start_poller(&state);
        assert!(service.poller_started());
        assert!(state.service::<ShutdownHooks>().is_some());
        service.stop_poller();
        assert!(!service.poller_started());
        // Stopping twice is harmless.
        service.stop_poller();
    }

    /// `_expected_serials`: the keys of `camera-info` as strings, in config
    /// order; empty without a config.
    #[test]
    fn expected_serials_come_from_the_loaded_config() {
        let state = AppState::new();
        assert!(expected_serials(&*state.recorder()).is_empty());
        let workdir = tempfile::tempdir().unwrap();
        let engine = MockEngine::install(&scenario("camera_status"), &state, workdir.path(), 0.0);
        let serials = expected_serials(&*engine);
        assert_eq!(serials, expected_serials(&*state.recorder()));
        assert!(
            serials
                .iter()
                .all(|s| s.chars().all(|c| c.is_ascii_digit())),
            "{serials:?}"
        );
    }

    #[test]
    fn dotted_quads_become_the_gev_integer() {
        assert_eq!(dotted_quad_to_int("192.168.1.51"), Some(0xC0A8_0133));
        assert_eq!(dotted_quad_to_int("0.0.0.0"), Some(0));
        assert_eq!(dotted_quad_to_int("192.168.1"), None);
        assert_eq!(dotted_quad_to_int("192.168.1.256"), None);
        assert_eq!(dotted_quad_to_int("a.b.c.d"), None);
    }

    replay_tests!(health_routes, health_poller, session_summary,);
}
