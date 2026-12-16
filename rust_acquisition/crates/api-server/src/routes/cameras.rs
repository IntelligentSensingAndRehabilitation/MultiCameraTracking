//! `cameras` routes (plan Appendix B): the camera table and the per-camera
//! maintenance actions. Implemented by WP45a.
//!
//! | Route | Python | Guard | Control lock |
//! |---|---|---|---|
//! | `GET /api/v1/camera_status` | `fa:609` (first wins, K17) | – | never; cached while handles change |
//! | `POST /api/v1/reset_cameras` | `fa:1483` | none (K21) | queued |
//! | `POST /api/v1/cameras/{serial}/exclude`, `/include` | `fa:1532`, `fa:1546` | BUSY | guarded |
//! | `POST /api/v1/cameras/{serial}/restore_defaults` | `fa:1554` | BUSY | guarded |
//! | `POST /api/v1/cameras/{mac}/force_ip` | `fa:1651` | mode, BUSY | guarded |
//! | `POST /api/v1/select_camera` | `fa:1851` | – | never |
//!
//! `/camera_status` follows plan §4.2 rule 6: it reads the cameras live
//! through the engine unless a control-lock operation is creating or
//! destroying handles, in which case the last snapshot is returned without
//! any node access.
//!
//! # Test-mode safety (DV9, plan §9.3)
//!
//! Unless the server runs with `MCT_PRODUCTION=1`, the three routes that
//! reset a camera, load a user set or re-IP a camera (`/reset_cameras`,
//! `restore_defaults`, `force_ip`) answer **403** before any guard, any
//! broadcast and any engine call, unless a [`DestructiveGrant`] is
//! registered: by a simulation (the scripted engine has no hardware behind
//! it, so Python's behaviour is reproduced), or by the hardware bring-up
//! when the operator passed `--allow-destructive`. Which cameras such an
//! operation may then touch is decided below the API, by the engine's
//! `SafetyPolicy` allowlist; these routes pass nothing that could widen it.

use acquisition_core::{CameraStatus, ForceIpRequest};
use axum::extract::{Extension, Path, State};
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use health::models::DeploymentMode;
use http::StatusCode;
use pycompat::pyjson::PyValue;

use crate::app::RouteInfo;
use crate::ctl::{BusyGuard, CameraStatusSource, ControlOp};
use crate::errors::{json_ok, ApiError};
use crate::extract::{RawBody, Validator};
use crate::models::{ForceIpData, SelectCameraData};
use crate::routes::config::{engine_failure, optional_str, profile, reset_and_configure};
use crate::routes::db::blocking;
use crate::routes::health::{health_service, refresh_after_configure};
use crate::state::AppState;

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/api/v1/camera_status", any(get_camera_status))
        .route("/api/v1/reset_cameras", any(reset_cameras))
        .route("/api/v1/cameras/:serial/exclude", any(exclude_camera))
        .route("/api/v1/cameras/:serial/include", any(include_camera))
        .route(
            "/api/v1/cameras/:serial/restore_defaults",
            any(restore_camera_defaults),
        )
        .route("/api/v1/cameras/:serial/force_ip", any(force_camera_ip))
        .route("/api/v1/select_camera", any(select_camera))
}

// ---------------------------------------------------------------------------
// Test-mode safety (DV9)
// ---------------------------------------------------------------------------

/// Permission to run the destructive camera operations outside production
/// mode. Registered with [`AppState::insert_service`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DestructiveGrant {
    /// The backend is a simulation (the scripted engine): nothing real can
    /// be reset, so the routes behave as in production.
    Simulation,
    /// The operator started a hardware test with `--allow-destructive`; the
    /// engine's `SafetyPolicy` restricts the operations to allowlisted,
    /// expendable cameras.
    AllowDestructive,
}

/// The operations [`destructive_gate`] guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DestructiveOp {
    /// `POST /reset_cameras` (`DeviceReset` on every camera, K25).
    ResetCameras,
    /// `POST /cameras/{serial}/restore_defaults` (`UserSetLoad`).
    RestoreDefaults,
    /// `POST /cameras/{mac}/force_ip` (GigE Vision ForceIP).
    ForceIp,
}

impl DestructiveOp {
    fn label(self) -> &'static str {
        match self {
            Self::ResetCameras => "Camera reset",
            Self::RestoreDefaults => "Restore camera defaults",
            Self::ForceIp => "Force IP",
        }
    }
}

/// `true` when a scripted engine was installed through the test-control
/// surface: a simulation by construction.
#[cfg(feature = "test-control")]
fn test_control_simulation(state: &AppState) -> bool {
    state
        .service::<crate::test_control::TestOverrides>()
        .is_some_and(|overrides| overrides.engine.lock().is_some())
}

#[cfg(not(feature = "test-control"))]
fn test_control_simulation(_state: &AppState) -> bool {
    false
}

/// DV9: refuse a destructive operation in test mode unless it was granted.
///
/// # Errors
///
/// 403 with an explanatory `detail`.
pub fn destructive_gate(state: &AppState, op: DestructiveOp) -> Result<(), ApiError> {
    if state.config.production
        || state.service::<DestructiveGrant>().is_some()
        || test_control_simulation(state)
    {
        return Ok(());
    }
    Err(ApiError::http(
        StatusCode::FORBIDDEN,
        format!(
            "{} is disabled in test mode. Restart the acquisition server with \
             --allow-destructive (allowlisted, expendable cameras only) to enable it.",
            op.label()
        ),
    ))
}

// ---------------------------------------------------------------------------
// /camera_status
// ---------------------------------------------------------------------------

/// One `CameraStatus` in the model's field order; `SyncOffset` is a float on
/// the wire even when integral (plan §7.10).
fn camera_status_to_py(status: &CameraStatus) -> PyValue {
    PyValue::dict([
        ("SerialNumber", PyValue::str(status.serial_number.as_str())),
        ("Status", PyValue::str(status.status.as_str())),
        ("PixelFormat", PyValue::str(status.pixel_format.as_str())),
        (
            "BinningHorizontal",
            PyValue::from(status.binning_horizontal),
        ),
        ("BinningVertical", PyValue::from(status.binning_vertical)),
        ("Width", PyValue::from(status.width)),
        ("Height", PyValue::from(status.height)),
        ("SyncOffset", PyValue::Float(status.sync_offset)),
    ])
}

/// `GET /camera_status` (`fa:609`): `List[CameraStatus]` sorted by serial.
/// A camera whose read fails is skipped by the engine, which fires the
/// `camera_status_unreadable` diagnostic (live reads only).
async fn get_camera_status(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let rows: Vec<PyValue> = match state.ctl.camera_status_source() {
        CameraStatusSource::Cached(snapshot) => snapshot.iter().map(camera_status_to_py).collect(),
        CameraStatusSource::Live(token) => {
            let recorder = state.recorder();
            let live = blocking(move || {
                recorder
                    .camera_status()
                    .map_err(|error| engine_failure("get_camera_status", &error))
            })
            .await?;
            let rows = live.iter().map(camera_status_to_py).collect();
            // Discarded if a handle-changing operation started meanwhile.
            state.ctl.store_camera_status(token, live);
            rows
        }
    };
    Ok(json_ok(&PyValue::List(rows), profile(route)))
}

// ---------------------------------------------------------------------------
// /reset_cameras
// ---------------------------------------------------------------------------

/// `POST /reset_cameras` (`fa:1483`). Unguarded (K21): queues on the control
/// lock, then runs the engine's reset-and-reconfigure (K25), which publishes
/// `Resetting → "Reset complete. Waiting to reconfigure." → Configuring…`.
async fn reset_cameras(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    destructive_gate(&state, DestructiveOp::ResetCameras)?;
    let _held = state.ctl.acquire_queued(ControlOp::ChangesHandles).await;
    let recorder = state.recorder();
    // The old handles are gone as soon as the reset starts.
    state.ctl.clear_camera_status();
    blocking(move || {
        recorder
            .reset_cameras()
            .map_err(|error| engine_failure("reset_cameras", &error))
    })
    .await?;
    Ok(json_ok(
        &PyValue::dict([("status", PyValue::str("success"))]),
        profile(route),
    ))
}

// ---------------------------------------------------------------------------
// exclude / include
// ---------------------------------------------------------------------------

/// `_set_camera_excluded(serial, excluded)` (`fa:1491-1529`): change the
/// operator's exclusion set, then reset and reconfigure so it takes effect.
async fn set_camera_excluded(
    state: AppState,
    route: &'static RouteInfo,
    serial: String,
    excluded: bool,
) -> Result<Response, ApiError> {
    let _held = state
        .ctl
        .acquire_guarded(
            ControlOp::ChangesHandles,
            BusyGuard::CameraExclusion,
            || state.recording_status(),
            || Ok(()),
        )
        .await?;
    let recorder = state.recorder();
    let saved_config = recorder.config_file();
    let mut current = recorder.excluded_serials();
    if excluded {
        current.insert(serial.clone());
    } else {
        current.remove(&serial);
    }
    recorder.set_excluded_serials(&current);

    let action = if excluded { "Excluded" } else { "Included" };
    state.broadcast_event(
        "session_insight",
        if excluded { "warn" } else { "ok" },
        if excluded {
            "camera_excluded"
        } else {
            "camera_included"
        },
        &format!("{action} camera {serial}; reconfiguring…"),
        None,
    );
    reset_and_configure(&state, saved_config.as_deref(), action).await?;
    refresh_after_configure(&state).await;
    Ok(json_ok(
        &PyValue::dict([
            ("status", PyValue::str("success")),
            ("serial", PyValue::str(serial)),
            ("excluded", PyValue::Bool(excluded)),
            (
                "excluded_serials",
                // A BTreeSet iterates in `sorted()` order for these strings.
                PyValue::list(current.iter().map(|s| PyValue::str(s.as_str()))),
            ),
        ]),
        profile(route),
    ))
}

/// `POST /cameras/{serial}/exclude` (`fa:1532`).
async fn exclude_camera(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    Path(serial): Path<String>,
) -> Result<Response, ApiError> {
    set_camera_excluded(state, route, serial, true).await
}

/// `POST /cameras/{serial}/include` (`fa:1546`).
async fn include_camera(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    Path(serial): Path<String>,
) -> Result<Response, ApiError> {
    set_camera_excluded(state, route, serial, false).await
}

// ---------------------------------------------------------------------------
// restore_defaults
// ---------------------------------------------------------------------------

/// `POST /cameras/{serial}/restore_defaults` (`fa:1554`): `UserSetLoad` on
/// one camera, then reset and reconfigure. A serial the engine does not hold
/// is its `ValueError`: 404 with that text. Any other engine failure is the
/// K20 500 (K39).
async fn restore_camera_defaults(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    Path(serial): Path<String>,
) -> Result<Response, ApiError> {
    destructive_gate(&state, DestructiveOp::RestoreDefaults)?;
    let _held = state
        .ctl
        .acquire_guarded(
            ControlOp::ChangesHandles,
            BusyGuard::RestoreDefaults,
            || state.recording_status(),
            || Ok(()),
        )
        .await?;
    let recorder = state.recorder();
    let saved_config = recorder.config_file();
    state.broadcast_event(
        "session_insight",
        "warn",
        "restore_defaults_started",
        &format!("Restoring factory defaults on camera {serial}…"),
        None,
    );
    {
        let serial = serial.clone();
        blocking(move || {
            recorder.restore_camera_defaults(&serial).map_err(|error| {
                if error.is_type("ValueError") {
                    ApiError::not_found(error.message)
                } else {
                    engine_failure("restore_camera_defaults", &error)
                }
            })
        })
        .await?;
    }
    reset_and_configure(&state, saved_config.as_deref(), "Restore defaults").await?;
    refresh_after_configure(&state).await;
    state.broadcast_event(
        "session_insight",
        "ok",
        "restore_defaults_complete",
        &format!("Camera {serial} restored to factory defaults and re-configured."),
        None,
    );
    Ok(json_ok(
        &PyValue::dict([
            ("status", PyValue::str("success")),
            ("serial", PyValue::str(serial)),
            ("config", optional_str(saved_config.as_deref())),
        ]),
        profile(route),
    ))
}

// ---------------------------------------------------------------------------
// force_ip
// ---------------------------------------------------------------------------

/// The deployment-mode guard of Force IP (`fa:1667-1676`): laptop mode only.
fn force_ip_mode_guard(state: &AppState) -> Result<(), ApiError> {
    let mode = health_service(state).config.read().deployment_mode;
    if mode == DeploymentMode::Laptop {
        return Ok(());
    }
    Err(ApiError::conflict(format!(
        "Force IP is only available in laptop deployment mode (current: {}). In network mode, \
         fix the upstream DHCP server so the camera receives a lease on its own subnet.",
        mode.as_str()
    )))
}

/// `POST /cameras/{mac}/force_ip` (`fa:1651`): GigE Vision ForceIP on a
/// camera identified by MAC. Guards, in Python's order: deployment mode,
/// then BUSY (with its own wording). An unknown MAC is the engine's
/// `ValueError` (404); any other failure broadcasts `force_ip_failed` and
/// answers **500 `{"detail": str(e)}`** (JSON, with CORS).
async fn force_camera_ip(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    Path(mac): Path<String>,
    body: RawBody,
) -> Result<Response, ApiError> {
    let mut validator = Validator::new();
    let data = validator.body::<ForceIpData>(&body);
    validator.finish(route)?;
    let Some(data) = data else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    destructive_gate(&state, DestructiveOp::ForceIp)?;
    force_ip_mode_guard(&state)?;
    let _held = state
        .ctl
        .acquire_guarded(
            ControlOp::ChangesHandles,
            BusyGuard::ForceIp,
            || state.recording_status(),
            || force_ip_mode_guard(&state),
        )
        .await?;
    state.broadcast_event(
        "session_insight",
        "warn",
        "force_ip_started",
        &format!("Forcing IP on camera {mac}…"),
        None,
    );
    let mut request = ForceIpRequest::new(mac.clone());
    request.ip = data.ip;
    request.mask = data.mask;
    if let Some(gateway) = data.gateway {
        request.gateway = gateway;
    }
    let recorder = state.recorder();
    let outcome = tokio::task::spawn_blocking(move || recorder.force_camera_ip(&request))
        .await
        .map_err(|join| ApiError::Internal(format!("force_camera_ip task failed: {join}")))?;
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) if error.is_type("ValueError") => {
            return Err(ApiError::not_found(error.message));
        }
        Err(error) => {
            state.broadcast_event(
                "session_insight",
                "error",
                "force_ip_failed",
                &format!("Force IP on {mac} failed: {error}"),
                Some(PyValue::dict([(
                    "remediation",
                    PyValue::list([
                        PyValue::str("Check that the camera is on a directly-connected interface."),
                        PyValue::str("Run `make reset` to power-cycle the camera."),
                    ]),
                )])),
            );
            return Err(ApiError::http(
                StatusCode::INTERNAL_SERVER_ERROR,
                error.message,
            ));
        }
    };
    refresh_after_configure(&state).await;
    state.broadcast_event(
        "session_insight",
        "ok",
        "force_ip_complete",
        &format!(
            "Camera {mac} is being re-IP'd; it should reappear in the Diagnostics tab within a \
             few seconds."
        ),
        None,
    );
    Ok(json_ok(
        &PyValue::dict([
            ("status", PyValue::str("success")),
            ("mac", PyValue::str(outcome.mac)),
            ("ip", PyValue::str(outcome.ip)),
        ]),
        profile(route),
    ))
}

// ---------------------------------------------------------------------------
// /select_camera
// ---------------------------------------------------------------------------

/// `POST /select_camera` (`fa:1851`): the preview shows this camera alone
/// (`null`: the grid). Any integer is stored and echoed; one outside the
/// row falls back to the grid when a frame is rendered.
async fn select_camera(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    body: RawBody,
) -> Result<Response, ApiError> {
    let mut validator = Validator::new();
    let data = validator.body::<SelectCameraData>(&body);
    validator.finish(route)?;
    let Some(data) = data else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    let echoed = data
        .camera_index
        .clone()
        .map_or(PyValue::None, PyValue::Int);
    *state.selected_camera.write() = data.camera_index;
    Ok(json_ok(
        &PyValue::dict([("selected_camera", echoed)]),
        profile(route),
    ))
}

#[cfg(test)]
mod tests {
    //! The camera scenarios, replayed in full (E0, DV10 where tagged). See [`crate::routes::trial::replay`].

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

    use acquisition_core::EngineHandle;

    use super::{DestructiveGrant, DestructiveOp};
    use crate::mock_engine::MockEngine;
    use crate::routes::db::test_support::{scenario, TestServer};
    use crate::state::{AppState, ServerConfig};

    const T0: &str = "2026-03-07T14:05:09.123456";

    /// DV9: in test mode, without a grant, the destructive routes answer 403
    /// and neither the engine nor the diagnostics hub sees anything.
    #[tokio::test]
    async fn destructive_routes_are_refused_in_test_mode() {
        let server = TestServer::start(T0).await;
        assert!(!server.state.config.production);
        let engine = MockEngine::install(
            &scenario("restore_defaults"),
            &server.state,
            server.workdir.path(),
            0.0,
        );
        let mut diagnostics = server.state.ws.diagnostics.register();
        for (target, body, label) in [
            ("/api/v1/reset_cameras", "", "Camera reset"),
            (
                "/api/v1/cameras/20000001/restore_defaults",
                "",
                "Restore camera defaults",
            ),
            (
                "/api/v1/cameras/00:11:22:33:44:55/force_ip",
                "{}",
                "Force IP",
            ),
        ] {
            let got = server
                .request("POST", target, Some("application/json"), body.as_bytes())
                .await;
            assert_eq!(got.status, 403, "{target}: {}", got.text());
            assert_eq!(
                got.text(),
                format!(
                    "{{\"detail\":\"{label} is disabled in test mode. Restart the acquisition \
                     server with --allow-destructive (allowlisted, expendable cameras only) to \
                     enable it.\"}}"
                ),
                "{target}"
            );
        }
        assert!(engine.calls().is_empty(), "{:?}", engine.calls());
        assert!(diagnostics.drain().is_empty());
        assert!(!server.state.ctl.is_held());
        // The cameras are still there.
        assert_eq!(engine.camera_serials().len(), 2);
    }

    /// DV9: a 422 still comes first, and a busy system is still refused by
    /// the gate (403), never reaching the 409 wording.
    #[tokio::test]
    async fn the_gate_precedes_the_busy_guard_but_not_validation() {
        let server = TestServer::start(T0).await;
        let _engine = MockEngine::install(
            &scenario("restore_defaults"),
            &server.state,
            server.workdir.path(),
            0.0,
        );
        server.state.set_status_silently("Recording");
        let (status, _) = server
            .post("/api/v1/cameras/20000001/restore_defaults")
            .await;
        assert_eq!(status, 403);
        let (status, body) = server
            .post_json("/api/v1/cameras/00:11:22:33:44:55/force_ip", "{\"ip\": 5}")
            .await;
        assert_eq!(status, 422, "{body}");
    }

    /// With a grant (a simulation, or `--allow-destructive`) and in
    /// production mode the gate is open.
    #[test]
    fn the_gate_opens_with_a_grant_or_in_production() {
        let state = AppState::new();
        for op in [
            DestructiveOp::ResetCameras,
            DestructiveOp::RestoreDefaults,
            DestructiveOp::ForceIp,
        ] {
            assert_eq!(
                super::destructive_gate(&state, op).unwrap_err().status(),
                http::StatusCode::FORBIDDEN
            );
        }
        state.insert_service(Arc::new(DestructiveGrant::AllowDestructive));
        assert!(super::destructive_gate(&state, DestructiveOp::ResetCameras).is_ok());
        let production = AppState::with_config(ServerConfig {
            production: true,
            ..ServerConfig::default()
        });
        assert!(super::destructive_gate(&production, DestructiveOp::ForceIp).is_ok());
    }

    replay_tests!(
        camera_status,
        reset_cameras,
        exclude_include,
        restore_defaults,
        force_ip,
        dv10_reset_cameras,
    );
}
