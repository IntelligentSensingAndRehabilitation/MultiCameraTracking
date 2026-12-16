//! `config` routes (plan Appendix B): the camera-config selection and the
//! rig-level maintenance actions. Implemented by WP45a.
//!
//! | Route | Python | Guard | Control lock |
//! |---|---|---|---|
//! | `GET /api/v1/configs` | `get_configs` (`fa:1364`) | – | never |
//! | `GET /api/v1/current_config` | `fa:1373` | – | never |
//! | `POST /api/v1/current_config` | `update_config` (`fa:1463`) | none (K21) | queued, whole operation |
//! | `POST /api/v1/rig/recalibrate` | `fa:1603` | config required (K24) | never |
//! | `POST /api/v1/restart_acquisition` | `fa:1738` | BUSY | guarded, whole operation |
//!
//! Engine calls run on blocking threads and the routes that create or
//! destroy camera handles hold the control lock for the whole operation,
//! including the health refresh that follows (plan §4.2 rules 1–4). The
//! status sequence (`Configuring → [Synchronizing] → Synchronized → Idle`)
//! is published by the engine itself; a failed configure answers the K20
//! text 500 with the status rolled back by the engine (`Idle` or
//! `Uninitialized`; capture-system#148 replaces K19).
//!
//! [`reset_and_configure`] is `_reset_and_configure` (`fa:1424-1460`), shared
//! with the camera maintenance routes.

use std::path::{Path, PathBuf};

use acquisition_core::{ConfigureRequest, EngineError};
use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use http::Method;
use pycompat::pyjson::PyValue;

use crate::app::RouteInfo;
use crate::ctl::{BusyGuard, ControlOp};
use crate::errors::{json_ok, ApiError};
use crate::extract::{RawBody, Validator};
use crate::models::ConfigFileData;
use crate::routes::db::blocking;
use crate::routes::health::{refresh_after_configure, start_poller};
use crate::routes::session::{persist_session_salt, py_path_join};
use crate::state::AppState;
use crate::wire::Profile;

/// The routes of this group.
///
/// Every route is registered for **any** method (here and in the other
/// WP45a modules). The Starlette routing layer (`app::starlette_router_layer`)
/// has already answered wrong methods with Python's 405 before a handler
/// runs, and a method-specific axum route would add its own `allow` header
/// to responses produced by outer layers (the CORS preflight `200 OK`),
/// which Python does not send.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/api/v1/configs", any(get_configs))
        .route("/api/v1/current_config", any(current_config))
        .route("/api/v1/rig/recalibrate", any(mark_rig_recalibrate))
        .route("/api/v1/restart_acquisition", any(restart_acquisition))
}

/// The serialization profile of a route's 200 body.
pub(crate) fn profile(route: &RouteInfo) -> Profile {
    route.profile.unwrap_or(Profile::RestJsonable)
}

/// An unhandled engine exception: logged with its Python class, answered as
/// the K20 text 500.
pub(crate) fn engine_failure(context: &str, error: &EngineError) -> ApiError {
    ApiError::Internal(format!(
        "{context}: {}: {}",
        error.exception_type, error.message
    ))
}

// ---------------------------------------------------------------------------
// /configs
// ---------------------------------------------------------------------------

type ListFn = dyn Fn(&Path) -> Result<Vec<String>, String> + Send + Sync;

/// A replacement for `os.listdir(CONFIG_PATH)`, registered as a service by
/// tests (the oracle harness scripts the listing order the same way). The
/// error text is Python's `str(exception)`.
pub struct ConfigLister(Box<ListFn>);

impl ConfigLister {
    /// A lister answering from `list`.
    pub fn new(
        list: impl Fn(&Path) -> Result<Vec<String>, String> + Send + Sync + 'static,
    ) -> Self {
        Self(Box::new(list))
    }
}

impl std::fmt::Debug for ConfigLister {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ConfigLister(..)")
    }
}

/// `os.listdir(path)`: the entry names in directory order, unsorted.
fn read_dir_names(path: &Path) -> Result<Vec<String>, String> {
    let entries = std::fs::read_dir(path).map_err(|error| {
        format!(
            "{}: {}",
            error,
            crate::wire::py_repr_str(&path.to_string_lossy())
        )
    })?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| error.to_string())?;
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    Ok(names)
}

/// The `configs_dir` override of the test-control surface
/// (`POST /__test/state` with `{"configs_dir": [names]}`).
#[cfg(feature = "test-control")]
fn test_control_listing(state: &AppState) -> Option<Vec<String>> {
    use crate::test_control::TestOverrides;
    let overrides = state.service::<TestOverrides>()?;
    let names = TestOverrides::lookup(&overrides.extra, "configs_dir")?;
    Some(
        names
            .as_list()?
            .iter()
            .filter_map(|name| name.as_str().map(str::to_owned))
            .collect(),
    )
}

#[cfg(not(feature = "test-control"))]
fn test_control_listing(_state: &AppState) -> Option<Vec<String>> {
    None
}

/// The entries of the config directory, in `os.listdir` order.
fn list_config_dir(state: &AppState) -> Result<Vec<String>, String> {
    if let Some(names) = test_control_listing(state) {
        return Ok(names);
    }
    let path = state.config.config_path.as_path();
    match state.service::<ConfigLister>() {
        Some(lister) => (lister.0)(path),
        None => read_dir_names(path),
    }
}

/// `GET /configs` (`fa:1364`): `["", *.yaml]` in `os.listdir` order. `.yml`
/// files are not listed. A missing directory is Python's unhandled
/// `FileNotFoundError`: the K20 500.
async fn get_configs(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let names = blocking(move || {
        list_config_dir(&state)
            .map_err(|error| ApiError::Internal(format!("os.listdir(CONFIG_PATH): {error}")))
    })
    .await?;
    let listing = std::iter::once(PyValue::str(""))
        .chain(
            names
                .iter()
                .filter(|name| name.ends_with(".yaml"))
                .map(|name| PyValue::str(name.as_str())),
        )
        .collect::<Vec<_>>();
    Ok(json_ok(&PyValue::List(listing), profile(route)))
}

// ---------------------------------------------------------------------------
// /current_config
// ---------------------------------------------------------------------------

/// `os.path.split(path)[-1]`: what follows the last `/`.
fn py_basename(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, tail)| tail)
}

/// `get_current_config()` (`fa:1373`): the basename of the recorder's config
/// file, or `""` when none is loaded.
pub fn current_config_name(state: &AppState) -> String {
    state
        .recorder()
        .config_file()
        .map(|path| py_basename(&path).to_owned())
        .unwrap_or_default()
}

/// `GET` and `POST /current_config`. One handler for both methods: see
/// [`router`] for why the method router is not split.
async fn current_config(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    method: Method,
    body: RawBody,
) -> Result<Response, ApiError> {
    if method == Method::GET {
        // `get_current_config` (`fa:1373`).
        return Ok(json_ok(
            &PyValue::str(current_config_name(&state)),
            profile(route),
        ));
    }
    update_config(state, route, body).await
}

/// `acquisition.configure_cameras(path)` on a blocking thread.
async fn configure(state: &AppState, path: String) -> Result<(), EngineError> {
    let recorder = state.recorder();
    let request = ConfigureRequest {
        config_file: Some(PathBuf::from(path)),
        ..ConfigureRequest::default()
    };
    match tokio::task::spawn_blocking(move || recorder.configure(&request)).await {
        Ok(result) => result.map(|_| ()),
        Err(join) => Err(EngineError::runtime(format!(
            "configure task failed: {join}"
        ))),
    }
}

/// `acquisition.reset()` on a blocking thread; the camera-status snapshot is
/// cleared because the handles are gone (plan §4.2 rule 6).
async fn reset(state: &AppState) -> Result<(), ApiError> {
    let recorder = state.recorder();
    let result = blocking(move || {
        recorder
            .reset()
            .map_err(|error| engine_failure("reset", &error))
    })
    .await;
    state.ctl.clear_camera_status();
    result
}

/// `POST /current_config` (`fa:1463`). Unguarded (K21): it queues on the
/// control lock in arrival order and then runs.
///
/// * `""`: `reset()` (sets no status).
/// * otherwise: `configure_cameras(CONFIG_PATH + name)`, then the idle
///   health poller is started (idempotent).
///
/// Both branches end with a forced health refresh and its
/// `post_configure_refresh` envelope, still under the lock.
async fn update_config(
    state: AppState,
    route: &'static RouteInfo,
    body: RawBody,
) -> Result<Response, ApiError> {
    let mut validator = Validator::new();
    let data = validator.body::<ConfigFileData>(&body);
    validator.finish(route)?;
    let Some(data) = data else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    tracing::info!("Received config: {}", data.config);
    let _held = state.ctl.acquire_queued(ControlOp::ChangesHandles).await;
    if data.config.is_empty() {
        reset(&state).await?;
    } else {
        let directory = state.config.config_path.to_string_lossy().into_owned();
        let path = py_path_join(&directory, &[data.config.as_str()]);
        configure(&state, path)
            .await
            .map_err(|error| engine_failure("configure_cameras", &error))?;
        start_poller(&state);
    }
    refresh_after_configure(&state).await;
    Ok(json_ok(
        &PyValue::dict([
            ("status", PyValue::str("success")),
            ("config", PyValue::str(data.config.as_str())),
        ]),
        profile(route),
    ))
}

/// `_reset_and_configure(saved_config, action)` (`fa:1424-1460`): release
/// every handle, then configure from `saved_config` if there is one. The
/// caller holds the control lock.
///
/// # Errors
///
/// A failing `reset()` or configure is the K20 500. A failing configure
/// first broadcasts the `reconfigure_failed` insight with its remediation
/// (the system is left with no camera initialised).
pub async fn reset_and_configure(
    state: &AppState,
    saved_config: Option<&str>,
    action: &str,
) -> Result<(), ApiError> {
    reset(state).await?;
    let Some(saved_config) = saved_config else {
        return Ok(());
    };
    if let Err(error) = configure(state, saved_config.to_owned()).await {
        tracing::error!("{action}: configure_cameras failed after reset: {error}");
        state.broadcast_event(
            "session_insight",
            "error",
            "reconfigure_failed",
            &format!("{action} failed: cameras did not come back up ({error})."),
            Some(PyValue::dict([(
                "remediation",
                PyValue::list([
                    PyValue::str("Click 'Restart acquisition' to retry."),
                    PyValue::str("If it fails again, power-cycle the camera switch and retry."),
                    PyValue::str(
                        "If the issue persists, check that all cameras are powered and connected.",
                    ),
                ]),
            )])),
        );
        return Err(engine_failure("configure_cameras", &error));
    }
    Ok(())
}

/// `saved_config` as JSON: the path, or `null`.
pub(crate) fn optional_str(value: Option<&str>) -> PyValue {
    value.map_or(PyValue::None, PyValue::str)
}

// ---------------------------------------------------------------------------
// /rig/recalibrate, /restart_acquisition
// ---------------------------------------------------------------------------

/// `POST /rig/recalibrate` (`fa:1603`): rotate the config-hash salt so later
/// trials record under a new `camera_config_hash`, and persist the salt next
/// to the session (K24: a loaded config is required). No reconfigure.
async fn mark_rig_recalibrate(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let recorder = state.recorder();
    if !recorder
        .camera_config()
        .as_ref()
        .is_some_and(PyValue::is_truthy)
    {
        return Err(ApiError::conflict(
            "No camera config loaded — select a config before marking the rig for recalibration.",
        ));
    }
    let persist_state = state.clone();
    let new_hash = blocking(move || {
        let new_hash = recorder.bump_config_hash(Some("rig recalibrate"));
        let session = persist_state.current_session.read().clone();
        persist_session_salt(&persist_state, session.as_ref(), &recorder.salt());
        Ok(new_hash)
    })
    .await?;
    state.broadcast_event(
        "session_insight",
        "warn",
        "rig_recalibrate",
        &format!(
            "Rig marked for recalibration. Future trials will record under a new \
             camera_config_hash ({new_hash}) — capture a new calibration recording before the \
             next trial."
        ),
        None,
    );
    Ok(json_ok(
        &PyValue::dict([
            ("status", PyValue::str("success")),
            ("new_config_hash", PyValue::str(new_hash)),
        ]),
        profile(route),
    ))
}

/// `POST /restart_acquisition` (`fa:1738`): tear the camera stack down and
/// bring it back from the saved config. 409 while BUSY.
async fn restart_acquisition(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    // capture-system#148: restart is the recovery route, so a busy status no
    // operation owns (or "Reset complete. Waiting to reconfigure.") does not
    // refuse it.
    let _held = state
        .ctl
        .acquire_recovery(
            ControlOp::ChangesHandles,
            BusyGuard::RestartAcquisition,
            || state.recording_status(),
        )
        .await?;
    // `close()` clears config_file; capture it before the reset.
    let saved_config = state.recorder().config_file();
    state.broadcast_event(
        "session_insight",
        "warn",
        "restart_started",
        "Restarting acquisition system…",
        None,
    );
    reset_and_configure(&state, saved_config.as_deref(), "Restart").await?;
    refresh_after_configure(&state).await;
    state.broadcast_event(
        "session_insight",
        "ok",
        "restart_complete",
        "Acquisition system restarted.",
        None,
    );
    Ok(json_ok(
        &PyValue::dict([
            ("status", PyValue::str("success")),
            ("config", optional_str(saved_config.as_deref())),
        ]),
        profile(route),
    ))
}

#[cfg(test)]
mod tests {
    //! The config scenarios, replayed in full (E0, DV10 where tagged). See [`crate::routes::trial::replay`].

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

    use super::{py_basename, read_dir_names};

    #[test]
    fn basename_is_what_follows_the_last_slash() {
        assert_eq!(py_basename("/configs/rig2.yaml"), "rig2.yaml");
        assert_eq!(py_basename("rig2.yaml"), "rig2.yaml");
        assert_eq!(py_basename("/configs/"), "");
        assert_eq!(py_basename(""), "");
    }

    /// The real directory listing: names only, sub-directories included (the
    /// route filters on the `.yaml` suffix), and a missing directory is an
    /// error (Python's `FileNotFoundError`, the K20 500).
    #[test]
    fn the_config_directory_is_listed_like_os_listdir() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.yaml", "b.yml", "notes.txt"] {
            std::fs::write(dir.path().join(name), "").unwrap();
        }
        std::fs::create_dir(dir.path().join("old.yaml")).unwrap();
        let mut names = read_dir_names(dir.path()).unwrap();
        names.sort();
        assert_eq!(names, ["a.yaml", "b.yml", "notes.txt", "old.yaml"]);
        let missing = read_dir_names(&dir.path().join("nope")).unwrap_err();
        assert!(missing.contains("nope"), "{missing}");
    }

    replay_tests!(
        configs_routes,
        rig_recalibrate,
        restart_acquisition,
        dv10_configure_reads,
        dv10_current_config_empty,
        dv10_second_configure_k21,
        dv10_configure_guarded_ptp,
    );
}
