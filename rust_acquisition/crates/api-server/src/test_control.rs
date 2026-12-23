//! The `test_control` HTTP surface (plan Appendix F.1): what the Python
//! tests did with `monkeypatch`, as requests.
//!
//! **Test builds only.** This module, and with it every `/__test/*` route,
//! exists only with the cargo feature `test-control`; a release build has no
//! such feature enabled and answers 404 for these paths.
//!
//! | Hook | Body | Effect |
//! |---|---|---|
//! | `POST /__test/recorder` | `{scenario: id, scenario_dir?}` or `{script: {initial, methods, bump_salts}}`, with optional `workdir`, `time_scale`; or `{update: {cams, camera_config, config_file, excluded_serials}}` | install a [`MockEngine`] as the recorder, or edit the installed one |
//! | `POST /__test/sync_dj` | `{mode: "noop" \| "real" \| "raise", class?, text?}` | what startup `synchronize_to_datajoint` does |
//! | `POST /__test/health` | health source fields (`ip_addr`, `host_subnet`, `enumerated`, `wrong_subnet`, `link_state`, `rmem_max`, `power`; `lease_file` is written by the caller) | merged into the health overrides, which every health check of this server reads instead of the host |
//! | `POST /__test/clock` | `{monotonic?, utc?, advance_s?}` | move the frozen clock |
//! | `POST /__test/db` | `{path}` | the SQLite file to use |
//! | `POST /__test/state` | `{recording_status, current_session, selected_camera, last_session_insights, deployment_mode, health_cache_clear, disk, configs_dir}` | direct state edits |
//! | `POST /__test/bridge` | `{route: response, …}` | DJ-bridge stub answers |
//! | `GET /__test/calls` | – | the recorder's call log |
//!
//! The recorder, state and clock hooks act on [`AppState`] directly. The
//! other hooks store their data in [`TestOverrides`], a service of the
//! state ([`AppState::service`]) that the health, database and bridge
//! packages consult when it is present.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::{Clock, ManualClock};
use axum::extract::State;
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use chrono::NaiveDateTime;
use health::models::DeploymentMode;
use http::StatusCode;
use parking_lot::Mutex;
use pycompat::pyjson::{PyInt, PyValue};

use crate::errors::{json_ok, ApiError};
use crate::extract::{lax_date, Input, ParsedBody, RawBody};
use crate::mock_engine::{load_library, load_scenario, MockEngine, Scenario};
use crate::routes::health::health_service;
use crate::state::{AppState, Session};
use crate::wire::Profile;

/// What startup `synchronize_to_datajoint` does (`POST /__test/sync_dj`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SyncDjMode {
    /// Do nothing (the default of every scenario).
    #[default]
    Noop,
    /// Run the real function.
    Real,
    /// Raise this exception.
    Raise {
        /// Python exception class.
        class: String,
        /// `str(exception)`.
        text: String,
    },
}

/// The data of the hooks whose consumers live in other packages.
#[derive(Debug, Default)]
pub struct TestOverrides {
    /// `POST /__test/sync_dj`.
    pub sync_dj: Mutex<SyncDjMode>,
    /// `POST /__test/health`: the merged health sources (`report`,
    /// `sequence`, or the scenario `health` fields).
    pub health: Mutex<Vec<(PyValue, PyValue)>>,
    /// `POST /__test/db`.
    pub db_path: Mutex<Option<PathBuf>>,
    /// `POST /__test/bridge`: route → scripted response.
    pub bridge: Mutex<Vec<(PyValue, PyValue)>>,
    /// The extra fields of `POST /__test/state` that are not `AppState`
    /// fields (`disk`, `configs_dir`, `deployment_mode`,
    /// `health_cache_clear`), merged.
    pub extra: Mutex<Vec<(PyValue, PyValue)>>,
    /// The frozen clock, when the server was prepared with one.
    pub clock: Option<Arc<ManualClock>>,
    /// The mock installed by `POST /__test/recorder`.
    pub engine: Mutex<Option<Arc<MockEngine>>>,
}

impl TestOverrides {
    /// One merged override: `health`, `bridge` or `extra` by key.
    pub fn lookup(map: &Mutex<Vec<(PyValue, PyValue)>>, key: &str) -> Option<PyValue> {
        map.lock()
            .iter()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v.clone())
    }
}

/// Prepare a state for a test-control server: register [`TestOverrides`]
/// and, when `frozen_at` is given, replace the clock with a [`ManualClock`]
/// at that UTC instant (local time = UTC + `utc_offset_minutes`).
#[must_use]
pub fn prepare(
    state: AppState,
    frozen_at: Option<NaiveDateTime>,
    utc_offset_minutes: i64,
) -> AppState {
    let clock = frozen_at.map(|utc| {
        Arc::new(ManualClock::new(
            Duration::ZERO,
            utc,
            utc + chrono::Duration::minutes(utc_offset_minutes),
        ))
    });
    let state = match &clock {
        Some(clock) => state.with_clock(Arc::clone(clock) as Arc<dyn Clock>),
        None => state,
    };
    state.insert_service(Arc::new(TestOverrides {
        clock,
        ..TestOverrides::default()
    }));
    state
}

/// The `/__test/*` routes.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/__test/recorder", post(recorder))
        .route("/__test/sync_dj", post(sync_dj))
        .route("/__test/health", post(health))
        .route("/__test/clock", post(clock))
        .route("/__test/db", post(db))
        .route("/__test/state", post(set_state))
        .route("/__test/bridge", post(bridge))
        .route("/__test/calls", get(calls))
}

fn bad_request(message: impl Into<String>) -> ApiError {
    ApiError::http(StatusCode::BAD_REQUEST, message)
}

fn ok() -> Response {
    json_ok(
        &PyValue::dict([("ok", PyValue::Bool(true))]),
        Profile::RestJsonable,
    )
}

/// The JSON object of a hook's body (the content type is not checked).
fn object(body: &RawBody) -> Result<Vec<(PyValue, PyValue)>, ApiError> {
    let json = RawBody {
        content_type: Some("application/json".to_owned()),
        bytes: body.bytes.clone(),
    };
    match json.parse() {
        ParsedBody::Json(PyValue::Dict(pairs)) => Ok(pairs),
        ParsedBody::Missing => Ok(Vec::new()),
        _ => Err(bad_request("the body must be a JSON object")),
    }
}

fn overrides(state: &AppState) -> Arc<TestOverrides> {
    match state.service::<TestOverrides>() {
        Some(existing) => existing,
        None => {
            let fresh = Arc::new(TestOverrides::default());
            state.insert_service(Arc::clone(&fresh));
            fresh
        }
    }
}

fn merge(map: &Mutex<Vec<(PyValue, PyValue)>>, pairs: Vec<(PyValue, PyValue)>) {
    let mut map = map.lock();
    for (key, value) in pairs {
        match map.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => map.push((key, value)),
        }
    }
}

fn number(value: &PyValue) -> Option<f64> {
    match value {
        PyValue::Float(x) => Some(*x),
        PyValue::Int(i) => Some(crate::extract::pyint_to_f64(i)),
        _ => None,
    }
}

async fn recorder(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    let fields = object(&body)?;
    let field = |name: &str| {
        fields
            .iter()
            .find(|(k, _)| k.as_str() == Some(name))
            .map(|(_, v)| v)
    };
    for (key, _) in &fields {
        if !matches!(
            key.as_str(),
            Some("scenario" | "scenario_dir" | "script" | "update" | "workdir" | "time_scale")
        ) {
            return Err(bad_request(format!(
                "recorder: unknown field {}",
                crate::wire::py_repr(key)
            )));
        }
    }
    let overrides = overrides(&state);
    if let Some(update) = field("update") {
        let engine = overrides
            .engine
            .lock()
            .clone()
            .ok_or_else(|| bad_request("recorder: no scripted engine is installed"))?;
        engine.update(update).map_err(|e| bad_request(e.0))?;
        return Ok(ok());
    }
    let scenario_dir = field("scenario_dir")
        .and_then(PyValue::as_str)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("MCT_STUB_SCENARIOS").map(PathBuf::from));
    let scenario = match (field("scenario").and_then(PyValue::as_str), field("script")) {
        (Some(id), None) => {
            let dir = scenario_dir.ok_or_else(|| {
                bad_request("recorder: scenario_dir or MCT_STUB_SCENARIOS is required")
            })?;
            if id.contains(['/', '\\']) || id.starts_with(['.', '_']) {
                return Err(bad_request("recorder: scenario is an id, not a path"));
            }
            load_scenario(&dir.join(format!("{id}.yaml")), None).map_err(|e| bad_request(e.0))?
        }
        (None, Some(script)) => {
            let lib = match &scenario_dir {
                Some(dir) => Some(load_library(dir).map_err(|e| bad_request(e.0))?),
                None => None,
            };
            Scenario::from_recorder("inline", script, lib.as_ref()).map_err(|e| bad_request(e.0))?
        }
        _ => {
            return Err(bad_request(
                "recorder: give exactly one of scenario, script or update",
            ))
        }
    };
    let workdir = field("workdir")
        .and_then(PyValue::as_str)
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    let time_scale = field("time_scale").and_then(number).unwrap_or(1.0);
    if !(0.0..=1.0).contains(&time_scale) {
        return Err(bad_request("recorder: time_scale must be between 0 and 1"));
    }
    // Building the engine publishes its initial status and may sleep in no
    // script, so it is safe on the reactor.
    let engine = MockEngine::install(&scenario, &state, workdir, time_scale);
    state.ctl.clear_camera_status();
    *overrides.engine.lock() = Some(engine);
    Ok(ok())
}

async fn sync_dj(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    let fields = object(&body)?;
    let text = |name: &str| {
        fields
            .iter()
            .find(|(k, _)| k.as_str() == Some(name))
            .and_then(|(_, v)| v.as_str())
            .map(str::to_owned)
    };
    let mode = match text("mode").as_deref() {
        Some("noop") => SyncDjMode::Noop,
        Some("real") => SyncDjMode::Real,
        Some("raise") => SyncDjMode::Raise {
            class: text("class").unwrap_or_else(|| "RuntimeError".to_owned()),
            text: text("text").unwrap_or_default(),
        },
        _ => return Err(bad_request("sync_dj: mode must be noop, real or raise")),
    };
    *overrides(&state).sync_dj.lock() = mode;
    Ok(ok())
}

async fn health(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    merge(&overrides(&state).health, object(&body)?);
    Ok(ok())
}

async fn bridge(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    merge(&overrides(&state).bridge, object(&body)?);
    Ok(ok())
}

async fn db(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    let fields = object(&body)?;
    match fields.as_slice() {
        [(key, PyValue::Str(path))] if key.as_str() == Some("path") => {
            *overrides(&state).db_path.lock() = Some(PathBuf::from(path.to_string_lossy()));
            Ok(ok())
        }
        _ => Err(bad_request("db: the body is {\"path\": \"<sqlite file>\"}")),
    }
}

async fn clock(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    let fields = object(&body)?;
    let overrides = overrides(&state);
    let Some(clock) = overrides.clock.as_ref() else {
        return Err(ApiError::conflict(
            "clock: this server runs on the system clock (start it with a frozen clock)",
        ));
    };
    let seconds = |value: &PyValue, name: &str| {
        number(value)
            .filter(|x| x.is_finite() && *x >= 0.0)
            .ok_or_else(|| bad_request(format!("clock: {name} must be a non-negative number")))
    };
    for (key, value) in &fields {
        match key.as_str() {
            // Absolute monotonic reading; time only moves forward.
            Some("monotonic") => {
                let target = Duration::from_secs_f64(seconds(value, "monotonic")?);
                let delta = target
                    .checked_sub(clock.monotonic())
                    .ok_or_else(|| bad_request("clock: monotonic cannot go backwards"))?;
                clock.advance(delta);
            }
            Some("advance_s") => {
                clock.advance(Duration::from_secs_f64(seconds(value, "advance_s")?))
            }
            Some("utc") => {
                let utc = value
                    .as_str()
                    .and_then(|text| {
                        NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f").ok()
                    })
                    .ok_or_else(|| bad_request("clock: utc must be an ISO datetime"))?;
                let offset = clock.local_now() - clock.utc_now();
                clock.set_wall(utc, utc + offset);
            }
            _ => {
                return Err(bad_request(format!(
                    "clock: unknown field {}",
                    crate::wire::py_repr(key)
                )))
            }
        }
    }
    Ok(ok())
}

async fn set_state(State(state): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
    let fields = object(&body)?;
    let mut extra = Vec::new();
    for (key, value) in fields {
        match key.as_str() {
            // A direct edit: no /ws message, exactly like the monkeypatch.
            Some("recording_status") => {
                let status = value
                    .as_str()
                    .ok_or_else(|| bad_request("state: recording_status must be a string"))?;
                state.set_status_silently(status);
            }
            Some("current_session") => {
                let session = match &value {
                    PyValue::None => None,
                    PyValue::Dict(_) => {
                        let text = |name: &str| {
                            value
                                .get(name)
                                .and_then(PyValue::as_str)
                                .map(str::to_owned)
                                .ok_or_else(|| {
                                    bad_request(format!(
                                        "state: current_session.{name} is required"
                                    ))
                                })
                        };
                        let date = value.get("session_date").ok_or_else(|| {
                            bad_request("state: current_session.session_date is required")
                        })?;
                        Some(Session {
                            participant_name: text("participant_name")?,
                            session_date: lax_date(Input::Json(date)).map_err(|e| {
                                bad_request(format!("state: session_date: {}", e.msg))
                            })?,
                            recording_path: text("recording_path")?,
                        })
                    }
                    _ => {
                        return Err(bad_request(
                            "state: current_session must be an object or null",
                        ))
                    }
                };
                *state.current_session.write() = session;
            }
            Some("selected_camera") => {
                let selected: Option<PyInt> = match value {
                    PyValue::None => None,
                    PyValue::Int(index) => Some(index),
                    _ => {
                        return Err(bad_request(
                            "state: selected_camera must be an integer or null",
                        ))
                    }
                };
                *state.selected_camera.write() = selected;
            }
            Some("last_session_insights") => {
                let PyValue::List(items) = &value else {
                    return Err(bad_request("state: last_session_insights must be a list"));
                };
                let insights = items
                    .iter()
                    .map(|item| {
                        item.as_str()
                            .map(str::to_owned)
                            .ok_or_else(|| bad_request("state: insights are strings"))
                    })
                    .collect::<Result<_, _>>()?;
                *state.last_session_insights.lock() = insights;
            }
            // `state.health_config.model_copy(update={"deployment_mode": v})`.
            Some("deployment_mode") => {
                let mode = value
                    .as_str()
                    .and_then(DeploymentMode::parse)
                    .ok_or_else(|| {
                        bad_request("state: deployment_mode must be \"laptop\" or \"network\"")
                    })?;
                health_service(&state).config.write().deployment_mode = mode;
                extra.push((key, value));
            }
            // `state._health_cache = None`: the next `/health*` runs a check.
            Some("health_cache_clear") => {
                health_service(&state).cache.clear();
                extra.push((key, value));
            }
            Some("disk" | "configs_dir") => extra.push((key, value)),
            _ => {
                return Err(bad_request(format!(
                    "state: unknown field {}",
                    crate::wire::py_repr(&key)
                )))
            }
        }
    }
    if !extra.is_empty() {
        merge(&overrides(&state).extra, extra);
    }
    Ok(ok())
}

async fn calls(State(state): State<AppState>) -> Response {
    let log = overrides(&state)
        .engine
        .lock()
        .as_ref()
        .map_or_else(|| PyValue::List(Vec::new()), |engine| engine.calls_json());
    json_ok(&log, Profile::RestJsonable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::build_router;
    use crate::static_assets::test_support::fixture_path;
    use acquisition_core::ConfigureRequest;
    use axum::body::Body;
    use http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn frozen() -> NaiveDateTime {
        NaiveDateTime::parse_from_str("2026-03-07T14:05:09.123456", "%Y-%m-%dT%H:%M:%S%.f").unwrap()
    }

    async fn call(app: &Router, method: &str, path: &str, body: &str) -> (u16, String) {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::from(body.to_owned()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    fn server() -> (Router, AppState) {
        let state = prepare(AppState::new(), Some(frozen()), 0);
        (build_router(state.clone()), state)
    }

    /// Every hook of Appendix F.1 is routed.
    #[tokio::test]
    async fn every_appendix_f_hook_exists() {
        let (app, _state) = server();
        for path in [
            "/__test/recorder",
            "/__test/sync_dj",
            "/__test/health",
            "/__test/clock",
            "/__test/db",
            "/__test/state",
            "/__test/bridge",
        ] {
            let (status, body) = call(&app, "POST", path, "[]").await;
            assert_eq!(
                (status, body.as_str()),
                (400, r#"{"detail":"the body must be a JSON object"}"#),
                "{path}"
            );
        }
        assert_eq!(
            call(&app, "GET", "/__test/calls", "").await,
            (200, "[]".to_owned())
        );
        assert_eq!(
            call(&app, "GET", "/__test/nope", "").await.0,
            501,
            "inside the prefix but not a hook"
        );
    }

    #[tokio::test]
    async fn recorder_hook_installs_scenarios_scripts_and_updates() {
        let (app, state) = server();
        let dir = fixture_path("stub_scenarios");
        let workdir = tempfile::tempdir().unwrap();
        let mut ws = state.ws.status.register();
        let body = format!(
            r#"{{"scenario":"new_trial_happy","scenario_dir":{:?},"workdir":{:?},"time_scale":0}}"#,
            dir.to_str().unwrap(),
            workdir.path().to_str().unwrap()
        );
        assert_eq!(
            call(&app, "POST", "/__test/recorder", &body).await,
            (200, r#"{"ok":true}"#.to_owned())
        );
        assert_eq!(ws.drain(), [r#"{"status":"Uninitialized"}"#]);
        assert_eq!(state.recording_status(), "Uninitialized");

        // The installed recorder is the scripted one, and it logs its calls.
        let recorder = state.recorder();
        tokio::task::spawn_blocking(move || {
            recorder
                .configure(&ConfigureRequest {
                    config_file: Some("/configs/rig2.yaml".into()),
                    ..ConfigureRequest::default()
                })
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(
            ws.drain(),
            [
                r#"{"status":"Configuring"}"#,
                r#"{"status":"Synchronized"}"#,
                r#"{"status":"Idle"}"#
            ]
        );
        assert_eq!(
            call(&app, "GET", "/__test/calls", "").await,
            (
                200,
                r#"[{"method":"configure_cameras","args":{"config_file":"/configs/rig2.yaml"}}]"#
                    .to_owned()
            )
        );

        // Partial update of the installed engine.
        let update = r#"{"update":{"cams":[{"serial":"7"}],"excluded_serials":["20000002"]}}"#;
        assert_eq!(call(&app, "POST", "/__test/recorder", update).await.0, 200);
        assert_eq!(state.recorder().camera_serials(), ["7"]);
        assert_eq!(
            state
                .recorder()
                .excluded_serials()
                .into_iter()
                .collect::<Vec<_>>(),
            ["20000002"]
        );
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/recorder",
                r#"{"update":{"bogus":1}}"#
            )
            .await
            .0,
            400
        );

        // An inline script (Appendix F: cams, configure failure with class and text).
        let script = r#"{"script":{"initial":{"cams":[{"serial":"1"}],"config_file":"/configs/a.yaml","status":"Idle"},
            "methods":{"configure_cameras":[{"status":"Configuring"},{"raise":{"class":"RuntimeError","text":"no cameras"}}]}},
            "time_scale":0}"#;
        assert_eq!(call(&app, "POST", "/__test/recorder", script).await.0, 200);
        assert_eq!(
            state.recorder().config_file().as_deref(),
            Some("/configs/a.yaml")
        );
        let error = state
            .recorder()
            .configure(&ConfigureRequest::default())
            .unwrap_err();
        assert_eq!(
            (error.exception_type.as_ref(), error.message.as_str()),
            ("RuntimeError", "no cameras")
        );
        assert_eq!(
            call(&app, "GET", "/__test/calls", "").await.1,
            r#"[{"method":"configure_cameras","args":{"config_file":null}}]"#
        );

        for bad in [
            r#"{}"#,
            r#"{"scenario":"../x","scenario_dir":"/tmp"}"#,
            r#"{"scenario":"missing","scenario_dir":"/nonexistent"}"#,
            r#"{"script":{"methods":{"fly":[]}}}"#,
            r#"{"script":{},"time_scale":5}"#,
            r#"{"script":{},"extra":1}"#,
        ] {
            assert_eq!(
                call(&app, "POST", "/__test/recorder", bad).await.0,
                400,
                "{bad}"
            );
        }
    }

    #[tokio::test]
    async fn state_hook_edits_state_without_broadcasting() {
        let (app, state) = server();
        let mut ws = state.ws.status.register();
        let body = r#"{"recording_status":"Recording","selected_camera":3,"last_session_insights":["b","a"],
            "current_session":{"participant_name":"p1","session_date":"2026-03-07","recording_path":"data/p1/20260307"},
            "deployment_mode":"network","disk":{"total":10,"free":1}}"#;
        assert_eq!(
            call(&app, "POST", "/__test/state", body).await,
            (200, r#"{"ok":true}"#.to_owned())
        );
        assert_eq!(state.recording_status(), "Recording");
        assert!(state.is_busy());
        assert!(ws.drain().is_empty(), "a direct edit sends no /ws message");
        assert_eq!(*state.selected_camera.read(), Some(PyInt::from(3_i64)));
        assert_eq!(
            state
                .last_session_insights
                .lock()
                .iter()
                .cloned()
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
        let session = state.current_session.read().clone().unwrap();
        assert_eq!(
            (
                session.participant_name.as_str(),
                session.session_date.to_string().as_str()
            ),
            ("p1", "2026-03-07")
        );
        let overrides = state.service::<TestOverrides>().unwrap();
        assert_eq!(
            TestOverrides::lookup(&overrides.extra, "deployment_mode"),
            Some(PyValue::str("network"))
        );

        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/state",
                r#"{"current_session":null,"selected_camera":null}"#
            )
            .await
            .0,
            200
        );
        assert!(state.current_session.read().is_none());
        assert!(state.selected_camera.read().is_none());
        for bad in [
            r#"{"nope":1}"#,
            r#"{"recording_status":1}"#,
            r#"{"current_session":{"participant_name":"p"}}"#,
            r#"{"selected_camera":"1"}"#,
        ] {
            assert_eq!(
                call(&app, "POST", "/__test/state", bad).await.0,
                400,
                "{bad}"
            );
        }
    }

    #[tokio::test]
    async fn clock_hook_moves_the_frozen_clock() {
        let (app, state) = server();
        assert_eq!(state.clock.utc_now(), frozen());
        assert_eq!(
            call(&app, "POST", "/__test/clock", r#"{"monotonic":12.5}"#)
                .await
                .0,
            200
        );
        assert_eq!(state.clock.monotonic(), Duration::from_millis(12_500));
        assert_eq!(
            state.clock.utc_now(),
            frozen() + chrono::Duration::milliseconds(12_500)
        );
        assert_eq!(
            call(&app, "POST", "/__test/clock", r#"{"advance_s":0.5}"#)
                .await
                .0,
            200
        );
        assert_eq!(state.clock.monotonic(), Duration::from_secs(13));
        assert_eq!(
            call(&app, "POST", "/__test/clock", r#"{"monotonic":1}"#)
                .await
                .0,
            400,
            "never backwards"
        );
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/clock",
                r#"{"utc":"2026-03-08T00:00:00"}"#
            )
            .await
            .0,
            200
        );
        assert_eq!(state.clock.utc_now().to_string(), "2026-03-08 00:00:00");
        assert_eq!(
            state.clock.monotonic(),
            Duration::from_secs(13),
            "a wall-clock step leaves monotonic alone"
        );
        // The diagnostics timestamp follows it (K38).
        let mut diag = state.ws.diagnostics.register();
        state.broadcast_event("t", "ok", "c", "m", None);
        assert!(diag.drain()[0].ends_with(r#""ts":"2026-03-08T00:00:00Z"}"#));

        // Without a frozen clock the hook refuses.
        let live = prepare(AppState::new(), None, 0);
        let app = build_router(live);
        assert_eq!(
            call(&app, "POST", "/__test/clock", r#"{"advance_s":1}"#)
                .await
                .0,
            409
        );
    }

    /// `POST /__test/health` is what the health checks of the server read
    /// (never the host), and the `deployment_mode` / `health_cache_clear`
    /// fields of `POST /__test/state` act on the health service.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_hook_drives_the_health_routes() {
        let (app, state) = server();
        let green = r#"{"link_state":{"present":true,"carrier":true,"mtu":9000},"rmem_max":10000000,
            "power":{"ac_online":true,"battery_percent":null,"power_profile":"performance"}}"#;
        assert_eq!(call(&app, "POST", "/__test/health", green).await.0, 200);
        let (status, body) = call(&app, "GET", "/api/v1/health/host_network", "").await;
        assert_eq!(status, 200);
        assert!(
            body.contains(r#""interface_present":true,"carrier_up":true,"mtu":9000,"#)
                && body.contains(r#""rmem_max":10000000,"#)
                && body.contains(r#""code":"host_network_ok""#),
            "{body}"
        );
        let (_, report) = call(&app, "GET", "/api/v1/health", "").await;
        assert!(
            report.contains(
                r#""power":{"ac_online":true,"battery_percent":null,"power_profile":"performance","#
            ),
            "{report}"
        );

        // A changed source is seen by the next check: after the cache is
        // cleared, or on a refresh.
        let down =
            r#"{"link_state":{"present":true,"carrier":false,"mtu":1500},"rmem_max":212992}"#;
        assert_eq!(call(&app, "POST", "/__test/health", down).await.0, 200);
        let (_, cached) = call(&app, "GET", "/api/v1/health/host_network", "").await;
        assert_eq!(
            cached, body,
            "the cached report is served until its TTL ends"
        );
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/state",
                r#"{"health_cache_clear":true}"#
            )
            .await
            .0,
            200
        );
        let (_, fresh) = call(&app, "GET", "/api/v1/health/host_network", "").await;
        assert!(
            fresh.contains(r#""carrier_up":false,"mtu":1500,"#)
                && fresh.contains(r#""rmem_max":212992,"#),
            "{fresh}"
        );
        // Fields the script does not set are the oracle's defaults, not the host's.
        *state.service::<TestOverrides>().unwrap().health.lock() = Vec::new();
        let (_, empty) = call(&app, "POST", "/api/v1/health/refresh", "").await;
        assert!(
            empty.contains(r#""interface_present":false,"carrier_up":null,"mtu":null,"#)
                && empty.contains(r#""rmem_max":null,"#)
                && empty.contains(
                    r#""power":{"ac_online":null,"battery_percent":null,"power_profile":null,"#
                ),
            "{empty}"
        );

        // deployment_mode reaches the health configuration (reports and force_ip).
        // (DV9: without a simulated engine the destructive routes answer 403 first.)
        state.insert_service(Arc::new(
            crate::routes::cameras::DestructiveGrant::Simulation,
        ));
        for (mode, guard_passes) in [("network", false), ("laptop", true)] {
            let body = format!(r#"{{"deployment_mode":"{mode}"}}"#);
            assert_eq!(call(&app, "POST", "/__test/state", &body).await.0, 200);
            let (_, report) = call(&app, "POST", "/api/v1/health/refresh", "").await;
            assert!(
                report.contains(&format!(r#""deployment_mode":"{mode}""#)),
                "{report}"
            );
            let request = Request::builder()
                .method("POST")
                .uri("/api/v1/cameras/00:11:22:33:44:55/force_ip")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            let status = response.status().as_u16();
            let answer = response.into_body().collect().await.unwrap().to_bytes();
            let answer = String::from_utf8_lossy(&answer).into_owned();
            assert_eq!(
                status == 409 && answer.contains("only available in laptop deployment mode"),
                !guard_passes,
                "{mode}: {status} {answer}"
            );
        }
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/state",
                r#"{"deployment_mode":"cloud"}"#
            )
            .await
            .0,
            400
        );
    }

    #[tokio::test]
    async fn sync_dj_health_db_and_bridge_hooks_store_overrides() {
        let (app, state) = server();
        let overrides = state.service::<TestOverrides>().unwrap();
        assert_eq!(*overrides.sync_dj.lock(), SyncDjMode::Noop);
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/sync_dj",
                r#"{"mode":"raise","class":"DataJointError","text":"no DJ"}"#
            )
            .await
            .0,
            200
        );
        assert_eq!(
            *overrides.sync_dj.lock(),
            SyncDjMode::Raise {
                class: "DataJointError".into(),
                text: "no DJ".into()
            }
        );
        assert_eq!(
            call(&app, "POST", "/__test/sync_dj", r#"{"mode":"sometimes"}"#)
                .await
                .0,
            400
        );

        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/health",
                r#"{"rmem_max":1,"report":{"overall":"ok"}}"#
            )
            .await
            .0,
            200
        );
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/health",
                r#"{"rmem_max":2,"sequence":[{"overall":"error"}]}"#
            )
            .await
            .0,
            200
        );
        assert_eq!(
            TestOverrides::lookup(&overrides.health, "rmem_max"),
            Some(PyValue::from(2_i64))
        );
        assert!(TestOverrides::lookup(&overrides.health, "report").is_some());
        assert!(TestOverrides::lookup(&overrides.health, "sequence").is_some());

        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/db",
                r#"{"path":"/tmp/x/recordings.db"}"#
            )
            .await
            .0,
            200
        );
        assert_eq!(
            overrides.db_path.lock().clone(),
            Some(PathBuf::from("/tmp/x/recordings.db"))
        );
        assert_eq!(
            call(
                &app,
                "POST",
                "/__test/db",
                r#"{"exec":"DROP TABLE recordings"}"#
            )
            .await
            .0,
            400
        );

        let stub = r#"{"POST /internal/calibrate":{"status":200,"json":{}}}"#;
        assert_eq!(call(&app, "POST", "/__test/bridge", stub).await.0, 200);
        assert!(TestOverrides::lookup(&overrides.bridge, "POST /internal/calibrate").is_some());
    }
}
