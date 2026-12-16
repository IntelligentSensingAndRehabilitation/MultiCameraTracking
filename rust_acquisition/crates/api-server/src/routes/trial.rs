//! `trial` routes (plan Appendix B, §7.10): running the engine and reading
//! its status. Implemented by WP45a.
//!
//! | Route | Python | Guard | Control lock |
//! |---|---|---|---|
//! | `POST /api/v1/new_trial` | `new_trial` (`fa:1046`) | BUSY, no cameras | guarded; held until the done-callback ends |
//! | `POST /api/v1/preview` | `fa:1181` | BUSY, no cameras | guarded; answers after the preview ends (K22) |
//! | `POST /api/v1/stop` | `fa:813` (first wins) | none (K31) | never |
//! | `POST /api/v1/validate_sync` | `fa:1221` | none (K21) | queued |
//! | `GET /api/v1/recording_status` | `fa:1858` | – | never |
//! | WS `/api/v1/ws` | `fa:1791` | – | – |
//!
//! # `/new_trial`
//!
//! 1. Body validation (422), then the BUSY and no-camera guards (409), the
//!    latter re-checked under the control lock (plan §4.2 rule 3).
//! 2. The recording path from the local clock; `selected_camera` cleared;
//!    the session captured as it is now.
//! 3. The reachability preflight, which may broadcast `camera_missing`.
//! 4. `Starting`, silently (K18).
//! 5. The engine runs on a blocking thread; the response
//!    `{"recording_file_name": path, **disk}` is sent at once.
//! 6. The done-callback runs when the engine returns, still under the
//!    control lock: one `add_recording` per record, then the new session
//!    insights from the DJ bridge. On any failure: `Idle` if the status is
//!    BUSY, then the `trial_failed` envelope (DV11).
//!
//! Because the control lock is held until the rows are committed, no other
//! engine run or reconfigure can start before the previous trial's rows
//! exist (plan §4.2 rule 8). The final `Idle` itself is published by the
//! engine: a backend that must not show `Idle` to read routes before the
//! rows exist (DV5) has to defer that publication in its bridge; the
//! scripted engine publishes it where its scenario says, as Python's stub
//! does.

use std::path::PathBuf;
use std::sync::Arc;

use acquisition_core::{EngineError, PreviewSink, TrialRecord, TrialRequest};
use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use pycompat::pyjson::{PyInt, PyValue};
use recdb::models::NewRecording;

use crate::app::RouteInfo;
use crate::ctl::{BusyGuard, ControlGuard, ControlOp};
use crate::errors::{json_ok, ApiError};
use crate::extract::{RawBody, Validator};
use crate::models::{NewTrialData, PreviewData};
use crate::routes::config::{current_config_name, engine_failure, profile};
use crate::routes::db::{blocking, recdb};
use crate::routes::disk::disk_space_info;
use crate::routes::dj_proxy;
use crate::routes::health::{expected_serials, preflight_reachability};
use crate::routes::preview_ws::PreviewRelay;
use crate::routes::session::py_path_join;
use crate::state::{AppState, Session};
use crate::ws;

/// `validate_sync(n_frames=100, timespread_threshold_ms=5.0)` defaults.
const VALIDATE_SYNC_FRAMES: i64 = 100;
const VALIDATE_SYNC_THRESHOLD_MS: f64 = 5.0;

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/api/v1/new_trial", any(new_trial))
        .route("/api/v1/preview", any(preview))
        .route("/api/v1/stop", any(stop))
        .route("/api/v1/validate_sync", any(validate_sync))
        .route("/api/v1/recording_status", any(recording_status))
        .route("/api/v1/ws", any(ws::endpoints::status))
}

/// A Python `int` as the engine's `i64`, saturating.
fn saturating_i64(value: &PyInt) -> i64 {
    value.to_i64().unwrap_or(if value.is_negative() {
        i64::MIN
    } else {
        i64::MAX
    })
}

/// The "no cameras configured" guard (`not getattr(acquisition, "cams", None)`).
fn cameras_guard(state: &AppState, purpose: &str) -> Result<(), ApiError> {
    if state.recorder().camera_serials().is_empty() {
        let detail = format!("No cameras configured — select a config before {purpose}.");
        tracing::warn!(
            recording_status = %state.recording_status(),
            cams_len = 0,
            ctl_held = state.ctl.is_held(),
            detail = %detail,
            "409 Conflict: no cameras"
        );
        return Err(ApiError::conflict(detail));
    }
    Ok(())
}

/// Put back a non-busy status that no operation owns (capture-system#148):
/// `Idle` with cameras configured, `Uninitialized` without. Returns whether
/// it did. A busy status while the control lock is held belongs to the
/// running operation and is left alone.
pub(crate) fn clear_orphaned_busy(state: &AppState, reason: &str) -> bool {
    if !state.is_busy() || state.ctl.is_held() {
        return false;
    }
    let cams_len = state.recorder().camera_serials().len();
    let next = if cams_len == 0 { "Uninitialized" } else { "Idle" };
    tracing::warn!(
        recording_status = %state.recording_status(),
        cams_len,
        reason,
        "busy status with no operation running; resetting to {next}"
    );
    state.recorder().set_status(next);
    if state.is_busy() {
        // A recorder that does not publish through the bus.
        state.set_status(next, None);
    }
    true
}

/// Dropped while armed (the `/preview` HTTP future was cancelled: the client
/// went away), it stops the engine run, which otherwise keeps the cameras and
/// the busy status with nobody waiting (capture-system#148).
struct StopOnCancel {
    state: Option<AppState>,
}

impl StopOnCancel {
    fn new(state: &AppState) -> Self {
        Self { state: Some(state.clone()) }
    }

    fn disarm(&mut self) {
        self.state = None;
    }
}

impl Drop for StopOnCancel {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            tracing::warn!("POST /preview cancelled by the client; stopping the preview run");
            state.recorder().stop_acquisition();
        }
    }
}

/// Start the preview relay for an engine run; a relay that cannot start
/// (no thread) only loses the preview, never the run.
fn preview_relay(state: &AppState) -> Option<Arc<PreviewRelay>> {
    match PreviewRelay::start(state, state.recorder().camera_serials()) {
        Ok(relay) => Some(relay),
        Err(error) => {
            tracing::error!("preview disabled for this run: {error}");
            None
        }
    }
}

/// `start_acquisition(...)` on a blocking thread, with the preview relay
/// stopped when the run is over.
///
/// `held`, if given, moves into the blocking task and is released when the
/// engine returns, not when this future is dropped (capture-system#148: a
/// cancelled request must not free the control lock under a running engine).
async fn run_engine(
    state: &AppState,
    request: TrialRequest,
    held: Option<ControlGuard>,
) -> Result<Vec<TrialRecord>, EngineError> {
    let recorder = state.recorder();
    let relay = preview_relay(state);
    let joined = tokio::task::spawn_blocking(move || {
        let _held = held;
        let sink = relay
            .as_ref()
            .map(|relay| Arc::clone(relay) as Arc<dyn PreviewSink>);
        let result = recorder.start_acquisition(&request, sink);
        if let Some(relay) = relay {
            relay.finish();
        }
        result
    })
    .await;
    match joined {
        Ok(result) => result,
        Err(join) => Err(EngineError::runtime(format!(
            "start_acquisition task failed: {join}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// /new_trial
// ---------------------------------------------------------------------------

/// What the done-callback needs from the request (`fa:1131-1147` closes over
/// these).
struct TrialContext {
    /// `current_session` at request time (`None`: K23).
    session: Option<Session>,
    /// `get_current_config()` at request time.
    config: String,
    /// `data.comment`.
    comment: String,
}

/// `POST /new_trial` (`fa:1046`). See the module documentation.
async fn new_trial(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    body: RawBody,
) -> Result<Response, ApiError> {
    // `db: Session = Depends(db_dependency)`.
    {
        let state = state.clone();
        blocking(move || recdb(&state).map(|_| ())).await?;
    }
    let mut validator = Validator::new();
    let data = validator.body::<NewTrialData>(&body);
    validator.finish(route)?;
    let Some(data) = data else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    let held = state
        .ctl
        .acquire_guarded(
            ControlOp::EngineRun,
            BusyGuard::NewTrial,
            || state.recording_status(),
            || cameras_guard(&state, "starting a trial"),
        )
        .await?;
    tracing::info!("New trial: {data:?}");

    let disk = {
        let state = state.clone();
        blocking(move || Ok(disk_space_info(&state))).await?
    };
    if disk.warning {
        tracing::warn!(
            "Low disk space: {}% remaining ({} GB)",
            disk.percent_remaining_text(),
            disk.gb_remaining_text()
        );
    }

    let now = state.clock.local_now();
    let time_str = pycompat::isoformat::strftime(&now, "%Y%m%d_%H%M%S")
        .map_err(|error| ApiError::Internal(format!("strftime: {error:?}")))?;
    let recording_path = py_path_join(
        &data.recording_dir,
        &[format!("{}_{time_str}", data.recording_filename).as_str()],
    );

    *state.selected_camera.write() = None;
    let context = TrialContext {
        session: state.current_session.read().clone(),
        config: current_config_name(&state),
        comment: data.comment.clone(),
    };

    let expected = expected_serials(&*state.recorder());
    if !expected.is_empty() {
        let preflight = {
            let state = state.clone();
            blocking(move || Ok(preflight_reachability(&state, &expected))).await?
        };
        if !preflight.missing.is_empty() {
            // The engine skips missing cameras and continues; warn the
            // operator without blocking the take.
            state.broadcast_event(
                "session_insight",
                "warn",
                "camera_missing",
                &format!(
                    "Recording started without camera(s) {} — check cables and power.",
                    preflight.missing.join(", ")
                ),
                Some(PyValue::dict([(
                    "missing",
                    PyValue::list(preflight.missing.iter().map(|s| PyValue::str(s.as_str()))),
                )])),
            );
        }
    }

    // Busy from here on, before the engine publishes `Recording` (K18).
    state.set_status_silently("Starting");

    let request = TrialRequest {
        recording_path: Some(PathBuf::from(&recording_path)),
        max_frames: saturating_i64(&data.max_frames),
        diagnostics_level: saturating_i64(&data.diagnostics_level),
        frame_skip_recovery: data.frame_skip_recovery,
        ..TrialRequest::default()
    };
    tokio::spawn(run_trial(state.clone(), held, request, context));

    let mut pairs = vec![(
        PyValue::str("recording_file_name"),
        PyValue::str(recording_path),
    )];
    pairs.extend(
        disk.pairs()
            .into_iter()
            .map(|(key, value)| (PyValue::str(key), value)),
    );
    Ok(json_ok(&PyValue::Dict(pairs), profile(route)))
}

/// The engine run of a trial and its done-callback, holding the control
/// lock throughout.
async fn run_trial(
    state: AppState,
    held: ControlGuard,
    request: TrialRequest,
    context: TrialContext,
) {
    let outcome = match run_engine(&state, request, None).await {
        Ok(records) => store_records(&state, records, context).await,
        Err(error) => Err(TrialFailure::engine(&error)),
    };
    match outcome {
        Ok(()) => broadcast_new_session_insights(&state).await,
        Err(failure) => trial_failed(&state, &failure),
    }
    drop(held);
}

/// `type(e).__name__`, `str(e)` and a traceback of a failed trial.
struct TrialFailure {
    exception_type: String,
    message: String,
    /// The innermost frame, for the traceback text.
    origin: &'static str,
}

impl TrialFailure {
    fn engine(error: &EngineError) -> Self {
        Self {
            exception_type: error.exception_type.to_string(),
            message: error.message.clone(),
            origin: "start_acquisition",
        }
    }
}

/// The success half of `task_done_callback` (`fa:1133-1147`): one row per
/// record, committed off the reactor.
async fn store_records(
    state: &AppState,
    records: Vec<TrialRecord>,
    context: TrialContext,
) -> Result<(), TrialFailure> {
    if records.is_empty() {
        return Ok(());
    }
    // K23: Python dereferences the captured session only inside the loop.
    let Some(session) = context.session else {
        return Err(TrialFailure {
            exception_type: "AttributeError".to_owned(),
            message: "'NoneType' object has no attribute 'participant_name'".to_owned(),
            origin: "task_done_callback",
        });
    };
    let state = state.clone();
    let stored = tokio::task::spawn_blocking(move || -> Result<(), TrialFailure> {
        let database = |exception_type: &str, message: String| TrialFailure {
            exception_type: exception_type.to_owned(),
            message,
            origin: "add_recording",
        };
        let db = recdb(&state).map_err(|error| database("OperationalError", error.to_string()))?;
        for record in records {
            let row = InsertedRow {
                participant: session.participant_name.clone(),
                session_date: session.session_date,
                filename: record.filename.clone(),
                recording_timestamp: record.recording_timestamp,
                config: context.config.clone(),
                comment: context.comment.clone(),
                timestamp_spread: record.timestamp_spread,
                duration: record.duration,
            };
            db.add_recording(NewRecording {
                participant_name: session.participant_name.clone(),
                session_date: session.session_date,
                session_path: session.recording_path.clone(),
                filename: record.filename,
                recording_timestamp: record.recording_timestamp,
                config_file: Some(context.config.clone()),
                comment: Some(context.comment.clone()),
                should_process: true,
                timestamp_spread: Some(record.timestamp_spread),
                duration: Some(record.duration),
            })
            .map_err(|error| {
                let class = error.python_exception().unwrap_or("RecDbError");
                database(
                    class,
                    sqlalchemy_message(&db, class, &error.to_string(), &row),
                )
            })?;
        }
        Ok(())
    })
    .await;
    match stored {
        Ok(result) => result,
        Err(join) => Err(TrialFailure {
            exception_type: "RuntimeError".to_owned(),
            message: format!("done-callback task failed: {join}"),
            origin: "task_done_callback",
        }),
    }
}

/// The values of one `add_recording` call, for the text of its failure.
struct InsertedRow {
    participant: String,
    session_date: chrono::NaiveDate,
    filename: String,
    recording_timestamp: chrono::NaiveDateTime,
    config: String,
    comment: String,
    timestamp_spread: f64,
    duration: f64,
}

/// SQLAlchemy's "Background on this error" code of a DBAPI exception class.
fn sqlalchemy_error_code(class: &str) -> &'static str {
    match class {
        "IntegrityError" => "gkpj",
        "OperationalError" => "e3q8",
        "ProgrammingError" => "f405",
        "DataError" => "9h9h",
        "InternalError" => "2j85",
        "InterfaceError" => "rvf5",
        "NotSupportedError" => "tw8g",
        _ => "4xp6",
    }
}

/// `str(e)` of the SQLAlchemy exception `add_recording` raises when its
/// `INSERT INTO recordings` fails (DV11, plan §7.10): the DBAPI class and
/// message, the statement, its parameters and the documentation link.
///
/// A failure of another statement of `add_recording` (the message does not
/// name the `recordings` table) is reported with the first line only, since
/// the statement Python would quote is not known here.
fn sqlalchemy_message(
    db: &recdb::store::RecDb,
    class: &str,
    message: &str,
    row: &InsertedRow,
) -> String {
    let first_line = format!("(sqlite3.{class}) {message}");
    if !message.contains("recordings") {
        return first_line;
    }
    // The session row Python had flushed before the failing statement: the
    // existing one, or the id the next insert gets.
    let (participant, date) = (
        row.participant.clone(),
        pycompat::isoformat::date_isoformat(row.session_date),
    );
    let session_id = db
        .call(move |conn| {
            let existing = conn
                .query_row(
                    "SELECT s.id FROM sessions s JOIN participants p ON s.participant_id = p.id \
                     WHERE p.name = ?1 AND s.session_date = ?2",
                    [participant, date],
                    |found| found.get::<_, i64>(0),
                )
                .ok();
            Ok(match existing {
                Some(id) => id,
                None => conn
                    .query_row(
                        "SELECT COALESCE(MAX(id), 0) + 1 FROM sessions",
                        [],
                        |found| found.get::<_, i64>(0),
                    )
                    .unwrap_or(1),
            })
        })
        .unwrap_or(1);
    let mut metadata = String::from("{\"comment\": ");
    pycompat::pyjson::write_str(&mut metadata, &row.comment, true);
    metadata.push('}');
    let timestamp = pycompat::isoformat::strftime(&row.recording_timestamp, "%Y-%m-%d %H:%M:%S.%f")
        .unwrap_or_default();
    let float = |x: f64| crate::wire::py_repr(&PyValue::Float(x));
    let text = crate::wire::py_repr_str;
    format!(
        "{first_line}\n[SQL: INSERT INTO recordings (session_id, filename, recording_timestamp, \
         comment, config_file, should_process, timestamp_spread, recording_metadata, duration) \
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)]\n[parameters: ({session_id}, {}, {}, None, {}, 1, {}, \
         {}, {})]\n(Background on this error at: https://sqlalche.me/e/20/{})",
        text(&row.filename),
        text(&timestamp),
        text(&row.config),
        float(row.timestamp_spread),
        text(&metadata),
        float(row.duration),
        sqlalchemy_error_code(class),
    )
}

/// The failure half of `task_done_callback` (`fa:1148-1176`): `Idle` if the
/// status would otherwise lock the operator out of the recovery routes, then
/// the `trial_failed` envelope (DV11).
fn trial_failed(state: &AppState, failure: &TrialFailure) {
    tracing::error!("Trial failed: {}", failure.message);
    if state.is_busy() {
        state.recorder().set_status("Idle");
    }
    let traceback = format!(
        "Traceback (most recent call last):\n  File \"mct-acq\", in {}\n{}: {}\n",
        failure.origin, failure.exception_type, failure.message
    );
    state.broadcast_event(
        "error",
        "error",
        "trial_failed",
        &format!("Recording failed: {}", failure.message),
        Some(PyValue::dict([
            (
                "exception_type",
                PyValue::str(failure.exception_type.as_str()),
            ),
            ("traceback", PyValue::str(traceback)),
        ])),
    );
}

/// `_broadcast_new_session_insights` (`fa:756-795`): the json_parser
/// detectors run in the DJ bridge over the current session's sidecars; only
/// findings not yet broadcast in this session are sent. A bridge failure is
/// logged and never fails the trial.
pub async fn broadcast_new_session_insights(state: &AppState) {
    let Some(session) = state.current_session.read().clone() else {
        return;
    };
    let insights = match dj_proxy::session_insights(state, &session.recording_path).await {
        Ok(insights) if insights.found => insights,
        Ok(insights) => {
            if let Some(error) = insights.error {
                tracing::error!("Could not run diagnostics: {error}");
            }
            return;
        }
        Err(error) => {
            tracing::error!("Could not run diagnostics: {error}");
            return;
        }
    };
    let n_trials = PyValue::from(insights.n_trials);
    // `current = session_set | per_trial_set`; `new = current - last`.
    let mut current = std::collections::BTreeSet::new();
    let mut fresh: Vec<(&String, bool)> = Vec::new();
    {
        let mut last = state.last_session_insights.lock();
        for insight in &insights.session {
            if current.insert(insight.clone()) && !last.contains(insight) {
                fresh.push((insight, false));
            }
        }
        for insight in &insights.per_trial {
            if current.insert(insight.clone()) && !last.contains(insight) {
                fresh.push((insight, true));
            }
        }
        *last = current;
    }
    for (insight, per_trial) in fresh {
        state.broadcast_event(
            "session_insight",
            "warn",
            if per_trial {
                "trial_symptom_detected"
            } else {
                "session_pattern_detected"
            },
            insight,
            Some(PyValue::dict([
                ("n_trials", n_trials.clone()),
                (
                    "scope",
                    PyValue::str(if per_trial { "trial" } else { "session" }),
                ),
            ])),
        );
    }
}

// ---------------------------------------------------------------------------
// /preview, /stop, /validate_sync, /recording_status
// ---------------------------------------------------------------------------

/// `POST /preview` (`fa:1181`): an engine run that records nothing. The
/// response is sent after the preview ends (K22). The busy 409 reuses the
/// trial's wording.
async fn preview(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    body: RawBody,
) -> Result<Response, ApiError> {
    let mut validator = Validator::new();
    let data = validator.body::<PreviewData>(&body);
    validator.finish(route)?;
    let Some(data) = data else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    let held = state
        .ctl
        .acquire_guarded(
            ControlOp::EngineRun,
            BusyGuard::Preview,
            || state.recording_status(),
            || cameras_guard(&state, "previewing"),
        )
        .await?;
    *state.selected_camera.write() = None;
    let request = TrialRequest {
        recording_path: None,
        max_frames: saturating_i64(&data.max_frames),
        ..TrialRequest::default()
    };
    // The lock moves into the engine task and is released when the run ends.
    // That task keeps running if this future is dropped (the client went
    // away), so the guard stops it (capture-system#148).
    let mut cancel = StopOnCancel::new(&state);
    let result = run_engine(&state, request, Some(held)).await;
    cancel.disarm();
    result.map_err(|error| engine_failure("start_acquisition (preview)", &error))?;
    Ok(json_ok(&PyValue::Dict(Vec::new()), profile(route)))
}

/// `POST /stop` (`fa:813`, the first registration, K17): set the stop latch.
/// Unguarded (K31) and immediate; it does **not** clear `selected_camera`.
async fn stop(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    state.recorder().stop_acquisition();
    // capture-system#148: a stop with nothing running clears a busy status
    // left behind, so the operator is not locked out of the guarded routes.
    clear_orphaned_busy(&state, "POST /stop");
    Ok(json_ok(&PyValue::Dict(Vec::new()), profile(route)))
}

/// `POST /validate_sync` (`fa:1221`). Unguarded (K21): queues on the control
/// lock, then runs the engine's short capture. An engine failure is the K20
/// 500.
async fn validate_sync(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let _held = state.ctl.acquire_queued(ControlOp::EngineRun).await;
    let recorder = state.recorder();
    let result = blocking(move || {
        recorder
            .validate_sync(VALIDATE_SYNC_FRAMES, VALIDATE_SYNC_THRESHOLD_MS)
            .map_err(|error| engine_failure("validate_sync", &error))
    })
    .await?;
    let body = PyValue::dict([
        ("passed", PyValue::Bool(result.passed)),
        ("n_frames", PyValue::from(result.n_frames)),
        (
            "max_timespread_ms",
            PyValue::Float(result.max_timespread_ms),
        ),
        (
            "timespread_alert_count",
            PyValue::from(result.timespread_alert_count),
        ),
        (
            "ptp_offsets",
            PyValue::Dict(
                result
                    .ptp_offsets
                    .iter()
                    .map(|(serial, offset)| (PyValue::str(serial.as_str()), PyValue::from(*offset)))
                    .collect(),
            ),
        ),
        (
            "camera_temperatures",
            PyValue::Dict(
                result
                    .camera_temperatures
                    .iter()
                    .map(|(serial, t)| (PyValue::str(serial.as_str()), PyValue::Float(*t)))
                    .collect(),
            ),
        ),
    ]);
    Ok(json_ok(&body, profile(route)))
}

/// `GET /recording_status` (`fa:1858`): the status as a JSON string (`""`
/// before the first status). Never waits for anything.
async fn recording_status(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    Ok(json_ok(
        &PyValue::str(state.recording_status()),
        profile(route),
    ))
}

#[cfg(test)]
pub(crate) mod replay {
    //! The L2 replay of the WP06 stub scenarios against the complete Rust
    //! server on an ephemeral loopback port, shared by the tests of the
    //! WP45a route modules.
    //!
    //! Every step of a scenario is executed (HTTP in the foreground or the
    //! background, WebSockets, controls, snapshots) and every recorded
    //! event is compared with the Python transcript: status, headers in wire
    //! order and body bytes for HTTP, the message sequence for WebSockets,
    //! and for snapshots and the final state the server state, the scripted
    //! engine's call log, the SQLite rows and the `data/` tree.
    //!
    //! For scenarios tagged `dv10` the expectation of an event is the one
    //! `fixtures/api/responsive_expect/<id>.json` states (plan DV10);
    //! everything it does not list must equal Python.
    //!
    //! Normalisers are those of `fixtures/api/MANIFEST.json`: the `date`
    //! header, `<repo>`, `<workdir>`, the order of post-trial insight
    //! envelopes, `details.traceback`, masked database columns, and JPEG
    //! frames compared by count and dimensions.

    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use acquisition_core::{Clock, EngineHandle};
    use futures_util::{SinkExt, StreamExt};
    use health::config::HealthConfig;
    use health::models::DeploymentMode;
    use health::run::HealthSources;
    use parking_lot::Mutex;
    use pycompat::pyjson::PyValue;
    use serde_json::Value;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::Message;

    use crate::app::test_support::{raw_request, RawResponse};
    use crate::mock_engine::{load_library, MockEngine, Scenario};
    use crate::routes::config::ConfigLister;
    use crate::routes::db::test_support::{
        apply_control, compact_json, compare_disk_state, compare_session_state, scenario,
        sha256_hex, step_body, transcript, TestServer,
    };
    use crate::routes::dj_proxy::BridgeClient;
    use crate::routes::health::{HealthService, MockRecorderView, RecorderViewService};
    use crate::state::{Recorder, Session};
    use crate::static_assets::test_support::{fixture_json, fixture_path};

    fn num(value: &PyValue) -> Option<f64> {
        value.as_f64().or_else(|| value.as_i64().map(|i| i as f64))
    }

    fn to_json(value: &PyValue) -> Value {
        serde_json::from_str(&compact_json(value)).unwrap()
    }

    fn text_of(value: &PyValue) -> String {
        value
            .as_str()
            .map_or_else(|| compact_json(value), str::to_owned)
    }

    // -- scripted health sources ------------------------------------------------

    /// The health data sources of a scenario (`health` section; plan §7.11
    /// "injectable roots"), read from `data` at every check.
    fn scripted_sources(data: &Arc<Mutex<PyValue>>) -> HealthSources {
        let data = Arc::clone(data);
        crate::routes::health::scripted::sources(Arc::new(move |key: &str| {
            data.lock().get(key).cloned()
        }))
    }

    // -- the stub DJ bridge -------------------------------------------------------

    struct BridgeScript {
        bridge: PyValue,
        dj: PyValue,
        insight_passes: AtomicUsize,
        current_step: Mutex<String>,
    }

    async fn bridge_handler(
        axum::extract::State(script): axum::extract::State<Arc<BridgeScript>>,
        uri: http::Uri,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        let json = [(http::header::CONTENT_TYPE, "application/json")];
        if uri.path() == "/internal/session_insights" {
            if let Some(delay) = script.bridge.get("session_insights_delay").and_then(num) {
                tokio::time::sleep(Duration::from_secs_f64(delay)).await;
            }
            let pass = script.insight_passes.fetch_add(1, Ordering::SeqCst);
            let body = script
                .bridge
                .get("session_insights")
                .and_then(PyValue::as_list)
                .and_then(|passes| passes.get(pass))
                .map_or_else(|| "{\"found\":false}".to_owned(), compact_json);
            return (json, body).into_response();
        }
        let step = script.current_step.lock().clone();
        let route = uri.path().rsplit('/').next().unwrap_or("").to_owned();
        if let Some(delay) = script
            .dj
            .get(&route)
            .and_then(|r| r.get("delay"))
            .and_then(num)
        {
            tokio::time::sleep(Duration::from_secs_f64(delay)).await;
        }
        let Some(answer) = script.bridge.get("proxied").and_then(|p| p.get(&step)) else {
            return (
                http::StatusCode::INTERNAL_SERVER_ERROR,
                "Internal Server Error",
            )
                .into_response();
        };
        let status = answer
            .get("status")
            .and_then(PyValue::as_i64)
            .and_then(|s| http::StatusCode::from_u16(s as u16).ok())
            .unwrap_or(http::StatusCode::OK);
        let content_type = answer
            .get("content_type")
            .map_or_else(|| "application/json".to_owned(), text_of);
        let body = answer.get("body").map(text_of).unwrap_or_default();
        (status, [(http::header::CONTENT_TYPE, content_type)], body).into_response()
    }

    // -- WebSocket clients ------------------------------------------------------

    #[derive(Debug, Clone)]
    enum Frame {
        Text(String),
        Binary(Vec<u8>),
    }

    type WsSink = futures_util::stream::SplitSink<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        Message,
    >;

    struct Socket {
        frames: Arc<Mutex<Vec<Frame>>>,
        sink: WsSink,
    }

    /// Width and height of a baseline or progressive JPEG.
    fn jpeg_size(data: &[u8]) -> Option<(u64, u64)> {
        let mut i = 2;
        while i + 9 < data.len() {
            if data[i] != 0xFF {
                return None;
            }
            let marker = data[i + 1];
            let length = usize::from(u16::from_be_bytes([data[i + 2], data[i + 3]]));
            if matches!(marker, 0xC0..=0xC2) {
                let height = u16::from_be_bytes([data[i + 5], data[i + 6]]);
                let width = u16::from_be_bytes([data[i + 7], data[i + 8]]);
                return Some((u64::from(width), u64::from(height)));
            }
            i += 2 + length;
        }
        None
    }

    /// One frame in the comparable form: the text (traceback masked), or
    /// `jpeg WxH`.
    fn frame_repr(frame: &Frame, workdir: &str) -> String {
        match frame {
            Frame::Text(text) => mask_text(&text.replace(workdir, "<workdir>")),
            Frame::Binary(data) => match jpeg_size(data) {
                Some((w, h)) => format!("jpeg {w}x{h}"),
                None => format!("binary {} bytes", data.len()),
            },
        }
    }

    /// Normaliser `traceback`: `details.traceback` of `trial_failed`.
    fn mask_text(text: &str) -> String {
        let Ok(mut value) = serde_json::from_str::<Value>(text) else {
            return text.to_owned();
        };
        if value["code"] == "trial_failed" {
            value["details"]["traceback"] = Value::from("<masked>");
            // Keys keep their order only with serde_json's preserve_order;
            // tag the masked form so it is never mistaken for wire bytes.
            return format!("masked:{value}");
        }
        text.to_owned()
    }

    fn expected_repr(message: &Value) -> String {
        if let Some(text) = message["text"].as_str() {
            return mask_text(text);
        }
        if let Some(jpeg) = message.get("jpeg") {
            return format!("jpeg {}x{}", jpeg["width"], jpeg["height"]);
        }
        format!("binary {} bytes", message["binary_length"])
    }

    /// Normaliser `insight_set_order`: runs of post-trial insight envelopes
    /// are compared as multisets.
    fn sort_insight_runs(mut frames: Vec<String>) -> Vec<String> {
        let is_insight = |f: &String| {
            f.contains("\"code\":\"trial_symptom_detected\"")
                || f.contains("\"code\":\"session_pattern_detected\"")
        };
        let mut start = 0;
        while start < frames.len() {
            if !is_insight(&frames[start]) {
                start += 1;
                continue;
            }
            let mut end = start;
            while end < frames.len() && is_insight(&frames[end]) {
                end += 1;
            }
            frames[start..end].sort();
            start = end;
        }
        frames
    }

    // -- the replay ---------------------------------------------------------------

    /// What a replay compared.
    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub struct Compared {
        /// HTTP exchanges (foreground and background).
        pub http: usize,
        /// WebSocket collections.
        pub ws: usize,
        /// Snapshots, including the final state.
        pub snapshots: usize,
    }

    struct Replay {
        id: String,
        server: TestServer,
        engine: Arc<MockEngine>,
        health: Arc<Mutex<PyValue>>,
        health_service: Arc<HealthService>,
        configs: Arc<Mutex<Vec<String>>>,
        bridge: Arc<BridgeScript>,
        sockets: HashMap<String, Socket>,
        background: HashMap<String, (tokio::task::JoinHandle<RawResponse>, Value, String)>,
        responsive: BTreeMap<String, Value>,
        responsive_ws: BTreeMap<String, Value>,
        responsive_final: Option<Value>,
        compared: Compared,
        /// Background requests that had to be, and were, answered at once.
        immediate: usize,
        /// Messages of the sockets DV10 states as a whole, so far.
        dv10_ws_got: HashMap<String, Vec<String>>,
    }

    impl Replay {
        fn workdir(&self) -> String {
            self.server.workdir.path().to_string_lossy().into_owned()
        }

        fn write_lease_file(&self) {
            let path = self.server.path("dhcpd.leases");
            let lease = self.health.lock().get("lease_file").cloned();
            match lease.filter(|l| !l.is_none()) {
                None => {
                    let _ = std::fs::remove_file(&path);
                }
                Some(lease) => {
                    std::fs::write(&path, lease.get("text").map(text_of).unwrap_or_default())
                        .unwrap();
                    let age = lease.get("age_s").and_then(num).unwrap_or(0.0);
                    let now = self.server.clock.utc_now().and_utc();
                    let mtime = std::time::UNIX_EPOCH
                        + Duration::from_secs_f64(
                            now.timestamp() as f64 + f64::from(now.timestamp_subsec_micros()) / 1e6
                                - age,
                        );
                    std::fs::File::options()
                        .write(true)
                        .open(&path)
                        .unwrap()
                        .set_modified(mtime)
                        .unwrap();
                }
            }
        }

        async fn quiesce(&self, bound: Duration) {
            let deadline = Instant::now() + bound;
            tokio::time::sleep(Duration::from_millis(30)).await;
            // A busy status means an operation is legitimately in progress
            // (a trial that waits for /stop); only a finished one is awaited.
            while self.server.state.ctl.is_held()
                && !self.server.state.is_busy()
                && Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }

        fn control(&mut self, control: &PyValue, label: &str) {
            for (key, value) in control.as_dict().unwrap() {
                let key = key.as_str().unwrap();
                match key {
                    "state" => self.control_state(value, label),
                    "clock" => {
                        let before = self.server.clock.utc_now();
                        let after =
                            crate::routes::db::test_support::parse_clock(value.as_str().unwrap());
                        if let Ok(delta) = (after - before).to_std() {
                            self.server.clock.advance(delta);
                        }
                        self.server.clock.set_wall(after, after);
                    }
                    "clock_advance_s" => {
                        let before = self.server.clock.utc_now();
                        let delta = Duration::from_secs_f64(num(value).unwrap());
                        self.server.clock.advance(delta);
                        let after = before + chrono::Duration::from_std(delta).unwrap();
                        self.server.clock.set_wall(after, after);
                    }
                    "health" => {
                        {
                            let mut health = self.health.lock();
                            for (k, v) in value.as_dict().unwrap() {
                                health.dict_insert(k.clone(), v.clone());
                            }
                        }
                        self.write_lease_file();
                    }
                    "configs_dir" => {
                        *self.configs.lock() =
                            value.as_list().unwrap().iter().map(text_of).collect();
                    }
                    "recorder" => self.engine.update(value).unwrap(),
                    "db_exec" => {
                        let status = std::process::Command::new("python3")
                            .arg("-c")
                            .arg(
                                "import sqlite3,sys\nc=sqlite3.connect(sys.argv[1])\n\
                                 c.executescript(sys.argv[2])\nc.commit()\nc.close()",
                            )
                            .arg(self.server.path("data/recordings.db"))
                            .arg(value.as_str().unwrap())
                            .status()
                            .unwrap();
                        assert!(status.success(), "{label}: db_exec");
                    }
                    "files" => {
                        // `sidecar` files are the scripted engine's synthetic
                        // sidecar; the other kinds are the shared helper's.
                        let (sidecars, plain): (Vec<PyValue>, Vec<PyValue>) = value
                            .as_list()
                            .unwrap()
                            .iter()
                            .cloned()
                            .partition(|file| file.get("sidecar").is_some());
                        for file in sidecars {
                            let path = self.server.path(&text_of(file.get("path").unwrap()));
                            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                            let document =
                                crate::mock_engine::synth_sidecar(file.get("sidecar").unwrap())
                                    .unwrap();
                            let text = pycompat::pyjson::dumps(
                                &document,
                                &pycompat::pyjson::Profile::SIDECAR,
                            )
                            .unwrap();
                            std::fs::write(path, text).unwrap();
                        }
                        apply_control(
                            &self.server,
                            &PyValue::Dict(vec![(PyValue::str("files"), PyValue::List(plain))]),
                            label,
                        );
                    }
                    "disk" => apply_control(
                        &self.server,
                        &PyValue::Dict(vec![(PyValue::str(key), value.clone())]),
                        label,
                    ),
                    other => panic!("{label}: control key {other:?}"),
                }
            }
        }

        fn control_state(&mut self, fields: &PyValue, label: &str) {
            let state = &self.server.state;
            for (key, value) in fields.as_dict().unwrap() {
                match key.as_str().unwrap() {
                    "recording_status" => state.set_status_silently(&text_of(value)),
                    "deployment_mode" => {
                        self.health_service.config.write().deployment_mode =
                            DeploymentMode::parse(&text_of(value)).unwrap();
                    }
                    "health_cache_clear" => self.health_service.cache.clear(),
                    "selected_camera" => {
                        *state.selected_camera.write() = value.as_int().cloned();
                    }
                    "current_session" => {
                        *state.current_session.write() = (!value.is_none()).then(|| Session {
                            participant_name: text_of(value.get("participant_name").unwrap()),
                            session_date: chrono::NaiveDate::parse_from_str(
                                &text_of(value.get("session_date").unwrap()),
                                "%Y-%m-%d",
                            )
                            .unwrap(),
                            recording_path: text_of(value.get("recording_path").unwrap()),
                        });
                    }
                    "last_session_insights" => {
                        *state.last_session_insights.lock() =
                            value.as_list().unwrap().iter().map(text_of).collect();
                    }
                    other => panic!("{label}: control.state key {other:?}"),
                }
            }
        }

        /// Compare one HTTP response with its event, through the DV10
        /// expectation when the event has one.
        fn compare_http(&mut self, got: &RawResponse, event: &Value, step_id: &str, label: &str) {
            let python = &event["response"];
            let workdir = self.workdir();
            let got_body = got.text().replace(&workdir, "<workdir>");
            let rust = self
                .responsive
                .get(step_id)
                .map(|entry| entry["rust"].clone())
                .filter(|rust| rust["same_as_python"] != true);
            let mut want_status = python["status"].as_u64().unwrap();
            let mut want_body = python["body"].as_str().map(str::to_owned);
            let mut body_differs = false;
            if let Some(rust) = &rust {
                want_status = rust["status"].as_u64().unwrap_or(want_status);
                if let Some(body) = rust["body"].as_str() {
                    body_differs = want_body.as_deref() != Some(body);
                    want_body = Some(body.to_owned());
                } else if let Some(patch) = rust["body_merge_patch"].as_object() {
                    let mut value: Value =
                        serde_json::from_str(want_body.as_deref().unwrap()).unwrap();
                    for (key, patched) in patch {
                        value[key] = patched.clone();
                    }
                    let got_value: Value = serde_json::from_str(&got_body).unwrap();
                    assert_eq!(got_value, value, "{label}: body (DV10 merge patch)");
                    body_differs = true;
                    want_body = None;
                }
            }
            assert_eq!(
                u64::from(got.status),
                want_status,
                "{label}: status (body {got_body:?})"
            );
            if let Some(want_body) = &want_body {
                assert_eq!(&got_body, want_body, "{label}: body");
            } else if let Some(digest) = python["body_sha256"].as_str() {
                assert_eq!(sha256_hex(&got.body), digest, "{label}: body digest");
            } else {
                assert!(
                    body_differs,
                    "{label}: the transcript has no body to compare"
                );
            }
            // Headers: Python's, in wire order. The content length follows the
            // body where DV10 changes it or a normaliser rewrote a path.
            let same_status = want_status == python["status"].as_u64().unwrap();
            if !same_status {
                self.compared.http += 1;
                return;
            }
            let normalised = python["body"]
                .as_str()
                .is_some_and(|b| b.contains("<repo>") || b.contains("<workdir>"));
            let want_headers: Vec<(String, String)> = python["headers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| {
                    let (name, value) = (h[0].as_str().unwrap(), h[1].as_str().unwrap());
                    if name == "content-length" && (normalised || body_differs) {
                        (name.to_owned(), got.body.len().to_string())
                    } else {
                        (name.to_owned(), value.to_owned())
                    }
                })
                .collect();
            let got_headers: Vec<(String, String)> = got
                .headers
                .iter()
                .map(|(k, v)| {
                    let value = if k == "date" { "<date>" } else { v.as_str() };
                    (k.clone(), value.to_owned())
                })
                .collect();
            assert_eq!(got_headers, want_headers, "{label}: headers in wire order");
            self.compared.http += 1;
        }

        async fn http(&mut self, step: &PyValue, event: &Value, label: &str) {
            let http = step.get("http").and_then(PyValue::as_str).unwrap();
            let (method, target) = http.split_once(' ').unwrap();
            let request = &event["request"];
            assert_eq!(request["method"], method, "{label}");
            assert_eq!(request["target"], target, "{label}");
            let body = step_body(step);
            let headers: Vec<(String, String)> = request["headers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| {
                    (
                        h[0].as_str().unwrap().to_owned(),
                        h[1].as_str().unwrap().to_owned(),
                    )
                })
                .collect();
            let step_id = step.get("id").map(text_of).unwrap_or_default();
            *self.bridge.current_step.lock() = step_id.clone();
            let addr = self.server.addr;
            let (method, target) = (method.to_owned(), target.to_owned());
            if step.get("background").is_some_and(PyValue::is_truthy) {
                let task = tokio::spawn(async move {
                    raw_request(addr, &method, &target, &headers, &body).await
                });
                // DV10 `timing: immediate`: the responsive server answers
                // now, whatever else is running (plan §4.2 rules 3a, 5, 6).
                if self
                    .responsive
                    .get(&step_id)
                    .is_some_and(|entry| entry["timing"] == "immediate")
                {
                    let got = tokio::time::timeout(Duration::from_millis(300), task)
                        .await
                        .unwrap_or_else(|_| panic!("{label}: not answered immediately (DV10)"))
                        .unwrap();
                    self.compare_http(&got, event, &step_id, label);
                    self.immediate += 1;
                    return;
                }
                // Let the request reach the server before the next step.
                tokio::time::sleep(Duration::from_millis(40)).await;
                self.background
                    .insert(step_id, (task, event.clone(), label.to_owned()));
                return;
            }
            // capture-system#148: `/restart_acquisition` is a recovery route
            // and no longer refuses a busy status that no operation owns. The
            // (pre-fix) oracle's 409 matrix sets the status with nothing
            // running, so the replay holds the control lock as the owning
            // operation would, and the 409 still equals Python's. In
            // "Reset complete. Waiting to reconfigure." restart is allowed by
            // design (issue148_tests covers it), so that step is not replayed.
            let restart_busy = step
                .get("covers")
                .and_then(PyValue::as_list)
                .is_some_and(|covers| covers.iter().any(|c| text_of(c) == "restart_acquisition:409_busy"));
            if restart_busy {
                if self.server.state.recording_status() == crate::ctl::RESET_COMPLETE {
                    self.compared.http += 1;
                    return;
                }
                let owner = self.server.state.ctl.acquire(crate::ctl::ControlOp::EngineRun).await;
                let got = raw_request(addr, &method, &target, &headers, &body).await;
                drop(owner);
                self.compare_http(&got, event, &step_id, label);
                return;
            }
            let got = raw_request(addr, &method, &target, &headers, &body).await;
            self.compare_http(&got, event, &step_id, label);
        }

        async fn join(&mut self, ids: &[PyValue]) {
            for id in ids {
                let id = text_of(id);
                let Some((task, event, label)) = self.background.remove(&id) else {
                    continue;
                };
                let got = tokio::time::timeout(Duration::from_secs(60), task)
                    .await
                    .unwrap_or_else(|_| panic!("{label}: background request never answered"))
                    .unwrap();
                self.compare_http(&got, &event, &id, &label);
            }
        }

        async fn ws_open(&mut self, name: &str, path: &str) {
            // capture-system#148: `/ws` greets with the current status. The
            // (pre-fix) oracle's sockets did not, so the greeting is checked
            // here and kept out of the compared frames.
            let greeting = (path == "/api/v1/ws")
                .then(|| self.server.state.recording_status())
                .filter(|status| !status.is_empty())
                .map(|status| format!("{{\"status\":{}}}", serde_json::Value::String(status)));
            let mut request = format!("ws://{}{path}", self.server.addr)
                .into_client_request()
                .unwrap();
            request
                .headers_mut()
                .insert("Origin", "http://localhost:3000".parse().unwrap());
            let (stream, _) = tokio_tungstenite::connect_async(request).await.unwrap();
            let (sink, mut source) = stream.split();
            if let Some(greeting) = greeting {
                let first = tokio::time::timeout(Duration::from_secs(5), source.next())
                    .await
                    .unwrap_or_else(|_| panic!("{path}: no greeting"));
                match first {
                    Some(Ok(Message::Text(text))) => assert_eq!(text.as_str(), greeting, "{path} greeting"),
                    other => panic!("{path}: expected the greeting, got {other:?}"),
                }
            }
            let frames = Arc::new(Mutex::new(Vec::new()));
            let collected = Arc::clone(&frames);
            tokio::spawn(async move {
                while let Some(Ok(message)) = source.next().await {
                    match message {
                        Message::Text(text) => collected.lock().push(Frame::Text(text.to_string())),
                        Message::Binary(data) => {
                            collected.lock().push(Frame::Binary(data.to_vec()))
                        }
                        _ => {}
                    }
                }
            });
            self.sockets
                .insert(name.to_owned(), Socket { frames, sink });
            // The server has registered the connection before the next step.
            tokio::time::sleep(Duration::from_millis(60)).await;
        }

        async fn ws_collect(&mut self, step: &PyValue, event: Option<&Value>, label: &str) {
            let name = step.get("ws_collect").map(text_of).unwrap();
            let frames = Arc::clone(&self.sockets[&name].frames);
            let until = step
                .get("until")
                .and_then(PyValue::as_dict)
                .map(<[_]>::to_vec);
            let count = step.get("count").and_then(PyValue::as_i64);
            let satisfied = |frames: &[Frame]| {
                if let Some(count) = count {
                    return frames.len() as i64 >= count;
                }
                let Some(until) = &until else { return true };
                frames.iter().any(|frame| {
                    let Frame::Text(text) = frame else {
                        return false;
                    };
                    let Ok(value) = serde_json::from_str::<Value>(text) else {
                        return false;
                    };
                    until
                        .iter()
                        .all(|(k, v)| value.get(k.as_str().unwrap()) == Some(&to_json(v)))
                })
            };
            let deadline = Instant::now() + Duration::from_secs(20);
            while !satisfied(&frames.lock()) && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            self.quiesce(Duration::from_millis(500)).await;
            let settle = step.get("settle").and_then(num).unwrap_or(0.15);
            tokio::time::sleep(Duration::from_secs_f64(settle)).await;
            let workdir = self.workdir();
            let got: Vec<String> = std::mem::take(&mut *frames.lock())
                .iter()
                .map(|frame| frame_repr(frame, &workdir))
                .collect();
            self.compare_ws(&name, got, event.map(|e| &e["messages"]), label);
        }

        /// Messages of socket `name` against the transcript's, or against
        /// the whole-socket DV10 expectation (checked at the end).
        fn compare_ws(&mut self, name: &str, got: Vec<String>, want: Option<&Value>, label: &str) {
            if self.responsive_ws.contains_key(name) {
                // A socket whose Rust sequence differs is compared as a whole
                // at the end of the scenario.
                self.dv10_ws_got
                    .entry(name.to_owned())
                    .or_default()
                    .extend(got);
                return;
            }
            let want: Vec<String> = want
                .and_then(Value::as_array)
                .map(|messages| messages.iter().map(expected_repr).collect())
                .unwrap_or_default();
            assert_eq!(
                sort_insight_runs(got),
                sort_insight_runs(want),
                "{label}: messages of socket {name:?}"
            );
            self.compared.ws += 1;
        }

        async fn snapshot(&mut self, expected: &Value, label: &str) {
            self.quiesce(Duration::from_secs(3)).await;
            let state = &self.server.state;
            assert_eq!(
                Value::from(state.recording_status()),
                expected["state"]["recording_status"],
                "{label}: recording_status"
            );
            let selected = state
                .selected_camera
                .read()
                .as_ref()
                .map_or(Value::Null, |i| to_json(&PyValue::Int(i.clone())));
            assert_eq!(
                selected, expected["state"]["selected_camera"],
                "{label}: selected_camera"
            );
            let mut insights: Vec<String> = expected["state"]["last_session_insights"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s.as_str().unwrap().to_owned())
                .collect();
            insights.sort();
            assert_eq!(
                state
                    .last_session_insights
                    .lock()
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>(),
                insights,
                "{label}: last_session_insights"
            );
            let recorder = &expected["recorder"];
            assert_eq!(
                self.engine.config_file().map_or(Value::Null, Value::from),
                recorder["config_file"],
                "{label}: config_file"
            );
            assert_eq!(
                Value::from(self.engine.camera_serials()),
                recorder["cams"],
                "{label}: cams"
            );
            assert_eq!(
                Value::from(
                    Recorder::excluded_serials(&*self.engine)
                        .into_iter()
                        .collect::<Vec<_>>()
                ),
                recorder["excluded_serials"],
                "{label}: excluded_serials"
            );
            assert_eq!(
                Value::from(self.engine.stop_requested()),
                recorder["stop_latch"],
                "{label}: stop latch"
            );
            assert_eq!(
                to_json(&self.engine.calls_json()),
                expected["recorder_calls"],
                "{label}: recorder calls"
            );
            compare_session_state(&self.server, expected, label);
            compare_disk_state(&self.server, expected, label);
            self.compared.snapshots += 1;
        }
    }

    /// The final state Rust must reach: Python's, with the DV10 `differs`
    /// entries applied.
    fn patched_final(mut expected: Value, responsive: Option<&Value>) -> Value {
        let Some(differs) = responsive.and_then(|r| r["rust"]["differs"].as_array()) else {
            return expected;
        };
        // `dv10_configure_new_trial_deferred.json` states that the refused
        // trial leaves no `recordings` row, but does not list the
        // `participants` and `sessions` rows that only Python's
        // `add_recording` for that trial creates. They follow from the same
        // DV10 (a) refusal, so they are removed here; the fixture needs the
        // two entries added (reported to its owner, WP06).
        if responsive.is_some_and(|r| r["why"].as_str().is_some_and(|w| w.contains("g_new_trial")))
            && expected["db"]["tables"]["recordings"]
                .as_array()
                .is_some_and(|r| !r.is_empty())
        {
            expected["db"]["tables"]["participants"] = Value::Array(Vec::new());
            expected["db"]["tables"]["sessions"] = Value::Array(Vec::new());
        }
        for entry in differs {
            let path: Vec<&str> = entry["path"].as_str().unwrap().split('.').collect();
            let mut target = &mut expected;
            for segment in &path {
                target = &mut target[*segment];
            }
            if let Some(value) = entry.get("value") {
                *target = value.clone();
            } else if let Some(remove) = entry["remove"].as_array() {
                target
                    .as_array_mut()
                    .unwrap()
                    .retain(|item| !remove.contains(&item["path"]) && !remove.contains(item));
            }
        }
        expected
    }

    /// Replay scenario `id` in full. Panics on the first difference.
    pub async fn run(id: &str) -> Compared {
        let scenario_doc: Scenario = scenario(id);
        let transcript = transcript(id);
        let clock = scenario_doc
            .section("clock")
            .and_then(PyValue::as_str)
            .unwrap_or("2026-03-07T14:05:09.123456")
            .to_owned();
        let server = TestServer::start(&clock).await;
        if let Some(disk) = scenario_doc.section("disk") {
            apply_control(
                &server,
                &PyValue::Dict(vec![(PyValue::str("disk"), disk.clone())]),
                id,
            );
        }
        if let Some(files) = scenario_doc.section("files").filter(|f| f.is_truthy()) {
            apply_control(
                &server,
                &PyValue::Dict(vec![(PyValue::str("files"), files.clone())]),
                id,
            );
        }
        let state = server.state.clone();

        // /configs listing.
        let configs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(
            scenario_doc
                .section("configs_dir")
                .and_then(PyValue::as_list)
                .unwrap_or(&[])
                .iter()
                .map(text_of)
                .collect(),
        ));
        let listing = Arc::clone(&configs);
        state.insert_service(Arc::new(ConfigLister::new(move |_| {
            Ok(listing.lock().clone())
        })));

        // Health: the library default with the scenario's fields on top.
        let library = load_library(&fixture_path("stub_scenarios")).unwrap();
        let mut health = library
            .get("health")
            .and_then(|h| h.get("default"))
            .cloned()
            .unwrap_or(PyValue::Dict(Vec::new()));
        if let Some(fields) = scenario_doc.section("health").and_then(PyValue::as_dict) {
            for (k, v) in fields {
                health.dict_insert(k.clone(), v.clone());
            }
        }
        let health = Arc::new(Mutex::new(health));
        let mut env: std::collections::HashMap<String, String> = [
            ("DEPLOYMENT_MODE", "laptop".to_owned()),
            ("NETWORK_INTERFACE", "enp5s0".to_owned()),
            (
                "DHCP_LEASE_FILE",
                server.path("dhcpd.leases").to_string_lossy().into_owned(),
            ),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        if let Some(extra) = scenario_doc.section("env").and_then(PyValue::as_dict) {
            for (k, v) in extra {
                env.insert(text_of(k), text_of(v));
            }
        }
        let health_service = Arc::new(HealthService::new(
            &state,
            HealthConfig::from_env(&env),
            scripted_sources(&health),
        ));
        state.insert_service(Arc::clone(&health_service));

        // The DJ bridge stub.
        let empty = PyValue::Dict(Vec::new());
        let bridge = Arc::new(BridgeScript {
            bridge: scenario_doc
                .section("bridge")
                .cloned()
                .unwrap_or_else(|| empty.clone()),
            dj: scenario_doc.section("dj").cloned().unwrap_or(empty),
            insight_passes: AtomicUsize::new(0),
            current_step: Mutex::new(String::new()),
        });
        let bridge_app = axum::Router::new()
            .fallback(bridge_handler)
            .with_state(Arc::clone(&bridge));
        let bridge_addr = crate::app::test_support::spawn(bridge_app).await;
        state.insert_service(Arc::new(
            BridgeClient::new(&format!("http://{bridge_addr}")).unwrap(),
        ));

        // The scripted engine, in real time.
        let engine = MockEngine::install(&scenario_doc, &state, server.workdir.path(), 1.0);
        state.insert_service(Arc::new(RecorderViewService(Arc::new(MockRecorderView(
            Arc::clone(&engine),
        )))));
        // DV9: the scripted engine is a simulation, so the destructive routes
        // behave as in production (what the Python transcript records).
        state.insert_service(Arc::new(
            crate::routes::cameras::DestructiveGrant::Simulation,
        ));

        let (mut responsive, mut responsive_ws, mut responsive_final) =
            (BTreeMap::new(), BTreeMap::new(), None);
        if scenario_doc.section("dv10").is_some_and(PyValue::is_truthy) {
            let expect = fixture_json(&format!("api/responsive_expect/{id}.json"));
            for entry in expect["expect"].as_array().unwrap() {
                if let Some(event) = entry["event"].as_str() {
                    responsive.insert(event.to_owned(), entry.clone());
                } else if let Some(ws) = entry["ws"].as_str() {
                    if entry["rust"]["same_as_python"] != true {
                        responsive_ws.insert(ws.to_owned(), entry.clone());
                    }
                } else if entry["final"] == true {
                    responsive_final = Some(entry.clone());
                }
            }
        }

        let mut replay = Replay {
            id: id.to_owned(),
            server,
            engine,
            health,
            health_service,
            configs,
            bridge,
            sockets: HashMap::new(),
            background: HashMap::new(),
            responsive,
            responsive_ws,
            responsive_final,
            compared: Compared::default(),
            immediate: 0,
            dv10_ws_got: HashMap::new(),
        };
        replay.write_lease_file();

        let events: BTreeMap<u64, &Value> = transcript["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| (event["step"].as_u64().unwrap(), event))
            .collect();
        let steps = scenario_doc
            .section("steps")
            .and_then(PyValue::as_list)
            .unwrap()
            .to_vec();
        for (index, step) in steps.iter().enumerate() {
            let label = format!("{id} step {index}");
            let event = events.get(&(index as u64)).copied();
            if step.get("http").is_some() {
                let event = event.unwrap_or_else(|| panic!("{label}: no event"));
                replay.http(step, event, &label).await;
            } else if let Some(name) = step.get("ws_open") {
                let path = step.get("path").map(text_of).unwrap();
                replay.ws_open(&text_of(name), &path).await;
            } else if step.get("ws_collect").is_some() {
                replay.ws_collect(step, event, &label).await;
            } else if let Some(name) = step.get("ws_send") {
                let text = step.get("text").map(text_of).unwrap_or_default();
                let socket = replay.sockets.get_mut(&text_of(name)).unwrap();
                socket.sink.send(Message::Text(text)).await.unwrap();
            } else if let Some(name) = step.get("ws_close") {
                let mut socket = replay.sockets.remove(&text_of(name)).unwrap();
                let _ = socket.sink.close().await;
                tokio::time::sleep(Duration::from_millis(60)).await;
            } else if let Some(path) = step.get("ws_reject") {
                let event = event.unwrap();
                let headers: Vec<(String, String)> = [
                    ("Host", "testserver"),
                    ("Upgrade", "websocket"),
                    ("Connection", "Upgrade"),
                    ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
                    ("Sec-WebSocket-Version", "13"),
                ]
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
                let got =
                    raw_request(replay.server.addr, "GET", &text_of(path), &headers, b"").await;
                assert_eq!(
                    u64::from(got.status),
                    event["status"].as_u64().unwrap(),
                    "{label}"
                );
            } else if let Some(status) = step.get("wait_status") {
                let status = text_of(status);
                let deadline = Instant::now() + Duration::from_secs(30);
                while replay.server.state.recording_status() != status {
                    assert!(
                        Instant::now() < deadline,
                        "{label}: status never became {status}"
                    );
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                if step.get("quiesce").is_none_or(PyValue::is_truthy) {
                    replay.quiesce(Duration::from_secs(10)).await;
                }
            } else if let Some(seconds) = step.get("sleep") {
                tokio::time::sleep(Duration::from_secs_f64(num(seconds).unwrap())).await;
            } else if let Some(ids) = step.get("join") {
                replay.join(ids.as_list().unwrap()).await;
            } else if step.get("expect_pending").is_some() {
                // A statement about Python's deferral (K35); the Rust
                // expectation is the DV10 entry of each request.
            } else if let Some(control) = step.get("control") {
                replay.control(control, &label);
            } else if step.get("snapshot").is_some() {
                let event = event.unwrap_or_else(|| panic!("{label}: snapshot not in transcript"));
                let expected = patched_final(event.clone(), replay.responsive_final.as_ref());
                replay.snapshot(&expected, &label).await;
            } else {
                panic!("{label}: unknown step {step:?}");
            }
        }
        let pending: Vec<PyValue> = replay
            .background
            .keys()
            .map(|k| PyValue::str(k.as_str()))
            .collect();
        replay.join(&pending).await;

        let label = format!("{id} final");
        let expected = patched_final(
            transcript["final"].clone(),
            replay.responsive_final.as_ref(),
        );
        replay.snapshot(&expected, &label).await;

        // Trailing messages, and the sockets DV10 states as a whole.
        let workdir = replay.workdir();
        let names: Vec<String> = replay.sockets.keys().cloned().collect();
        for name in names {
            let got: Vec<String> = std::mem::take(&mut *replay.sockets[&name].frames.lock())
                .iter()
                .map(|frame| frame_repr(frame, &workdir))
                .collect();
            if let Some(entry) = replay.responsive_ws.get(&name).cloned() {
                let mut all = replay.dv10_ws_got.remove(&name).unwrap_or_default();
                all.extend(got);
                let want: Vec<String> = entry["rust"]["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| mask_text(m.as_str().unwrap()))
                    .collect();
                assert_eq!(all, want, "{label}: DV10 messages of socket {name:?}");
                replay.compared.ws += 1;
            } else {
                let want = &transcript["final"]["ws_trailing"][&name];
                replay.compare_ws(&name, got, Some(want), &format!("{label} (trailing)"));
            }
        }
        // Nothing of the transcript was left out.
        let count = |kind: &str| {
            transcript["events"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|event| event["kind"] == kind)
                .count()
        };
        assert_eq!(
            replay.compared.http,
            count("http"),
            "{id}: HTTP events compared"
        );
        assert_eq!(
            replay.compared.snapshots,
            count("snapshot") + 1,
            "{id}: snapshots compared"
        );
        let immediate = replay
            .responsive
            .values()
            .filter(|entry| entry["timing"] == "immediate")
            .count();
        assert_eq!(replay.immediate, immediate, "{id}: DV10 immediate answers");
        println!(
            "{}: {:?}, {} immediate (DV10)",
            replay.id, replay.compared, replay.immediate
        );
        replay.compared.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::replay::run;

    macro_rules! replay_tests {
        ($($name:ident),* $(,)?) => {$(
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn $name() {
                let compared = run(stringify!($name)).await;
                assert!(compared.http + compared.ws > 0, "{compared:?}");
            }
        )*};
    }

    use pycompat::pyjson::PyInt;

    #[test]
    fn python_ints_saturate_into_the_engine_range() {
        assert_eq!(super::saturating_i64(&PyInt::from(300_i64)), 300);
        let huge = PyInt::parse_decimal("123456789012345678901234567890").unwrap();
        assert_eq!(super::saturating_i64(&huge), i64::MAX);
        let tiny = PyInt::parse_decimal("-123456789012345678901234567890").unwrap();
        assert_eq!(super::saturating_i64(&tiny), i64::MIN);
    }

    #[test]
    fn sqlalchemy_background_codes() {
        assert_eq!(super::sqlalchemy_error_code("IntegrityError"), "gkpj");
        assert_eq!(super::sqlalchemy_error_code("OperationalError"), "e3q8");
        assert_eq!(super::sqlalchemy_error_code("DatabaseError"), "4xp6");
    }

    replay_tests!(
        new_trial_happy,
        preview_and_select,
        stop_route,
        validate_sync,
        trial_failed_rows,
        insights_after_trial,
        ws_sequences,
        matrix_409,
        dv10_k21_during_trial,
        dv10_done_callback_slow,
        dv10_configure_new_trial_deferred,
    );
}
