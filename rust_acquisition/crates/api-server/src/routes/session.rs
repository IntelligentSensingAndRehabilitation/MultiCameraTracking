//! `session` routes (plan Appendix B): the participant session and the
//! recordings table. Implemented by WP44.
//!
//! | Route | Python | Notes |
//! |---|---|---|
//! | `POST /api/v1/session` | `set_session` (`fa:820`) | creates `data/{subject}/{YYYYMMDD}`, restores the hash salt, stores the FIN |
//! | `GET /api/v1/session` | `get_session` (`fa:883`) | 404 `No current session` |
//! | `GET /api/v1/participant_by_fin` | `participant_by_fin` (`fa:891`) | most recent session carrying the FIN |
//! | `GET /api/v1/prior_recordings` | `get_prior_recordings` (`fa:1228`) | the current participant's recordings, database order reversed |
//! | `POST /api/v1/update_recording` | `update_recording` (`fa:1265`) | metadata container and `should_process` |
//! | `POST /api/v1/rename_recording` | `rename_recording` (`fa:1295`) | K29: in practice only the row is renamed |
//!
//! # The hash salt of a session
//!
//! `POST /rig/recalibrate` rotates the salt that goes into
//! `camera_config_hash` and persists it in
//! `{session}/.config_hash_salt` ([`persist_session_salt`]: the salt text,
//! no trailing newline). `POST /session` loads that file
//! ([`load_session_salt`]: content stripped, `""` when absent) and **always**
//! calls `set_salt` on the recorder, so opening another participant clears a
//! salt left from the previous session and reopening the same participant
//! and date after a restart restores it.
//!
//! # Differences from Python
//!
//! Python's handlers are `async def` without awaits, so each runs to
//! completion on the event loop. Here file and database work runs on
//! blocking threads (plan §4.2), and `POST /session` requests are serialized
//! with each other so that the session, the salt and the FIN row always
//! belong to the same request, as they do in Python.

use std::path::Path;

use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use http::StatusCode;
use pycompat::isoformat;
use pycompat::pyjson::{PyStr, PyValue};
use recdb::models::{ParticipantOut, RecordingMetadata as StoredMetadata, RecordingOut};
use recdb::store::RecDbError;

use crate::app::RouteInfo;
use crate::errors::{json_ok, ApiError};
use crate::extract::{QueryParams, RawBody, Validator};
use crate::models::{session_to_py, PriorRecordings, RecordingMetadata, RenameRecordingData};
use crate::routes::db::{blocking, db_error, recdb, resolve_path, service_or_insert_with};
use crate::state::{AppState, Session};
use crate::wire::Profile;

/// `_SESSION_SALT_FILENAME` (`fa:118`).
pub const SESSION_SALT_FILENAME: &str = ".config_hash_salt";

/// `subject_extended.FIN_MAX_LENGTH` (`varchar(20)`), mirrored at `fa:840`.
pub const FIN_MAX_LENGTH: usize = 20;

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/api/v1/session", post(set_session).get(get_session))
        .route("/api/v1/participant_by_fin", get(participant_by_fin))
        .route("/api/v1/prior_recordings", get(prior_recordings))
        .route("/api/v1/update_recording", post(update_recording))
        .route("/api/v1/rename_recording", post(rename_recording))
}

fn profile(route: &RouteInfo) -> Profile {
    route.profile.unwrap_or(Profile::RestJsonable)
}

fn empty_object(route: &RouteInfo) -> Response {
    json_ok(&PyValue::Dict(Vec::new()), profile(route))
}

// ---------------------------------------------------------------------------
// Python string and path helpers
// ---------------------------------------------------------------------------

/// `str.strip()`: Python's whitespace is Unicode `White_Space` plus the four
/// information separators U+001C..U+001F.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// `os.path.join(first, *rest)` for POSIX paths: a component starting with
/// `/` discards everything before it; otherwise components are joined with
/// exactly one `/` (none after an empty or `/`-terminated prefix).
pub fn py_path_join(first: &str, rest: &[&str]) -> String {
    let mut path = first.to_owned();
    for part in rest {
        if part.starts_with('/') {
            (*part).clone_into(&mut path);
        } else if path.is_empty() || path.ends_with('/') {
            path.push_str(part);
        } else {
            path.push('/');
            path.push_str(part);
        }
    }
    path
}

/// The trimmed FIN, or the `HTTPException(422)` both FIN routes raise for an
/// overlong one. The length is counted in characters, as `len()` does.
fn check_fin_length(fin: &str) -> Result<(), ApiError> {
    let length = fin.chars().count();
    if length > FIN_MAX_LENGTH {
        return Err(ApiError::http(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("FIN must be at most {FIN_MAX_LENGTH} characters (got {length})"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Salt sidecar
// ---------------------------------------------------------------------------

/// `_session_salt_path` (`fa:121`): `{recording_path}/.config_hash_salt`, or
/// `None` without a session or with an empty recording path.
pub fn session_salt_path(session: Option<&Session>) -> Option<String> {
    let session = session?;
    if session.recording_path.is_empty() {
        return None;
    }
    Some(py_path_join(
        &session.recording_path,
        &[SESSION_SALT_FILENAME],
    ))
}

/// `_persist_session_salt` (`fa:127`): write `salt` to the session's sidecar
/// (exactly the salt, no newline). Without a session this does nothing; an
/// I/O failure is logged and otherwise ignored, as in Python.
///
/// Used by `POST /rig/recalibrate`. Blocking file I/O.
pub fn persist_session_salt(state: &AppState, session: Option<&Session>, salt: &str) {
    let Some(path) = session_salt_path(session) else {
        return;
    };
    if let Err(error) = std::fs::write(resolve_path(state, &path), salt) {
        tracing::warn!("Could not write {path}: {error}");
    }
}

/// `_load_session_salt` (`fa:137`): the stripped content of the session's
/// sidecar, or `""` when there is no session, no file, or the file cannot be
/// read (logged).
///
/// # Errors
///
/// A file that is not UTF-8: Python's `read_text()` raises
/// `UnicodeDecodeError`, which `set_session` does not catch (K20 500).
pub fn load_session_salt(state: &AppState, session: Option<&Session>) -> Result<String, ApiError> {
    let Some(path) = session_salt_path(session) else {
        return Ok(String::new());
    };
    let on_disk = resolve_path(state, &path);
    // `Path.exists()` is false for anything `stat` cannot reach.
    if std::fs::metadata(&on_disk).is_err() {
        return Ok(String::new());
    }
    match std::fs::read(&on_disk) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => Ok(py_strip(&universal_newlines(&text)).to_owned()),
            Err(error) => Err(ApiError::Internal(format!(
                "UnicodeDecodeError: {path}: {}",
                error.utf8_error()
            ))),
        },
        Err(error) => {
            tracing::warn!("Could not read {path}: {error}");
            Ok(String::new())
        }
    }
}

/// Text-mode reading translates `\r\n` and a lone `\r` to `\n`.
fn universal_newlines(text: &str) -> String {
    if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text.to_owned()
    }
}

// ---------------------------------------------------------------------------
// /session
// ---------------------------------------------------------------------------

/// Serializes `POST /session` requests (see the module documentation).
#[derive(Debug, Default)]
struct SessionGate(tokio::sync::Mutex<()>);

/// `os.makedirs(path, exist_ok=True)`.
fn makedirs(path: &Path, shown: &str) -> Result<(), ApiError> {
    std::fs::create_dir_all(path)
        .map_err(|error| ApiError::Internal(format!("OSError: makedirs({shown:?}): {error}")))
}

/// `POST /session` (`fa:820`).
///
/// In Python's order: the database dependency, parameter validation, the
/// FIN length check (before any side effect), `makedirs`, the new session
/// and the reset of the insight set, the salt restore, and last the FIN row.
/// A failure after the session was set leaves it set, as in Python.
async fn set_session(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    query: QueryParams,
) -> Result<Response, ApiError> {
    let db = {
        let state = state.clone();
        blocking(move || recdb(&state)).await?
    };
    let mut validator = Validator::new();
    let subject_id = validator.query_str(&query, "subject_id");
    let fin = validator.query_opt_str(&query, "fin");
    validator.finish(route)?;
    let Some(subject_id) = subject_id else {
        return Err(ApiError::internal(
            "subject_id passed validation without a value",
        ));
    };

    // `fin = fin.strip() if fin else None`; later uses test its truthiness.
    let fin = fin
        .map(|fin| py_strip(&fin).to_owned())
        .filter(|fin| !fin.is_empty());
    if let Some(fin) = &fin {
        check_fin_length(fin)?;
    }

    let gate = service_or_insert_with(&state, SessionGate::default);
    let _serialized = gate.0.lock().await;

    let date = state.clock.local_now().date();
    let session_dir = py_path_join(
        &state.config.recording_base.to_string_lossy(),
        &[&subject_id, &date.format("%Y%m%d").to_string()],
    );
    {
        let on_disk = resolve_path(&state, &session_dir);
        let shown = session_dir.clone();
        blocking(move || makedirs(&on_disk, &shown)).await?;
    }

    let session = Session {
        participant_name: subject_id,
        session_date: date,
        recording_path: session_dir,
    };
    *state.current_session.write() = Some(session.clone());
    state.last_session_insights.lock().clear();
    tracing::info!("New session: {session:?}");

    {
        let state = state.clone();
        let session = session.clone();
        blocking(move || {
            // Restore the rig-recalibrate salt of this session directory, or
            // clear the one left from another session.
            let saved_salt = load_session_salt(&state, Some(&session))?;
            state.recorder().set_salt(&saved_salt);
            if !saved_salt.is_empty() {
                tracing::info!(
                    "Restored config_hash_salt from {}",
                    session_salt_path(Some(&session)).unwrap_or_default()
                );
            }
            if let Some(fin) = fin {
                db.store_fin(
                    &session.participant_name,
                    session.session_date,
                    &session.recording_path,
                    &fin,
                )
                .map_err(|error| db_error(&error))?;
                tracing::info!(
                    "FIN stored for session {} / {}",
                    session.participant_name,
                    session.session_date
                );
            }
            Ok(())
        })
        .await?;
    }

    Ok(json_ok(&session_to_py(&session), profile(route)))
}

/// `GET /session` (`fa:883`).
async fn get_session(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let session = state.current_session.read().clone();
    match session {
        Some(session) => Ok(json_ok(&session_to_py(&session), profile(route))),
        None => Err(ApiError::not_found("No current session")),
    }
}

/// `GET /participant_by_fin` (`fa:891`): read-only lookup in this server's
/// database; the most recent session carrying the FIN wins.
async fn participant_by_fin(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    query: QueryParams,
) -> Result<Response, ApiError> {
    let db = {
        let state = state.clone();
        blocking(move || recdb(&state)).await?
    };
    let mut validator = Validator::new();
    let fin = validator.query_str(&query, "fin");
    validator.finish(route)?;
    let fin = py_strip(&fin.unwrap_or_default()).to_owned();
    if fin.is_empty() {
        return Err(ApiError::http(
            StatusCode::UNPROCESSABLE_ENTITY,
            "FIN must not be empty",
        ));
    }
    check_fin_length(&fin)?;
    let found = blocking(move || {
        db.get_participant_by_fin(&fin)
            .map_err(|error| db_error(&error))
    })
    .await?;
    match found {
        Some(found) => Ok(json_ok(&found.to_wire(), profile(route))),
        None => Err(ApiError::not_found("No session found for this FIN")),
    }
}

// ---------------------------------------------------------------------------
// Recordings
// ---------------------------------------------------------------------------

/// `PriorRecordings(participant=..., **recording)` serialized by the
/// response model, or the reason Pydantic refuses the row.
fn prior_recording_to_py(participant: &str, recording: &RecordingOut) -> Result<PyValue, ApiError> {
    // `config_file: str` and `timestamp_spread: float` are not optional in
    // `PriorRecordings`; a NULL column fails the model (500 in Python).
    let invalid = |field: &str| {
        ApiError::Internal(format!(
            "ValidationError: PriorRecordings.{field} is None for recording {:?}",
            recording.filename
        ))
    };
    let config_file = recording
        .config_file
        .as_deref()
        .ok_or_else(|| invalid("config_file"))?;
    let timestamp_spread = recording
        .timestamp_spread
        .ok_or_else(|| invalid("timestamp_spread"))?;
    Ok(PyValue::dict([
        ("participant", PyValue::str(participant)),
        ("filename", PyValue::str(recording.filename.as_str())),
        (
            "recording_timestamp",
            PyValue::str(isoformat::isoformat(&recording.recording_timestamp)),
        ),
        ("metadata", recording.metadata.model_dump()),
        ("config_file", PyValue::str(config_file)),
        ("should_process", PyValue::Bool(recording.should_process)),
        ("timestamp_spread", PyValue::Float(timestamp_spread)),
        (
            "duration",
            recording.duration.map_or(PyValue::None, PyValue::Float),
        ),
    ]))
}

/// The body of `/prior_recordings`: every recording of `participants` in
/// database order, then reversed ("to put in chronological order", `fa:1260`).
fn prior_recordings_to_py(participants: &[ParticipantOut]) -> Result<PyValue, ApiError> {
    let mut items = Vec::new();
    for participant in participants {
        for session in &participant.sessions {
            for recording in &session.recordings {
                items.push(prior_recording_to_py(&participant.name, recording)?);
            }
        }
    }
    items.reverse();
    Ok(PyValue::List(items))
}

/// `GET /prior_recordings` (`fa:1228`): `[]` without a session.
async fn prior_recordings(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
) -> Result<Response, ApiError> {
    let db = {
        let state = state.clone();
        blocking(move || recdb(&state)).await?
    };
    let Some(session) = state.current_session.read().clone() else {
        return Ok(json_ok(&PyValue::List(Vec::new()), profile(route)));
    };
    let participants = blocking(move || {
        db.get_recordings(Some(&session.participant_name), None)
            .map_err(|error| db_error(&error))
    })
    .await?;
    Ok(json_ok(
        &prior_recordings_to_py(&participants)?,
        profile(route),
    ))
}

/// The request model's metadata container as the database crate stores it.
fn stored_metadata(metadata: &RecordingMetadata) -> Result<StoredMetadata, ApiError> {
    let mut extra = Vec::with_capacity(metadata.extra.len());
    for (key, value) in &metadata.extra {
        let key = key.as_str().ok_or_else(|| {
            // A JSON object key holding a lone surrogate: Python fails when
            // it encodes the container for SQLite.
            ApiError::Internal(format!(
                "UnicodeEncodeError: metadata key {}",
                crate::wire::py_repr(key)
            ))
        })?;
        extra.push((key.to_owned(), value.clone()));
    }
    Ok(StoredMetadata {
        comment: PyStr::from(metadata.comment.as_str()),
        ten_mwt_time: metadata.ten_mwt_time,
        extra,
    })
}

/// `except FileExistsError → 409`, `except ValueError → 404` (`fa:1284`,
/// `fa:1300`); anything else is unhandled.
fn recording_error(error: &RecDbError) -> ApiError {
    match error {
        RecDbError::AlreadyExists(message) => ApiError::conflict(message.clone()),
        RecDbError::NotFound(message)
        | RecDbError::InvalidFilename(message)
        | RecDbError::Value(message) => ApiError::not_found(message.clone()),
        other => db_error(other),
    }
}

/// `POST /update_recording` (`fa:1265`): replaces the metadata container and
/// `should_process`. `duration`, `timestamp_spread`, `config_file` and the
/// timestamp are validated but never written.
async fn update_recording(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    body: RawBody,
) -> Result<Response, ApiError> {
    let db = {
        let state = state.clone();
        blocking(move || recdb(&state)).await?
    };
    let mut validator = Validator::new();
    let recording = validator.body::<PriorRecordings>(&body);
    validator.finish(route)?;
    let Some(recording) = recording else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    tracing::info!("Updating recording: {recording:?}");
    let metadata = stored_metadata(&recording.metadata)?;
    blocking(move || {
        db.modify_recording_entry(
            &recording.participant,
            &recording.filename,
            metadata,
            recording.should_process,
        )
        .map_err(|error| recording_error(&error))
    })
    .await?;
    Ok(empty_object(route))
}

/// `POST /rename_recording` (`fa:1295`): renames the database row and, when
/// a path of the old name exists, that path (K29: recordings are files
/// `{name}.{serial}.mp4`, so normally nothing on disk matches).
async fn rename_recording(
    State(state): State<AppState>,
    Extension(route): Extension<&'static RouteInfo>,
    body: RawBody,
) -> Result<Response, ApiError> {
    let db = {
        let state = state.clone();
        blocking(move || recdb(&state)).await?
    };
    let mut validator = Validator::new();
    let data = validator.body::<RenameRecordingData>(&body);
    validator.finish(route)?;
    let Some(data) = data else {
        return Err(ApiError::internal("body passed validation without a value"));
    };
    tracing::info!("Renaming recording: {data:?}");
    blocking(move || {
        db.rename_recording_entry(&data.participant, &data.filename, &data.new_filename)
            .map_err(|error| recording_error(&error))
    })
    .await?;
    Ok(empty_object(route))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use chrono::NaiveDate;
    use recdb::models::NewRecording;

    use super::*;
    use crate::mock_engine::MockEngine;
    use crate::routes::db::test_support::{
        file_tree, parse_clock, replay, scenario, Foreign, TestServer,
    };

    const T0: &str = "2026-03-07T14:05:09.123456";

    fn session_at(dir: &Path) -> Session {
        Session {
            participant_name: "t111".to_owned(),
            session_date: NaiveDate::from_ymd_opt(2026, 5, 20).unwrap(),
            recording_path: dir.to_string_lossy().into_owned(),
        }
    }

    // -- transcripts (E0) ------------------------------------------------------

    /// `session_routes`: POST/GET `/session`, `/participant_by_fin` and
    /// `/recording_db` with every documented error, the rows and the
    /// directory tree.
    #[tokio::test]
    async fn session_routes_transcript() {
        let (server, compared) = replay("session_routes", |_, _, _| Foreign::Unknown).await;
        assert_eq!(compared, 17);
        // Every successful POST /session calls set_salt, as the Python
        // recorder_calls of the transcript show (4 calls of set_salt("")).
        assert_eq!(server.state.recorder().salt(), "");
    }

    /// `recordings_routes`: `/prior_recordings`, `/update_recording`,
    /// `/rename_recording` (K29) and `/recording_db`.
    ///
    /// The two `/new_trial` requests belong to the trial routes. Their
    /// effect on what this package serves is the done-callback's
    /// `add_recording` per record (`fa:1131-1147`) and the sidecar the
    /// scripted engine writes; both are applied here from the scenario's
    /// own records, through `RecDb::add_recording`, so every later event is
    /// compared against Python byte for byte.
    #[tokio::test]
    async fn recordings_routes_transcript() {
        let scenario_doc = scenario("recordings_routes");
        let transcript = crate::routes::db::test_support::transcript("recordings_routes");
        let sidecar_text = sidecar_of_scenario(&scenario_doc);
        let mut trial = 0;
        let (_server, compared) = replay("recordings_routes", |server, _index, step| {
            if step.get("wait_status").is_some() {
                return Foreign::Handled;
            }
            let Some(http) = step.get("http").and_then(PyValue::as_str) else {
                return Foreign::Unknown;
            };
            if http != "POST /api/v1/new_trial" {
                return Foreign::Unknown;
            }
            // (comment, record) of the scenario's two scripted trials.
            let records = [
                (
                    "first trial",
                    "data/p1/20260307/walk_20260307_140509",
                    "2026-03-07T14:05:10.250000",
                    0.0481,
                    3.4056,
                ),
                (
                    "calibration — Zoë",
                    "data/p1/20260307/calib_20260307_141000",
                    "2026-03-07T14:10:00",
                    1.0,
                    12.0,
                ),
            ];
            let (comment, filename, timestamp, spread, duration) = records[trial];
            trial += 1;
            assert_eq!(
                step.get("json")
                    .and_then(|j| j.get("comment"))
                    .and_then(PyValue::as_str),
                Some(comment)
            );
            let session = server.session().expect("a session is open");
            let db = recdb(&server.state).unwrap();
            db.add_recording(NewRecording {
                participant_name: session.participant_name.clone(),
                session_date: session.session_date,
                session_path: session.recording_path.clone(),
                filename: filename.to_owned(),
                recording_timestamp: parse_clock(timestamp),
                config_file: Some("rig2.yaml".to_owned()),
                comment: Some(comment.to_owned()),
                should_process: true,
                timestamp_spread: Some(spread),
                duration: Some(duration),
            })
            .unwrap();
            std::fs::write(server.path(&format!("{filename}.json")), &sidecar_text).unwrap();
            Foreign::Handled
        })
        .await;
        assert_eq!(trial, 2);
        assert_eq!(compared, 21);
        // The records used above are the ones Python inserted.
        let rows = transcript["final"]["db"]["tables"]["recordings"]
            .as_array()
            .unwrap();
        assert_eq!(rows.len(), 2);
    }

    /// The sidecar the scripted engine writes for a `/new_trial` of
    /// `recordings_routes` (both trials write the same bytes).
    fn sidecar_of_scenario(scenario: &crate::mock_engine::Scenario) -> String {
        let workdir = tempfile::tempdir().unwrap();
        let state = AppState::new();
        let engine = MockEngine::install(scenario, &state, workdir.path(), 0.0);
        std::fs::create_dir_all(workdir.path().join("data/p1/20260307")).unwrap();
        let request = acquisition_core::TrialRequest {
            recording_path: Some("data/p1/20260307/walk_20260307_140509".into()),
            max_frames: 300,
            ..acquisition_core::TrialRequest::default()
        };
        acquisition_core::EngineHandle::start_acquisition(&*engine, &request, None).unwrap();
        std::fs::read_to_string(
            workdir
                .path()
                .join("data/p1/20260307/walk_20260307_140509.json"),
        )
        .unwrap()
    }

    /// `rig_recalibrate`: the salt half of this package. `/rig/recalibrate`
    /// itself is a config route; its two effects on the salt (the engine's
    /// `bump_config_hash`, then [`persist_session_salt`] with the engine's
    /// new salt, `fa:1626-1631`) are applied here with the scenario's
    /// scripted engine. Every `/session` response, the recorder's salt and
    /// `set_salt` calls, and the `.config_hash_salt` files (bytes) are
    /// compared with Python at each snapshot.
    #[tokio::test]
    async fn rig_recalibrate_transcript_salt_handling() {
        let scenario_doc = scenario("rig_recalibrate");
        let mut engine: Option<Arc<MockEngine>> = None;
        let (server, compared) = replay("rig_recalibrate", |server, _index, step| {
            let engine = engine.get_or_insert_with(|| {
                MockEngine::install(&scenario_doc, &server.state, server.workdir.path(), 0.0)
            });
            if step.get("ws_open").is_some() || step.get("ws_collect").is_some() {
                return Foreign::Handled;
            }
            match step.get("http").and_then(PyValue::as_str) {
                Some("POST /api/v1/rig/recalibrate") => {
                    acquisition_core::EngineHandle::bump_config_hash(
                        &**engine,
                        Some("rig recalibrate"),
                    );
                    let salt = acquisition_core::EngineHandle::salt(&**engine);
                    persist_session_salt(&server.state, server.session().as_ref(), &salt);
                    Foreign::Handled
                }
                _ => Foreign::Unknown,
            }
        })
        .await;
        assert_eq!(compared, 4);
        // The recorder's call log equals Python's recorder_calls.
        let calls = crate::routes::db::test_support::compact_json(&engine.unwrap().calls_json());
        assert_eq!(
            calls,
            concat!(
                r#"[{"method":"bump_config_hash","args":{"reason":"rig recalibrate"}},"#,
                r#"{"method":"set_salt","args":{"salt":""}},"#,
                r#"{"method":"bump_config_hash","args":{"reason":"rig recalibrate"}},"#,
                r#"{"method":"set_salt","args":{"salt":""}},"#,
                r#"{"method":"set_salt","args":{"salt":"fedcba9876543210"}},"#,
                r#"{"method":"set_salt","args":{"salt":"feedface00112233"}}]"#
            )
        );
        // 16 hex characters, no trailing newline (plan §6.1).
        assert_eq!(
            std::fs::read(server.path("data/p1/20260307/.config_hash_salt")).unwrap(),
            b"fedcba9876543210"
        );
    }

    // -- test_session_salt_persistence.py (Appendix F.2) -----------------------

    /// `TestSidecarRoundTrip::test_persist_then_load`.
    #[test]
    fn salt_persist_then_load() {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::new();
        let session = session_at(dir.path());
        persist_session_salt(&state, Some(&session), "deadbeefdeadbeef");
        assert_eq!(
            std::fs::read(dir.path().join(".config_hash_salt")).unwrap(),
            b"deadbeefdeadbeef"
        );
        assert_eq!(
            load_session_salt(&state, Some(&session)).unwrap(),
            "deadbeefdeadbeef"
        );
    }

    /// `TestSidecarRoundTrip::test_load_returns_empty_when_no_sidecar`.
    #[test]
    fn salt_load_returns_empty_when_no_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let session = session_at(dir.path());
        assert_eq!(
            load_session_salt(&AppState::new(), Some(&session)).unwrap(),
            ""
        );
    }

    /// `TestSidecarRoundTrip::test_helpers_noop_when_session_is_none`, and
    /// the empty recording path of `_session_salt_path`.
    #[test]
    fn salt_helpers_noop_when_session_is_none() {
        let state = AppState::new();
        persist_session_salt(&state, None, "x");
        assert_eq!(load_session_salt(&state, None).unwrap(), "");
        assert_eq!(session_salt_path(None), None);
        let mut session = session_at(Path::new(""));
        assert_eq!(session_salt_path(Some(&session)), None);
        persist_session_salt(&state, Some(&session), "x");
        assert!(!Path::new(".config_hash_salt").exists());
        session.recording_path = "data/p1/20260307".to_owned();
        assert_eq!(
            session_salt_path(Some(&session)).as_deref(),
            Some("data/p1/20260307/.config_hash_salt")
        );
    }

    /// `TestEndpointPersistsSalt::test_recalibrate_writes_sidecar`: the
    /// persist half of the endpoint writes exactly the recorder's salt.
    /// (`test_recalibrate_without_active_session_does_not_crash` is the
    /// `None` case above; `test_recalibrate_409_when_no_config_loaded` is
    /// the config route's guard, covered by the `rig_recalibrate` scenario
    /// in the config package.)
    #[test]
    fn salt_recalibrate_writes_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::new();
        let session = session_at(dir.path());
        state.recorder().set_salt("newsalt123");
        persist_session_salt(&state, Some(&session), &state.recorder().salt());
        assert_eq!(
            std::fs::read_to_string(dir.path().join(".config_hash_salt")).unwrap(),
            "newsalt123"
        );
        // An unwritable sidecar is logged, not raised.
        let gone = session_at(&dir.path().join("missing/dir"));
        persist_session_salt(&state, Some(&gone), "x");
    }

    /// `TestSetSessionRestoresSalt::test_set_session_restores_existing_salt`.
    #[tokio::test]
    async fn set_session_restores_existing_salt() {
        let server = TestServer::start("2026-05-20T10:00:00").await;
        std::fs::create_dir_all(server.path("data/t111/20260520")).unwrap();
        std::fs::write(
            server.path("data/t111/20260520/.config_hash_salt"),
            "priorsalt",
        )
        .unwrap();
        let (status, body) = server.post("/api/v1/session?subject_id=t111").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(server.state.recorder().salt(), "priorsalt");
    }

    /// `TestSetSessionRestoresSalt::test_set_session_clears_salt_when_no_sidecar`.
    #[tokio::test]
    async fn set_session_clears_salt_when_no_sidecar() {
        let server = TestServer::start("2026-05-21T10:00:00").await;
        server
            .state
            .recorder()
            .set_salt("left-from-another-session");
        let (status, _) = server.post("/api/v1/session?subject_id=t999").await;
        assert_eq!(status, 200);
        assert_eq!(server.state.recorder().salt(), "");
    }

    /// The sidecar is read as text and stripped like `read_text().strip()`;
    /// a directory in its place reads as "no salt"; bytes that are not
    /// UTF-8 are Python's unhandled `UnicodeDecodeError`.
    #[tokio::test]
    async fn salt_sidecar_edge_cases() {
        let server = TestServer::start(T0).await;
        let dir = server.path("data/p1/20260307");
        std::fs::create_dir_all(&dir).unwrap();
        let salt_file = dir.join(".config_hash_salt");

        std::fs::write(&salt_file, "\u{1f} \tfeedface00112233\r\n\u{a0}").unwrap();
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        assert_eq!(server.state.recorder().salt(), "feedface00112233");

        std::fs::write(&salt_file, "").unwrap();
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        assert_eq!(server.state.recorder().salt(), "");

        std::fs::write(&salt_file, [0xff, 0xfe, b'a']).unwrap();
        server.state.recorder().set_salt("kept");
        let got = server
            .request("POST", "/api/v1/session?subject_id=p1", None, b"")
            .await;
        assert_eq!(
            (got.status, got.text().as_str()),
            (500, "Internal Server Error")
        );
        assert_eq!(server.state.recorder().salt(), "kept");

        std::fs::remove_file(&salt_file).unwrap();
        std::fs::create_dir(&salt_file).unwrap();
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        assert_eq!(server.state.recorder().salt(), "");
    }

    // -- behaviour probed on the Python oracle ---------------------------------
    //
    // The expectations below were produced by running the unmodified Python
    // application under the WP06 harness (`gen_api_transcripts.py --child`)
    // on an ad-hoc scenario with these requests, 2026-12-09, same library
    // versions as fixtures/api/MANIFEST.json.

    #[tokio::test]
    async fn session_edge_cases_match_the_python_oracle() {
        let server = TestServer::start(T0).await;
        let ok = |name: &str, path: &str| {
            (
                200,
                format!(
                    r#"{{"participant_name":"{name}","session_date":"2026-03-07","recording_path":"{path}"}}"#
                ),
            )
        };
        // An empty subject: os.path.join drops the empty component.
        assert_eq!(
            server.post("/api/v1/session?subject_id=").await,
            ok("", "data/20260307")
        );
        assert_eq!(server.get("/api/v1/session").await, ok("", "data/20260307"));
        // The FIN is stripped with Python's whitespace (U+001F included).
        assert_eq!(
            server
                .post("/api/v1/session?subject_id=a%2Fb&fin=%1F%20F%20%1F")
                .await,
            ok("a/b", "data/a/b/20260307")
        );
        let found = (
            200,
            r#"{"participant_name":"a/b","session_date":"2026-03-07"}"#.to_owned(),
        );
        assert_eq!(server.get("/api/v1/participant_by_fin?fin=F").await, found);
        assert_eq!(
            server
                .get("/api/v1/participant_by_fin?fin=%1F%20F%C2%A0%E2%80%83")
                .await,
            found
        );
        // The last value of a repeated parameter; a blank FIN is no FIN.
        assert_eq!(
            server
                .post("/api/v1/session?subject_id=x&subject_id=y&fin=%20")
                .await,
            ok("y", "data/y/20260307")
        );
        // The limit counts characters, not bytes.
        let e10 = "%C3%A9".repeat(10);
        assert_eq!(
            server
                .post(&format!(
                    "/api/v1/session?subject_id=q&fin={e10}12345678901"
                ))
                .await,
            (
                422,
                r#"{"detail":"FIN must be at most 20 characters (got 21)"}"#.to_owned()
            )
        );
        assert_eq!(
            server
                .post(&format!("/api/v1/session?subject_id=q&fin={e10}1234567890"))
                .await,
            ok("q", "data/q/20260307")
        );
        assert_eq!(
            server.post("/api/v1/session?subject_id=sub%2F").await,
            ok("sub/", "data/sub/20260307")
        );
        assert_eq!(
            server.post("/api/v1/session?subject_id=..%2Fescape").await,
            ok("../escape", "data/../escape/20260307")
        );
        // makedirs failures are unhandled and leave the session unchanged.
        let nul = server
            .request("POST", "/api/v1/session?subject_id=nul%00x", None, b"")
            .await;
        assert_eq!(
            (nul.status, nul.text().as_str()),
            (500, "Internal Server Error")
        );
        assert!(nul.header("vary").is_none(), "K20: no CORS headers");
        std::fs::write(server.path("data/blocked"), "file in the way").unwrap();
        assert_eq!(
            server.post("/api/v1/session?subject_id=blocked").await,
            (500, "Internal Server Error".to_owned())
        );
        assert_eq!(
            server.get("/api/v1/session").await,
            ok("../escape", "data/../escape/20260307")
        );
        assert_eq!(
            server.post("/api/v1/session?subject_id=p1").await,
            ok("p1", "data/p1/20260307")
        );
        assert_eq!(
            server.get("/api/v1/prior_recordings").await,
            (200, "[]".to_owned())
        );
        assert_eq!(
            server
                .post_json(
                    "/api/v1/rename_recording",
                    r#"{"participant":"p1","filename":"x","new_filename":"x"}"#
                )
                .await,
            (
                404,
                r#"{"detail":"Recording not found: participant=p1, filename=x"}"#.to_owned()
            )
        );
        assert_eq!(
            server
                .post_json(
                    "/api/v1/update_recording",
                    r#"{"participant":"p1","filename":"x","recording_timestamp":"2026-03-07T14:10:00","metadata":{"comment":"c","ten_mwt_time":1,"10mwt_time":"2.5","k":[1]},"config_file":"c","should_process":1,"timestamp_spread":1}"#
                )
                .await,
            (
                404,
                r#"{"detail":"Recording not found: participant=p1, filename=x"}"#.to_owned()
            )
        );
        // Python's final database: FIN rows for a/b and q, none for the rest.
        let dump = crate::routes::db::test_support::db_dump(&server.path("data/recordings.db"));
        let sessions: Vec<(String, serde_json::Value)> = dump["tables"]["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["session_path"][1].as_str().unwrap().to_owned(),
                    row["fin"][1].clone(),
                )
            })
            .collect();
        assert_eq!(
            sessions,
            [
                ("data/a/b/20260307".to_owned(), serde_json::json!("F")),
                (
                    "data/q/20260307".to_owned(),
                    serde_json::json!("éééééééééé1234567890")
                ),
            ]
        );
        for dir in [
            "data/20260307",
            "data/a/b/20260307",
            "data/y/20260307",
            "data/sub/20260307",
            "escape/20260307",
        ] {
            assert!(server.path(dir).is_dir(), "{dir}");
        }
    }

    // -- unit tests -------------------------------------------------------------

    #[test]
    fn python_strip_and_join() {
        assert_eq!(py_strip("  FIN-0042 "), "FIN-0042");
        assert_eq!(py_strip("\u{1c}\u{1d}\u{1e}\u{1f}x\u{85}\u{3000}"), "x");
        assert_eq!(py_strip("\u{200b}x"), "\u{200b}x", "ZWSP is not whitespace");
        assert_eq!(py_strip(" \t\r\n"), "");
        assert_eq!(
            py_path_join("data", &["p1", "20260307"]),
            "data/p1/20260307"
        );
        assert_eq!(py_path_join("data", &["", "20260307"]), "data/20260307");
        assert_eq!(
            py_path_join("data", &["sub/", "20260307"]),
            "data/sub/20260307"
        );
        assert_eq!(py_path_join("data", &["/abs", "20260307"]), "/abs/20260307");
        assert_eq!(py_path_join("", &["a"]), "a");
        assert_eq!(py_path_join("data/", &["a"]), "data/a");
    }

    /// A new session resets the set of insights already broadcast.
    #[tokio::test]
    async fn set_session_resets_the_insight_set() {
        let server = TestServer::start(T0).await;
        server
            .state
            .last_session_insights
            .lock()
            .insert("seen".to_owned());
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        assert!(server.state.last_session_insights.lock().is_empty());
        // A rejected request does not.
        server
            .state
            .last_session_insights
            .lock()
            .insert("seen".to_owned());
        assert_eq!(
            server
                .post("/api/v1/session?subject_id=p1&fin=123456789012345678901")
                .await
                .0,
            422
        );
        assert_eq!(server.state.last_session_insights.lock().len(), 1);
    }

    /// The session date is the **local** date of the clock.
    #[tokio::test]
    async fn the_session_date_is_local() {
        let server = TestServer::start(T0).await;
        server.clock.set_wall(
            parse_clock("2026-03-07T23:30:00"),
            parse_clock("2026-03-08T01:30:00"),
        );
        assert_eq!(
            server.post("/api/v1/session?subject_id=p1").await.1,
            r#"{"participant_name":"p1","session_date":"2026-03-08","recording_path":"data/p1/20260308"}"#
        );
    }

    /// Concurrent `POST /session` requests are serialized: afterwards the
    /// session and the recorder's salt belong to the same request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_set_session_requests_do_not_interleave() {
        let server = Arc::new(TestServer::start(T0).await);
        for name in ["a", "b"] {
            let dir = server.path(&format!("data/{name}/20260307"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(".config_hash_salt"), format!("salt-{name}")).unwrap();
        }
        for _round in 0..10 {
            let mut tasks = Vec::new();
            for name in ["a", "b", "a", "b"] {
                let server = Arc::clone(&server);
                tasks.push(tokio::spawn(async move {
                    server
                        .post(&format!("/api/v1/session?subject_id={name}&fin=F-{name}"))
                        .await
                }));
            }
            for task in tasks {
                assert_eq!(task.await.unwrap().0, 200);
            }
            let session = server.session().unwrap();
            assert_eq!(
                server.state.recorder().salt(),
                format!("salt-{}", session.participant_name)
            );
        }
    }

    /// A stored row that `PriorRecordings` cannot represent (NULL
    /// `config_file`) is a response-model failure: 500 for
    /// `/prior_recordings`, while `/recording_db` (optional field) lists it.
    #[tokio::test]
    async fn prior_recordings_needs_a_config_file() {
        let server = TestServer::start(T0).await;
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        let session = server.session().unwrap();
        recdb(&server.state)
            .unwrap()
            .add_recording(NewRecording {
                participant_name: "p1".to_owned(),
                session_date: session.session_date,
                session_path: session.recording_path.clone(),
                filename: "data/p1/20260307/t".to_owned(),
                recording_timestamp: parse_clock(T0),
                config_file: None,
                comment: None,
                should_process: true,
                timestamp_spread: Some(-1.0),
                duration: None,
            })
            .unwrap();
        assert_eq!(
            server.get("/api/v1/prior_recordings").await,
            (500, "Internal Server Error".to_owned())
        );
        assert_eq!(
            server.get("/api/v1/recording_db").await,
            (
                200,
                concat!(
                    r#"[{"name":"p1","sessions":[{"session_date":"2026-03-07","session_path":"data/p1/20260307","#,
                    r#""recordings":[{"filename":"data/p1/20260307/t","recording_timestamp":"2026-03-07T14:05:09.123456","#,
                    r#""metadata":{"comment":"","10mwt_time":null},"config_file":null,"should_process":true,"#,
                    r#""timestamp_spread":-1.0,"duration":null}],"photos":[],"imported":false}]}]"#
                )
                .to_owned()
            )
        );
    }

    /// `/prior_recordings` lists only the current participant, and an
    /// update is visible in both listings; unknown metadata keys survive.
    #[tokio::test]
    async fn update_recording_round_trips_the_whole_container() {
        let server = TestServer::start(T0).await;
        let db = recdb(&server.state).unwrap();
        for (participant, filename) in [("p1", "data/p1/20260307/a"), ("p2", "data/p2/20260307/b")]
        {
            db.add_recording(NewRecording {
                participant_name: participant.to_owned(),
                session_date: NaiveDate::from_ymd_opt(2026, 3, 7).unwrap(),
                session_path: format!("data/{participant}/20260307"),
                filename: filename.to_owned(),
                recording_timestamp: parse_clock("2026-03-07T14:10:00"),
                config_file: Some("rig.yaml".to_owned()),
                comment: Some("c".to_owned()),
                should_process: true,
                timestamp_spread: Some(0.5),
                duration: Some(2.0),
            })
            .unwrap();
        }
        assert_eq!(server.post("/api/v1/session?subject_id=p1").await.0, 200);
        let (status, body) = server
            .post_json(
                "/api/v1/update_recording",
                r#"{"participant":"p1","filename":"data/p1/20260307/a","recording_timestamp":"2026-03-07T14:10:00","metadata":{"comment":"new","ten_mwt_time":1,"10mwt_time":"2.5","k":[1]},"config_file":"other.yaml","should_process":"no","timestamp_spread":7,"duration":99}"#,
            )
            .await;
        assert_eq!((status, body.as_str()), (200, "{}"));
        assert_eq!(
            server.get("/api/v1/prior_recordings").await.1,
            concat!(
                r#"[{"participant":"p1","filename":"data/p1/20260307/a","recording_timestamp":"2026-03-07T14:10:00","#,
                r#""metadata":{"comment":"new","10mwt_time":2.5,"ten_mwt_time":1,"k":[1]},"config_file":"rig.yaml","#,
                r#""should_process":false,"timestamp_spread":0.5,"duration":2.0}]"#
            )
        );
        // Nothing but the two session directories of the route was created.
        assert_eq!(
            serde_json::Value::Array(file_tree(server.workdir.path())),
            serde_json::json!([
                {"path": "data/p1/", "type": "dir"},
                {"path": "data/p1/20260307/", "type": "dir"},
                {"path": "data/recordings.db", "type": "file", "content": "sqlite (see db)"},
            ])
        );
    }
}
