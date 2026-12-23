//! The queries of `recording_db.py` that the acquisition routes use.
//!
//! | Function | Python | Route |
//! |---|---|---|
//! | [`add_recording`] | `add_recording` | `/new_trial` done-callback |
//! | [`add_photo`] | `add_photo` | `/upload_image` |
//! | [`store_fin`] | `store_fin` | `POST /session` |
//! | [`get_fin`] | `get_fin` | (DataJoint bridge) |
//! | [`get_participant_by_fin`] | `get_participant_by_fin` | `/participant_by_fin` |
//! | [`get_recordings`] | `get_recordings` | `/prior_recordings`, `/recording_db` |
//! | [`sessions_by_date`] | `get_recordings(order_by_date=True)` | (unused by routes) |
//! | [`modify_recording_entry`] | `modify_recording_entry` | `/update_recording` |
//! | [`rename_recording_entry`] | `rename_recording_entry` | `/rename_recording` |
//!
//! The rows written are identical to SQLAlchemy's (see [`crate::encodings`]).
//! Two things differ from the Python code, neither visible in the data:
//!
//! * Every write runs in one `BEGIN IMMEDIATE` transaction. SQLAlchemy reads
//!   first and takes the write lock at its first `INSERT`/`UPDATE`; taking it
//!   up front means a concurrent writer is always waited for (busy timeout)
//!   instead of failing the lock upgrade.
//!   Each is also one [`crate::store::WriteTurn`]: after a write the thread
//!   stays off the write lock for as long as it held it, so back-to-back
//!   writes cannot starve the Python bridge's writer.
//! * Python's queries have no `ORDER BY` (except `get_participant_by_fin`),
//!   so their row order is whatever SQLite's query plan yields. That order
//!   is stable in practice and visible to the operator, so it is spelled out
//!   here: the lowest row id for the `.first()` lookups, and the order of
//!   the automatic covering indexes for the lists of [`get_recordings`].
//!
//! Values of a storage class that neither implementation writes (a BLOB in a
//! text column, say) are reported as [`RecDbError::Decode`] rather than
//! coerced.

use std::path::Path;

use chrono::{NaiveDate, NaiveDateTime};
use pycompat::pyjson::PyValue;
use rusqlite::types::{Value, ValueRef};
use rusqlite::{Connection, OptionalExtension, Row, Transaction};

use crate::encodings::{self, DecodeError};
use crate::models::{
    ErrorKind, FieldError, NewPhoto, NewRecording, ParticipantByFinOut, ParticipantOut, PhotoOut,
    RecordingMetadata, RecordingOut, SessionOut, SessionRow, ValidationError,
};
use crate::store::{begin_write, RecDbError};

// ---------------------------------------------------------------------------
// Column decoding helpers
// ---------------------------------------------------------------------------

/// Where a value came from, for error reports.
#[derive(Clone, Copy)]
struct Origin {
    table: &'static str,
    row_id: i64,
}

impl Origin {
    fn error(self, column: &'static str, source: DecodeError) -> RecDbError {
        RecDbError::decode(self.table, column, self.row_id, source)
    }

    fn text(self, row: &Row<'_>, index: usize, column: &'static str) -> Result<Option<String>, RecDbError> {
        encodings::decode_text(row.get_ref(index)?).map_err(|e| self.error(column, e))
    }

    /// A `Date` column: NULL or `date.fromisoformat(text)`.
    fn date(self, row: &Row<'_>, index: usize, column: &'static str) -> Result<Option<NaiveDate>, RecDbError> {
        self.text(row, index, column)?
            .map(|text| encodings::decode_date(&text).map_err(|e| self.error(column, e)))
            .transpose()
    }

    /// A `DateTime` column: NULL or `datetime.fromisoformat(text)`.
    fn datetime(
        self,
        row: &Row<'_>,
        index: usize,
        column: &'static str,
    ) -> Result<Option<NaiveDateTime>, RecDbError> {
        self.text(row, index, column)?
            .map(|text| encodings::decode_datetime(&text).map_err(|e| self.error(column, e)))
            .transpose()
    }

    /// A `JSON` column: NULL or `json.loads(text)`. A value stored as a
    /// number is returned as that number: the column has NUMERIC affinity,
    /// so JSON text like `5` is stored as an integer, and SQLAlchemy's SQLite
    /// JSON type passes numbers through.
    fn json(self, row: &Row<'_>, index: usize, column: &'static str) -> Result<Option<PyValue>, RecDbError> {
        match row.get_ref(index)? {
            ValueRef::Null => Ok(None),
            ValueRef::Integer(integer) => Ok(Some(PyValue::from(integer))),
            ValueRef::Real(real) => Ok(Some(PyValue::Float(real))),
            ValueRef::Text(bytes) => {
                let text = std::str::from_utf8(bytes)
                    .map_err(|_| self.error(column, DecodeError::InvalidUtf8))?;
                encodings::decode_json(text)
                    .map(Some)
                    .map_err(|e| self.error(column, e))
            }
            ValueRef::Blob(_) => Err(self.error(
                column,
                DecodeError::UnexpectedStorageClass {
                    expected: "TEXT, number or NULL",
                    found: "blob",
                },
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Participants and sessions
// ---------------------------------------------------------------------------

/// `_get_or_create_participant`: the id of the first participant with this
/// name, inserting one if there is none.
fn get_or_create_participant(tx: &Transaction<'_>, name: &str) -> Result<i64, RecDbError> {
    let existing: Option<i64> = tx
        .query_row(
            "SELECT id FROM participants WHERE name = ?1 ORDER BY id LIMIT 1",
            [name],
            |row| row.get(0),
        )
        .optional()?;
    if let Some(id) = existing {
        return Ok(id);
    }
    tx.execute("INSERT INTO participants (name) VALUES (?1)", [name])?;
    Ok(tx.last_insert_rowid())
}

fn read_session(tx: &Transaction<'_>, id: i64) -> Result<SessionRow, RecDbError> {
    let origin = Origin {
        table: "sessions",
        row_id: id,
    };
    tx.query_row(
        "SELECT session_date, session_path, participant_id, fin FROM sessions WHERE id = ?1",
        [id],
        |row| {
            Ok((|| {
                let session_date = origin.date(row, 0, "session_date")?.ok_or_else(|| {
                    RecDbError::Internal(format!("sessions row {id} has no session_date"))
                })?;
                Ok(SessionRow {
                    id,
                    participant_id: row.get(2)?,
                    session_date,
                    session_path: origin.text(row, 1, "session_path")?,
                    fin: origin.text(row, 3, "fin")?,
                })
            })())
        },
    )?
}

/// `_get_or_create_session`: the first session of this participant on this
/// date, creating the participant and the session as needed. `session_path`
/// is stored only when the session is created.
fn get_or_create_session(
    tx: &Transaction<'_>,
    participant_name: &str,
    session_date: NaiveDate,
    session_path: &str,
) -> Result<i64, RecDbError> {
    let participant_id = get_or_create_participant(tx, participant_name)?;
    let date = encodings::encode_date(session_date);
    let existing: Option<i64> = tx
        .query_row(
            "SELECT id FROM sessions WHERE participant_id = ?1 AND session_date = ?2 \
             ORDER BY id LIMIT 1",
            (participant_id, &date),
            |row| row.get(0),
        )
        .optional()?;
    if let Some(id) = existing {
        return Ok(id);
    }
    tx.execute(
        "INSERT INTO sessions (session_date, session_path, participant_id, fin) \
         VALUES (?1, ?2, ?3, NULL)",
        (&date, session_path, participant_id),
    )?;
    Ok(tx.last_insert_rowid())
}

/// `store_fin`: sets the FIN on the session of `participant_name` on
/// `session_date`, creating participant and session if needed, and returns
/// the session row.
///
/// # Errors
///
/// Any SQLite failure; nothing is written in that case.
pub fn store_fin(
    conn: &mut Connection,
    participant_name: &str,
    session_date: NaiveDate,
    session_path: &str,
    fin: &str,
) -> Result<SessionRow, RecDbError> {
    let (_turn, tx) = begin_write(conn)?;
    let session_id = get_or_create_session(&tx, participant_name, session_date, session_path)?;
    tx.execute("UPDATE sessions SET fin = ?1 WHERE id = ?2", (fin, session_id))?;
    let session = read_session(&tx, session_id)?;
    tx.commit()?;
    Ok(session)
}

/// `get_fin`: the FIN stored for a participant's session on a date, or
/// `None` when there is no such session or its FIN is NULL or empty.
///
/// # Errors
///
/// Any SQLite failure.
pub fn get_fin(
    conn: &Connection,
    participant_name: &str,
    session_date: NaiveDate,
) -> Result<Option<String>, RecDbError> {
    let found = conn
        .query_row(
            "SELECT sessions.id, sessions.fin \
             FROM sessions JOIN participants ON sessions.participant_id = participants.id \
             WHERE participants.name = ?1 AND sessions.session_date = ?2 \
             ORDER BY sessions.id LIMIT 1",
            (participant_name, encodings::encode_date(session_date)),
            |row| {
                let origin = Origin {
                    table: "sessions",
                    row_id: row.get(0)?,
                };
                Ok(origin.text(row, 1, "fin"))
            },
        )
        .optional()?
        .transpose()?
        .flatten();
    Ok(found.filter(|fin| !fin.is_empty()))
}

/// `get_participant_by_fin`: the participant a FIN was last stored against.
/// The most recent session wins, the higher row id breaking a tie between
/// two sessions on one date. Only `sessions.fin` is consulted, matched
/// exactly.
///
/// # Errors
///
/// Any SQLite failure; [`RecDbError::Validation`] if the matching row has a
/// NULL participant name or session date.
pub fn get_participant_by_fin(
    conn: &Connection,
    fin: &str,
) -> Result<Option<ParticipantByFinOut>, RecDbError> {
    conn.query_row(
        "SELECT participants.name, sessions.session_date, sessions.id, participants.id \
         FROM participants JOIN sessions ON sessions.participant_id = participants.id \
         WHERE sessions.fin = ?1 ORDER BY sessions.session_date DESC, sessions.id DESC LIMIT 1",
        [fin],
        |row| {
            Ok((|| {
                let session = Origin {
                    table: "sessions",
                    row_id: row.get(2)?,
                };
                let participant = Origin {
                    table: "participants",
                    row_id: row.get(3)?,
                };
                let name = participant.text(row, 0, "name")?;
                let date = session.date(row, 1, "session_date")?;
                let mut errors = Vec::new();
                if name.is_none() {
                    errors.push(field_error("participant_name", ErrorKind::StringType));
                }
                if date.is_none() {
                    errors.push(field_error("session_date", ErrorKind::DateType));
                }
                match (name, date) {
                    (Some(participant_name), Some(session_date)) => Ok(ParticipantByFinOut {
                        participant_name,
                        session_date,
                    }),
                    _ => Err(RecDbError::Validation(ValidationError {
                        model: "ParticipantByFinOut",
                        errors,
                    })),
                }
            })())
        },
    )
    .optional()?
    .transpose()
}

// ---------------------------------------------------------------------------
// Inserts
// ---------------------------------------------------------------------------

/// `add_recording`: inserts one recording, creating the participant and the
/// session as needed, and returns the new row id.
///
/// The comment goes into the metadata container (`{"comment": comment or
/// ""}`); the deprecated `comment` column is left NULL.
///
/// # Errors
///
/// Any SQLite failure; nothing is written in that case (no participant or
/// session row is left behind either).
pub fn add_recording(conn: &mut Connection, recording: &NewRecording) -> Result<i64, RecDbError> {
    tracing::info!(
        participant = %recording.participant_name,
        session_date = %recording.session_date,
        filename = %recording.filename,
        "Adding recording to database"
    );
    // `recording_metadata={"comment": comment or ""}`: exactly this one key.
    let container = PyValue::Dict(vec![(
        PyValue::from("comment"),
        PyValue::from(recording.comment.as_deref().unwrap_or("")),
    )]);
    let (_turn, tx) = begin_write(conn)?;
    let session_id = get_or_create_session(
        &tx,
        &recording.participant_name,
        recording.session_date,
        &recording.session_path,
    )?;
    tx.execute(
        "INSERT INTO recordings (session_id, filename, recording_timestamp, comment, \
         config_file, should_process, timestamp_spread, recording_metadata, duration) \
         VALUES (?1, ?2, ?3, NULL, ?4, ?5, ?6, ?7, ?8)",
        (
            session_id,
            &recording.filename,
            encodings::encode_datetime(&recording.recording_timestamp),
            &recording.config_file,
            encodings::encode_bool(recording.should_process),
            recording.timestamp_spread,
            encodings::encode_json(&container)?,
            recording.duration,
        ),
    )?;
    let id = tx.last_insert_rowid();
    tx.commit()?;
    Ok(id)
}

/// `add_photo`: inserts one photo row, creating the participant and the
/// session as needed, and returns the new row id.
///
/// # Errors
///
/// Any SQLite failure; nothing is written in that case.
pub fn add_photo(conn: &mut Connection, photo: &NewPhoto) -> Result<i64, RecDbError> {
    let (_turn, tx) = begin_write(conn)?;
    let session_id = get_or_create_session(
        &tx,
        &photo.participant_name,
        photo.session_date,
        &photo.session_path,
    )?;
    tx.execute(
        "INSERT INTO photos (session_id, filename, original_filename, saved_path, description, \
         file_size_mb, upload_timestamp) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        (
            session_id,
            &photo.filename,
            &photo.original_filename,
            &photo.saved_path,
            &photo.description,
            photo.file_size_mb,
            encodings::encode_datetime(&photo.upload_timestamp),
        ),
    )?;
    let id = tx.last_insert_rowid();
    tx.commit()?;
    Ok(id)
}

// ---------------------------------------------------------------------------
// get_recordings
// ---------------------------------------------------------------------------

/// A `recordings` row as SQLAlchemy loads it: column types decoded, model
/// validation not yet done.
struct LoadedRecording {
    filename: Option<String>,
    recording_timestamp: Option<NaiveDateTime>,
    comment: Option<String>,
    config_file: Option<String>,
    should_process: Option<bool>,
    timestamp_spread: Value,
    recording_metadata: Option<PyValue>,
    duration: Value,
}

struct LoadedPhoto {
    filename: Option<String>,
    original_filename: Option<String>,
    saved_path: Option<String>,
    description: Option<String>,
    file_size_mb: Value,
    upload_timestamp: Option<NaiveDateTime>,
}

struct LoadedSession {
    session_date: Option<NaiveDate>,
    session_path: Option<String>,
    recordings: Vec<LoadedRecording>,
    photos: Vec<LoadedPhoto>,
    imported: bool,
}

struct LoadedParticipant {
    name: Option<String>,
    sessions: Vec<LoadedSession>,
}

fn field_error(field: &str, kind: ErrorKind) -> FieldError {
    FieldError {
        loc: vec![PyValue::from(field)],
        kind,
        input: PyValue::None,
    }
}

/// pydantic's lax `float` validation of a SQLite number.
fn validate_float(
    value: &Value,
    field: &str,
    required: bool,
    errors: &mut Vec<FieldError>,
) -> Option<f64> {
    match encodings::lax_float(ValueRef::from(value)) {
        Ok(Some(float)) => Some(float),
        Ok(None) => {
            if required {
                errors.push(field_error(field, ErrorKind::FloatType));
            }
            None
        }
        Err(_) => {
            let kind = match value {
                Value::Text(_) => ErrorKind::FloatParsing,
                _ => ErrorKind::FloatType,
            };
            errors.push(field_error(field, kind));
            None
        }
    }
}

/// `_recording_to_out`: builds the output model, falling back to the legacy
/// `comment` column when the container is NULL (a row written by a pre-#28
/// binary after the column migration ran).
fn recording_to_out(row: LoadedRecording) -> Result<RecordingOut, ValidationError> {
    const MODEL: &str = "RecordingOut";
    let mut errors = Vec::new();
    if row.filename.is_none() {
        errors.push(field_error("filename", ErrorKind::StringType));
    }
    if row.recording_timestamp.is_none() {
        errors.push(field_error("recording_timestamp", ErrorKind::DatetimeType));
    }
    let metadata = match row.recording_metadata {
        Some(raw) if !raw.is_none() => match RecordingMetadata::validate(&raw) {
            Ok(metadata) => Some(metadata),
            Err(error) => {
                errors.extend(error.nested_in(MODEL, "metadata").errors);
                None
            }
        },
        _ => Some(RecordingMetadata::with_comment(row.comment.as_deref().unwrap_or(""))),
    };
    if row.should_process.is_none() {
        errors.push(field_error("should_process", ErrorKind::BoolType));
    }
    let timestamp_spread = validate_float(&row.timestamp_spread, "timestamp_spread", false, &mut errors);
    let duration = validate_float(&row.duration, "duration", false, &mut errors);
    match (row.filename, row.recording_timestamp, metadata, row.should_process) {
        (Some(filename), Some(recording_timestamp), Some(metadata), Some(should_process))
            if errors.is_empty() =>
        {
            Ok(RecordingOut {
                filename,
                recording_timestamp,
                metadata,
                config_file: row.config_file,
                should_process,
                timestamp_spread,
                duration,
            })
        }
        _ => Err(ValidationError { model: MODEL, errors }),
    }
}

fn photo_to_out(row: LoadedPhoto) -> Result<PhotoOut, ValidationError> {
    const MODEL: &str = "PhotoOut";
    let mut errors = Vec::new();
    for (value, field) in [
        (&row.filename, "filename"),
        (&row.original_filename, "original_filename"),
        (&row.saved_path, "saved_path"),
    ] {
        if value.is_none() {
            errors.push(field_error(field, ErrorKind::StringType));
        }
    }
    let file_size_mb = validate_float(&row.file_size_mb, "file_size_mb", true, &mut errors);
    if row.upload_timestamp.is_none() {
        errors.push(field_error("upload_timestamp", ErrorKind::DatetimeType));
    }
    match (
        row.filename,
        row.original_filename,
        row.saved_path,
        file_size_mb,
        row.upload_timestamp,
    ) {
        (
            Some(filename),
            Some(original_filename),
            Some(saved_path),
            Some(file_size_mb),
            Some(upload_timestamp),
        ) if errors.is_empty() => Ok(PhotoOut {
            filename,
            original_filename,
            saved_path,
            description: row.description,
            file_size_mb,
            upload_timestamp,
        }),
        _ => Err(ValidationError { model: MODEL, errors }),
    }
}

/// The `ORDER BY` list that reproduces the row order of Python's joined
/// eager load for one child table.
///
/// SQLAlchemy loads sessions, recordings and photos with one `LEFT OUTER
/// JOIN` query that has no `ORDER BY`. None of the join columns is indexed,
/// so SQLite answers each join with an *automatic covering index*: the join
/// column, then every other column the query reads in table order, then the
/// rowid. The children of one parent therefore come out sorted by their own
/// column values, not by id: sessions by date (then path, then FIN),
/// recordings by file name (then timestamp, ...), photos by file name. The
/// operator-visible order of `/prior_recordings` and `/recording_db` is this
/// order, so it is stated here explicitly instead of being left to the query
/// planner.
///
/// "Table order" is the order of the columns in the file, which for a
/// migrated legacy database differs from a new one (`duration` was added
/// before `recording_metadata`), hence the `PRAGMA` lookup. `id` is the
/// rowid and comes last; `columns` are the model's other columns.
fn joined_load_order(conn: &Connection, table: &str, columns: &[&str]) -> Result<String, RecDbError> {
    let mut order: Vec<String> = crate::migrations::column_names(conn, table)?
        .into_iter()
        .filter(|name| columns.contains(&name.as_str()))
        .map(|name| format!("\"{name}\""))
        .collect();
    order.push("id".to_owned());
    Ok(order.join(", "))
}

const SESSION_COLUMNS: [&str; 4] = ["session_date", "session_path", "participant_id", "fin"];
const RECORDING_COLUMNS: [&str; 9] = [
    "session_id",
    "filename",
    "recording_timestamp",
    "comment",
    "config_file",
    "should_process",
    "timestamp_spread",
    "recording_metadata",
    "duration",
];
const PHOTO_COLUMNS: [&str; 7] = [
    "session_id",
    "filename",
    "original_filename",
    "saved_path",
    "description",
    "file_size_mb",
    "upload_timestamp",
];

/// The three child queries of [`get_recordings`], prepared once per call.
struct ChildQueries<'conn> {
    sessions: rusqlite::Statement<'conn>,
    recordings: rusqlite::Statement<'conn>,
    photos: rusqlite::Statement<'conn>,
    imported: rusqlite::Statement<'conn>,
}

impl<'conn> ChildQueries<'conn> {
    fn prepare(conn: &'conn Connection) -> Result<Self, RecDbError> {
        Ok(ChildQueries {
            sessions: conn.prepare(&format!(
                "SELECT id, session_date, session_path FROM sessions \
                 WHERE participant_id = ?1 ORDER BY {}",
                joined_load_order(conn, "sessions", &SESSION_COLUMNS)?
            ))?,
            recordings: conn.prepare(&format!(
                "SELECT id, filename, recording_timestamp, comment, config_file, should_process, \
                 timestamp_spread, recording_metadata, duration \
                 FROM recordings WHERE session_id = ?1 ORDER BY {}",
                joined_load_order(conn, "recordings", &RECORDING_COLUMNS)?
            ))?,
            photos: conn.prepare(&format!(
                "SELECT id, filename, original_filename, saved_path, description, file_size_mb, \
                 upload_timestamp FROM photos WHERE session_id = ?1 ORDER BY {}",
                joined_load_order(conn, "photos", &PHOTO_COLUMNS)?
            ))?,
            imported: conn.prepare("SELECT 1 FROM imported WHERE session_id = ?1 LIMIT 1")?,
        })
    }

    fn load_recordings(&mut self, session_id: i64) -> Result<Vec<LoadedRecording>, RecDbError> {
        let mut rows = self.recordings.query([session_id])?;
        let mut loaded = Vec::new();
        while let Some(row) = rows.next()? {
            let origin = Origin {
                table: "recordings",
                row_id: row.get(0)?,
            };
            loaded.push(LoadedRecording {
                filename: origin.text(row, 1, "filename")?,
                recording_timestamp: origin.datetime(row, 2, "recording_timestamp")?,
                comment: origin.text(row, 3, "comment")?,
                config_file: origin.text(row, 4, "config_file")?,
                should_process: encodings::decode_bool(row.get_ref(5)?),
                timestamp_spread: row.get(6)?,
                recording_metadata: origin.json(row, 7, "recording_metadata")?,
                duration: row.get(8)?,
            });
        }
        Ok(loaded)
    }

    fn load_photos(&mut self, session_id: i64) -> Result<Vec<LoadedPhoto>, RecDbError> {
        let mut rows = self.photos.query([session_id])?;
        let mut loaded = Vec::new();
        while let Some(row) = rows.next()? {
            let origin = Origin {
                table: "photos",
                row_id: row.get(0)?,
            };
            loaded.push(LoadedPhoto {
                filename: origin.text(row, 1, "filename")?,
                original_filename: origin.text(row, 2, "original_filename")?,
                saved_path: origin.text(row, 3, "saved_path")?,
                description: origin.text(row, 4, "description")?,
                file_size_mb: row.get(5)?,
                upload_timestamp: origin.datetime(row, 6, "upload_timestamp")?,
            });
        }
        Ok(loaded)
    }

    fn load_sessions(&mut self, participant_id: i64) -> Result<Vec<LoadedSession>, RecDbError> {
        // Collect the session rows first: the statement cannot stay borrowed
        // while the other statements of `self` run.
        let mut heads = Vec::new();
        {
            let mut rows = self.sessions.query([participant_id])?;
            while let Some(row) = rows.next()? {
                let id: i64 = row.get(0)?;
                let origin = Origin {
                    table: "sessions",
                    row_id: id,
                };
                heads.push((
                    id,
                    origin.date(row, 1, "session_date")?,
                    origin.text(row, 2, "session_path")?,
                ));
            }
        }
        let mut loaded = Vec::with_capacity(heads.len());
        for (id, session_date, session_path) in heads {
            loaded.push(LoadedSession {
                session_date,
                session_path,
                recordings: self.load_recordings(id)?,
                photos: self.load_photos(id)?,
                imported: self.imported.exists([id])?,
            });
        }
        Ok(loaded)
    }
}

fn load_participants(
    conn: &Connection,
    participant_name: Option<&str>,
) -> Result<Vec<LoadedParticipant>, RecDbError> {
    // `if participant_name:` in Python: an empty name does not filter.
    let filter = participant_name.filter(|name| !name.is_empty());
    let mut children = ChildQueries::prepare(conn)?;
    let mut statement = conn
        .prepare("SELECT id, name FROM participants WHERE ?1 IS NULL OR name = ?1 ORDER BY id")?;
    let mut rows = statement.query([filter])?;
    let mut loaded = Vec::new();
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let origin = Origin {
            table: "participants",
            row_id: id,
        };
        loaded.push(LoadedParticipant {
            name: origin.text(row, 1, "name")?,
            sessions: children.load_sessions(id)?,
        });
    }
    Ok(loaded)
}

/// `get_recordings`: every participant (or only those named
/// `participant_name`) with their sessions, recordings and photos.
///
/// Participants come in row-id order. Their sessions, and each session's
/// recordings and photos, come in the order of Python's joined eager load,
/// which is by column value: sessions by date, recordings and photos by
/// file name (see `joined_load_order` in the source for the full rule).
///
/// With `filter_by_session_date`, sessions on other dates (and sessions
/// without a date) are left out; participants are still listed, with the
/// sessions that remain.
///
/// The read happens in one transaction, so it is a consistent snapshot even
/// while the Python bridge writes.
///
/// # Errors
///
/// * Any SQLite failure.
/// * [`RecDbError::Decode`] for a stored date, timestamp or JSON value that
///   cannot be decoded, anywhere in the selected participants' rows (Python
///   fails while loading them).
/// * [`RecDbError::Validation`] for a row that does not satisfy its output
///   model, e.g. a NULL `should_process` or a container whose `comment` is
///   not a string. Rows of sessions removed by the date filter are not
///   validated.
pub fn get_recordings(
    conn: &Connection,
    participant_name: Option<&str>,
    filter_by_session_date: Option<NaiveDate>,
) -> Result<Vec<ParticipantOut>, RecDbError> {
    // Phase 1: load and decode everything, as `query.all()` does.
    let loaded = {
        let tx = conn.unchecked_transaction()?;
        let loaded = load_participants(&tx, participant_name)?;
        tx.commit()?;
        loaded
    };

    // Phase 2: build the output models, in Python's order.
    let mut participants = Vec::with_capacity(loaded.len());
    for participant in loaded {
        let mut sessions = Vec::with_capacity(participant.sessions.len());
        for session in participant.sessions {
            if let Some(wanted) = filter_by_session_date {
                if session.session_date != Some(wanted) {
                    continue;
                }
            }
            let recordings = session
                .recordings
                .into_iter()
                .map(recording_to_out)
                .collect::<Result<Vec<_>, _>>()?;
            let photos = session
                .photos
                .into_iter()
                .map(photo_to_out)
                .collect::<Result<Vec<_>, _>>()?;
            let mut errors = Vec::new();
            if session.session_date.is_none() {
                errors.push(field_error("session_date", ErrorKind::DateType));
            }
            if session.session_path.is_none() {
                errors.push(field_error("session_path", ErrorKind::StringType));
            }
            match (session.session_date, session.session_path) {
                (Some(session_date), Some(session_path)) => sessions.push(SessionOut {
                    session_date,
                    session_path,
                    recordings,
                    photos,
                    imported: session.imported,
                }),
                _ => {
                    return Err(RecDbError::Validation(ValidationError {
                        model: "SessionOut",
                        errors,
                    }))
                }
            }
        }
        let name = participant.name.ok_or_else(|| {
            RecDbError::Validation(ValidationError::single(
                "ParticipantOut",
                "name",
                ErrorKind::StringType,
            ))
        })?;
        participants.push(ParticipantOut { name, sessions });
    }
    Ok(participants)
}

/// `get_recordings(..., order_by_date=True)`: flattens the participants'
/// sessions and sorts them by date (stable, so equal dates keep their
/// order). Returns the sessions and, in parallel, the participant names.
///
/// # Errors
///
/// [`RecDbError::Value`] when there is no session at all: Python's
/// `zip(*[])` unpacking raises `ValueError` there.
pub fn sessions_by_date(
    participants: Vec<ParticipantOut>,
) -> Result<(Vec<SessionOut>, Vec<String>), RecDbError> {
    let mut pairs: Vec<(SessionOut, String)> = participants
        .into_iter()
        .flat_map(|participant| {
            let name = participant.name;
            participant
                .sessions
                .into_iter()
                .map(move |session| (session, name.clone()))
        })
        .collect();
    if pairs.is_empty() {
        return Err(RecDbError::Value(
            "not enough values to unpack (expected 2, got 0)".to_owned(),
        ));
    }
    pairs.sort_by_key(|(session, _)| session.session_date);
    Ok(pairs.into_iter().unzip())
}

// ---------------------------------------------------------------------------
// Updates
// ---------------------------------------------------------------------------

/// The id of the first recording with this file name that belongs to a
/// participant with this name.
fn find_recording(
    tx: &Transaction<'_>,
    participant_name: &str,
    filename: &str,
) -> Result<Option<i64>, RecDbError> {
    Ok(tx
        .query_row(
            "SELECT recordings.id FROM recordings \
             JOIN sessions ON sessions.id = recordings.session_id \
             JOIN participants ON participants.id = sessions.participant_id \
             WHERE participants.name = ?1 AND recordings.filename = ?2 \
             ORDER BY recordings.id LIMIT 1",
            (participant_name, filename),
            |row| row.get(0),
        )
        .optional()?)
}

fn not_found(participant_name: &str, filename: &str) -> RecDbError {
    RecDbError::NotFound(format!(
        "Recording not found: participant={participant_name}, filename={filename}"
    ))
}

/// `modify_recording_entry`: replaces a recording's metadata container
/// wholesale (unknown keys included, so clients round-trip them) and its
/// `should_process` flag. `duration` and `timestamp_spread` are
/// server-computed and never changed here.
///
/// # Errors
///
/// [`RecDbError::NotFound`] (`ValueError`, HTTP 404) when the participant has
/// no recording with this file name; any SQLite failure.
pub fn modify_recording_entry(
    conn: &mut Connection,
    participant_name: &str,
    filename: &str,
    metadata: &RecordingMetadata,
    should_process: bool,
) -> Result<(), RecDbError> {
    let container = encodings::encode_json(&metadata.model_dump())?;
    let (_turn, tx) = begin_write(conn)?;
    let id = find_recording(&tx, participant_name, filename)?
        .ok_or_else(|| not_found(participant_name, filename))?;
    tx.execute(
        "UPDATE recordings SET recording_metadata = ?1, should_process = ?2 WHERE id = ?3",
        (container, encodings::encode_bool(should_process), id),
    )?;
    tx.commit()?;
    Ok(())
}

/// `os.path.dirname` for POSIX paths.
fn posix_dirname(path: &str) -> &str {
    let head = &path[..path.rfind('/').map_or(0, |slash| slash + 1)];
    if head.bytes().all(|byte| byte == b'/') {
        head
    } else {
        head.trim_end_matches('/')
    }
}

/// `rename_recording_entry`: renames a recording in the database and, if it
/// exists, the path of that name on disk.
///
/// Only the last path component may change. Recording paths are stored
/// relative to the server's working directory; `fs_root` is that directory
/// (an empty path means the process working directory, as in Python).
///
/// The checks run in Python's order, and as in Python the path on disk is
/// renamed before the database row is updated.
///
/// # Errors
///
/// * [`RecDbError::InvalidFilename`] (`ValueError`, HTTP 404): `new_filename`
///   is absolute, contains a `..` component, or is in another directory.
/// * [`RecDbError::NotFound`] (`ValueError`, HTTP 404): no such recording.
/// * [`RecDbError::AlreadyExists`] (`FileExistsError`, HTTP 409): a recording
///   named `new_filename` exists, or that path exists on disk.
/// * [`RecDbError::Io`] (`OSError`): the rename on disk failed.
/// * Any SQLite failure.
pub fn rename_recording_entry(
    conn: &mut Connection,
    fs_root: &Path,
    participant_name: &str,
    old_filename: &str,
    new_filename: &str,
) -> Result<(), RecDbError> {
    if new_filename.starts_with('/') {
        return Err(RecDbError::InvalidFilename(
            "new_filename must not be an absolute path".to_owned(),
        ));
    }
    if new_filename.split('/').any(|part| part == "..") {
        return Err(RecDbError::InvalidFilename(
            "new_filename must not contain '..' path segments".to_owned(),
        ));
    }
    if posix_dirname(new_filename) != posix_dirname(old_filename) {
        return Err(RecDbError::InvalidFilename(
            "new_filename must be in the same directory as the original recording".to_owned(),
        ));
    }

    let (_turn, tx) = begin_write(conn)?;
    let id = find_recording(&tx, participant_name, old_filename)?
        .ok_or_else(|| not_found(participant_name, old_filename))?;

    let collision: Option<i64> = tx
        .query_row(
            "SELECT id FROM recordings WHERE filename = ?1 ORDER BY id LIMIT 1",
            [new_filename],
            |row| row.get(0),
        )
        .optional()?;
    if collision.is_some() {
        return Err(RecDbError::AlreadyExists(format!(
            "A recording with filename '{new_filename}' already exists in the database"
        )));
    }
    // `os.path.exists("")` is false, while joining an empty name to the root
    // would test the root itself.
    let exists = |name: &str| !name.is_empty() && fs_root.join(name).exists();
    if exists(new_filename) {
        return Err(RecDbError::AlreadyExists(format!(
            "Path already exists on disk: {new_filename}"
        )));
    }
    if exists(old_filename) {
        // An empty target makes `rename` fail with ENOENT, as `os.rename(old, "")` does.
        let target = if new_filename.is_empty() {
            std::path::PathBuf::new()
        } else {
            fs_root.join(new_filename)
        };
        std::fs::rename(fs_root.join(old_filename), target).map_err(|source| RecDbError::Io {
            context: format!("renaming '{old_filename}' -> '{new_filename}'"),
            source,
        })?;
    }

    tx.execute("UPDATE recordings SET filename = ?1 WHERE id = ?2", (new_filename, id))?;
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirname_matches_posixpath() {
        assert_eq!(posix_dirname("data/p1/20260102/trial"), "data/p1/20260102");
        assert_eq!(posix_dirname("trial"), "");
        assert_eq!(posix_dirname("/trial"), "/");
        assert_eq!(posix_dirname("//trial"), "//");
        assert_eq!(posix_dirname("a//b"), "a");
        assert_eq!(posix_dirname("a/"), "a");
        assert_eq!(posix_dirname(""), "");
    }
}
