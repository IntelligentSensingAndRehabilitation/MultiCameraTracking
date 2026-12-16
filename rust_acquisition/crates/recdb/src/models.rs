//! Input and output models of the recording database: the Rust counterparts
//! of the pydantic models in `recording_db.py`.
//!
//! * Inputs: [`NewRecording`] and [`NewPhoto`] carry the arguments of
//!   `add_recording` and `add_photo`.
//! * Outputs: [`ParticipantOut`] → [`SessionOut`] → [`RecordingOut`] /
//!   [`PhotoOut`], [`ParticipantByFinOut`], and the per-recording
//!   [`RecordingMetadata`] container (#28).
//!
//! Every output model has a `to_wire` method that returns the value FastAPI
//! serializes for it (`model_dump(mode="json", by_alias=True)`): field order
//! as declared, dates and datetimes as ISO strings, `None` fields present.
//! Serialize that value with `pycompat::pyjson::Profile::COMPACT_STRICT` to
//! get the REST body bytes. A NaN or infinite float makes that serialization
//! fail, as it makes the Python route fail.
//!
//! [`RecordingMetadata::validate`] is pydantic's lax-mode validation of the
//! container, used both for JSON read from the database and for request
//! bodies.

use std::fmt;

use chrono::{NaiveDate, NaiveDateTime};
use pycompat::isoformat;
use pycompat::pyjson::{PyStr, PyValue};

use crate::encodings;

// ---------------------------------------------------------------------------
// Validation errors
// ---------------------------------------------------------------------------

/// The pydantic error types the recording models can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// `string_type`.
    StringType,
    /// `float_type`.
    FloatType,
    /// `float_parsing`.
    FloatParsing,
    /// `string_unicode`: a string holding a lone surrogate, as a container
    /// key or where a number was to be parsed from it.
    StringUnicode,
    /// `bool_type`.
    BoolType,
    /// `date_type`.
    DateType,
    /// `datetime_type`.
    DatetimeType,
    /// `model_type`: the container is not a JSON object.
    ModelType,
    /// `invalid_key`: a non-string key in the container.
    InvalidKey,
}

impl ErrorKind {
    /// pydantic's `type` field of the error.
    #[must_use]
    pub fn type_name(self) -> &'static str {
        match self {
            ErrorKind::StringType => "string_type",
            ErrorKind::FloatType => "float_type",
            ErrorKind::FloatParsing => "float_parsing",
            ErrorKind::StringUnicode => "string_unicode",
            ErrorKind::BoolType => "bool_type",
            ErrorKind::DateType => "date_type",
            ErrorKind::DatetimeType => "datetime_type",
            ErrorKind::ModelType => "model_type",
            ErrorKind::InvalidKey => "invalid_key",
        }
    }

    /// pydantic's `msg` field of the error.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            ErrorKind::StringType => "Input should be a valid string",
            ErrorKind::FloatType => "Input should be a valid number",
            ErrorKind::FloatParsing => {
                "Input should be a valid number, unable to parse string as a number"
            }
            ErrorKind::StringUnicode => {
                "Input should be a valid string, unable to parse raw data as a unicode string"
            }
            ErrorKind::BoolType => "Input should be a valid boolean",
            ErrorKind::DateType => "Input should be a valid date",
            ErrorKind::DatetimeType => "Input should be a valid datetime",
            ErrorKind::ModelType => {
                "Input should be a valid dictionary or instance of RecordingMetadata"
            }
            ErrorKind::InvalidKey => "Keys should be strings",
        }
    }
}

/// One entry of a pydantic `ValidationError`.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldError {
    /// pydantic's `loc`: the path to the offending value. Empty for an error
    /// on the model itself.
    pub loc: Vec<PyValue>,
    /// The error type.
    pub kind: ErrorKind,
    /// pydantic's `input`: the offending value.
    pub input: PyValue,
}

/// A pydantic `ValidationError`: a model could not be built from its input.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidationError {
    /// The model's class name (pydantic's error title).
    pub model: &'static str,
    /// The errors, in pydantic's order (declared field order).
    pub errors: Vec<FieldError>,
}

impl ValidationError {
    pub(crate) fn single(model: &'static str, field: &str, kind: ErrorKind) -> Self {
        ValidationError {
            model,
            errors: vec![FieldError {
                loc: vec![PyValue::from(field)],
                kind,
                input: PyValue::None,
            }],
        }
    }

    /// Returns the same errors with `prefix` put in front of every `loc`, as
    /// pydantic does for a model nested in a field.
    #[must_use]
    pub fn nested_in(mut self, model: &'static str, prefix: &str) -> Self {
        self.model = model;
        for error in &mut self.errors {
            error.loc.insert(0, PyValue::from(prefix));
        }
        self
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.errors.len();
        let plural = if count == 1 { "" } else { "s" };
        write!(f, "{count} validation error{plural} for {}", self.model)?;
        for error in &self.errors {
            let loc = error
                .loc
                .iter()
                .map(|part| part.py_str().map_or_else(String::new, |s| s.to_string_lossy()))
                .collect::<Vec<_>>()
                .join(".");
            write!(f, "; {loc}: {} [type={}]", error.kind.message(), error.kind.type_name())?;
        }
        Ok(())
    }
}

impl std::error::Error for ValidationError {}

// ---------------------------------------------------------------------------
// RecordingMetadata
// ---------------------------------------------------------------------------

/// Wire and storage key of the walk-test time.
pub const TEN_MWT_KEY: &str = "10mwt_time";
/// The Python field name, also accepted on input (`populate_by_name`).
const TEN_MWT_FIELD: &str = "ten_mwt_time";
const COMMENT_KEY: &str = "comment";

/// Per-recording metadata container (#28): `{"comment": str, "10mwt_time":
/// float | null, ...}`.
///
/// Unknown keys are kept in [`RecordingMetadata::extra`] and written back
/// unchanged (pydantic `extra="allow"`), so elements added by newer clients
/// survive a round trip.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingMetadata {
    /// Free-text comment. A Python `str`, so it can hold a lone surrogate
    /// that came from a `\udXXX` JSON escape.
    pub comment: PyStr,
    /// Ten-metre walk-test time in seconds (`"10mwt_time"`).
    pub ten_mwt_time: Option<f64>,
    /// Every other key, in input order.
    pub extra: Vec<(String, PyValue)>,
}

impl Default for RecordingMetadata {
    /// `RecordingMetadata()`: an empty comment, no time, no unknown keys.
    fn default() -> Self {
        RecordingMetadata {
            comment: PyStr::from(""),
            ten_mwt_time: None,
            extra: Vec::new(),
        }
    }
}

impl RecordingMetadata {
    /// A container holding only a comment.
    #[must_use]
    pub fn with_comment(comment: &str) -> Self {
        RecordingMetadata {
            comment: PyStr::from(comment),
            ..RecordingMetadata::default()
        }
    }

    /// The comment as a Rust string (lone surrogates become U+FFFD).
    #[must_use]
    pub fn comment_lossy(&self) -> String {
        self.comment.to_string_lossy()
    }

    /// `RecordingMetadata.model_validate(raw)`: pydantic's lax validation.
    ///
    /// * `comment` must be a string; it defaults to `""`.
    /// * `10mwt_time` (or, if that key is absent, `ten_mwt_time`) may be
    ///   null, a number, a bool, or a string holding a number; it defaults to
    ///   null. When both keys are present the alias wins and `ten_mwt_time`
    ///   is kept as an unknown key.
    /// * Every other key is kept as is.
    /// * A key holding a lone surrogate fails the whole container
    ///   (`string_unicode`, empty `loc`).
    ///
    /// # Errors
    ///
    /// A [`ValidationError`] listing every offending field, as pydantic does.
    pub fn validate(raw: &PyValue) -> Result<Self, ValidationError> {
        const MODEL: &str = "RecordingMetadata";
        let model_error = |kind| ValidationError {
            model: MODEL,
            errors: vec![FieldError {
                loc: Vec::new(),
                kind,
                input: raw.clone(),
            }],
        };
        let Some(pairs) = raw.as_dict() else {
            return Err(model_error(ErrorKind::ModelType));
        };
        // A key that is not valid Unicode (a lone surrogate from a `\udXXX`
        // escape) fails the whole model at once, before any field error.
        if pairs
            .iter()
            .any(|(key, _)| key.as_pystr().is_some_and(|text| text.as_str().is_none()))
        {
            return Err(model_error(ErrorKind::StringUnicode));
        }
        let has_alias = pairs.iter().any(|(key, _)| key.as_str() == Some(TEN_MWT_KEY));
        let time_key = if has_alias { TEN_MWT_KEY } else { TEN_MWT_FIELD };

        let mut metadata = RecordingMetadata::default();
        let mut comment_error = None;
        let mut time_error = None;
        let mut key_errors = Vec::new();
        for (key, value) in pairs {
            let Some(key_text) = key.as_str() else {
                key_errors.push(FieldError {
                    loc: vec![key.clone()],
                    kind: ErrorKind::InvalidKey,
                    input: key.clone(),
                });
                continue;
            };
            let fail = |kind| FieldError {
                loc: vec![key.clone()],
                kind,
                input: value.clone(),
            };
            if key_text == COMMENT_KEY {
                match value.as_pystr() {
                    Some(text) => metadata.comment = text.clone(),
                    None => comment_error = Some(fail(ErrorKind::StringType)),
                }
            } else if key_text == time_key {
                match lax_optional_float(value) {
                    Ok(time) => metadata.ten_mwt_time = time,
                    Err(kind) => time_error = Some(fail(kind)),
                }
            } else {
                metadata.extra.push((key_text.to_owned(), value.clone()));
            }
        }
        let errors: Vec<FieldError> = comment_error
            .into_iter()
            .chain(time_error)
            .chain(key_errors)
            .collect();
        if errors.is_empty() {
            Ok(metadata)
        } else {
            Err(ValidationError { model: MODEL, errors })
        }
    }

    /// `model_dump(by_alias=True)`: `comment`, `10mwt_time` (null when unset),
    /// then the unknown keys in input order. This is both the value stored in
    /// `recordings.recording_metadata` and the wire value.
    #[must_use]
    pub fn model_dump(&self) -> PyValue {
        let mut pairs = Vec::with_capacity(2 + self.extra.len());
        pairs.push((PyValue::from(COMMENT_KEY), PyValue::Str(self.comment.clone())));
        pairs.push((
            PyValue::from(TEN_MWT_KEY),
            self.ten_mwt_time.map_or(PyValue::None, PyValue::Float),
        ));
        for (key, value) in &self.extra {
            pairs.push((PyValue::from(key.as_str()), value.clone()));
        }
        PyValue::Dict(pairs)
    }
}

/// pydantic's lax validation of an `Optional[float]` field.
fn lax_optional_float(value: &PyValue) -> Result<Option<f64>, ErrorKind> {
    match value {
        PyValue::None => Ok(None),
        PyValue::Bool(flag) => Ok(Some(if *flag { 1.0 } else { 0.0 })),
        PyValue::Float(float) => Ok(Some(*float)),
        PyValue::Int(int) => encodings::int_to_float(int)
            .map(Some)
            .ok_or(ErrorKind::FloatType),
        PyValue::Str(text) => encodings::lax_float_from_str(
            text.as_str().ok_or(ErrorKind::StringUnicode)?,
        )
        .map(Some)
        .ok_or(ErrorKind::FloatParsing),
        PyValue::List(_) | PyValue::Dict(_) => Err(ErrorKind::FloatType),
    }
}

// ---------------------------------------------------------------------------
// Output models
// ---------------------------------------------------------------------------

fn opt_str(value: Option<&str>) -> PyValue {
    value.map_or(PyValue::None, PyValue::from)
}

fn opt_float(value: Option<f64>) -> PyValue {
    value.map_or(PyValue::None, PyValue::Float)
}

/// One recording of a session (`RecordingOut`).
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingOut {
    /// Recording base path, relative to the server's working directory
    /// (`data/{participant}/{date}/{name}_{timestamp}`).
    pub filename: String,
    /// When the recording started (naive local time).
    pub recording_timestamp: NaiveDateTime,
    /// The metadata container.
    pub metadata: RecordingMetadata,
    /// Camera configuration file name.
    pub config_file: Option<String>,
    /// Whether the recording is to be pushed to the processing pipeline.
    pub should_process: bool,
    /// Worst cross-camera timestamp spread in milliseconds, `-1` if unknown.
    pub timestamp_spread: Option<f64>,
    /// Duration in seconds; `None` for rows written before #25.
    pub duration: Option<f64>,
}

impl RecordingOut {
    /// The value FastAPI serializes for this model.
    #[must_use]
    pub fn to_wire(&self) -> PyValue {
        PyValue::Dict(vec![
            (PyValue::from("filename"), PyValue::from(self.filename.as_str())),
            (
                PyValue::from("recording_timestamp"),
                PyValue::from(isoformat::isoformat(&self.recording_timestamp)),
            ),
            (PyValue::from("metadata"), self.metadata.model_dump()),
            (PyValue::from("config_file"), opt_str(self.config_file.as_deref())),
            (PyValue::from("should_process"), PyValue::Bool(self.should_process)),
            (PyValue::from("timestamp_spread"), opt_float(self.timestamp_spread)),
            (PyValue::from("duration"), opt_float(self.duration)),
        ])
    }
}

/// One uploaded participant photo of a session (`PhotoOut`).
#[derive(Clone, Debug, PartialEq)]
pub struct PhotoOut {
    /// Sanitised file name the photo was saved under.
    pub filename: String,
    /// File name as uploaded.
    pub original_filename: String,
    /// Path of the saved file.
    pub saved_path: String,
    /// Optional operator description.
    pub description: Option<String>,
    /// File size in megabytes.
    pub file_size_mb: f64,
    /// Upload time (naive local time).
    pub upload_timestamp: NaiveDateTime,
}

impl PhotoOut {
    /// The value FastAPI serializes for this model.
    #[must_use]
    pub fn to_wire(&self) -> PyValue {
        PyValue::Dict(vec![
            (PyValue::from("filename"), PyValue::from(self.filename.as_str())),
            (
                PyValue::from("original_filename"),
                PyValue::from(self.original_filename.as_str()),
            ),
            (PyValue::from("saved_path"), PyValue::from(self.saved_path.as_str())),
            (PyValue::from("description"), opt_str(self.description.as_deref())),
            (PyValue::from("file_size_mb"), PyValue::Float(self.file_size_mb)),
            (
                PyValue::from("upload_timestamp"),
                PyValue::from(isoformat::isoformat(&self.upload_timestamp)),
            ),
        ])
    }
}

/// One session of a participant (`SessionOut`).
#[derive(Clone, Debug, PartialEq)]
pub struct SessionOut {
    /// The session's date.
    pub session_date: NaiveDate,
    /// The session directory, relative to the server's working directory.
    pub session_path: String,
    /// Recordings in insertion order.
    pub recordings: Vec<RecordingOut>,
    /// Photos in insertion order.
    pub photos: Vec<PhotoOut>,
    /// Whether the session has been pushed to DataJoint (a row in `imported`).
    pub imported: bool,
}

impl SessionOut {
    /// The value FastAPI serializes for this model.
    #[must_use]
    pub fn to_wire(&self) -> PyValue {
        PyValue::Dict(vec![
            (
                PyValue::from("session_date"),
                PyValue::from(isoformat::date_isoformat(self.session_date)),
            ),
            (PyValue::from("session_path"), PyValue::from(self.session_path.as_str())),
            (
                PyValue::from("recordings"),
                PyValue::List(self.recordings.iter().map(RecordingOut::to_wire).collect()),
            ),
            (
                PyValue::from("photos"),
                PyValue::List(self.photos.iter().map(PhotoOut::to_wire).collect()),
            ),
            (PyValue::from("imported"), PyValue::Bool(self.imported)),
        ])
    }
}

/// A participant with all of their sessions (`ParticipantOut`).
#[derive(Clone, Debug, PartialEq)]
pub struct ParticipantOut {
    /// Participant identifier as entered by the operator.
    pub name: String,
    /// Sessions in insertion order.
    pub sessions: Vec<SessionOut>,
}

impl ParticipantOut {
    /// The value FastAPI serializes for this model.
    #[must_use]
    pub fn to_wire(&self) -> PyValue {
        PyValue::Dict(vec![
            (PyValue::from("name"), PyValue::from(self.name.as_str())),
            (
                PyValue::from("sessions"),
                PyValue::List(self.sessions.iter().map(SessionOut::to_wire).collect()),
            ),
        ])
    }

    /// The wire value of `List[ParticipantOut]` (`GET /recording_db`).
    #[must_use]
    pub fn list_to_wire(participants: &[ParticipantOut]) -> PyValue {
        PyValue::List(participants.iter().map(ParticipantOut::to_wire).collect())
    }
}

/// The participant a FIN was most recently recorded against (#51).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParticipantByFinOut {
    /// Participant identifier as originally submitted.
    pub participant_name: String,
    /// Date of the session that carries the FIN.
    pub session_date: NaiveDate,
}

impl ParticipantByFinOut {
    /// The value FastAPI serializes for this model.
    #[must_use]
    pub fn to_wire(&self) -> PyValue {
        PyValue::Dict(vec![
            (
                PyValue::from("participant_name"),
                PyValue::from(self.participant_name.as_str()),
            ),
            (
                PyValue::from("session_date"),
                PyValue::from(isoformat::date_isoformat(self.session_date)),
            ),
        ])
    }
}

/// A row of the `sessions` table, as returned by `store_fin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionRow {
    /// `sessions.id`.
    pub id: i64,
    /// `sessions.participant_id`.
    pub participant_id: i64,
    /// `sessions.session_date`.
    pub session_date: NaiveDate,
    /// `sessions.session_path`.
    pub session_path: Option<String>,
    /// `sessions.fin`.
    pub fin: Option<String>,
}

// ---------------------------------------------------------------------------
// Input models
// ---------------------------------------------------------------------------

/// The arguments of `add_recording`.
#[derive(Clone, Debug, PartialEq)]
pub struct NewRecording {
    /// Participant identifier; the participant row is created if missing.
    pub participant_name: String,
    /// Session date; the session row is created if missing.
    pub session_date: NaiveDate,
    /// Session directory, stored only when the session row is created.
    pub session_path: String,
    /// Recording base path.
    pub filename: String,
    /// When the recording started.
    pub recording_timestamp: NaiveDateTime,
    /// Camera configuration file name.
    pub config_file: Option<String>,
    /// Operator comment; stored as `{"comment": comment or ""}` in
    /// `recording_metadata`. The legacy `comment` column stays NULL.
    pub comment: Option<String>,
    /// Python's default is `True`.
    pub should_process: bool,
    /// Bound as a float; the column's INTEGER affinity stores integral
    /// values as integers.
    pub timestamp_spread: Option<f64>,
    /// Duration in seconds.
    pub duration: Option<f64>,
}

/// The arguments of `add_photo`.
#[derive(Clone, Debug, PartialEq)]
pub struct NewPhoto {
    /// Participant identifier; the participant row is created if missing.
    pub participant_name: String,
    /// Session date; the session row is created if missing.
    pub session_date: NaiveDate,
    /// Session directory, stored only when the session row is created.
    pub session_path: String,
    /// Sanitised file name the photo was saved under.
    pub filename: String,
    /// File name as uploaded.
    pub original_filename: String,
    /// Path of the saved file.
    pub saved_path: String,
    /// File size in megabytes.
    pub file_size_mb: f64,
    /// Upload time.
    pub upload_timestamp: NaiveDateTime,
    /// Optional operator description.
    pub description: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use pycompat::pyjson::{dumps, loads, Profile};

    fn validate(json: &str) -> Result<String, ValidationError> {
        let metadata = RecordingMetadata::validate(&loads(json).unwrap())?;
        Ok(dumps(&metadata.model_dump(), &Profile::SIDECAR).unwrap())
    }

    #[test]
    fn defaults_alias_and_extras() {
        assert_eq!(validate("{}").unwrap(), r#"{"comment": "", "10mwt_time": null}"#);
        assert_eq!(
            validate(r#"{"comment": "a", "ten_mwt_time": 3}"#).unwrap(),
            r#"{"comment": "a", "10mwt_time": 3.0}"#
        );
        assert_eq!(
            validate(r#"{"10mwt_time": "12.5", "ten_mwt_time": 4, "z": [1, {"a": null}]}"#)
                .unwrap(),
            r#"{"comment": "", "10mwt_time": 12.5, "ten_mwt_time": 4, "z": [1, {"a": null}]}"#
        );
        assert_eq!(
            validate(r#"{"10mwt_time": true}"#).unwrap(),
            r#"{"comment": "", "10mwt_time": 1.0}"#
        );
    }

    #[test]
    fn errors_are_collected_in_field_order() {
        let error = validate(r#"{"ten_mwt_time": "x", "comment": 3}"#).unwrap_err();
        let kinds: Vec<_> = error.errors.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, [ErrorKind::StringType, ErrorKind::FloatParsing]);
        assert_eq!(error.errors[1].loc, [PyValue::from("ten_mwt_time")]);
        let error = validate("[]").unwrap_err();
        assert_eq!(error.errors[0].kind, ErrorKind::ModelType);
        assert!(error.errors[0].loc.is_empty());
    }
}
