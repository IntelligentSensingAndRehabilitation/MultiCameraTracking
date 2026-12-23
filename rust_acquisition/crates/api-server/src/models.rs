//! The request and response models of `fastapi.py` (plan §7.10, Appendix B).
//!
//! Request models implement [`BodyModel`]: their fields are read with
//! Pydantic's lax coercions ([`crate::extract`]) and every error is reported
//! in Pydantic's form. Integers stay arbitrary-precision ([`PyInt`]): Python
//! accepts and echoes integers of any size (`/select_camera`).
//!
//! `to_py` is `model_dump()` by field name: serialized in the
//! `rest-pydantic` profile it is `model_dump_json()`.

use chrono::NaiveDate;
use pycompat::pyjson::{PyInt, PyValue};

use crate::errors::ApiError;
use crate::extract::{lax_float, BodyModel, FieldReader, Input};
use crate::state::Session;
use crate::wire::{date_iso, Profile, PyDateTime};

fn opt_str(value: &Option<String>) -> PyValue {
    value.as_deref().map_or(PyValue::None, PyValue::str)
}

fn opt_float(value: Option<f64>) -> PyValue {
    value.map_or(PyValue::None, PyValue::Float)
}

/// `NewTrialData` (`fa:566`): the body of `POST /new_trial`.
#[derive(Debug, Clone, PartialEq)]
pub struct NewTrialData {
    /// Directory under the session path.
    pub recording_dir: String,
    /// Base file name of the trial.
    pub recording_filename: String,
    /// Operator comment.
    pub comment: String,
    /// Frame limit.
    pub max_frames: PyInt,
    /// Default 1.
    pub diagnostics_level: PyInt,
    /// Default `true`.
    pub frame_skip_recovery: bool,
}

impl BodyModel for NewTrialData {
    const NAME: &'static str = "NewTrialData";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        let recording_dir = f.req_str("recording_dir");
        let recording_filename = f.req_str("recording_filename");
        let comment = f.req_str("comment");
        let max_frames = f.req_int("max_frames");
        let diagnostics_level = f.int_or("diagnostics_level", 1);
        let frame_skip_recovery = f.bool_or("frame_skip_recovery", true);
        Some(Self {
            recording_dir: recording_dir?,
            recording_filename: recording_filename?,
            comment: comment?,
            max_frames: max_frames?,
            diagnostics_level: diagnostics_level?,
            frame_skip_recovery: frame_skip_recovery?,
        })
    }
}

impl NewTrialData {
    /// `model_dump()`.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([
            ("recording_dir", PyValue::str(self.recording_dir.as_str())),
            (
                "recording_filename",
                PyValue::str(self.recording_filename.as_str()),
            ),
            ("comment", PyValue::str(self.comment.as_str())),
            ("max_frames", PyValue::Int(self.max_frames.clone())),
            (
                "diagnostics_level",
                PyValue::Int(self.diagnostics_level.clone()),
            ),
            (
                "frame_skip_recovery",
                PyValue::Bool(self.frame_skip_recovery),
            ),
        ])
    }
}

/// `PreviewData` (`fa:575`): the body of `POST /preview`.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewData {
    /// Frame limit.
    pub max_frames: PyInt,
}

impl BodyModel for PreviewData {
    const NAME: &'static str = "PreviewData";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        Some(Self {
            max_frames: f.req_int("max_frames")?,
        })
    }
}

impl PreviewData {
    /// `model_dump()`.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([("max_frames", PyValue::Int(self.max_frames.clone()))])
    }
}

/// `ConfigFileData` (`fa:579`): the body of `POST /current_config`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigFileData {
    /// Config file name under `CONFIG_PATH`.
    pub config: String,
}

impl BodyModel for ConfigFileData {
    const NAME: &'static str = "ConfigFileData";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        Some(Self {
            config: f.req_str("config")?,
        })
    }
}

impl ConfigFileData {
    /// `model_dump()`.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([("config", PyValue::str(self.config.as_str()))])
    }
}

/// `RecordingMetadata` (`recording_db.py`): `extra="allow"`,
/// `populate_by_name=True`; `ten_mwt_time` is sent as `10mwt_time`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RecordingMetadata {
    /// Default `""`.
    pub comment: String,
    /// Wire name `10mwt_time`.
    pub ten_mwt_time: Option<f64>,
    /// Unknown keys, in the client's order, values untouched (clients
    /// round-trip them, #28).
    pub extra: Vec<(PyValue, PyValue)>,
}

impl RecordingMetadata {
    /// The wire alias of `ten_mwt_time`.
    pub const TEN_MWT_ALIAS: &'static str = "10mwt_time";
}

impl BodyModel for RecordingMetadata {
    const NAME: &'static str = "RecordingMetadata";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        let comment = f.str_or("comment", "");
        let ten_mwt_time = f.opt_float_aliased(Self::TEN_MWT_ALIAS, "ten_mwt_time");
        let object = f.object();
        // The key that populated ten_mwt_time is consumed; the alias wins.
        let consumed = if object.get(Self::TEN_MWT_ALIAS).is_some() {
            Self::TEN_MWT_ALIAS
        } else {
            "ten_mwt_time"
        };
        let extra = object
            .as_dict()
            .map(|pairs| {
                pairs
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), Some(key) if key == "comment" || key == consumed))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            comment: comment?,
            ten_mwt_time: ten_mwt_time?,
            extra,
        })
    }
}

impl RecordingMetadata {
    /// `model_dump()` (`by_alias` chooses `10mwt_time` over `ten_mwt_time`):
    /// declared fields, then the extras.
    pub fn to_py(&self, by_alias: bool) -> PyValue {
        let key = if by_alias {
            Self::TEN_MWT_ALIAS
        } else {
            "ten_mwt_time"
        };
        let mut pairs = vec![
            (PyValue::str("comment"), PyValue::str(self.comment.as_str())),
            (PyValue::str(key), opt_float(self.ten_mwt_time)),
        ];
        pairs.extend(self.extra.iter().cloned());
        PyValue::Dict(pairs)
    }
}

/// `PriorRecordings` (`fa:583`): a recording row; the body of
/// `/update_recording` and `/calibrate`, and the item of `/prior_recordings`.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorRecordings {
    /// Participant name.
    pub participant: String,
    /// Recording path stem.
    pub filename: String,
    /// When the recording started.
    pub recording_timestamp: PyDateTime,
    /// Comment, 10 m walk time and client-defined keys.
    pub metadata: RecordingMetadata,
    /// Camera config file name.
    pub config_file: String,
    /// Whether the session pipeline should process it.
    pub should_process: bool,
    /// Timestamp spread in ms.
    pub timestamp_spread: f64,
    /// Seconds; server-computed.
    pub duration: Option<f64>,
}

impl BodyModel for PriorRecordings {
    const NAME: &'static str = "PriorRecordings";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        let participant = f.req_str("participant");
        let filename = f.req_str("filename");
        let recording_timestamp = f.req_datetime("recording_timestamp");
        let metadata = f.nested_or_default::<RecordingMetadata>("metadata");
        let config_file = f.req_str("config_file");
        let should_process = f.req_bool("should_process");
        let timestamp_spread = f.req_float("timestamp_spread");
        let duration = f.opt_float("duration");
        Some(Self {
            participant: participant?,
            filename: filename?,
            recording_timestamp: recording_timestamp?,
            metadata: metadata?,
            config_file: config_file?,
            should_process: should_process?,
            timestamp_spread: timestamp_spread?,
            duration: duration?,
        })
    }
}

impl PriorRecordings {
    /// `model_dump()` with datetimes rendered for `profile`.
    pub fn to_py(&self, profile: Profile, by_alias: bool) -> PyValue {
        PyValue::dict([
            ("participant", PyValue::str(self.participant.as_str())),
            ("filename", PyValue::str(self.filename.as_str())),
            (
                "recording_timestamp",
                PyValue::str(self.recording_timestamp.to_wire(profile)),
            ),
            ("metadata", self.metadata.to_py(by_alias)),
            ("config_file", PyValue::str(self.config_file.as_str())),
            ("should_process", PyValue::Bool(self.should_process)),
            ("timestamp_spread", PyValue::Float(self.timestamp_spread)),
            ("duration", opt_float(self.duration)),
        ])
    }
}

/// `RenameRecordingData` (`fa:1289`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameRecordingData {
    /// Participant name.
    pub participant: String,
    /// Current recording name.
    pub filename: String,
    /// New recording name.
    pub new_filename: String,
}

impl BodyModel for RenameRecordingData {
    const NAME: &'static str = "RenameRecordingData";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        let participant = f.req_str("participant");
        let filename = f.req_str("filename");
        let new_filename = f.req_str("new_filename");
        Some(Self {
            participant: participant?,
            filename: filename?,
            new_filename: new_filename?,
        })
    }
}

impl RenameRecordingData {
    /// `model_dump()`.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([
            ("participant", PyValue::str(self.participant.as_str())),
            ("filename", PyValue::str(self.filename.as_str())),
            ("new_filename", PyValue::str(self.new_filename.as_str())),
        ])
    }
}

/// `ProcessSession` (`fa:1345`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessSession {
    /// Participant name.
    pub participant_name: String,
    /// Session date.
    pub session_date: NaiveDate,
    /// DataJoint video project.
    pub video_project: String,
}

impl BodyModel for ProcessSession {
    const NAME: &'static str = "ProcessSession";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        let participant_name = f.req_str("participant_name");
        let session_date = f.req_date("session_date");
        let video_project = f.req_str("video_project");
        Some(Self {
            participant_name: participant_name?,
            session_date: session_date?,
            video_project: video_project?,
        })
    }
}

impl ProcessSession {
    /// `model_dump()` (JSON mode: the date as ISO text).
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([
            (
                "participant_name",
                PyValue::str(self.participant_name.as_str()),
            ),
            ("session_date", PyValue::str(date_iso(self.session_date))),
            ("video_project", PyValue::str(self.video_project.as_str())),
        ])
    }
}

/// `ForceIpData` (`fa:1645`): every field optional.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ForceIpData {
    /// Target IP, or auto-pick.
    pub ip: Option<String>,
    /// Netmask.
    pub mask: Option<String>,
    /// Gateway.
    pub gateway: Option<String>,
}

impl BodyModel for ForceIpData {
    const NAME: &'static str = "ForceIpData";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        let ip = f.opt_str("ip");
        let mask = f.opt_str("mask");
        let gateway = f.opt_str("gateway");
        Some(Self {
            ip: ip?,
            mask: mask?,
            gateway: gateway?,
        })
    }
}

impl ForceIpData {
    /// `model_dump()`.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([
            ("ip", opt_str(&self.ip)),
            ("mask", opt_str(&self.mask)),
            ("gateway", opt_str(&self.gateway)),
        ])
    }
}

/// `SelectCameraData` (`fa:1847`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SelectCameraData {
    /// The preview tile to enlarge, or `None` for the grid.
    pub camera_index: Option<PyInt>,
}

impl BodyModel for SelectCameraData {
    const NAME: &'static str = "SelectCameraData";
    fn from_fields(f: &mut FieldReader<'_>) -> Option<Self> {
        Some(Self {
            camera_index: f.opt_int("camera_index")?,
        })
    }
}

impl SelectCameraData {
    /// `model_dump()`.
    pub fn to_py(&self) -> PyValue {
        PyValue::dict([(
            "camera_index",
            self.camera_index
                .clone()
                .map_or(PyValue::None, PyValue::Int),
        )])
    }
}

// ---------------------------------------------------------------------------
// Response models
// ---------------------------------------------------------------------------

/// `Session.model_dump(mode="json")` (`fa:107`).
pub fn session_to_py(session: &Session) -> PyValue {
    PyValue::dict([
        (
            "participant_name",
            PyValue::str(session.participant_name.as_str()),
        ),
        ("session_date", PyValue::str(date_iso(session.session_date))),
        (
            "recording_path",
            PyValue::str(session.recording_path.as_str()),
        ),
    ])
}

/// Response-model validation of a `float` (or `Optional[float]`) field:
/// what FastAPI does to a handler's return value before serializing it
/// (plan §7.10: an `int` `SyncOffset` is sent as `123.0`).
///
/// # Errors
///
/// A value Pydantic rejects (`None` into a non-optional field, an unparsable
/// string, a container) is a `ResponseValidationError`: the K20 500.
pub fn coerce_response_float(value: &PyValue, optional: bool) -> Result<PyValue, ApiError> {
    if optional && matches!(value, PyValue::None) {
        return Ok(PyValue::None);
    }
    lax_float(Input::Json(value))
        .map(PyValue::Float)
        .map_err(|error| ApiError::Internal(format!("ResponseValidationError: {}", error.msg)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{route_info, RouteInfo};
    use crate::errors::validation_message;
    use crate::extract::{validate_model, Loc, QueryParams, RawBody, ValidationItem, Validator};
    use crate::static_assets::test_support::fixture_json;
    use crate::wire;
    use http::Method;
    use pycompat::pyjson;
    use serde_json::Value;

    /// (type, loc, msg, ctx) of one Pydantic error.
    type ErrorRow = (String, Vec<Loc>, String, Vec<(String, String)>);

    /// A model validated from `body`, dumped as `model_dump_json()`.
    fn run_model(name: &str, body: &PyValue) -> Result<String, Vec<ValidationItem>> {
        let dump = |v: PyValue| wire::dumps(&v, Profile::RestPydantic).unwrap();
        Ok(match name {
            "NewTrialData" => dump(validate_model::<NewTrialData>(body)?.to_py()),
            "PreviewData" => dump(validate_model::<PreviewData>(body)?.to_py()),
            "ConfigFileData" => dump(validate_model::<ConfigFileData>(body)?.to_py()),
            "PriorRecordings" => {
                dump(validate_model::<PriorRecordings>(body)?.to_py(Profile::RestPydantic, false))
            }
            "RenameRecordingData" => dump(validate_model::<RenameRecordingData>(body)?.to_py()),
            "ProcessSession" => dump(validate_model::<ProcessSession>(body)?.to_py()),
            "ForceIpData" => dump(validate_model::<ForceIpData>(body)?.to_py()),
            "SelectCameraData" => dump(validate_model::<SelectCameraData>(body)?.to_py()),
            other => panic!("unknown model {other}"),
        })
    }

    /// The fixture's body for one case: the baseline with a field replaced or
    /// removed, or a whole body.
    fn case_body(baseline: &Value, case: &Value) -> PyValue {
        if let Some(text) = case["body_json"].as_str() {
            return pyjson::loads(text).unwrap();
        }
        let field = case["field"].as_str().unwrap();
        // Rebuild the baseline as Python would: `dict(baseline)`, then
        // `body[field] = value` (replace in place, or append) or `del`.
        let mut pairs: Vec<(PyValue, PyValue)> = match pyjson::loads(&baseline.to_string()).unwrap()
        {
            PyValue::Dict(pairs) => pairs,
            other => panic!("baseline is not an object: {other:?}"),
        };
        match case["case"].as_str().unwrap() {
            "missing" => pairs.retain(|(k, _)| k.as_str() != Some(field)),
            "field" => {
                let value = pyjson::loads(case["value_json"].as_str().unwrap()).unwrap();
                match pairs.iter_mut().find(|(k, _)| k.as_str() == Some(field)) {
                    Some(slot) => slot.1 = value,
                    None => pairs.push((PyValue::str(field), value)),
                }
            }
            other => panic!("unknown case kind {other}"),
        }
        PyValue::Dict(pairs)
    }

    /// L1: every case of `fixtures/coercion/models.json`.
    #[test]
    fn request_models_match_pydantic() {
        let table = fixture_json("coercion/models.json");
        let mut cases_run = 0;
        let mut failures = Vec::new();
        for (name, model) in table["models"].as_object().unwrap() {
            let Some(cases) = model["cases"].as_array() else {
                continue;
            };
            for case in cases {
                cases_run += 1;
                let body = case_body(&model["baseline"], case);
                let label = format!(
                    "{name} {} {} {}",
                    case["case"], case["field"], case["value_json"]
                );
                let got = run_model(name, &body);
                if let Some(expected) = case["ok_json"].as_str() {
                    match got {
                        Ok(dump) if dump == expected => {}
                        other => {
                            failures.push(format!("{label}: expected {expected}, got {other:?}"))
                        }
                    }
                    continue;
                }
                let expected: Vec<ErrorRow> = case["errors"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|e| {
                        let loc = e["loc"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|l| match l {
                                Value::String(s) => Loc::Key(s.clone()),
                                other => {
                                    Loc::Index(usize::try_from(other.as_u64().unwrap()).unwrap())
                                }
                            })
                            .collect();
                        let ctx = e["ctx"]
                            .as_object()
                            .map(|c| {
                                c.iter()
                                    .map(|(k, v)| {
                                        (
                                            k.clone(),
                                            wire::py_repr_str(
                                                v.as_str().expect("ctx values are strings"),
                                            ),
                                        )
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        (
                            e["type"].as_str().unwrap().to_owned(),
                            loc,
                            e["msg"].as_str().unwrap().to_owned(),
                            ctx,
                        )
                    })
                    .collect();
                match got {
                    Err(items) => {
                        let got: Vec<_> = items
                            .into_iter()
                            .map(|i| (i.kind, i.loc, i.msg, i.ctx))
                            .collect();
                        if got != expected {
                            failures.push(format!("{label}: expected {expected:?}, got {got:?}"));
                        }
                    }
                    Ok(dump) => {
                        failures.push(format!("{label}: expected errors {expected:?}, got {dump}"))
                    }
                }
            }
        }
        assert_eq!(cases_run, 1099, "the fixture's case count changed");
        assert!(
            failures.is_empty(),
            "{} of {cases_run} cases differ:\n{}",
            failures.len(),
            failures[..failures.len().min(12)].join("\n")
        );
    }

    /// The parameter declarations of one route, as FastAPI evaluates them:
    /// query parameters first, then the body.
    fn validate_request(
        route: &'static RouteInfo,
        query: &QueryParams,
        body: &RawBody,
    ) -> Result<(), ApiError> {
        let mut v = Validator::new();
        match (route.methods[0], route.path) {
            ("POST", "/api/v1/new_trial") => drop(v.body::<NewTrialData>(body)),
            ("POST", "/api/v1/preview") => drop(v.body::<PreviewData>(body)),
            ("POST", "/api/v1/update_recording") => drop(v.body::<PriorRecordings>(body)),
            ("POST", "/api/v1/rename_recording") => drop(v.body::<RenameRecordingData>(body)),
            ("POST", "/api/v1/calibrate") => {
                v.query_bool(query, "charuco_flag");
                v.body::<PriorRecordings>(body);
            }
            ("POST", "/api/v1/process_session") => drop(v.body::<ProcessSession>(body)),
            ("POST", "/api/v1/current_config") => drop(v.body::<ConfigFileData>(body)),
            ("POST", "/api/v1/cameras/{mac}/force_ip") => drop(v.body::<ForceIpData>(body)),
            ("POST", "/api/v1/select_camera") => drop(v.body::<SelectCameraData>(body)),
            ("POST", "/api/v1/session") => {
                v.query_str(query, "subject_id");
                v.query_opt_str(query, "fin");
            }
            ("GET", "/api/v1/participant_by_fin") => drop(v.query_str(query, "fin")),
            ("GET", "/api/v1/mesh") => {
                v.query_opt_str(query, "filename");
                v.query_int_or(query, "downsample", 5);
            }
            ("POST", "/api/v1/upload_image") => {
                if body.bytes.is_empty() {
                    v.missing_form_field("file");
                }
            }
            other => panic!("no parameter declaration for {other:?}"),
        }
        v.finish(route)
    }

    /// L1: every case of `fixtures/coercion/http_422.json`, byte for byte.
    #[test]
    fn validation_envelopes_match_fastapi() {
        let table = fixture_json("coercion/http_422.json");
        let cases = table["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 220);
        let mut failures = Vec::new();
        for case in cases {
            let label = format!("{} {} body={}", case["case"], case["target"], case["body"]);
            let target = case["target"].as_str().unwrap();
            let (path, raw_query) = match target.split_once('?') {
                Some((p, q)) => (p, Some(q)),
                None => (target, None),
            };
            let method = Method::from_bytes(case["method"].as_str().unwrap().as_bytes()).unwrap();
            let route = route_info(&method, path).unwrap_or_else(|| panic!("no route for {label}"));
            let body = RawBody {
                content_type: case["content_type"].as_str().map(str::to_owned),
                bytes: case["body"].as_str().unwrap().as_bytes().to_vec().into(),
            };
            let expected = case["response"]["body"].as_str().unwrap();
            let got = match validate_request(route, &QueryParams::parse(raw_query), &body) {
                Err(ApiError::Validation { items, route }) => {
                    let envelope = PyValue::dict([
                        ("status_code", PyValue::from(10422_i64)),
                        (
                            "message",
                            PyValue::str(validation_message(&items, route, "<repo>")),
                        ),
                        ("data", PyValue::None),
                    ]);
                    wire::dumps(&envelope, Profile::RestJsonable).unwrap()
                }
                other => format!("{other:?}"),
            };
            if got != expected {
                failures.push(format!("{label}\n  expected {expected}\n  got      {got}"));
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} cases differ:\n{}",
            failures.len(),
            cases.len(),
            failures[..failures.len().min(10)].join("\n")
        );
    }

    #[test]
    fn metadata_round_trips_unknown_keys_by_alias() {
        let body =
            pyjson::loads(r#"{"z":[1,{"a":null}],"10mwt_time":"7.5","comment":"c","y":1e3}"#)
                .unwrap();
        let meta = validate_model::<RecordingMetadata>(&body).unwrap();
        assert_eq!(meta.ten_mwt_time, Some(7.5));
        assert_eq!(
            wire::dumps(&meta.to_py(true), Profile::RestPydantic).unwrap(),
            r#"{"comment":"c","10mwt_time":7.5,"z":[1,{"a":null}],"y":1000.0}"#
        );
        // populate_by_name: the field name is accepted too.
        let by_name =
            validate_model::<RecordingMetadata>(&pyjson::loads(r#"{"ten_mwt_time":3}"#).unwrap())
                .unwrap();
        assert_eq!(by_name.ten_mwt_time, Some(3.0));
        assert!(by_name.extra.is_empty());
        assert_eq!(
            RecordingMetadata::default().to_py(false),
            validate_model::<RecordingMetadata>(&PyValue::Dict(vec![]))
                .unwrap()
                .to_py(false)
        );
    }

    #[test]
    fn select_camera_keeps_big_integers() {
        let body = pyjson::loads(r#"{"camera_index":123456789012345678901234567890}"#).unwrap();
        let data = validate_model::<SelectCameraData>(&body).unwrap();
        let echoed = PyValue::dict([(
            "selected_camera",
            data.camera_index.map_or(PyValue::None, PyValue::Int),
        )]);
        assert_eq!(
            wire::dumps(&echoed, Profile::RestJsonable).unwrap(),
            r#"{"selected_camera":123456789012345678901234567890}"#
        );
    }

    #[test]
    fn session_dump() {
        let session = Session {
            participant_name: "p1".into(),
            session_date: NaiveDate::from_ymd_opt(2026, 3, 7).unwrap(),
            recording_path: "data/p1/20260307".into(),
        };
        assert_eq!(
            wire::dumps(&session_to_py(&session), Profile::RestPydantic).unwrap(),
            r#"{"participant_name":"p1","session_date":"2026-03-07","recording_path":"data/p1/20260307"}"#
        );
    }
}
