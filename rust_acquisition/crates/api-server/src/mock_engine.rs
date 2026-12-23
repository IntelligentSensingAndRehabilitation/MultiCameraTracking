//! [`MockEngine`]: a scripted acquisition backend driven **only** by the stub
//! scenarios (`fixtures/stub_scenarios/*.yaml`, format in that directory's
//! `README.md`, WP06).
//!
//! It is the Rust twin of `oracle/stub_recorder.py`'s `StubRecorder`: the
//! same file makes the Python application (through `StubRecorder`) and this
//! server (through `MockEngine`) behave the same way, which is what the L2
//! twin runner compares. Nothing here invents behaviour: a method without a
//! script fails loudly (`AssertionError`), as it does in Python.
//!
//! # What is interpreted
//!
//! * [`load_scenario`]: YAML, `"@section.name"` references into `_lib.yaml`,
//!   `{use: name}` op macros, defaults and shape validation.
//! * `recorder.initial`: cameras, `config_file`, `camera_config`,
//!   `excluded_serials`, `salt`, `status`.
//! * `recorder.methods`: one op list per method, or `{calls: [...]}` with one
//!   list per successive call (the last repeats).
//! * Every op of the README, including `write_sidecar` (the normative
//!   synthetic sidecar) and `preview` (synthetic raw frames).
//! * The fixed behaviour of the real class: the constructor publishes the
//!   initial status; `close()`/`reset()` empty the cameras and clear
//!   `config_file`; `start_acquisition` clears the stop latch first and the
//!   diagnostic dedupe set after its first `status` op;
//!   `restore_camera_defaults` raises the real "not found" `ValueError`;
//!   `get_camera_status` reads each camera as `fra:1286` does.
//!
//! # Time
//!
//! `block` and `yield` both sleep on the calling thread: engine calls run on
//! blocking threads here, so neither holds the server (plan §4.2, DV10).
//! [`MockEngine::with_time_scale`] shortens them for unit tests.
//!
//! The other top-level scenario sections (`health`, `dj`, `bridge`, `files`,
//! `steps`, …) are kept verbatim in [`Scenario::doc`] for their owners (the
//! test-control surface, the health and bridge stubs, the twin runner).

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::engine_handle::PreviewFrame;
use acquisition_core::{
    Arena, CameraStatus, ConfigureRequest, EngineError, EngineHandle, ForceIpOutcome,
    ForceIpRequest, PreviewSink, SyncValidation, TrialRecord, TrialRequest,
};
use chrono::NaiveDateTime;
use encoder::sink::RawPixelFormat;
use parking_lot::{Condvar, Mutex};
use pycompat::pyjson::{self, PyInt, PyValue};

use crate::state::{AppState, Recorder};
use crate::wire::py_repr_str;

/// The scenario schema this interpreter implements.
pub const SCHEMA_VERSION: i64 = 1;

const TOP_KEYS: [&str; 18] = [
    "schema",
    "id",
    "title",
    "refs",
    "env",
    "clock",
    "utc_offset_minutes",
    "disk",
    "configs_dir",
    "sync_dj",
    "health",
    "recorder",
    "dj",
    "bridge",
    "steps",
    "files",
    "dv10",
    "provisional",
];
const OP_KEYS: [&str; 15] = [
    "status",
    "progress",
    "block",
    "yield",
    "set",
    "raise",
    "diagnostic",
    "return",
    "wait_stop",
    "preview",
    "write_sidecar",
    "close",
    "configure",
    "use",
    "clear_cams",
];
const STEP_KEYS: [&str; 12] = [
    "http",
    "ws_open",
    "ws_send",
    "ws_collect",
    "ws_close",
    "wait_status",
    "control",
    "sleep",
    "join",
    "expect_pending",
    "snapshot",
    "ws_reject",
];
const METHODS: [&str; 8] = [
    "configure_cameras",
    "reset",
    "reset_cameras",
    "start_acquisition",
    "validate_sync",
    "restore_camera_defaults",
    "force_camera_ip",
    "close",
];
const LIB_SECTIONS: [&str; 7] = [
    "schema",
    "cams",
    "camera_configs",
    "ops",
    "health",
    "values",
    "recorders",
];

/// A scenario file is malformed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScenarioError(pub String);

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ScenarioError {}

fn err<T>(message: impl Into<String>) -> Result<T, ScenarioError> {
    Err(ScenarioError(message.into()))
}

// ---------------------------------------------------------------------------
// Value helpers
// ---------------------------------------------------------------------------

fn s(text: &str) -> PyValue {
    PyValue::str(text)
}

fn as_i64(value: &PyValue) -> Option<i64> {
    match value {
        PyValue::Int(i) => i.to_i64(),
        PyValue::Bool(b) => Some(i64::from(*b)),
        // Python's int(x) truncates a float.
        #[allow(clippy::cast_possible_truncation)]
        PyValue::Float(x) if x.is_finite() => Some(x.trunc() as i64),
        _ => None,
    }
}

fn as_f64(value: &PyValue) -> Option<f64> {
    match value {
        PyValue::Float(x) => Some(*x),
        PyValue::Int(i) => Some(crate::extract::pyint_to_f64(i)),
        PyValue::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

fn as_list(value: &PyValue) -> Option<&[PyValue]> {
    match value {
        PyValue::List(items) => Some(items),
        _ => None,
    }
}

/// Python `str(value)` for the scalar kinds scenarios interpolate.
fn py_str(value: &PyValue) -> String {
    match value {
        PyValue::None => "None".to_owned(),
        PyValue::Bool(true) => "True".to_owned(),
        PyValue::Bool(false) => "False".to_owned(),
        PyValue::Str(text) => text.to_string_lossy(),
        other => crate::wire::py_repr(other),
    }
}

fn truthy(value: &PyValue) -> bool {
    match value {
        PyValue::None => false,
        PyValue::Bool(b) => *b,
        PyValue::Int(i) => *i != PyInt::ZERO,
        PyValue::Float(x) => *x != 0.0,
        PyValue::Str(text) => text.code_points().next().is_some(),
        PyValue::List(items) => !items.is_empty(),
        PyValue::Dict(pairs) => !pairs.is_empty(),
    }
}

/// `dict[key] = value`: replace in place or append.
fn dict_set(pairs: &mut Vec<(PyValue, PyValue)>, key: &str, value: PyValue) {
    match pairs.iter_mut().find(|(k, _)| k.as_str() == Some(key)) {
        Some(slot) => slot.1 = value,
        None => pairs.push((s(key), value)),
    }
}

/// `dict.setdefault(key, default)`.
fn dict_default(pairs: &mut Vec<(PyValue, PyValue)>, key: &str, default: impl FnOnce() -> PyValue) {
    if !pairs.iter().any(|(k, _)| k.as_str() == Some(key)) {
        pairs.push((s(key), default()));
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

fn yaml_load(path: &Path) -> Result<PyValue, ScenarioError> {
    let bytes =
        std::fs::read(path).map_err(|e| ScenarioError(format!("{}: {e}", path.display())))?;
    pycompat::yaml::load_bytes(&bytes)
        .map_err(|e| ScenarioError(format!("{}: {}", path.display(), e.message())))
}

/// `_lib.yaml` of a scenario directory.
///
/// # Errors
///
/// Unreadable or malformed file, or an unknown section.
pub fn load_library(scenario_dir: &Path) -> Result<PyValue, ScenarioError> {
    let lib = yaml_load(&scenario_dir.join("_lib.yaml"))?;
    let Some(pairs) = lib.as_dict() else {
        return err("_lib.yaml: not a mapping");
    };
    for (key, _) in pairs {
        if !key.as_str().is_some_and(|k| LIB_SECTIONS.contains(&k)) {
            return err(format!(
                "_lib.yaml: unknown section {}",
                crate::wire::py_repr(key)
            ));
        }
    }
    Ok(lib)
}

/// Expand `"@section.name"` value references and `{use: name}` op macros.
fn resolve_refs(node: &PyValue, lib: &PyValue, location: &str) -> Result<PyValue, ScenarioError> {
    match node {
        PyValue::Str(text) => {
            let text = text.to_string_lossy();
            let Some(reference) = text.strip_prefix('@') else {
                return Ok(node.clone());
            };
            let (section, name) = reference.split_once('.').unwrap_or((reference, ""));
            match lib.get(section).and_then(|sec| sec.get(name)) {
                Some(target) => resolve_refs(target, lib, location),
                None => err(format!(
                    "{location}: unknown library reference {}",
                    py_repr_str(&text)
                )),
            }
        }
        PyValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let macro_name = match item.as_dict() {
                    Some([(key, value)]) if key.as_str() == Some("use") => Some(value),
                    _ => None,
                };
                if let Some(name) = macro_name {
                    let name = py_str(name);
                    let Some(PyValue::List(ops)) = lib.get("ops").and_then(|ops| ops.get(&name))
                    else {
                        return err(format!(
                            "{location}: unknown op macro {}",
                            py_repr_str(&name)
                        ));
                    };
                    match resolve_refs(&PyValue::List(ops.clone()), lib, location)? {
                        PyValue::List(expanded) => out.extend(expanded),
                        _ => unreachable!("a list resolves to a list"),
                    }
                } else {
                    out.push(resolve_refs(item, lib, location)?);
                }
            }
            Ok(PyValue::List(out))
        }
        PyValue::Dict(pairs) => {
            let mut out = Vec::with_capacity(pairs.len());
            for (key, value) in pairs {
                out.push((key.clone(), resolve_refs(value, lib, location)?));
            }
            Ok(PyValue::Dict(out))
        }
        other => Ok(other.clone()),
    }
}

fn check_ops(ops: &PyValue, location: &str) -> Result<(), ScenarioError> {
    let Some(ops) = as_list(ops) else {
        return err(format!("{location}: expected a list of ops"));
    };
    for (i, op) in ops.iter().enumerate() {
        let name = match op.as_dict() {
            Some([(key, _)]) => key.as_str(),
            _ => None,
        };
        match name {
            Some(name) if OP_KEYS.contains(&name) => {}
            Some(name) => return err(format!("{location}[{i}]: unknown op {}", py_repr_str(name))),
            None => return err(format!("{location}[{i}]: each op is a single-key mapping")),
        }
    }
    Ok(())
}

/// Validate the `methods` of a `recorder` section.
fn check_methods(recorder: &PyValue, location: &str) -> Result<(), ScenarioError> {
    let methods = recorder
        .get("methods")
        .and_then(PyValue::as_dict)
        .unwrap_or(&[]);
    for (name, script) in methods {
        let name = py_str(name);
        if !METHODS.contains(&name.as_str()) {
            return err(format!(
                "{location}: unknown recorder method {}",
                py_repr_str(&name)
            ));
        }
        for (j, ops) in script_calls(script).into_iter().enumerate() {
            check_ops(ops, &format!("{location}: recorder.methods.{name}[{j}]"))?;
        }
    }
    Ok(())
}

/// The op lists of one method script: `[ops]` or `{calls: [ops, ops, …]}`.
fn script_calls(script: &PyValue) -> Vec<&PyValue> {
    match script.get("calls") {
        Some(PyValue::List(calls)) if script.as_dict().is_some() => calls.iter().collect(),
        _ => vec![script],
    }
}

/// One loaded scenario: references expanded, defaults filled, shape checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    /// The scenario id (the file stem).
    pub id: String,
    /// The whole document.
    pub doc: PyValue,
}

impl Scenario {
    /// A top-level section.
    pub fn section(&self, key: &str) -> Option<&PyValue> {
        self.doc.get(key)
    }

    fn recorder(&self) -> &PyValue {
        self.doc
            .get("recorder")
            .expect("load_scenario fills recorder")
    }

    /// A scenario made of a `recorder` section only (`POST /__test/recorder`
    /// with an inline script). The section has the scenario-file shape
    /// (`initial`, `methods`, `bump_salts`), validated the same way;
    /// `"@section.name"` references and `{use: name}` macros are expanded
    /// when `lib` is given.
    ///
    /// # Errors
    ///
    /// Unknown methods, ops or references.
    pub fn from_recorder(
        id: &str,
        recorder: &PyValue,
        lib: Option<&PyValue>,
    ) -> Result<Self, ScenarioError> {
        let empty = PyValue::Dict(Vec::new());
        let resolved = resolve_refs(recorder, lib.unwrap_or(&empty), id)?;
        let PyValue::Dict(mut section) = resolved else {
            return err(format!("{id}: recorder is not a mapping"));
        };
        for (key, _) in &section {
            if !matches!(key.as_str(), Some("initial" | "methods" | "bump_salts")) {
                return err(format!(
                    "{id}: unknown recorder key {}",
                    crate::wire::py_repr(key)
                ));
            }
        }
        dict_default(&mut section, "initial", || PyValue::Dict(Vec::new()));
        dict_default(&mut section, "methods", || PyValue::Dict(Vec::new()));
        dict_default(&mut section, "bump_salts", || PyValue::List(Vec::new()));
        let section = PyValue::Dict(section);
        check_methods(&section, id)?;
        Ok(Self {
            id: id.to_owned(),
            doc: PyValue::dict([("id", s(id)), ("recorder", section)]),
        })
    }

    /// The frozen UTC instant the scenario starts at.
    pub fn clock(&self) -> Option<NaiveDateTime> {
        parse_iso(self.doc.get("clock")?.as_str()?)
    }
}

/// `datetime.fromisoformat` for the forms scenarios use.
fn parse_iso(text: &str) -> Option<NaiveDateTime> {
    NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f")
        .or_else(|_| NaiveDateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f"))
        .ok()
        .or_else(|| {
            chrono::NaiveDate::parse_from_str(text, "%Y-%m-%d")
                .ok()?
                .and_hms_opt(0, 0, 0)
        })
}

/// Load one scenario file (`load_scenario` of `stub_recorder.py`). `lib` is
/// read from the file's directory when not given.
///
/// # Errors
///
/// Unreadable or malformed YAML, unknown keys, ops, methods or references,
/// a wrong `schema`, or an `id` that is not the file stem.
pub fn load_scenario(path: &Path, lib: Option<&PyValue>) -> Result<Scenario, ScenarioError> {
    let loaded;
    let lib = match lib {
        Some(lib) => lib,
        None => {
            loaded = load_library(path.parent().unwrap_or(Path::new(".")))?;
            &loaded
        }
    };
    let location = path.display().to_string();
    let raw = yaml_load(path)?;
    let Some(pairs) = raw.as_dict() else {
        return err(format!("{location}: not a mapping"));
    };
    let mut unknown: Vec<String> = pairs
        .iter()
        .filter(|(k, _)| !k.as_str().is_some_and(|k| TOP_KEYS.contains(&k)))
        .map(|(k, _)| py_str(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        return err(format!("{location}: unknown keys {unknown:?}"));
    }
    if raw.get("schema").and_then(as_i64) != Some(SCHEMA_VERSION) {
        return err(format!("{location}: schema must be {SCHEMA_VERSION}"));
    }
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default()
        .to_owned();
    if raw.get("id").and_then(PyValue::as_str) != Some(stem.as_str()) {
        return err(format!("{location}: id must equal the file stem {stem:?}"));
    }
    let PyValue::Dict(mut doc) = resolve_refs(&raw, lib, &location)? else {
        unreachable!("a mapping resolves to a mapping")
    };

    dict_default(&mut doc, "title", || s(""));
    dict_default(&mut doc, "refs", || PyValue::List(Vec::new()));
    dict_default(&mut doc, "env", || PyValue::Dict(Vec::new()));
    dict_default(&mut doc, "clock", || s("2026-03-07T14:05:09.123456"));
    dict_default(&mut doc, "utc_offset_minutes", || PyValue::from(0_i64));
    dict_default(&mut doc, "disk", || {
        PyValue::dict([
            ("total", PyValue::from(1_000_000_000_000_i64)),
            ("free", PyValue::from(400_000_000_000_i64)),
        ])
    });
    dict_default(&mut doc, "configs_dir", || PyValue::List(Vec::new()));
    dict_default(&mut doc, "sync_dj", || s("noop"));
    // health = {**lib.health.default, **scenario.health}
    let mut health = match lib
        .get("health")
        .and_then(|h| h.get("default"))
        .map(|d| resolve_refs(d, lib, &location))
    {
        Some(Ok(PyValue::Dict(pairs))) => pairs,
        Some(Err(error)) => return Err(error),
        _ => Vec::new(),
    };
    if let Some(PyValue::Dict(overrides)) = doc
        .iter()
        .find(|(k, _)| k.as_str() == Some("health"))
        .map(|(_, v)| v.clone())
    {
        for (key, value) in overrides {
            dict_set(&mut health, &py_str(&key), value);
        }
    }
    dict_set(&mut doc, "health", PyValue::Dict(health));
    dict_default(&mut doc, "recorder", || PyValue::Dict(Vec::new()));
    if let Some((_, PyValue::Dict(recorder))) =
        doc.iter_mut().find(|(k, _)| k.as_str() == Some("recorder"))
    {
        dict_default(recorder, "initial", || PyValue::Dict(Vec::new()));
        dict_default(recorder, "methods", || PyValue::Dict(Vec::new()));
        dict_default(recorder, "bump_salts", || PyValue::List(Vec::new()));
    } else {
        return err(format!("{location}: recorder is not a mapping"));
    }
    dict_default(&mut doc, "dj", || PyValue::dict([("mode", s("stubbed"))]));
    dict_default(&mut doc, "bridge", || PyValue::Dict(Vec::new()));
    dict_default(&mut doc, "files", || PyValue::List(Vec::new()));
    dict_default(&mut doc, "steps", || PyValue::List(Vec::new()));
    let doc = PyValue::Dict(doc);

    check_methods(doc.get("recorder").unwrap_or(&PyValue::None), &location)?;
    for (i, step) in doc
        .get("steps")
        .and_then(as_list)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let known = step.as_dict().is_some_and(|pairs| {
            pairs
                .iter()
                .any(|(k, _)| k.as_str().is_some_and(|k| STEP_KEYS.contains(&k)))
        });
        if !known {
            return err(format!("{location}: steps[{i}] has no known step kind"));
        }
    }
    Ok(Scenario { id: stem, doc })
}

/// Every scenario file of a directory, sorted (files starting with `_` are
/// libraries).
pub fn scenario_paths(scenario_dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(scenario_dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|ext| ext == "yaml")
                && !path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('_'))
        })
        .collect();
    paths.sort();
    paths
}

// ---------------------------------------------------------------------------
// Sinks
// ---------------------------------------------------------------------------

/// Where the mock publishes: Python's `status_callback` and
/// `diagnostics_callback`.
pub trait MockSink: Send + Sync {
    /// `status_callback(status)` / `status_callback(status, progress=p)`.
    /// `progress` keeps the scenario's JSON type (an `int` stays an `int`).
    fn status(&self, status: &str, progress: Option<PyValue>);

    /// `diagnostics_callback(envelope)`: `details` already contains
    /// `serial`; `remediation` is present only when non-empty.
    fn diagnostic(
        &self,
        level: &str,
        code: &str,
        message: &str,
        details: PyValue,
        remediation: Option<PyValue>,
    );
}

/// The server wiring: `receive_status` and `_on_acquisition_diagnostic`.
impl MockSink for AppState {
    fn status(&self, status: &str, progress: Option<PyValue>) {
        self.set_status(status, progress);
    }

    fn diagnostic(
        &self,
        level: &str,
        code: &str,
        message: &str,
        details: PyValue,
        remediation: Option<PyValue>,
    ) {
        let mut pairs = match details {
            PyValue::Dict(pairs) => pairs,
            _ => Vec::new(),
        };
        if let Some(remediation) = remediation {
            dict_set(&mut pairs, "remediation", remediation);
        }
        self.broadcast_event(
            "session_insight",
            level,
            code,
            message,
            Some(PyValue::Dict(pairs)),
        );
    }
}

/// A sink that records what was published, as compact JSON lines.
#[derive(Debug, Default)]
pub struct RecordingSink {
    events: Mutex<Vec<String>>,
}

impl RecordingSink {
    /// An empty recorder.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The events so far and clear them.
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.events.lock())
    }

    fn push(&self, value: &PyValue) {
        let text =
            pyjson::dumps(value, &pyjson::Profile::COMPACT).unwrap_or_else(|e| format!("<{e}>"));
        self.events.lock().push(text);
    }
}

impl MockSink for RecordingSink {
    fn status(&self, status: &str, progress: Option<PyValue>) {
        let mut pairs = vec![(s("status"), s(status))];
        if let Some(progress) = progress {
            pairs.push((s("progress"), progress));
        }
        self.push(&PyValue::Dict(pairs));
    }

    fn diagnostic(
        &self,
        level: &str,
        code: &str,
        message: &str,
        details: PyValue,
        remediation: Option<PyValue>,
    ) {
        let mut pairs = vec![
            (s("level"), s(level)),
            (s("code"), s(code)),
            (s("message"), s(message)),
            (s("details"), details),
        ];
        if let Some(remediation) = remediation {
            pairs.push((s("remediation"), remediation));
        }
        self.push(&PyValue::Dict(pairs));
    }
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

/// One logged call (`GET /__test/calls`).
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    /// The Python method name.
    pub method: &'static str,
    /// The logged arguments, as a JSON object.
    pub args: PyValue,
}

#[derive(Debug)]
struct MockState {
    status: String,
    cams: Vec<PyValue>,
    config_file: Option<String>,
    camera_config: Option<PyValue>,
    excluded: BTreeSet<String>,
    salt: String,
    bump_salts: VecDeque<String>,
    call_counts: HashMap<&'static str, usize>,
    diagnostics_fired: HashSet<(String, String)>,
    calls: Vec<Call>,
}

/// The scripted engine. See the module documentation.
pub struct MockEngine {
    methods: PyValue,
    sink: Arc<dyn MockSink>,
    state: Mutex<MockState>,
    stop: Mutex<bool>,
    stop_changed: Condvar,
    workdir: PathBuf,
    time_scale: f64,
}

impl fmt::Debug for MockEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock();
        f.debug_struct("MockEngine")
            .field("status", &state.status)
            .field("cams", &state.cams.len())
            .field("config_file", &state.config_file)
            .field("calls", &state.calls.len())
            .finish_non_exhaustive()
    }
}

type Args<'a> = [(&'a str, PyValue)];

fn cam_specs(value: Option<&PyValue>) -> Vec<PyValue> {
    value
        .and_then(as_list)
        .map(<[PyValue]>::to_vec)
        .unwrap_or_default()
}

fn str_set(value: Option<&PyValue>) -> BTreeSet<String> {
    value
        .and_then(as_list)
        .unwrap_or(&[])
        .iter()
        .map(py_str)
        .collect()
}

/// `make_exception(spec)` as the server sees it: the class name and
/// `str(exception)`.
fn make_exception(spec: &PyValue) -> EngineError {
    let class = spec
        .get("class")
        .map_or_else(|| "Exception".to_owned(), py_str);
    let message = match spec.get("text") {
        None => String::new(),
        Some(text) => {
            let text = py_str(text);
            // str(KeyError("count")) is "'count'".
            if class == "KeyError" {
                py_repr_str(&text)
            } else {
                text
            }
        }
    };
    EngineError::new(class, message)
}

fn assertion(message: String) -> EngineError {
    EngineError::new("AssertionError", message)
}

/// `_ATTRS` of `FakeCam`: GenICam attribute → spec key.
fn spec_key(attribute: &str) -> Option<&'static str> {
    Some(match attribute {
        "DeviceSerialNumber" => "serial",
        "PixelFormat" => "pixel_format",
        "BinningHorizontal" => "binning_horizontal",
        "BinningVertical" => "binning_vertical",
        "Width" => "width",
        "Height" => "height",
        "GevIEEE1588OffsetFromMasterLatched" => "sync_offset",
        "GevLinkSpeed" => "link_speed",
        "DeviceLinkThroughputLimit" => "throughput",
        "GevCurrentIPAddress" => "ip",
        _ => return None,
    })
}

/// Read one attribute of a scripted camera (`FakeCam.__getattr__`).
///
/// # Errors
///
/// The camera's `read_error` when it covers `attribute`; `AttributeError`
/// when the spec has no such key.
pub fn read_camera_attribute(spec: &PyValue, attribute: &str) -> Result<PyValue, EngineError> {
    let attribute_error = || EngineError::new("AttributeError", attribute);
    let key = spec_key(attribute).ok_or_else(attribute_error)?;
    if let Some(error) = spec.get("read_error").filter(|e| truthy(e)) {
        let covered = match error.get("attrs") {
            None => true,
            Some(attrs) => as_list(attrs)
                .is_some_and(|attrs| attrs.iter().any(|a| a.as_str() == Some(attribute))),
        };
        if covered {
            return Err(make_exception(error));
        }
    }
    spec.get(key).cloned().ok_or_else(attribute_error)
}

impl MockEngine {
    /// The engine of `scenario`, publishing to `sink`. As in Python, the
    /// constructor publishes the initial status (default `Uninitialized`).
    pub fn new(scenario: &Scenario, sink: Arc<dyn MockSink>) -> Arc<Self> {
        Self::build(scenario, sink, PathBuf::from("."), 1.0)
    }

    /// As [`MockEngine::new`], with the directory relative paths of
    /// `write_sidecar` resolve against (the server's working directory in
    /// Python) and a factor applied to every scripted duration.
    pub fn with_options(
        scenario: &Scenario,
        sink: Arc<dyn MockSink>,
        workdir: impl Into<PathBuf>,
        time_scale: f64,
    ) -> Arc<Self> {
        Self::build(scenario, sink, workdir.into(), time_scale)
    }

    /// As [`MockEngine::new`] with scripted durations multiplied by `scale`
    /// (0 for unit tests).
    pub fn with_time_scale(scenario: &Scenario, sink: Arc<dyn MockSink>, scale: f64) -> Arc<Self> {
        Self::build(scenario, sink, PathBuf::from("."), scale)
    }

    /// Install a mock for `scenario` as the server's recorder, wired to the
    /// server's status and diagnostics fan-out.
    pub fn install(
        scenario: &Scenario,
        state: &AppState,
        workdir: impl Into<PathBuf>,
        time_scale: f64,
    ) -> Arc<Self> {
        let engine = Self::build(
            scenario,
            Arc::new(state.clone()),
            workdir.into(),
            time_scale,
        );
        state.set_recorder(Arc::clone(&engine) as Arc<dyn Recorder>);
        engine
    }

    fn build(
        scenario: &Scenario,
        sink: Arc<dyn MockSink>,
        workdir: PathBuf,
        time_scale: f64,
    ) -> Arc<Self> {
        let recorder = scenario.recorder();
        let empty = PyValue::Dict(Vec::new());
        let initial = recorder.get("initial").unwrap_or(&empty);
        let status = initial
            .get("status")
            .map_or_else(|| "Uninitialized".to_owned(), py_str);
        let engine = Arc::new(Self {
            methods: recorder
                .get("methods")
                .cloned()
                .unwrap_or_else(|| empty.clone()),
            sink,
            state: Mutex::new(MockState {
                status: String::new(),
                cams: cam_specs(initial.get("cams")),
                config_file: initial
                    .get("config_file")
                    .filter(|v| !matches!(v, PyValue::None))
                    .map(py_str),
                camera_config: initial
                    .get("camera_config")
                    .filter(|v| !matches!(v, PyValue::None))
                    .cloned(),
                excluded: str_set(initial.get("excluded_serials")),
                salt: initial.get("salt").map(py_str).unwrap_or_default(),
                bump_salts: recorder
                    .get("bump_salts")
                    .and_then(as_list)
                    .unwrap_or(&[])
                    .iter()
                    .map(py_str)
                    .collect(),
                call_counts: HashMap::new(),
                diagnostics_fired: HashSet::new(),
                calls: Vec::new(),
            }),
            stop: Mutex::new(false),
            stop_changed: Condvar::new(),
            workdir,
            time_scale,
        });
        engine.publish_status(&status);
        engine
    }

    // -- bookkeeping ------------------------------------------------------

    fn log(&self, method: &'static str, args: Vec<(&str, PyValue)>) {
        let args = PyValue::Dict(
            args.into_iter()
                .map(|(k, v)| (s(k), jsonable(&v)))
                .collect(),
        );
        self.state.lock().calls.push(Call { method, args });
    }

    /// Every call so far, oldest first.
    pub fn calls(&self) -> Vec<Call> {
        self.state.lock().calls.clone()
    }

    /// The call log as the JSON of `GET /__test/calls`:
    /// `[{"method": …, "args": {…}}, …]`.
    pub fn calls_json(&self) -> PyValue {
        PyValue::List(
            self.calls()
                .into_iter()
                .map(|c| PyValue::dict([("method", s(c.method)), ("args", c.args)]))
                .collect(),
        )
    }

    /// `POST /__test/recorder` partial update (`control.recorder` of a
    /// scenario step): `cams`, `camera_config`, `config_file`,
    /// `excluded_serials`.
    ///
    /// # Errors
    ///
    /// An unknown field.
    pub fn update(&self, fields: &PyValue) -> Result<(), ScenarioError> {
        let Some(pairs) = fields.as_dict() else {
            return err("control.recorder: not a mapping");
        };
        let mut state = self.state.lock();
        for (key, value) in pairs {
            match key.as_str() {
                Some("cams") => state.cams = cam_specs(Some(value)),
                Some("camera_config") => {
                    state.camera_config =
                        Some(value.clone()).filter(|v| !matches!(v, PyValue::None))
                }
                Some("config_file") => {
                    state.config_file = Some(value)
                        .filter(|v| !matches!(v, PyValue::None))
                        .map(py_str)
                }
                Some("excluded_serials") => state.excluded = str_set(Some(value)),
                _ => {
                    return err(format!(
                        "control.recorder: unknown field {}",
                        crate::wire::py_repr(key)
                    ))
                }
            }
        }
        Ok(())
    }

    /// The scripted camera specs (for the health stubs, which read link
    /// speed, IP and throughput from them).
    pub fn camera_specs(&self) -> Vec<PyValue> {
        self.state.lock().cams.clone()
    }

    /// `true` once `stop_acquisition` was called and no trial has started
    /// since.
    pub fn stop_requested(&self) -> bool {
        *self.stop.lock()
    }

    fn publish_status(&self, status: &str) {
        status.clone_into(&mut self.state.lock().status);
        self.sink.status(status, None);
    }

    fn sleep(&self, seconds: f64) {
        let scaled = seconds * self.time_scale;
        if scaled > 0.0 && scaled.is_finite() {
            std::thread::sleep(Duration::from_secs_f64(scaled));
        }
    }

    /// `_fire_diagnostic_once`: at most once per `(serial, code)` until the
    /// next trial.
    fn fire_diagnostic_once(
        &self,
        serial: &str,
        code: &str,
        level: &str,
        message: &str,
        details: Option<&PyValue>,
        remediation: Option<&PyValue>,
    ) {
        if !self
            .state
            .lock()
            .diagnostics_fired
            .insert((serial.to_owned(), code.to_owned()))
        {
            return;
        }
        let mut pairs = vec![(s("serial"), s(serial))];
        if let Some(PyValue::Dict(extra)) = details {
            for (key, value) in extra {
                dict_set(&mut pairs, &py_str(key), value.clone());
            }
        }
        let remediation = remediation.filter(|r| truthy(r)).cloned();
        self.sink
            .diagnostic(level, code, message, PyValue::Dict(pairs), remediation);
    }

    /// `get_camera_status` (`fra:1286`): one row per readable camera, the
    /// latched PTP offset where it can be read, sorted by serial. An
    /// unreadable camera is skipped, with a `camera_status_unreadable`
    /// diagnostic when `fire` is set.
    fn read_camera_status(&self, fire: bool) -> Vec<CameraStatus> {
        let cams = self.state.lock().cams.clone();
        let mut rows = Vec::new();
        for cam in &cams {
            let read = || -> Result<CameraStatus, EngineError> {
                let int = |attribute: &str| -> Result<i64, EngineError> {
                    let value = read_camera_attribute(cam, attribute)?;
                    as_i64(&value).ok_or_else(|| {
                        EngineError::new(
                            "ValidationError",
                            format!("{attribute} is not an integer"),
                        )
                    })
                };
                Ok(CameraStatus {
                    serial_number: py_str(&read_camera_attribute(cam, "DeviceSerialNumber")?),
                    status: "Initialized".to_owned(),
                    pixel_format: py_str(&read_camera_attribute(cam, "PixelFormat")?),
                    binning_horizontal: int("BinningHorizontal")?,
                    binning_vertical: int("BinningVertical")?,
                    width: int("Width")?,
                    height: int("Height")?,
                    sync_offset: 0.0,
                })
            };
            match read() {
                Ok(row) => rows.push(row),
                Err(error) if fire => self.fire_diagnostic_once(
                    "?",
                    "camera_status_unreadable",
                    "warn",
                    &format!(
                        "A camera handle did not respond to a basic status read: {}. Try Restart acquisition.",
                        error.message
                    ),
                    None,
                    None,
                ),
                Err(_) => {}
            }
        }
        for cam in &cams {
            if cam.get("latch_error").is_some_and(truthy) {
                continue;
            }
            let Ok(offset) = read_camera_attribute(cam, "GevIEEE1588OffsetFromMasterLatched")
            else {
                continue;
            };
            let Ok(serial) = read_camera_attribute(cam, "DeviceSerialNumber") else {
                continue;
            };
            let (serial, Some(offset)) = (py_str(&serial), as_f64(&offset)) else {
                continue;
            };
            for row in rows.iter_mut().filter(|row| row.serial_number == serial) {
                row.sync_offset = offset;
            }
        }
        rows.sort_by(|a, b| a.serial_number.cmp(&b.serial_number));
        rows
    }

    // -- the interpreter --------------------------------------------------

    /// The op list for this call of `method`: its own list, or the last one
    /// once the script's `calls` are used up.
    fn ops_for(&self, method: &'static str) -> Result<Vec<PyValue>, EngineError> {
        let Some(script) = self.methods.get(method) else {
            return Err(assertion(format!(
                "StubRecorder.{method} called but the scenario has no script for it"
            )));
        };
        let calls = script_calls(script);
        let mut state = self.state.lock();
        let count = state.call_counts.entry(method).or_insert(0);
        let index = (*count).min(calls.len().saturating_sub(1));
        *count += 1;
        Ok(calls
            .get(index)
            .and_then(|ops| as_list(ops))
            .map(<[PyValue]>::to_vec)
            .unwrap_or_default())
    }

    /// Run the script of `method`. Returns the value of its `return` op
    /// (`None` when it has none).
    fn run(
        &self,
        method: &'static str,
        args: &Args<'_>,
        preview: Option<&Arc<dyn PreviewSink>>,
    ) -> Result<Option<PyValue>, EngineError> {
        let ops = self.ops_for(method)?;
        let mut first_status_seen = false;
        for op in &ops {
            let Some([(name, raw)]) = op.as_dict() else {
                continue;
            };
            let value = substitute(raw, args);
            match name.as_str().unwrap_or_default() {
                "status" => {
                    self.publish_status(&py_str(&value));
                    if method == "start_acquisition" && !first_status_seen {
                        self.state.lock().diagnostics_fired.clear();
                    }
                    first_status_seen = true;
                }
                "progress" => {
                    let status = self.state.lock().status.clone();
                    self.sink.status(&status, Some(value));
                }
                "block" | "yield" => self.sleep(as_f64(&value).unwrap_or(0.0)),
                "set" => {
                    let mut state = self.state.lock();
                    for (key, new) in value.as_dict().unwrap_or(&[]) {
                        match key.as_str() {
                            Some("cams") => state.cams = cam_specs(Some(new)),
                            Some("camera_config") => {
                                state.camera_config =
                                    Some(new.clone()).filter(|v| !matches!(v, PyValue::None));
                            }
                            Some("config_file") => {
                                state.config_file = Some(new)
                                    .filter(|v| !matches!(v, PyValue::None))
                                    .map(py_str);
                            }
                            _ => {
                                return Err(EngineError::value(format!(
                                    "set: unknown attribute {}",
                                    crate::wire::py_repr(key)
                                )))
                            }
                        }
                    }
                }
                "clear_cams" => self.state.lock().cams.clear(),
                "close" => self.close()?,
                "configure" => {
                    if !matches!(method, "configure_cameras" | "reset_cameras") {
                        return Err(EngineError::value(format!(
                            "{method}: 'configure' op needs an async method"
                        )));
                    }
                    if truthy(&value) {
                        self.configure_path(Some(&py_str(&value)))?;
                    }
                }
                "raise" => return Err(make_exception(&value)),
                "diagnostic" => {
                    let field = |key: &str| value.get(key).map(py_str).unwrap_or_default();
                    self.fire_diagnostic_once(
                        &field("serial"),
                        &field("code"),
                        &field("level"),
                        &field("message"),
                        value.get("details"),
                        value.get("remediation"),
                    );
                }
                "wait_stop" => {
                    let limit = as_f64(&value).unwrap_or(0.0) * self.time_scale;
                    let mut stopped = self.stop.lock();
                    if !*stopped && limit > 0.0 && limit.is_finite() {
                        self.stop_changed.wait_while_for(
                            &mut stopped,
                            |stopped| !*stopped,
                            Duration::from_secs_f64(limit),
                        );
                    }
                }
                "preview" => {
                    if let Some(sink) = preview {
                        if matches!(value, PyValue::None) {
                            sink.on_end();
                        } else {
                            let frames = self.synth_preview_frames(&value)?;
                            sink.on_row(&frames);
                        }
                    }
                }
                "write_sidecar" => self.write_sidecar(&value)?,
                "return" => return Ok(Some(value)),
                other => return Err(EngineError::value(format!("unknown op {other:?}"))),
            }
        }
        Ok(None)
    }

    fn write_sidecar(&self, spec: &PyValue) -> Result<(), EngineError> {
        let io = |e: std::io::Error| EngineError::new("OSError", e.to_string());
        let path = spec
            .get("path")
            .map(py_str)
            .ok_or_else(|| EngineError::new("KeyError", "'path'"))?;
        let path = self.workdir.join(path);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(io)?;
        }
        let text = pyjson::dumps(&synth_sidecar(spec)?, &pyjson::Profile::SIDECAR)
            .map_err(|e| EngineError::new("ValueError", e.to_string()))?;
        std::fs::write(&path, text).map_err(io)
    }

    /// The frames of a `preview` op: pixel `(y, x)` of camera `c` is
    /// `(3x + 5y + 40c + value) % 256`.
    fn synth_preview_frames(&self, spec: &PyValue) -> Result<Vec<PreviewFrame>, EngineError> {
        let dimension = |key: &str| {
            spec.get(key)
                .and_then(as_i64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or_else(|| EngineError::new("KeyError", py_repr_str(key)))
        };
        let (width, height) = (dimension("width")?, dimension("height")?);
        let value = spec.get("value").and_then(as_i64).unwrap_or(0);
        let format_name = spec
            .get("pixel_format")
            .map_or_else(|| "BayerRG8".to_owned(), py_str);
        let pixel_format = RawPixelFormat::parse(&format_name)
            .ok_or_else(|| EngineError::new("KeyError", py_repr_str(&format_name)))?;
        let serials: Vec<String> = spec
            .get("serials")
            .and_then(as_list)
            .unwrap_or(&[])
            .iter()
            .map(py_str)
            .collect();
        let known = self.camera_serials();
        let slab_len = width as usize * height as usize;
        let capacity = u32::try_from(serials.len().max(1)).unwrap_or(u32::MAX);
        let arena =
            Arena::new(slab_len, capacity).map_err(|e| EngineError::runtime(e.to_string()))?;
        let mut frames = Vec::with_capacity(serials.len());
        for (c, serial) in serials.iter().enumerate() {
            let mut slab = arena
                .try_acquire()
                .ok_or_else(|| EngineError::runtime("preview arena exhausted"))?;
            let pixels = slab
                .as_mut_slice()
                .ok_or_else(|| EngineError::runtime("preview slab is shared"))?;
            let offset = 40 * i64::try_from(c).unwrap_or(0) + value;
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let (x, y) = (i % width as usize, i / width as usize);
                let level = (3 * i64::try_from(x).unwrap_or(0)
                    + 5 * i64::try_from(y).unwrap_or(0)
                    + offset)
                    .rem_euclid(256);
                *pixel = u8::try_from(level).unwrap_or(0);
            }
            // The tile position is the camera's index among the configured
            // cameras; an unknown serial keeps its position in the op.
            let index = known.iter().position(|k| k == serial).unwrap_or(c);
            frames.push(PreviewFrame {
                camera_index: u16::try_from(index).unwrap_or(u16::MAX),
                pixel_format,
                width,
                height,
                slab,
            });
        }
        Ok(frames)
    }

    /// `configure_cameras(config_file)`.
    fn configure_path(&self, config_file: Option<&str>) -> Result<(), EngineError> {
        let file = config_file.map_or(PyValue::None, s);
        self.log("configure_cameras", vec![("config_file", file.clone())]);
        let name = config_file
            .and_then(|f| Path::new(f).file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("");
        self.run(
            "configure_cameras",
            &[("config_file", file), ("config_name", s(name))],
            None,
        )?;
        Ok(())
    }

    /// `close()` and `reset()`: the optional script, then the fixed part.
    fn release(&self, method: &'static str) -> Result<(), EngineError> {
        self.log(method, Vec::new());
        if self.methods.get(method).is_some() {
            self.run(method, &[], None)?;
        }
        let mut state = self.state.lock();
        state.cams.clear();
        state.config_file = None;
        Ok(())
    }
}

/// `_substitute`: `"$name"` is the typed argument, `"…${name}…"` is string
/// substitution (`string.Template.safe_substitute`, `None` as `""`).
/// `{$datetime: iso}` and `{$bytes_b64: s}` stay as they are (JSON has no
/// such types) and are interpreted where a typed value is built.
fn substitute(node: &PyValue, args: &Args<'_>) -> PyValue {
    match node {
        PyValue::Str(text) => {
            let text = text.to_string_lossy();
            if let Some(name) = text.strip_prefix('$') {
                if let Some((_, value)) = args.iter().find(|(k, _)| *k == name) {
                    return value.clone();
                }
            }
            if text.contains("${") {
                return s(&template_substitute(&text, args));
            }
            node.clone()
        }
        PyValue::List(items) => {
            PyValue::List(items.iter().map(|item| substitute(item, args)).collect())
        }
        PyValue::Dict(pairs) => PyValue::Dict(
            pairs
                .iter()
                .map(|(k, v)| (k.clone(), substitute(v, args)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `string.Template(text).safe_substitute(args)`: `$$`, `$name` and
/// `${name}`; unknown names are left alone.
fn template_substitute(text: &str, args: &Args<'_>) -> String {
    let lookup = |name: &str| {
        args.iter().find(|(k, _)| *k == name).map(|(_, v)| {
            if matches!(v, PyValue::None) {
                String::new()
            } else {
                py_str(v)
            }
        })
    };
    let is_start = |c: char| c == '_' || c.is_ascii_alphabetic();
    let is_part = |c: char| c == '_' || c.is_ascii_alphanumeric();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find('$') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        if let Some(tail) = after.strip_prefix('$') {
            out.push('$');
            rest = tail;
        } else if let Some((name, tail)) = after
            .strip_prefix('{')
            .and_then(|braced| braced.split_once('}'))
        {
            let valid = name.chars().next().is_some_and(is_start) && name.chars().all(is_part);
            match lookup(name).filter(|_| valid) {
                Some(value) => out.push_str(&value),
                None => {
                    out.push_str("${");
                    out.push_str(name);
                    out.push('}');
                }
            }
            rest = tail;
        } else {
            let end = after
                .char_indices()
                .find(|(i, c)| if *i == 0 { !is_start(*c) } else { !is_part(*c) })
                .map_or(after.len(), |(i, _)| i);
            let name = &after[..end];
            match lookup(name).filter(|_| !name.is_empty()) {
                Some(value) => out.push_str(&value),
                None => {
                    out.push('$');
                    out.push_str(name);
                }
            }
            rest = &after[end..];
        }
    }
    out.push_str(rest);
    out
}

/// `_jsonable`: non-finite floats become `{"$float": "nan" | "inf" | "-inf"}`.
fn jsonable(value: &PyValue) -> PyValue {
    match value {
        PyValue::Float(x) if x.is_nan() => PyValue::dict([("$float", s("nan"))]),
        PyValue::Float(x) if x.is_infinite() => {
            PyValue::dict([("$float", s(if *x > 0.0 { "inf" } else { "-inf" }))])
        }
        PyValue::List(items) => PyValue::List(items.iter().map(jsonable).collect()),
        PyValue::Dict(pairs) => PyValue::Dict(
            pairs
                .iter()
                .map(|(k, v)| (s(&py_str(k)), jsonable(v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `synth_sidecar(spec)`: the synthetic JSON sidecar of the `write_sidecar`
/// op. The formula is normative (the bridge's `json_parser` reads these
/// files); the file is `json.dumps(…)` with Python's defaults.
///
/// # Errors
///
/// `KeyError`/`IndexError` for a spec Python would also reject.
pub fn synth_sidecar(spec: &PyValue) -> Result<PyValue, EngineError> {
    let key_error = |key: &str| EngineError::new("KeyError", py_repr_str(key));
    let index_error = || EngineError::new("IndexError", "list index out of range");
    let int = |key: &str, default: i64| spec.get(key).and_then(as_i64).unwrap_or(default);
    let serials: Vec<String> = spec
        .get("serials")
        .and_then(as_list)
        .ok_or_else(|| key_error("serials"))?
        .iter()
        .map(py_str)
        .collect();
    let n = usize::try_from(int("n_frames", 30)).unwrap_or(0);
    let base = int("base_timestamp_ns", 1_000_000_000_000);
    let period = int("frame_period_ns", 34_400_000);
    let first_id = int("first_frame_id", 1000);
    let cams = serials.len();
    let mut timestamps: Vec<Vec<i64>> = (0..n)
        .map(|i| {
            (0..cams)
                .map(|c| {
                    base + i64::try_from(i).unwrap_or(0) * period
                        + i64::try_from(c).unwrap_or(0) * 100
                })
                .collect()
        })
        .collect();
    let mut frame_ids: Vec<Vec<i64>> = (0..n)
        .map(|i| vec![first_id + i64::try_from(i).unwrap_or(0); cams])
        .collect();
    // Python list indexing: negative indices count from the end.
    let index = |value: Option<&PyValue>, len: usize, key: &str| -> Result<usize, EngineError> {
        let raw = value.and_then(as_i64).ok_or_else(|| key_error(key))?;
        let len_i = i64::try_from(len).unwrap_or(i64::MAX);
        let resolved = if raw < 0 { raw + len_i } else { raw };
        usize::try_from(resolved)
            .ok()
            .filter(|i| *i < len)
            .ok_or_else(index_error)
    };
    for offset in spec
        .get("timestamp_offsets")
        .and_then(as_list)
        .unwrap_or(&[])
    {
        let frame = index(offset.get("frame"), n, "frame")?;
        let cam = index(offset.get("cam"), cams, "cam")?;
        timestamps[frame][cam] += offset
            .get("add_ns")
            .and_then(as_i64)
            .ok_or_else(|| key_error("add_ns"))?;
    }
    for offset in spec
        .get("frame_id_offsets")
        .and_then(as_list)
        .unwrap_or(&[])
    {
        // range(o["frame"], n): a start beyond the end is an empty range.
        let start = offset
            .get("frame")
            .and_then(as_i64)
            .ok_or_else(|| key_error("frame"))?;
        let add = offset
            .get("add")
            .and_then(as_i64)
            .ok_or_else(|| key_error("add"))?;
        let rows = usize::try_from(start.max(0)).unwrap_or(usize::MAX).min(n)..n;
        if rows.is_empty() {
            continue;
        }
        let cam = index(offset.get("cam"), cams, "cam")?;
        for row in &mut frame_ids[rows] {
            row[cam] += add;
        }
    }
    let ints = |rows: Vec<Vec<i64>>| {
        PyValue::List(
            rows.into_iter()
                .map(|r| PyValue::List(r.into_iter().map(PyValue::from).collect()))
                .collect(),
        )
    };
    let per_cam = |value: i64| PyValue::List(vec![PyValue::from(value); cams]);
    let mut data = vec![
        (
            s("serials"),
            PyValue::List(serials.iter().map(|x| s(x)).collect()),
        ),
        (s("timestamps"), ints(timestamps)),
        (s("frame_id"), ints(frame_ids)),
        (
            s("real_times"),
            PyValue::List(vec![PyValue::List(vec![PyValue::Float(0.0); cams]); n]),
        ),
        (s("exposure_times"), per_cam(15000)),
        (s("frame_rates_requested"), per_cam(30)),
        (s("frame_rates_binning"), per_cam(30)),
        (
            s("camera_config_hash"),
            spec.get("camera_config_hash")
                .cloned()
                .unwrap_or_else(|| s("deadbeef")),
        ),
        (
            s("camera_info"),
            PyValue::Dict(
                serials
                    .iter()
                    .map(|x| (s(x), PyValue::Dict(Vec::new())))
                    .collect(),
            ),
        ),
        (s("meta_info"), PyValue::Dict(Vec::new())),
        (s("system_info"), PyValue::Dict(Vec::new())),
    ];
    if let Some(PyValue::Dict(extra)) = spec.get("extra") {
        for (key, value) in extra {
            dict_set(&mut data, &py_str(key), value.clone());
        }
    }
    Ok(PyValue::Dict(data))
}

/// One scripted trial record as the typed [`TrialRecord`].
fn trial_record(record: &PyValue) -> Result<TrialRecord, EngineError> {
    let field = |key: &str| {
        record
            .get(key)
            .ok_or_else(|| EngineError::new("KeyError", py_repr_str(key)))
    };
    let number = |key: &str| {
        field(key).and_then(|v| {
            as_f64(v).ok_or_else(|| EngineError::new("TypeError", format!("{key} is not a number")))
        })
    };
    let timestamp = field("recording_timestamp")?;
    let iso = timestamp
        .get("$datetime")
        .or(Some(timestamp))
        .and_then(PyValue::as_str)
        .unwrap_or_default();
    Ok(TrialRecord {
        filename: py_str(field("filename")?),
        timestamp_spread: number("timestamp_spread")?,
        recording_timestamp: parse_iso(iso).ok_or_else(|| {
            EngineError::value(format!("Invalid isoformat string: {}", py_repr_str(iso)))
        })?,
        duration: number("duration")?,
        frame_skip_count: record.get("frame_skip_count").and_then(as_i64).unwrap_or(0),
    })
}

impl EngineHandle for MockEngine {
    fn status(&self) -> String {
        self.state.lock().status.clone()
    }

    fn set_status(&self, status: &str) {
        self.publish_status(status);
    }

    fn camera_serials(&self) -> Vec<String> {
        let cams = self.state.lock().cams.clone();
        cams.iter()
            .map(|cam| cam.get("serial").map(py_str).unwrap_or_default())
            .collect()
    }

    fn configure(&self, request: &ConfigureRequest) -> Result<Vec<CameraStatus>, EngineError> {
        let file = request
            .config_file
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        self.configure_path(file.as_deref())?;
        // Python's configure returns nothing; the rows are read without the
        // `camera_status_unreadable` diagnostic, which belongs to the route.
        Ok(self.read_camera_status(false))
    }

    fn camera_status(&self) -> Result<Vec<CameraStatus>, EngineError> {
        Ok(self.read_camera_status(true))
    }

    fn start_acquisition(
        &self,
        request: &TrialRequest,
        preview: Option<Arc<dyn PreviewSink>>,
    ) -> Result<Vec<TrialRecord>, EngineError> {
        let path = request
            .recording_path
            .as_ref()
            .map_or(PyValue::None, |p| s(&p.to_string_lossy()));
        let args = [
            ("recording_path", path),
            ("max_frames", PyValue::from(request.max_frames)),
            (
                "diagnostics_level",
                PyValue::from(request.diagnostics_level),
            ),
            (
                "frame_skip_recovery",
                PyValue::Bool(request.frame_skip_recovery),
            ),
        ];
        let mut logged: Vec<(&str, PyValue)> = args.to_vec();
        logged.push(("preview", PyValue::Bool(preview.is_some())));
        self.log("start_acquisition", logged);
        // K31 fix of oracle O: a stale stop request must not end this trial.
        *self.stop.lock() = false;
        match self.run("start_acquisition", &args, preview.as_ref())? {
            Some(PyValue::List(records)) => records.iter().map(trial_record).collect(),
            // The done-callback iterates the result.
            None | Some(PyValue::None) => Err(EngineError::new(
                "TypeError",
                "'NoneType' object is not iterable",
            )),
            Some(other) => Err(EngineError::new(
                "TypeError",
                format!(
                    "start_acquisition returned {}",
                    crate::wire::py_repr(&other)
                ),
            )),
        }
    }

    fn validate_sync(
        &self,
        n_frames: i64,
        _timespread_threshold_ms: f64,
    ) -> Result<SyncValidation, EngineError> {
        let args = [("n_frames", PyValue::from(n_frames))];
        self.log("validate_sync", args.to_vec());
        let result = self.run("validate_sync", &args, None)?.ok_or_else(|| {
            assertion("validate_sync: the scenario script has no return op".to_owned())
        })?;
        let field = |key: &str| {
            result
                .get(key)
                .ok_or_else(|| EngineError::new("KeyError", py_repr_str(key)))
        };
        let pairs = |key: &str| field(key).map(|v| v.as_dict().unwrap_or(&[]));
        Ok(SyncValidation {
            passed: truthy(field("passed")?),
            n_frames: as_i64(field("n_frames")?).unwrap_or(0),
            max_timespread_ms: as_f64(field("max_timespread_ms")?).unwrap_or(f64::NAN),
            timespread_alert_count: as_i64(field("timespread_alert_count")?).unwrap_or(0),
            ptp_offsets: pairs("ptp_offsets")?
                .iter()
                .map(|(k, v)| (py_str(k), as_i64(v).unwrap_or(0)))
                .collect(),
            camera_temperatures: pairs("camera_temperatures")?
                .iter()
                .map(|(k, v)| (py_str(k), as_f64(v).unwrap_or(f64::NAN)))
                .collect(),
        })
    }

    fn stop_acquisition(&self) {
        self.log("stop_acquisition", Vec::new());
        *self.stop.lock() = true;
        self.stop_changed.notify_all();
    }

    fn set_excluded_serials(&self, serials: &BTreeSet<String>) {
        self.state.lock().excluded.clone_from(serials);
        let sorted = PyValue::List(serials.iter().map(|x| s(x)).collect());
        self.log("set_excluded_serials", vec![("serials", sorted)]);
    }

    fn restore_camera_defaults(&self, serial: &str) -> Result<(), EngineError> {
        self.log("restore_camera_defaults", vec![("serial", s(serial))]);
        // The real lookup (`fra:2301`), so the not-found text is Python's.
        let cams = self.state.lock().cams.clone();
        let mut have = Vec::with_capacity(cams.len());
        let mut found = false;
        for cam in &cams {
            let value = read_camera_attribute(cam, "DeviceSerialNumber")?;
            found |= py_str(&value) == serial;
            if found {
                break;
            }
            have.push(value);
        }
        if !found {
            // The message lists every camera, so finish reading them.
            let all: Result<Vec<PyValue>, EngineError> = cams
                .iter()
                .map(|cam| read_camera_attribute(cam, "DeviceSerialNumber"))
                .collect();
            return Err(EngineError::value(format!(
                "Camera {serial} not found in self.cams (have: {})",
                crate::wire::py_repr(&PyValue::List(all?))
            )));
        }
        self.run("restore_camera_defaults", &[("serial", s(serial))], None)?;
        Ok(())
    }

    fn force_camera_ip(&self, request: &ForceIpRequest) -> Result<ForceIpOutcome, EngineError> {
        let optional = |value: &Option<String>| value.as_deref().map_or(PyValue::None, s);
        let args = [
            ("mac", s(&request.mac)),
            ("ip", optional(&request.ip)),
            ("mask", optional(&request.mask)),
            ("gateway", s(&request.gateway)),
        ];
        self.log("force_camera_ip", args.to_vec());
        let result = self.run("force_camera_ip", &args, None)?.ok_or_else(|| {
            assertion("force_camera_ip: the scenario script has no return op".to_owned())
        })?;
        let field = |key: &str| {
            result
                .get(key)
                .map(py_str)
                .ok_or_else(|| EngineError::new("KeyError", py_repr_str(key)))
        };
        Ok(ForceIpOutcome {
            mac: field("mac")?,
            ip: field("ip")?,
        })
    }

    fn reset_cameras(&self) -> Result<(), EngineError> {
        self.log("reset_cameras", Vec::new());
        let saved = self
            .state
            .lock()
            .config_file
            .as_deref()
            .map_or(PyValue::None, s);
        self.run("reset_cameras", &[("saved_config", saved)], None)?;
        Ok(())
    }

    fn reset(&self) -> Result<(), EngineError> {
        self.release("reset")
    }

    fn close(&self) -> Result<(), EngineError> {
        self.release("close")
    }

    fn salt(&self) -> String {
        self.state.lock().salt.clone()
    }

    fn set_salt(&self, salt: &str) {
        self.log("set_salt", vec![("salt", s(salt))]);
        salt.clone_into(&mut self.state.lock().salt);
    }

    /// # Panics
    ///
    /// When `recorder.bump_salts` is exhausted: the scenario is incomplete
    /// (Python raises `AssertionError`; both end as a 500).
    fn bump_config_hash(&self, reason: Option<&str>) -> String {
        self.log(
            "bump_config_hash",
            vec![("reason", reason.map_or(PyValue::None, s))],
        );
        let mut state = self.state.lock();
        let salt = state.bump_salts.pop_front();
        let salt = salt.unwrap_or_else(|| {
            panic!("bump_config_hash called but recorder.bump_salts is exhausted")
        });
        state.salt.clone_from(&salt);
        let hash = match state.camera_config.as_ref().filter(|config| truthy(config)) {
            Some(config) => {
                pycompat::config_hash::config_hash(config, &salt).unwrap_or_else(|_| "?".to_owned())
            }
            None => "?".to_owned(),
        };
        drop(state);
        tracing::info!("[config_hash] bumped salt (reason={reason:?}); new hash={hash}");
        hash
    }

    fn needs_restart(&self) -> bool {
        false
    }
}

impl Recorder for MockEngine {
    fn config_file(&self) -> Option<String> {
        self.state.lock().config_file.clone()
    }

    fn camera_config(&self) -> Option<PyValue> {
        self.state.lock().camera_config.clone()
    }

    fn excluded_serials(&self) -> BTreeSet<String> {
        self.state.lock().excluded.clone()
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::static_assets::test_support::fixture_path;

    /// A scenario of `fixtures/stub_scenarios`.
    pub fn scenario(id: &str) -> Scenario {
        load_scenario(&fixture_path(&format!("stub_scenarios/{id}.yaml")), None)
            .unwrap_or_else(|e| panic!("{id}: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::scenario;
    use super::*;
    use crate::static_assets::test_support::{fixture_json, fixture_path};
    use std::path::PathBuf;

    fn engine(id: &str) -> (Arc<MockEngine>, Arc<RecordingSink>, tempfile::TempDir) {
        let sink = RecordingSink::new();
        let dir = tempfile::tempdir().unwrap();
        let engine = MockEngine::with_options(
            &scenario(id),
            Arc::clone(&sink) as Arc<dyn MockSink>,
            dir.path(),
            0.0,
        );
        (engine, sink, dir)
    }

    fn configure(engine: &MockEngine, path: &str) -> Result<Vec<CameraStatus>, EngineError> {
        engine.configure(&ConfigureRequest {
            config_file: Some(PathBuf::from(path)),
            ..ConfigureRequest::default()
        })
    }

    /// Every scenario file loads, and every transcript of the oracle has its
    /// scenario (the mock is driven by nothing else).
    #[test]
    fn every_stub_scenario_loads() {
        let dir = fixture_path("stub_scenarios");
        let lib = load_library(&dir).unwrap();
        let paths = scenario_paths(&dir);
        assert_eq!(paths.len(), 38);
        let mut scripted_methods = BTreeSet::new();
        for path in &paths {
            let scenario = load_scenario(path, Some(&lib)).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(
                Some(scenario.id.as_str()),
                path.file_stem().and_then(|x| x.to_str())
            );
            assert!(scenario.clock().is_some(), "{}", scenario.id);
            for key in [
                "health",
                "dj",
                "bridge",
                "files",
                "steps",
                "disk",
                "configs_dir",
                "sync_dj",
            ] {
                assert!(scenario.section(key).is_some(), "{}: {key}", scenario.id);
            }
            // No reference or macro survives loading.
            fn check(node: &PyValue, id: &str) {
                match node {
                    PyValue::Str(text) => assert!(
                        !text.to_string_lossy().starts_with('@'),
                        "{id}: unresolved {text:?}"
                    ),
                    PyValue::List(items) => items.iter().for_each(|i| check(i, id)),
                    PyValue::Dict(pairs) => pairs.iter().for_each(|(k, v)| {
                        assert!(
                            k.as_str() != Some("use") || pairs.len() != 1,
                            "{id}: unexpanded macro"
                        );
                        check(v, id);
                    }),
                    _ => {}
                }
            }
            check(scenario.recorder(), &scenario.id);
            for (name, _) in scenario
                .recorder()
                .get("methods")
                .and_then(PyValue::as_dict)
                .unwrap()
            {
                scripted_methods.insert(py_str(name));
            }
            // The engine can be built from it and publishes its initial status.
            let sink = RecordingSink::new();
            let engine =
                MockEngine::with_time_scale(&scenario, Arc::clone(&sink) as Arc<dyn MockSink>, 0.0);
            let status = engine.status();
            assert_eq!(
                sink.take(),
                [format!("{{\"status\":\"{status}\"}}")],
                "{}",
                scenario.id
            );
            // Each transcript names the scenario it was generated from.
            let transcript = fixture_json(&format!("api/transcripts/{}.json", scenario.id));
            assert_eq!(transcript["id"].as_str(), Some(scenario.id.as_str()));
        }
        assert_eq!(
            scripted_methods.into_iter().collect::<Vec<_>>(),
            [
                "configure_cameras",
                "force_camera_ip",
                "reset",
                "reset_cameras",
                "restore_camera_defaults",
                "start_acquisition",
                "validate_sync"
            ]
        );
    }

    #[test]
    fn malformed_scenarios_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(
            fixture_path("stub_scenarios/_lib.yaml"),
            dir.path().join("_lib.yaml"),
        )
        .unwrap();
        let try_load = |name: &str, text: &str| {
            let path = dir.path().join(format!("{name}.yaml"));
            std::fs::write(&path, text).unwrap();
            load_scenario(&path, None).map(|sc| sc.id).map_err(|e| e.0)
        };
        assert_eq!(try_load("ok", "schema: 1\nid: ok\n"), Ok("ok".to_owned()));
        assert!(try_load("a", "schema: 2\nid: a\n")
            .unwrap_err()
            .contains("schema must be 1"));
        assert!(try_load("b", "schema: 1\nid: other\n")
            .unwrap_err()
            .contains("id must equal the file stem"));
        assert!(try_load("c", "schema: 1\nid: c\nbogus: 1\n")
            .unwrap_err()
            .contains("unknown keys"));
        assert!(
            try_load("d", "schema: 1\nid: d\nrecorder: {methods: {fly: []}}\n")
                .unwrap_err()
                .contains("unknown recorder method 'fly'")
        );
        assert!(try_load(
            "e",
            "schema: 1\nid: e\nrecorder: {methods: {reset: [{explode: 1}]}}\n"
        )
        .unwrap_err()
        .contains("unknown op 'explode'"));
        assert!(try_load(
            "f",
            "schema: 1\nid: f\nrecorder: {initial: {cams: \"@cams.nine\"}}\n"
        )
        .unwrap_err()
        .contains("unknown library reference '@cams.nine'"));
        assert!(try_load(
            "g",
            "schema: 1\nid: g\nrecorder: {methods: {reset: [{use: nope}]}}\n"
        )
        .unwrap_err()
        .contains("unknown op macro 'nope'"));
        assert!(try_load("h", "schema: 1\nid: h\nsteps: [{dance: 1}]\n")
            .unwrap_err()
            .contains("steps[0] has no known step kind"));
    }

    /// `new_trial_happy`: configure, then a trial with progress, a sidecar on
    /// disk and one typed record; the call log has Python's shape.
    #[test]
    fn configure_and_trial_follow_the_script() {
        let (engine, sink, dir) = engine("new_trial_happy");
        assert_eq!(sink.take(), [r#"{"status":"Uninitialized"}"#]);
        assert!(engine.camera_serials().is_empty());
        assert_eq!(engine.config_file(), None);

        let rows = configure(&engine, "/configs/rig2.yaml").unwrap();
        assert_eq!(
            sink.take(),
            [
                r#"{"status":"Configuring"}"#,
                r#"{"status":"Synchronized"}"#,
                r#"{"status":"Idle"}"#
            ]
        );
        assert_eq!(engine.config_file().as_deref(), Some("/configs/rig2.yaml"));
        assert_eq!(engine.camera_serials(), ["20000001", "20000002"]);
        assert_eq!(
            rows,
            [
                CameraStatus {
                    serial_number: "20000001".into(),
                    status: "Initialized".into(),
                    pixel_format: "BayerRG8".into(),
                    binning_horizontal: 1,
                    binning_vertical: 1,
                    width: 2048,
                    height: 1536,
                    sync_offset: 12.0,
                },
                CameraStatus {
                    serial_number: "20000002".into(),
                    sync_offset: -7.0,
                    ..rows[0].clone()
                },
            ]
        );
        assert!(engine.camera_config().unwrap().get("camera-info").is_some());

        let request = TrialRequest {
            recording_path: Some(PathBuf::from("data/p1/20260307/walk_20260307_140509")),
            max_frames: 300,
            ..TrialRequest::default()
        };
        engine.stop_acquisition();
        let records = engine.start_acquisition(&request, None).unwrap();
        assert!(
            !engine.stop_requested(),
            "start_acquisition clears a stale stop request"
        );
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].filename, "data/p1/20260307/walk_20260307_140509");
        assert_eq!(records[0].timestamp_spread, 0.0481);
        assert_eq!(records[0].duration, 3.4056);
        assert_eq!(
            records[0].recording_timestamp.to_string(),
            "2026-03-07 14:05:10.250"
        );
        assert_eq!(
            sink.take(),
            [
                r#"{"status":"Recording"}"#,
                r#"{"status":"Recording","progress":0.0}"#,
                r#"{"status":"Recording","progress":0.5}"#,
                r#"{"status":"Recording","progress":1.0}"#,
                r#"{"status":"Idle"}"#,
            ]
        );
        // The sidecar is json.dumps(synth_sidecar(...)) under the workdir.
        let sidecar = std::fs::read_to_string(
            dir.path()
                .join("data/p1/20260307/walk_20260307_140509.json"),
        )
        .unwrap();
        assert!(sidecar.starts_with(r#"{"serials": ["20000001", "20000002"], "timestamps": [[1000000000000, 1000000000100], [1000034400000, 1000034400100], "#));
        assert!(sidecar.ends_with(r#""camera_config_hash": "deadbeef", "camera_info": {"20000001": {}, "20000002": {}}, "meta_info": {}, "system_info": {}}"#));
        let parsed = pyjson::loads(&sidecar).unwrap();
        assert_eq!(as_list(parsed.get("frame_id").unwrap()).unwrap().len(), 30);

        let calls = pyjson::dumps(&engine.calls_json(), &pyjson::Profile::COMPACT).unwrap();
        assert_eq!(
            calls,
            concat!(
                r#"[{"method":"configure_cameras","args":{"config_file":"/configs/rig2.yaml"}},"#,
                r#"{"method":"stop_acquisition","args":{}},"#,
                r#"{"method":"start_acquisition","args":{"recording_path":"data/p1/20260307/walk_20260307_140509","#,
                r#""max_frames":300,"diagnostics_level":1,"frame_skip_recovery":true,"preview":false}}]"#
            )
        );
    }

    /// The synthetic sidecar equals what `stub_recorder.synth_sidecar`
    /// produced for the oracle (file hashes recorded in the transcript tree).
    #[test]
    fn synth_sidecar_offsets_and_extra() {
        let spec = pyjson::loads(
            r#"{"path":"x.json","serials":[20000001,"20000002"],"n_frames":3,"first_frame_id":7,
                "timestamp_offsets":[{"frame":1,"cam":1,"add_ns":5000000},{"frame":-1,"cam":0,"add_ns":-1}],
                "frame_id_offsets":[{"frame":1,"cam":0,"add":2},{"frame":9,"cam":0,"add":1}],
                "camera_config_hash":"abc","extra":{"meta_info":{"k":1},"added":[1.5]}}"#,
        )
        .unwrap();
        let text =
            pyjson::dumps(&synth_sidecar(&spec).unwrap(), &pyjson::Profile::SIDECAR).unwrap();
        assert_eq!(
            text,
            concat!(
                r#"{"serials": ["20000001", "20000002"], "#,
                r#""timestamps": [[1000000000000, 1000000000100], [1000034400000, 1000039400100], [1000068799999, 1000068800100]], "#,
                r#""frame_id": [[7, 7], [10, 8], [11, 9]], "#,
                r#""real_times": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "#,
                r#""exposure_times": [15000, 15000], "frame_rates_requested": [30, 30], "frame_rates_binning": [30, 30], "#,
                r#""camera_config_hash": "abc", "camera_info": {"20000001": {}, "20000002": {}}, "#,
                r#""meta_info": {"k": 1}, "system_info": {}, "added": [1.5]}"#
            )
        );
        let bad = pyjson::loads(r#"{"serials":["a"],"n_frames":1,"timestamp_offsets":[{"frame":4,"cam":0,"add_ns":1}]}"#).unwrap();
        assert!(synth_sidecar(&bad).unwrap_err().is_type("IndexError"));
    }

    /// Successive calls take successive scripts, the last one repeats, and
    /// scripted exceptions carry Python's class and `str()`.
    #[test]
    fn call_sequences_and_exceptions() {
        let (engine, sink, _dir) = engine("validate_sync");
        sink.take();
        let first = engine.validate_sync(100, 5.0).unwrap();
        assert!(first.passed);
        assert_eq!(
            first.ptp_offsets,
            [("20000001".to_owned(), 12), ("20000002".to_owned(), -7)]
        );
        assert_eq!(
            first.camera_temperatures,
            [
                ("20000001".to_owned(), 41.5),
                ("20000002".to_owned(), 39.25)
            ]
        );
        let second = engine.validate_sync(100, 5.0).unwrap();
        assert!(!second.passed);
        assert_eq!(second.max_timespread_ms, 5.555_555_555_555_556e-5);
        assert_eq!(second.ptp_offsets[1].1, 10_000_000_000_000_000);
        let third = engine.validate_sync(100, 5.0).unwrap();
        assert!(third.max_timespread_ms.is_nan());
        let fourth = engine.validate_sync(100, 5.0).unwrap_err();
        assert_eq!(
            (fourth.exception_type.as_ref(), fourth.message.as_str()),
            ("KeyError", "'count'")
        );
        // The last script repeats.
        assert_eq!(engine.validate_sync(100, 5.0).unwrap_err(), fourth);
        assert_eq!(engine.calls().len(), 5);

        let (engine, _sink, _dir) = engine_for_force_ip();
        let mut request = ForceIpRequest::new("00:11:22:33:44:55");
        assert_eq!(
            engine.force_camera_ip(&request).unwrap(),
            ForceIpOutcome {
                mac: "00:11:22:33:44:55".into(),
                ip: "192.168.1.240".into()
            }
        );
        request.ip = Some("192.168.1.77".into());
        assert_eq!(
            engine.force_camera_ip(&request).unwrap().ip,
            "192.168.1.77",
            "\"$ip\" is the typed argument"
        );
        let not_found = engine.force_camera_ip(&request).unwrap_err();
        assert!(not_found.is_type("ValueError"));
        assert_eq!(
            not_found.message,
            "No camera with MAC 00:11:22:33:44:66 found on re-enumeration"
        );
        assert!(engine
            .force_camera_ip(&request)
            .unwrap_err()
            .is_type("RuntimeError"));
    }

    fn engine_for_force_ip() -> (Arc<MockEngine>, Arc<RecordingSink>, tempfile::TempDir) {
        engine("force_ip")
    }

    /// A method without a script fails loudly; `reset`/`close` need none and
    /// always empty the cameras and clear `config_file` but keep
    /// `camera_config`.
    #[test]
    fn unscripted_methods_and_fixed_behaviour() {
        let (engine, _sink, _dir) = engine("new_trial_happy");
        let error = engine.validate_sync(100, 5.0).unwrap_err();
        assert!(error.is_type("AssertionError"));
        assert_eq!(
            error.message,
            "StubRecorder.validate_sync called but the scenario has no script for it"
        );
        assert!(engine
            .reset_cameras()
            .unwrap_err()
            .is_type("AssertionError"));

        configure(&engine, "/configs/rig2.yaml").unwrap();
        // The real lookup of restore_camera_defaults runs before any script.
        let missing = engine.restore_camera_defaults("99999999").unwrap_err();
        assert!(missing.is_type("ValueError"));
        assert_eq!(
            missing.message,
            "Camera 99999999 not found in self.cams (have: ['20000001', '20000002'])"
        );
        // Found, but this scenario has no script for it.
        assert!(engine
            .restore_camera_defaults("20000002")
            .unwrap_err()
            .is_type("AssertionError"));

        engine.close().unwrap();
        assert!(engine.camera_serials().is_empty());
        assert_eq!(engine.config_file(), None);
        assert!(
            engine.camera_config().is_some(),
            "camera_config survives close()"
        );
        assert!(engine.camera_status().unwrap().is_empty());
        configure(&engine, "/configs/rig2.yaml").unwrap();
        engine.reset().unwrap();
        assert!(engine.camera_serials().is_empty());
        assert_eq!(
            engine.restore_camera_defaults("1").unwrap_err().message,
            "Camera 1 not found in self.cams (have: [])"
        );
    }

    /// Diagnostics are deduplicated per (serial, code) until the next trial,
    /// and unreadable cameras are reported once by `camera_status`.
    #[test]
    fn diagnostics_dedupe_and_unreadable_cameras() {
        let lib_dir = fixture_path("stub_scenarios");
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(lib_dir.join("_lib.yaml"), dir.path().join("_lib.yaml")).unwrap();
        let path = dir.path().join("diag.yaml");
        std::fs::write(
            &path,
            r#"
schema: 1
id: diag
recorder:
  initial:
    cams:
      - "@cams.a"
      - {serial: "20000002", pixel_format: BayerRG8, binning_horizontal: 1, binning_vertical: 1, width: 8, height: 4,
         sync_offset: 3, latch_error: {class: RuntimeError, text: latch}}
      - {serial: "20000003", read_error: {class: SpinnakerException, text: "Spinnaker: boom [-1010]"}}
      - {serial: "20000004", pixel_format: Mono8}
  methods:
    start_acquisition:
      - {diagnostic: {serial: "20000001", code: camera_grab_error, level: warn, message: before}}
      - {status: Recording}
      - {diagnostic: {serial: "20000001", code: camera_grab_error, level: warn, message: first, details: {n: 1}}}
      - {diagnostic: {serial: "20000001", code: camera_grab_error, level: warn, message: again}}
      - {diagnostic: {serial: "?", code: ptp, level: error, message: m, remediation: [a, b]}}
      - {diagnostic: {serial: "?", code: other, level: error, message: m2, remediation: []}}
      - {progress: 1}
      - {wait_stop: 30}
      - {status: Idle}
      - {return: []}
"#,
        )
        .unwrap();
        let sink = RecordingSink::new();
        let engine = MockEngine::with_time_scale(
            &load_scenario(&path, None).unwrap(),
            Arc::clone(&sink) as Arc<dyn MockSink>,
            0.0,
        );
        sink.take();

        let rows = engine.camera_status().unwrap();
        let summary: Vec<_> = rows
            .iter()
            .map(|r| (r.serial_number.as_str(), r.sync_offset, r.width))
            .collect();
        // 20000002: latch fails, offset stays 0.0; 20000003: unreadable;
        // 20000004: no binning key, so the read raises AttributeError.
        assert_eq!(summary, [("20000001", 12.0, 2048), ("20000002", 0.0, 8)]);
        assert_eq!(
            sink.take(),
            [concat!(
                r#"{"level":"warn","code":"camera_status_unreadable","message":"A camera handle did not respond to a basic "#,
                r#"status read: Spinnaker: boom [-1010]. Try Restart acquisition.","details":{"serial":"?"}}"#
            )]
        );
        engine.camera_status().unwrap();
        assert!(sink.take().is_empty(), "deduplicated until the next trial");
        // configure-style reads never fire it.
        assert_eq!(engine.read_camera_status(false).len(), 2);

        assert!(engine
            .start_acquisition(&TrialRequest::default(), None)
            .unwrap()
            .is_empty());
        assert_eq!(
            sink.take(),
            [
                r#"{"level":"warn","code":"camera_grab_error","message":"before","details":{"serial":"20000001"}}"#,
                r#"{"status":"Recording"}"#,
                // The dedupe set was cleared by the first status op.
                r#"{"level":"warn","code":"camera_grab_error","message":"first","details":{"serial":"20000001","n":1}}"#,
                r#"{"level":"error","code":"ptp","message":"m","details":{"serial":"?"},"remediation":["a","b"]}"#,
                r#"{"level":"error","code":"other","message":"m2","details":{"serial":"?"}}"#,
                r#"{"status":"Recording","progress":1}"#,
                r#"{"status":"Idle"}"#,
            ]
        );
        // After the trial's first status the unreadable camera is reported again.
        engine.camera_status().unwrap();
        assert_eq!(sink.take().len(), 1);
    }

    /// `wait_stop` returns as soon as `stop_acquisition` is called.
    #[test]
    fn wait_stop_observes_the_stop_latch() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(
            fixture_path("stub_scenarios/_lib.yaml"),
            dir.path().join("_lib.yaml"),
        )
        .unwrap();
        let path = dir.path().join("stop.yaml");
        std::fs::write(
            &path,
            "schema: 1\nid: stop\nrecorder:\n  methods:\n    start_acquisition:\n      - {status: Recording}\n      - {wait_stop: 60}\n      - {status: Idle}\n      - {return: []}\n",
        )
        .unwrap();
        let sink = RecordingSink::new();
        let engine = MockEngine::with_time_scale(
            &load_scenario(&path, None).unwrap(),
            Arc::clone(&sink) as Arc<dyn MockSink>,
            1.0,
        );
        let worker = {
            let engine = Arc::clone(&engine);
            std::thread::spawn(move || engine.start_acquisition(&TrialRequest::default(), None))
        };
        let started = std::time::Instant::now();
        while engine.status() != "Recording" {
            assert!(started.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(2));
        }
        engine.stop_acquisition();
        assert!(worker.join().unwrap().unwrap().is_empty());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "did not wait out the 60 s"
        );
        assert_eq!(engine.status(), "Idle");
    }

    /// The `preview` op hands synthetic frames to the preview sink, then the
    /// end marker.
    #[test]
    fn preview_frames_follow_the_formula() {
        /// (camera index, width, height, pixels)
        type Tile = (u16, u32, u32, Vec<u8>);
        #[derive(Default)]
        struct Collect {
            rows: Mutex<Vec<Vec<Tile>>>,
            ended: Mutex<u32>,
        }
        impl PreviewSink for Collect {
            fn on_row(&self, frames: &[PreviewFrame]) {
                self.rows.lock().push(
                    frames
                        .iter()
                        .map(|f| {
                            (
                                f.camera_index,
                                f.width,
                                f.height,
                                f.slab.as_slice().to_vec(),
                            )
                        })
                        .collect(),
                );
            }
            fn on_end(&self) {
                *self.ended.lock() += 1;
            }
        }
        let (engine, _sink, _dir) = engine("preview_and_select");
        let collect = Arc::new(Collect::default());
        let sink: Arc<dyn PreviewSink> = Arc::clone(&collect) as Arc<dyn PreviewSink>;
        // First call: one frame set, no end marker; second: value 7, then the end.
        assert!(engine
            .start_acquisition(&TrialRequest::default(), Some(Arc::clone(&sink)))
            .unwrap()
            .is_empty());
        assert_eq!(*collect.ended.lock(), 0);
        assert!(engine
            .start_acquisition(&TrialRequest::default(), Some(sink))
            .unwrap()
            .is_empty());
        assert_eq!(*collect.ended.lock(), 1);
        let rows = collect.rows.lock();
        assert_eq!(rows.len(), 2);
        for (row, value) in rows.iter().zip([0_usize, 7]) {
            assert_eq!(row.len(), 2);
            for (c, (index, width, height, pixels)) in row.iter().enumerate() {
                assert_eq!((*width, *height, pixels.len()), (64, 48, 64 * 48));
                assert_eq!(usize::from(*index), c);
                for (x, y) in [(0_usize, 0_usize), (63, 0), (0, 47), (63, 47), (17, 31)] {
                    assert_eq!(
                        usize::from(pixels[y * 64 + x]),
                        (3 * x + 5 * y + 40 * c + value) % 256
                    );
                }
            }
        }
        // Without a preview sink the op is skipped.
        assert!(engine
            .start_acquisition(&TrialRequest::default(), None)
            .is_ok());
    }

    #[test]
    fn substitution_rules() {
        let args = [
            ("recording_path", s("data/p1/walk")),
            ("ip", PyValue::None),
            ("max_frames", PyValue::from(300_i64)),
        ];
        let sub = |text: &str| substitute(&s(text), &args);
        assert_eq!(sub("$recording_path"), s("data/p1/walk"));
        assert_eq!(
            sub("$max_frames"),
            PyValue::from(300_i64),
            "typed, not a string"
        );
        assert_eq!(sub("$ip"), PyValue::None);
        assert_eq!(sub("${recording_path}.json"), s("data/p1/walk.json"));
        assert_eq!(
            sub("${max_frames} frames, ip=${ip}, $recording_path, $$5, ${unknown}, $unknown"),
            s("300 frames, ip=, data/p1/walk, $5, ${unknown}, $unknown")
        );
        assert_eq!(sub("$unknown"), s("$unknown"));
        assert_eq!(
            sub("no dollar brace $recording_path"),
            s("no dollar brace $recording_path")
        );
        let nested = pyjson::loads(r#"{"a":["$ip",{"$datetime":"2026-03-07T14:05:10"}]}"#).unwrap();
        assert_eq!(
            pyjson::dumps(&substitute(&nested, &args), &pyjson::Profile::COMPACT).unwrap(),
            r#"{"a":[null,{"$datetime":"2026-03-07T14:05:10"}]}"#
        );
    }

    /// Salt handling: `bump_config_hash` draws the scripted salts and hashes
    /// as Python does; `update` is the test-control partial update.
    #[test]
    fn salts_hash_and_partial_update() {
        let (engine, _sink, _dir) = engine("rig_recalibrate");
        assert_eq!(engine.salt(), "");
        let config = engine.camera_config();
        let first = engine.bump_config_hash(Some("camera bumped"));
        let salt = engine.salt();
        assert!(!salt.is_empty());
        match &config {
            Some(config) => assert_eq!(
                first,
                pycompat::config_hash::config_hash(config, &salt).unwrap()
            ),
            None => assert_eq!(first, "?"),
        }
        engine.set_salt("");
        assert_eq!(engine.salt(), "");

        engine
            .update(&pyjson::loads(r#"{"cams":[{"serial":"1"}],"config_file":null,"excluded_serials":[3,"2"],"camera_config":{}}"#).unwrap())
            .unwrap();
        assert_eq!(engine.camera_serials(), ["1"]);
        assert_eq!(engine.config_file(), None);
        assert_eq!(
            engine.excluded_serials().into_iter().collect::<Vec<_>>(),
            ["2", "3"]
        );
        assert!(engine
            .update(&pyjson::loads(r#"{"status":"x"}"#).unwrap())
            .is_err());
        let serials: BTreeSet<String> = ["9".to_owned()].into();
        engine.set_excluded_serials(&serials);
        assert_eq!(engine.excluded_serials(), serials);
        assert_eq!(
            engine.calls().last().unwrap().method,
            "set_excluded_serials"
        );
    }

    /// Installed in the server, the mock publishes through the hubs exactly
    /// what the Python application sent (the `ws_sequences` transcript).
    #[test]
    fn installed_engine_reproduces_the_ws_sequences_transcript() {
        let state = AppState::new().with_clock(Arc::new(acquisition_core::ManualClock::new(
            Duration::ZERO,
            parse_iso("2026-03-07T14:05:09.123456").unwrap(),
            parse_iso("2026-03-07T14:05:09.123456").unwrap(),
        )));
        let scenario = scenario("ws_sequences");
        let dir = tempfile::tempdir().unwrap();
        let mut status = state.ws.status.register();
        let mut diagnostics = state.ws.diagnostics.register();
        let engine = MockEngine::install(&scenario, &state, dir.path(), 0.0);
        assert_eq!(state.recording_status(), "Uninitialized");
        assert_eq!(state.recorder().status(), "Uninitialized");

        // Drive the engine as the scenario's HTTP steps would, in order.
        let transcript = fixture_json("api/transcripts/ws_sequences.json");
        let mut expected_status = Vec::new();
        let mut expected_diagnostics = Vec::new();
        for event in transcript["events"].as_array().unwrap() {
            if event["kind"] == "ws_collect" {
                let target = match event["name"].as_str().unwrap() {
                    name if name.starts_with("status") => &mut expected_status,
                    _ => &mut expected_diagnostics,
                };
                for message in event["messages"].as_array().unwrap() {
                    target.push(message["text"].as_str().unwrap().to_owned());
                }
            }
            if event["kind"] != "http" {
                continue;
            }
            let target = event["request"]["target"].as_str().unwrap();
            match target {
                "/api/v1/current_config" if event["request"]["method"] == "POST" => {
                    let body = pyjson::loads(event["request"]["body"].as_str().unwrap()).unwrap();
                    let name = body
                        .get("config")
                        .and_then(PyValue::as_str)
                        .unwrap()
                        .to_owned();
                    if name.is_empty() {
                        engine.reset().unwrap();
                    } else {
                        let _ = configure(&engine, &format!("/configs/{name}"));
                    }
                }
                "/api/v1/new_trial" | "/api/v1/preview" => {
                    if !engine.camera_serials().is_empty() {
                        let request = TrialRequest {
                            recording_path: Some(PathBuf::from(
                                "data/p1/20260307/walk_20260307_140509",
                            )),
                            ..TrialRequest::default()
                        };
                        let _ = engine.start_acquisition(&request, None);
                    }
                }
                "/api/v1/validate_sync" => drop(engine.validate_sync(100, 5.0)),
                "/api/v1/reset_cameras" => drop(engine.reset_cameras()),
                _ => {}
            }
        }
        let got_status = status.drain();
        let got_diagnostics = diagnostics.drain();
        // The transcript's clients connected after startup: skip the
        // constructor's "Uninitialized".
        assert_eq!(got_status[0], r#"{"status":"Uninitialized"}"#);
        // Every status/progress frame the engine itself produced appears, in
        // order, in the transcript (which also contains frames the routes
        // produce, e.g. the trial_failed Idle).
        let mut cursor = 0;
        for frame in &got_status[1..] {
            let found = expected_status[cursor..].iter().position(|e| e == frame);
            let Some(offset) = found else {
                panic!("engine frame {frame} is not in the transcript after position {cursor}")
            };
            cursor += offset + 1;
        }
        assert!(got_status.len() > 10, "the scenario exercised the engine");
        for frame in &got_diagnostics {
            assert!(
                expected_diagnostics.contains(frame),
                "diagnostic {frame} is not in the transcript"
            );
        }
        assert!(!got_diagnostics.is_empty());
    }
}
