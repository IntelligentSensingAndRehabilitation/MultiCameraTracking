//! Shared helpers of the `recdb` integration tests: fixture access, the
//! Python tools (canonical dump, oracle runner), and the Rust executor of the
//! operation scripts that `tests/gen/oracle_ops.py` runs against the Python
//! oracle.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::{NaiveDate, NaiveDateTime};
use pycompat::pyjson::{dumps, loads, Profile, PyValue};
use recdb::crud;
use recdb::encodings::{decode_date, decode_datetime, int_to_float};
use recdb::models::{
    NewPhoto, NewRecording, ParticipantOut, RecordingMetadata, SessionOut, ValidationError,
};
use recdb::store::{RecDb, RecDbConfig, RecDbError};
use tempfile::TempDir;

/// `crates/recdb/tests/fixtures`: goldens written by `tests/gen/gen_fixtures.py`.
pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn workspace_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn read_fixture(name: &str) -> String {
    let path = fixtures_dir().join(name);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn json(text: &str) -> PyValue {
    loads(text).unwrap_or_else(|e| panic!("fixture JSON does not parse: {e}"))
}

/// The lines of a `.jsonl` fixture, parsed.
pub fn read_jsonl(name: &str) -> Vec<PyValue> {
    read_fixture(name).lines().map(json).collect()
}

pub fn field<'a>(value: &'a PyValue, key: &str) -> Option<&'a PyValue> {
    value.get(key).filter(|v| !v.is_none())
}

pub fn text_field(value: &PyValue, key: &str) -> Option<String> {
    field(value, key).map(|v| {
        v.as_str()
            .unwrap_or_else(|| panic!("{key} is not a plain string: {v:?}"))
            .to_owned()
    })
}

pub fn req_text(value: &PyValue, key: &str) -> String {
    text_field(value, key).unwrap_or_else(|| panic!("missing {key} in {value:?}"))
}

fn float_field(value: &PyValue, key: &str) -> Option<f64> {
    field(value, key).map(|v| match v {
        PyValue::Float(float) => *float,
        PyValue::Int(int) => int_to_float(int).expect("op numbers fit a double"),
        other => panic!("{key} is not a number: {other:?}"),
    })
}

fn date_field(value: &PyValue, key: &str) -> Option<NaiveDate> {
    text_field(value, key).map(|text| decode_date(&text).expect("op dates are ISO dates"))
}

fn datetime_field(value: &PyValue, key: &str) -> NaiveDateTime {
    decode_datetime(&req_text(value, key)).expect("op timestamps are ISO timestamps")
}

// ---------------------------------------------------------------------------
// Python tools
// ---------------------------------------------------------------------------

/// `python3` (or `$MCT_PYTHON`) with the plan §9.0 guards loaded: no
/// DataJoint, no real PySpin.
pub fn python() -> Command {
    let mut command = Command::new(std::env::var("MCT_PYTHON").unwrap_or_else(|_| "python3".into()));
    let guards = workspace_dir().join("oracle/guards");
    let mut python_path = guards.into_os_string();
    if let Some(existing) = std::env::var_os("PYTHONPATH") {
        python_path.push(":");
        python_path.push(existing);
    }
    command
        .env("PYTHONPATH", python_path)
        .env("MCT_NO_HW", "1")
        .env("MCT_DATAJOINT", "off");
    command
}

fn run(mut command: Command, what: &str) -> String {
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("cannot run python3 for {what}: {e} (these tests need python3)"));
    assert!(
        output.status.success(),
        "{what} failed ({}):\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("tool output is UTF-8")
}

/// The canonical dump of a database: `tools/equiv/sqldump.py` (plan §8), the
/// same script that produced the goldens from the Python-written files.
pub fn sqldump(db: &Path) -> String {
    let mut command = python();
    command.arg(workspace_dir().join("tools/equiv/sqldump.py")).arg(db);
    run(command, "sqldump.py")
}

/// Runs `ops` against the Python oracle (`tests/gen/oracle_ops.py run`) with
/// `root` as the working directory, and returns its results.
pub fn oracle_run(root: &Path, ops: &PyValue) -> Vec<OpResult> {
    let scratch = TempDir::new().unwrap();
    let ops_path = scratch.path().join("ops.json");
    let out_path = scratch.path().join("results.json");
    fs::write(&ops_path, dumps(ops, &Profile::SIDECAR).unwrap()).unwrap();
    let mut command = python();
    command
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/gen/oracle_ops.py"))
        .arg("run")
        .arg(root)
        .arg(&ops_path)
        .arg(&out_path);
    run(command, "oracle_ops.py run (needs sqlalchemy, pydantic and git)");
    parse_results(&fs::read_to_string(&out_path).unwrap())
}

/// A command that inserts `count` recordings through the Python oracle
/// (`oracle_ops.py writer`), one committed transaction each.
pub fn oracle_writer(root: &Path, count: usize, tag: &str) -> Command {
    let mut command = python();
    command
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/gen/oracle_ops.py"))
        .arg("writer")
        .arg(root)
        .arg(count.to_string())
        .arg(tag);
    command
}

// ---------------------------------------------------------------------------
// Op scripts
// ---------------------------------------------------------------------------

/// The outcome of one operation, in the encoding of `oracle_ops.py`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpResult {
    /// `"ok"` or `"err"`.
    pub status: String,
    /// The Python exception class for `"err"`, else empty.
    pub class: String,
    /// The response body, or the exception message.
    pub text: String,
}

pub fn parse_results(text: &str) -> Vec<OpResult> {
    json(text)
        .as_list()
        .expect("results are a list")
        .iter()
        .map(|entry| {
            let parts = entry.as_list().expect("a result is a list");
            let part = |i: usize| -> String {
                // Messages may quote a lone surrogate; compare them lossily.
                parts[i].as_pystr().expect("result parts are strings").to_string_lossy()
            };
            OpResult {
                status: part(0),
                class: part(1),
                text: part(2),
            }
        })
        .collect()
}

/// A working directory for one test: `<root>/data/recordings.db`, recording
/// paths resolved against `<root>`.
pub struct Root {
    dir: TempDir,
}

impl Root {
    pub fn new() -> Root {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("data")).unwrap();
        Root { dir }
    }

    /// A root whose database starts as a copy of a legacy fixture.
    pub fn with_base(base: Option<&str>) -> Root {
        let root = Root::new();
        if let Some(base) = base {
            fs::copy(fixtures_dir().join(base), root.db_path()).unwrap();
        }
        root
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn db_path(&self) -> PathBuf {
        self.dir.path().join("data/recordings.db")
    }

    pub fn config(&self) -> RecDbConfig {
        RecDbConfig::new(self.db_path()).with_fs_root(self.path())
    }

    pub fn open(&self) -> RecDb {
        RecDb::open_with(self.config()).expect("the database opens")
    }
}

fn ok(text: String) -> (OpResult, bool) {
    (
        OpResult {
            status: "ok".into(),
            class: String::new(),
            text,
        },
        true,
    )
}

fn validation_text(error: &ValidationError) -> String {
    let parts: Vec<String> = error
        .errors
        .iter()
        .map(|e| {
            let loc: Vec<String> = e
                .loc
                .iter()
                .map(|part| part.py_str().expect("loc parts are scalars").to_string_lossy())
                .collect();
            format!("{}:{}", loc.join("."), e.kind.type_name())
        })
        .collect();
    format!("{}|{}", error.model, parts.join(";"))
}

/// Maps an error to the oracle's encoding. The flag says whether the message
/// is expected to equal Python's: decode and serialization failures are
/// compared by exception class only (their texts are CPython internals).
fn err(error: &RecDbError) -> (OpResult, bool) {
    let class = error
        .python_exception()
        .unwrap_or_else(|| panic!("an error with no Python counterpart: {error}"));
    let (text, exact) = match error {
        RecDbError::Validation(validation) => (validation_text(validation), true),
        RecDbError::Decode { .. } | RecDbError::Json(_) => (error.to_string(), false),
        other => (other.to_string(), true),
    };
    (
        OpResult {
            status: "err".into(),
            class: class.to_owned(),
            text,
        },
        exact,
    )
}

/// A response body: `JSONResponse.render` of the wire value.
fn body(wire: &PyValue) -> (OpResult, bool) {
    match dumps(wire, &Profile::COMPACT_STRICT) {
        Ok(text) => ok(text),
        Err(error) => err(&RecDbError::Json(error)),
    }
}

fn finish<T>(result: Result<T, RecDbError>, render: impl FnOnce(T) -> (OpResult, bool)) -> (OpResult, bool) {
    match result {
        Ok(value) => render(value),
        Err(error) => err(&error),
    }
}

fn tree_listing(root: &Path) -> String {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let rel = path.strip_prefix(root).unwrap().to_str().unwrap().to_owned();
            if path.is_dir() {
                out.push(format!("{rel}/"));
                walk(root, &path, out);
            } else if !rel.starts_with("data/recordings.db") {
                out.push(rel);
            }
        }
    }
    let mut entries = Vec::new();
    walk(root, root, &mut entries);
    entries.sort();
    entries.join("\n")
}

/// Runs one operation through `recdb`. On `reopen` the handle is closed and
/// the file opened again, as a server restart does.
pub fn run_op(root: &Root, slot: &mut Option<RecDb>, op: &PyValue) -> (OpResult, bool) {
    let kind = req_text(op, "op");
    if kind == "reopen" {
        let config = slot.take().expect("an open database").config().clone();
        *slot = Some(RecDb::open_with(config).expect("the database reopens"));
        return ok(String::new());
    }
    let db = slot.as_ref().expect("an open database");
    match kind.as_str() {
        "mkdir" => {
            fs::create_dir_all(root.path().join(req_text(op, "path"))).unwrap();
            ok(String::new())
        }
        "touch" => {
            fs::write(root.path().join(req_text(op, "path")), b"").unwrap();
            ok(String::new())
        }
        "tree" => ok(tree_listing(root.path())),
        "sql" => {
            let script = req_text(op, "script");
            db.call(move |conn| Ok(conn.execute_batch(&script)?))
                .expect("scaffolding SQL runs");
            ok(String::new())
        }
        "add_recording" => finish(
            db.add_recording(NewRecording {
                participant_name: req_text(op, "participant_name"),
                session_date: date_field(op, "session_date").unwrap(),
                session_path: req_text(op, "session_path"),
                filename: req_text(op, "filename"),
                recording_timestamp: datetime_field(op, "recording_timestamp"),
                config_file: text_field(op, "config_file"),
                comment: text_field(op, "comment"),
                should_process: field(op, "should_process").is_none_or(|v| v.as_bool().unwrap()),
                timestamp_spread: float_field(op, "timestamp_spread"),
                duration: float_field(op, "duration"),
            }),
            |_| ok(String::new()),
        ),
        "add_photo" => finish(
            db.add_photo(NewPhoto {
                participant_name: req_text(op, "participant_name"),
                session_date: date_field(op, "session_date").unwrap(),
                session_path: req_text(op, "session_path"),
                filename: req_text(op, "filename"),
                original_filename: req_text(op, "original_filename"),
                saved_path: req_text(op, "saved_path"),
                file_size_mb: float_field(op, "file_size_mb").unwrap(),
                upload_timestamp: datetime_field(op, "upload_timestamp"),
                description: text_field(op, "description"),
            }),
            |_| ok(String::new()),
        ),
        "store_fin" => finish(
            db.store_fin(
                &req_text(op, "participant_name"),
                date_field(op, "session_date").unwrap(),
                &req_text(op, "session_path"),
                &req_text(op, "fin"),
            ),
            |_| ok(String::new()),
        ),
        "get_fin" => finish(
            db.get_fin(
                &req_text(op, "participant_name"),
                date_field(op, "session_date").unwrap(),
            ),
            |fin| body(&PyValue::from(fin)),
        ),
        "get_participant_by_fin" => finish(db.get_participant_by_fin(&req_text(op, "fin")), |found| {
            body(&found.map_or(PyValue::None, |out| out.to_wire()))
        }),
        "get_recordings" => {
            let participants = db.get_recordings(
                text_field(op, "participant_name").as_deref(),
                date_field(op, "filter_by_session_date"),
            );
            let by_date = field(op, "order_by_date").is_some_and(|v| v.as_bool().unwrap());
            if by_date {
                finish(participants.and_then(crud::sessions_by_date), |(sessions, names)| {
                    body(&PyValue::List(vec![
                        PyValue::List(sessions.iter().map(SessionOut::to_wire).collect()),
                        PyValue::from(names),
                    ]))
                })
            } else {
                finish(participants, |out| body(&ParticipantOut::list_to_wire(&out)))
            }
        }
        "modify_recording_entry" => {
            let raw = op.get("metadata").expect("modify has metadata");
            match RecordingMetadata::validate(raw) {
                Err(error) => err(&RecDbError::Validation(error)),
                Ok(metadata) => finish(
                    db.modify_recording_entry(
                        &req_text(op, "participant"),
                        &req_text(op, "filename"),
                        metadata,
                        op.get("should_process").and_then(PyValue::as_bool).unwrap(),
                    ),
                    |()| ok(String::new()),
                ),
            }
        }
        "rename_recording_entry" => finish(
            db.rename_recording_entry(
                &req_text(op, "participant"),
                &req_text(op, "filename"),
                // An empty new name is a legal (if odd) argument.
                op.get("new_filename").and_then(PyValue::as_str).unwrap(),
            ),
            |()| ok(String::new()),
        ),
        other => panic!("unknown op {other}"),
    }
}

/// Runs a list of operations and returns each result with its
/// "message is comparable" flag.
pub fn run_ops(root: &Root, db: &mut Option<RecDb>, ops: &[PyValue]) -> Vec<(OpResult, bool)> {
    ops.iter().map(|op| run_op(root, db, op)).collect()
}

/// Asserts that the Rust results equal the oracle's: status and exception
/// class always, the text whenever it is comparable.
pub fn assert_results_equal(what: &str, ops: &[PyValue], rust: &[(OpResult, bool)], python: &[OpResult]) {
    assert_eq!(rust.len(), python.len(), "{what}: result count");
    for (index, ((got, exact), want)) in rust.iter().zip(python).enumerate() {
        let context = || format!("{what}: op {index} {:?}", dumps(&ops[index], &Profile::SIDECAR));
        assert_eq!(got.status, want.status, "{}\nrust: {got:?}\npython: {want:?}", context());
        assert_eq!(got.class, want.class, "{}\nrust: {got:?}\npython: {want:?}", context());
        if *exact && got.text != want.text {
            // Show the neighbourhood of the first difference, not two whole bodies.
            let (a, b): (Vec<char>, Vec<char>) = (got.text.chars().collect(), want.text.chars().collect());
            let at = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
            let window = |chars: &[char]| -> String {
                chars[at.saturating_sub(120)..chars.len().min(at + 120)].iter().collect()
            };
            panic!(
                "{}: text differs at char {at}\n  rust:   …{}…\n  python: …{}…",
                context(),
                window(&a),
                window(&b)
            );
        }
    }
}
