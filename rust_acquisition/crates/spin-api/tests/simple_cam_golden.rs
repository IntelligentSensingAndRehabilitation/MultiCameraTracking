//! `SimpleCam` against the real `simple_pyspin` (plan §7.2, WP19 acceptance).
//!
//! `tests/golden/simple_cam.json` was recorded by
//! `tests/gen_simple_cam_golden.py`: the installed `simple_pyspin.Camera`
//! running on the oracle's `fake_pyspin`, driven through a table of steps that
//! covers every node of the camera nodemap fixture (and so every node type of
//! the PySpin surface file) in the idle, streaming, dead and closed states.
//! This test replays every step on [`SimpleCam`] over the node-level test
//! double in `common::fake` and requires, per step:
//!
//! * the same result: the same value with the same Python type, or the same
//!   exception class and `str(exception)`;
//! * the same node-level operations in the same order;
//! * the same `running` and `initialized` flags.
//!
//! Three deliberate mappings, each checked explicitly below:
//!
//! 1. Python `TypeError` (SWIG refusing an argument, or calling a non-command)
//!    is carried as `SpinError::Camera` with Python's exact text, because the
//!    frozen `SpinError` has no `TypeError` variant.
//! 2. Reading a command without calling it returns a bound method in Python;
//!    `SimpleCam::get` returns `simple_cam::method_read`.
//! 3. `fake_pyspin` logs `IsReadable`/`IsWritable` as `is_readable` /
//!    `is_writable` with the boolean result; the Rust side makes one
//!    `Node::access_mode` call, logged as `access` with the mode. The boolean
//!    must equal the mode's predicate. `fake_pyspin` also logs the write that
//!    SWIG refuses with a `TypeError`; the real SWIG layer raises before the
//!    SDK is called, and so does `SimpleCam`, so that entry has no counterpart.

mod common;

use std::collections::BTreeMap;

use serde_json::Value;

use common::fake::{self, FakeCam, FakeHandle};
use spin_api::simple_cam::{self, SimpleCam};
use spin_api::{AccessMode, InterfaceType, NodeValue, SimpleCamOps, SpinError};

fn golden() -> Value {
    common::read_json(&common::golden_dir().join("simple_cam.json"))
}

fn nodemap() -> Value {
    common::read_json(&common::golden_dir().join("nodemap_static.json"))
}

/// What a step produced on the Rust side.
enum Outcome {
    Unit(Result<(), SpinError>),
    Value(Result<NodeValue, SpinError>),
}

fn parse_access(name: &str) -> AccessMode {
    match name {
        "NI" => AccessMode::NI,
        "NA" => AccessMode::NA,
        "WO" => AccessMode::WO,
        "RO" => AccessMode::RO,
        "RW" => AccessMode::RW,
        other => panic!("unknown access mode {other}"),
    }
}

/// `true` for the log entry of a write that SWIG refused (mapping 3).
fn is_swig_refusal(op: &Value) -> bool {
    op["op"] == "write" && op["error"].as_str().is_some_and(|e| e.starts_with("in method '"))
}

/// A tagged number as f64 (`bool` counts as 0/1, as in Python).
fn numeric(tagged: &Value) -> Option<f64> {
    match tagged["t"].as_str()? {
        "bool" => tagged["v"].as_bool().map(|b| if b { 1.0 } else { 0.0 }),
        "int" | "float" => tagged["v"].as_f64(),
        _ => None,
    }
}

/// Compare one Python log entry with one Rust log entry.
fn ops_match(python: &Value, rust: &Value) -> Result<(), String> {
    let op = python["op"].as_str().unwrap_or_default();
    if op == "is_readable" || op == "is_writable" {
        if rust["op"] != "access" || rust["node"] != python["node"] || rust["map"] != python["map"] {
            return Err("expected an access-mode read of the same node".to_owned());
        }
        return match (python.get("error"), rust.get("error")) {
            (Some(a), Some(b)) if a == b => Ok(()),
            (None, None) => {
                let mode = parse_access(rust["mode"].as_str().ok_or("no mode")?);
                let predicate =
                    if op == "is_readable" { mode.is_readable() } else { mode.is_writable() };
                let expected = python["value"]["v"].as_bool().ok_or("no boolean result")?;
                if predicate == expected {
                    Ok(())
                } else {
                    Err(format!("{op} is {expected} in Python but the mode is {mode:?}"))
                }
            }
            _ => Err("one side failed, the other did not".to_owned()),
        };
    }
    if python == rust {
        return Ok(());
    }
    // A failed write: fake_pyspin logs the argument as passed (5, True), the
    // node receives it converted (5.0, 1). Everything else must be identical.
    if python.get("error").is_some() && (op == "write" || op == "write_int") {
        let same_but_value = ["op", "map", "node", "error"].iter().all(|k| python.get(*k) == rust.get(*k));
        let (a, b) = (numeric(&python["value"]), numeric(&rust["value"]));
        if same_but_value && a.is_some() && a == b {
            return Ok(());
        }
    }
    Err("entries differ".to_owned())
}

fn compare_ops(context: &str, python: &[Value], rust: &[Value]) {
    let expected: Vec<&Value> = python.iter().filter(|op| !is_swig_refusal(op)).collect();
    assert_eq!(
        expected.len(),
        rust.len(),
        "{context}: operation count differs\n python: {python:?}\n rust:   {rust:?}"
    );
    for (i, (p, r)) in expected.iter().zip(rust).enumerate() {
        if let Err(why) = ops_match(p, r) {
            panic!("{context}: operation {i}: {why}\n python: {p}\n rust:   {r}");
        }
    }
}

fn compare_result(context: &str, step: &Value, outcome: &Outcome, counts: &mut BTreeMap<String, usize>) {
    let result = &step["result"];
    let error = match outcome {
        Outcome::Unit(r) => r.as_ref().err(),
        Outcome::Value(r) => r.as_ref().err(),
    };
    if let Some(expected) = result.get("err") {
        let class = expected["type"].as_str().expect("exception class");
        let text = expected["text"].as_str().expect("exception text");
        *counts.entry(class.to_owned()).or_default() += 1;
        let Some(error) = error else {
            panic!("{context}: Python raised {class}({text:?}) but Rust succeeded");
        };
        assert_eq!(error.to_string(), text, "{context}: error text");
        if class == "TypeError" {
            // Mapping 1.
            assert!(
                matches!(error, SpinError::Camera(_)),
                "{context}: a Python TypeError must be carried as SpinError::Camera, got {error:?}"
            );
        } else {
            assert_eq!(error.python_type_name(), class, "{context}: exception class");
        }
        return;
    }
    let ok = &result["ok"];
    let tag = ok["t"].as_str().expect("value tag");
    *counts.entry(format!("ok:{tag}")).or_default() += 1;
    match (tag, outcome) {
        ("none", Outcome::Unit(Ok(()))) => {}
        ("callable", Outcome::Value(Err(e))) => {
            // Mapping 2.
            let name = step["name"].as_str().expect("name");
            assert_eq!(*e, simple_cam::method_read(name), "{context}");
        }
        ("int" | "float" | "bool" | "str", Outcome::Value(Ok(value))) => {
            let expected = fake::untag(ok).expect("a tagged value");
            assert_eq!(*value, expected, "{context}: value (type included)");
        }
        _ => panic!("{context}: Python returned {ok}, Rust returned {:?}", error.map(ToString::to_string)),
    }
}

fn run_step(cam: &mut SimpleCam<FakeCam>, handle: &FakeHandle, step: &Value) -> Outcome {
    let name = step["name"].as_str();
    match step["action"].as_str().expect("action") {
        "init" => Outcome::Unit(cam.init()),
        "start" => Outcome::Unit(cam.start()),
        "stop" => Outcome::Unit(cam.stop()),
        "close" => Outcome::Unit(cam.close()),
        "get" => Outcome::Value(cam.get(name.expect("name"))),
        "set" => {
            let value = fake::untag(&step["value"]).expect("a value to set");
            Outcome::Unit(cam.set(name.expect("name"), value))
        }
        "call" => Outcome::Unit(cam.call(name.expect("name"))),
        "kill" => {
            handle.kill();
            Outcome::Unit(Ok(()))
        }
        other => panic!("unknown action {other}"),
    }
}

#[test]
fn simple_cam_matches_simple_pyspin_step_for_step() {
    let golden = golden();
    assert_eq!(golden["schema"], "mct-simple-cam-golden");
    let nodemap = nodemap();
    let manifest = common::read_json(&common::golden_dir().join("MANIFEST.json"));
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut steps = 0usize;
    let mut touched: BTreeMap<String, usize> = BTreeMap::new();

    let sessions = golden["sessions"].as_array().expect("sessions");
    for session in sessions {
        let session_name = session["name"].as_str().expect("session name");
        let (raw, handle) = FakeCam::new(&nodemap, session["dead_mode"].as_str().expect("dead_mode"));
        let mut cam = SimpleCam::with_lock(raw, session["lock"].as_bool().expect("lock"));
        assert!(handle.take_log().is_empty(), "constructing SimpleCam touches nothing");
        for (i, step) in session["steps"].as_array().expect("steps").iter().enumerate() {
            let context = format!(
                "session {session_name}, step {i} ({} {})",
                step["action"].as_str().unwrap_or("?"),
                step["name"].as_str().unwrap_or("")
            );
            let outcome = run_step(&mut cam, &handle, step);
            compare_result(&context, step, &outcome, &mut counts);
            compare_ops(&context, step["ops"].as_array().expect("ops"), &handle.take_log());
            assert_eq!(cam.is_running(), step["running"], "{context}: running flag");
            assert_eq!(cam.is_initialized(), step["initialized"], "{context}: initialized flag");
            if let Some(name) = step["name"].as_str() {
                *touched.entry(name.to_owned()).or_default() += 1;
            }
            steps += 1;
        }
    }

    // The replay was not vacuous: every session and step of the manifest ran...
    assert_eq!(sessions.len() as u64, manifest["counts"]["sessions"].as_u64().expect("sessions"));
    assert_eq!(steps as u64, manifest["counts"]["steps"].as_u64().expect("steps"));
    assert!(steps > 1000, "only {steps} steps");
    // ... every outcome class occurred ...
    for class in [
        "CameraError", "AttributeError", "SpinnakerException", "TypeError", "ok:none", "ok:int",
        "ok:float", "ok:bool", "ok:str", "ok:callable",
    ] {
        assert!(counts.get(class).copied().unwrap_or(0) >= 5, "too few {class} outcomes: {counts:?}");
    }
    // ... and every node of the nodemap, of every node type, was exercised.
    let (_, handle) = FakeCam::new(&nodemap, "unreadable");
    let mut types = BTreeMap::new();
    for (name, ty) in handle.nodes() {
        assert!(touched.get(&name).copied().unwrap_or(0) >= 4, "node {name} was not exercised");
        *types.entry(format!("{ty:?}")).or_insert(0usize) += 1;
    }
    for ty in ["Integer", "Float", "Boolean", "String", "Enumeration", "Command", "Category"] {
        assert!(types.contains_key(ty), "the nodemap has no {ty} node");
    }
}

fn initialized_camera() -> (SimpleCam<FakeCam>, FakeHandle) {
    let (raw, handle) = FakeCam::new(&nodemap(), "unreadable");
    let mut cam = SimpleCam::new(raw);
    cam.init().expect("init");
    handle.take_log();
    (cam, handle)
}

#[test]
fn init_walks_the_camera_nodemap_once_and_files_nodes_by_type() {
    let (raw, handle) = FakeCam::new(&nodemap(), "unreadable");
    let mut cam = SimpleCam::new(raw);
    assert!(cam.is_locked() && !cam.is_initialized() && cam.node_types().is_empty());
    cam.init().expect("init");
    let ops: Vec<String> =
        handle.take_log().iter().map(|op| op["op"].as_str().unwrap_or_default().to_owned()).collect();
    assert_eq!(ops, ["Init", "GetNodeMap", "GetNodes"]);
    assert_eq!(cam.node_types(), handle.nodes().as_slice());
    for (name, ty) in handle.nodes() {
        let attribute = matches!(
            ty,
            InterfaceType::Integer
                | InterfaceType::Float
                | InterfaceType::Boolean
                | InterfaceType::String
                | InterfaceType::Enumeration
        );
        assert_eq!(cam.has_attribute(&name), attribute, "{name}");
        assert_eq!(cam.has_method(&name), ty == InterfaceType::Command, "{name}");
        assert_eq!(cam.node_type(&name), Some(ty));
    }
    // K14: a TL-stream node is not in the camera nodemap, so it is unknown.
    assert_eq!(
        cam.get("StreamDroppedFrameCount"),
        Err(SpinError::unknown_attribute("StreamDroppedFrameCount"))
    );
}

#[test]
fn enumerations_go_through_to_string_and_from_string() {
    let (mut cam, handle) = initialized_camera();
    assert_eq!(cam.get("PixelFormat"), Ok(NodeValue::Str("BayerRG8".into())));
    cam.set("PixelFormat", NodeValue::Str("Mono8".into())).expect("write");
    assert_eq!(cam.get("PixelFormat"), Ok(NodeValue::Str("Mono8".into())));
    // The test double refuses GetValue/SetValue on an enumeration with PySpin's
    // AttributeError, so success proves the ToString/FromString path was taken.
    let ops: Vec<String> =
        handle.take_log().iter().map(|op| op["op"].as_str().unwrap_or_default().to_owned()).collect();
    assert_eq!(ops, ["access", "read", "access", "write", "access", "read"]);
}

#[test]
fn integers_written_to_float_nodes_are_converted() {
    let (mut cam, handle) = initialized_camera();
    cam.set("ExposureTime", NodeValue::Int(15000)).expect("write");
    let log = handle.take_log();
    assert_eq!(log[1]["op"], "write");
    assert_eq!(log[1]["value"], serde_json::json!({"t": "float", "v": 15000.0}));
    assert_eq!(cam.get("ExposureTime"), Ok(NodeValue::Float(15000.0)));
}

#[test]
fn commands_execute_without_access_check_or_is_done_wait() {
    let (mut cam, handle) = initialized_camera();
    cam.call("TimestampLatch").expect("execute");
    let log = handle.take_log();
    assert_eq!(log.len(), 1, "exactly one SDK call: {log:?}");
    assert_eq!(log[0]["op"], "exec");
}

#[test]
fn close_stops_and_drops_the_handle_without_deinit() {
    let (mut cam, handle) = initialized_camera();
    cam.start().expect("start");
    assert!(cam.raw().is_some() && cam.raw_mut().is_some());
    cam.close().expect("close");
    let ops: Vec<String> =
        handle.take_log().iter().map(|op| op["op"].as_str().unwrap_or_default().to_owned()).collect();
    assert_eq!(ops, ["BeginAcquisition", "EndAcquisition"], "no DeInit");
    assert!(cam.raw().is_none() && cam.raw_mut().is_none());
    assert!(!handle.handle_alive(), "close() must drop the camera handle");
    // The device was left initialized: close() is not DeInit.
    assert_eq!(handle.device_state(), (true, false));
    assert!(!cam.is_running() && !cam.is_initialized());
}

#[test]
fn lookups_of_cached_pointers_are_marked_and_silent() {
    let (mut cam, handle) = initialized_camera();
    cam.get("Width").expect("read");
    cam.set("Width", NodeValue::Int(640)).expect("write");
    cam.call("TimestampLatch").expect("execute");
    for op in handle.take_log() {
        assert!(
            op["op"] != "GetNodeMap" && op["op"] != "GetNode",
            "attribute access must not look like a GetNodeMap/GetNode call: {op}"
        );
    }
    assert!(!simple_cam::in_cached_pointer_lookup(), "the scope ends with the access");
    // The engine's own explicit lookups (restore_camera_defaults) are logged.
    use spin_api::{NodeMap, NodeMapKind, RawCamera};
    let raw = cam.raw().expect("handle");
    let map = raw.node_map(NodeMapKind::Camera).expect("map");
    assert!(map.node("UserSetSelector").expect("lookup").is_some());
    let ops: Vec<String> =
        handle.take_log().iter().map(|op| op["op"].as_str().unwrap_or_default().to_owned()).collect();
    assert_eq!(ops, ["GetNodeMap", "GetNode"]);
}

#[test]
fn into_raw_returns_the_handle_untouched() {
    let (cam, handle) = initialized_camera();
    let raw = cam.into_raw().expect("handle");
    assert!(handle.take_log().is_empty());
    drop(raw);
    assert!(!handle.handle_alive());
}
