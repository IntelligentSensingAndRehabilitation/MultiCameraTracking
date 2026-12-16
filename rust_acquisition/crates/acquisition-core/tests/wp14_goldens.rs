//! WP14 golden tests: classify, serial decode, `_fire_diagnostic_once`,
//! throttled print and console lines against the Python oracle.
//!
//! Two fixture sets are read:
//!
//! * `fixtures/pure/{classify,serial_decode}` (WP03, `oracle/gen_pure.py`);
//! * `tests/wp14/goldens` (`tests/wp14/gen_goldens.py`), which executes the
//!   oracle's own statements: the nested `throttled_print`, the real
//!   `_fire_diagnostic_once`, the grab loop's exception handler and every
//!   `print` call site.
//!
//! Nothing here is compared with values computed by the Rust code under test.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};

use acquisition_core::console::line::{self, CameraSelection, FrameSkip, PtpJump};
use acquisition_core::console::pyfmt::PyItem;
use acquisition_core::console::{
    CaptureConsole, ErrorType, ThrottledPrinter, ERROR_PRINT_INTERVAL_S,
};
use acquisition_core::diag::{
    envelope_value, Diagnostic, DiagnosticsOnce, FireOutcome, UNKNOWN_SERIAL,
};
use acquisition_core::engine_handle::{
    DiagLevel, DiagValue, DiagnosticEnvelope, StatusBus, StatusEvent,
};
use acquisition_core::errors::{self, classify_spinnaker_error, GrabErrorKind, CLASSIFY_TABLE};
use acquisition_core::serial_chunk::{
    encode_count, process_serial_data, SerialChunkSource, SerialDecode, SerialText,
};
use parking_lot::Mutex;
use serde_json::Value;
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Fixture access
// ---------------------------------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn pure_dir() -> PathBuf {
    workspace_root().join("fixtures/pure")
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/wp14/goldens")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

fn jsonl(path: &Path) -> Vec<Value> {
    let rows: Vec<Value> = read(path)
        .lines()
        .enumerate()
        .map(|(n, text)| {
            serde_json::from_str(text)
                .unwrap_or_else(|e| panic!("{}:{}: {e}", path.display(), n + 1))
        })
        .collect();
    assert!(!rows.is_empty(), "{} is empty", path.display());
    rows
}

fn json(path: &Path) -> Value {
    serde_json::from_str(&read(path)).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn sha256_hex(path: &Path) -> String {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    hex::encode(Sha256::digest(bytes))
}

fn text<'a>(row: &'a Value, key: &str) -> &'a str {
    row[key].as_str().unwrap_or_else(|| panic!("`{key}` is not a string in {row}"))
}

fn int(row: &Value, key: &str) -> i64 {
    row[key].as_i64().unwrap_or_else(|| panic!("`{key}` is not an integer in {row}"))
}

fn opt_int(row: &Value, key: &str) -> Option<i64> {
    if row[key].is_null() {
        None
    } else {
        Some(int(row, key))
    }
}

fn boolean(row: &Value, key: &str) -> bool {
    row[key].as_bool().unwrap_or_else(|| panic!("`{key}` is not a bool in {row}"))
}

/// A typed float `{"f": "<16 hex digits>"}`.
fn float_bits(value: &Value) -> f64 {
    let hex = value["f"].as_str().unwrap_or_else(|| panic!("not a typed float: {value}"));
    f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
}

fn float(row: &Value, key: &str) -> f64 {
    float_bits(&row[key])
}

// ---------------------------------------------------------------------------
// Typed values (fixtures/pure/README.md §2)
// ---------------------------------------------------------------------------

/// A Python value with its exact type, bits and order.
#[derive(Debug, Clone, PartialEq)]
enum Tv {
    Null,
    Bool(bool),
    Int(i128),
    Float(u64),
    /// A `str` as code points (it may hold lone surrogates).
    Str(Vec<u32>),
    List(Vec<Tv>),
    Dict(Vec<(Tv, Tv)>),
}

impl Tv {
    fn str(text: &str) -> Self {
        Self::Str(text.chars().map(u32::from).collect())
    }

    fn parse(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::String(s) => Self::str(s),
            Value::Array(items) => Self::List(items.iter().map(Self::parse).collect()),
            Value::Object(map) => {
                assert_eq!(map.len(), 1, "typed value object with several keys: {value}");
                let (tag, inner) = map.iter().next().unwrap();
                match tag.as_str() {
                    "i" => Self::Int(inner.as_str().unwrap().parse().unwrap()),
                    "f" => Self::Float(u64::from_str_radix(inner.as_str().unwrap(), 16).unwrap()),
                    "u" => Self::Str(
                        inner
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|cp| u32::try_from(cp.as_u64().unwrap()).unwrap())
                            .collect(),
                    ),
                    "d" => Self::Dict(
                        inner
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|pair| (Self::parse(&pair[0]), Self::parse(&pair[1])))
                            .collect(),
                    ),
                    other => panic!("unknown typed value tag {other}"),
                }
            }
            Value::Number(_) => panic!("bare number in a typed value: {value}"),
        }
    }

    fn from_diag(value: &DiagValue) -> Self {
        match value {
            DiagValue::Null => Self::Null,
            DiagValue::Bool(b) => Self::Bool(*b),
            DiagValue::Int(i) => Self::Int(i128::from(*i)),
            DiagValue::Float(x) => Self::Float(x.to_bits()),
            DiagValue::Str(s) => Self::str(s),
            DiagValue::List(items) => Self::List(items.iter().map(Self::from_diag).collect()),
            DiagValue::Dict(entries) => Self::Dict(
                entries.iter().map(|(k, v)| (Self::str(k), Self::from_diag(v))).collect(),
            ),
        }
    }

    fn to_diag(&self) -> DiagValue {
        match self {
            Self::Null => DiagValue::Null,
            Self::Bool(b) => DiagValue::Bool(*b),
            Self::Int(i) => DiagValue::Int(i64::try_from(*i).unwrap()),
            Self::Float(bits) => DiagValue::Float(f64::from_bits(*bits)),
            Self::Str(_) => DiagValue::Str(self.as_string()),
            Self::List(items) => DiagValue::List(items.iter().map(Self::to_diag).collect()),
            Self::Dict(entries) => {
                DiagValue::Dict(entries.iter().map(|(k, v)| (k.as_string(), v.to_diag())).collect())
            }
        }
    }

    fn as_string(&self) -> String {
        match self {
            Self::Str(cps) => {
                cps.iter().map(|&cp| char::from_u32(cp).expect("lone surrogate")).collect()
            }
            other => panic!("not a string: {other:?}"),
        }
    }
}

fn level(name: &str) -> DiagLevel {
    [DiagLevel::Ok, DiagLevel::Info, DiagLevel::Warn, DiagLevel::Error]
        .into_iter()
        .find(|l| l.as_str() == name)
        .unwrap_or_else(|| panic!("unknown level {name}"))
}

/// Compare an envelope with the golden record of what the Python callback got.
fn assert_envelope(envelope: &DiagnosticEnvelope, golden: &Value, context: &str) {
    let got = Tv::from_diag(&envelope_value(envelope));
    let want = Tv::parse(&golden["value"]);
    assert_eq!(got, want, "{context}: envelope differs from\n{}", golden["dumps"]);
}

// ---------------------------------------------------------------------------
// Staleness
// ---------------------------------------------------------------------------

#[test]
fn goldens_are_not_stale() {
    let manifest = json(&golden_dir().join("MANIFEST.json"));
    assert_eq!(manifest["schema"], "mct-wp14-goldens/1");

    // The generator that wrote the goldens is the one in the tree.
    let generator = workspace_root().join("..").join(text(&manifest, "generator"));
    assert_eq!(
        sha256_hex(&generator),
        text(&manifest, "generator_sha256"),
        "tests/wp14/gen_goldens.py changed: regenerate the goldens"
    );

    // Every golden file is the one the generator wrote.
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 5);
    for (name, sha) in files {
        assert_eq!(
            sha256_hex(&golden_dir().join(name)),
            sha.as_str().unwrap(),
            "{name} was edited"
        );
    }

    // Both fixture sets come from the same oracle O (same engine source, same
    // classifier source).
    let pure = json(&pure_dir().join("MANIFEST.json"));
    let fra = "multi_camera/acquisition/flir_recording_api.py";
    assert_eq!(
        manifest["oracle"]["sources"][fra]["sha256"], pure["oracle"]["sources"][fra]["sha256"],
        "the WP14 goldens and fixtures/pure were generated from different oracle sources"
    );
    assert_eq!(manifest["oracle"]["base_commit"], pure["oracle"]["base_commit"]);
    assert_eq!(manifest["oracle"]["patches"], pure["oracle"]["patches"]);
    assert_eq!(
        manifest["function_source_sha256"]["classify_spinnaker_error"],
        pure["oracle"]["function_source_sha256"]["flir_recording_api.classify_spinnaker_error"]
    );

    // The interval constant was read from the oracle's source.
    assert_eq!(
        float(&manifest, "error_print_interval_s").to_bits(),
        ERROR_PRINT_INTERVAL_S.to_bits()
    );
}

// ---------------------------------------------------------------------------
// classify_spinnaker_error (Appendix C.3)
// ---------------------------------------------------------------------------

/// `json.dumps` of the classification dict. The table is plain ASCII without
/// characters that JSON escapes, which the test asserts.
fn dumps_classified(row: &errors::Classified) -> String {
    let plain = |s: &str| {
        assert!(s.chars().all(|c| (' '..='~').contains(&c) && c != '"' && c != '\\'), "{s}");
        format!("\"{s}\"")
    };
    let steps: Vec<String> = row.remediation.iter().map(|s| plain(s)).collect();
    format!(
        "{{\"code\": {}, \"level\": {}, \"message\": {}, \"remediation\": [{}]}}",
        plain(row.code),
        plain(row.level.as_str()),
        plain(row.message),
        steps.join(", ")
    )
}

#[test]
fn classify_matches_the_oracle_table_verbatim() {
    let rows = jsonl(&pure_dir().join("classify/cases.jsonl"));
    assert_eq!(rows.len(), 72);
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for row in &rows {
        let name = text(row, "name");
        let got = classify_spinnaker_error(text(row, "message"));
        let want = &row["result"];
        match (got, want.is_null()) {
            (None, true) => {
                assert_eq!(text(row, "sidecar"), "null", "{name}");
                *seen.entry("(none)".to_owned()).or_default() += 1;
            }
            (Some(got), false) => {
                // Key order of the Python dict.
                let keys: Vec<&str> =
                    want.as_object().unwrap().keys().map(String::as_str).collect();
                assert_eq!(keys, ["code", "level", "message", "remediation"], "{name}");
                assert_eq!(got.code, text(want, "code"), "{name}");
                assert_eq!(got.level.as_str(), text(want, "level"), "{name}");
                assert_eq!(got.message, text(want, "message"), "{name}");
                let steps: Vec<&str> = want["remediation"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s.as_str().unwrap())
                    .collect();
                assert_eq!(got.remediation, steps.as_slice(), "{name}");
                assert_eq!(dumps_classified(got), text(row, "sidecar"), "{name}");
                *seen.entry(got.code.to_owned()).or_default() += 1;
            }
            (got, _) => panic!("{name}: got {got:?}, oracle says {want}"),
        }
    }
    // The fixture exercises every row of the table and the fall-through.
    for row in CLASSIFY_TABLE {
        assert!(seen.get(row.code).copied().unwrap_or(0) >= 2, "{}: {seen:?}", row.code);
    }
    assert!(seen["(none)"] >= 3, "{seen:?}");
}

// ---------------------------------------------------------------------------
// process_serial_data
// ---------------------------------------------------------------------------

struct RecordingCamera {
    length: i64,
    data: SerialText,
    reads: Vec<&'static str>,
}

impl SerialChunkSource for RecordingCamera {
    type Error = std::convert::Infallible;

    fn chunk_serial_data_length(&mut self) -> Result<i64, Self::Error> {
        self.reads.push("ChunkSerialDataLength");
        Ok(self.length)
    }

    fn chunk_serial_data(&mut self) -> Result<SerialText, Self::Error> {
        self.reads.push("ChunkSerialData");
        Ok(self.data)
    }
}

fn code_points(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|cp| u32::try_from(cp.as_u64().unwrap()).unwrap())
        .collect()
}

#[test]
fn serial_decode_matches_the_oracle() {
    let rows = jsonl(&pure_dir().join("serial_decode/cases.jsonl"));
    assert_eq!(rows.len(), 453);
    let (mut raw_cases, mut nul_cases, mut decoded, mut surrogates, mut empty_strings) =
        (0, 0, 0, 0, 0);
    for row in &rows {
        let name = text(row, "name");
        let data = code_points(&row["data"]);
        let tags: Vec<&str> =
            row["tags"].as_array().unwrap().iter().map(|t| t.as_str().unwrap()).collect();
        let data_text = SerialText::from_code_points(data.iter().copied())
            .unwrap_or_else(|e| panic!("{name}: {e}"));

        // String level: the oracle's real input.
        let mut camera =
            RecordingCamera { length: int(row, "length"), data: data_text, reads: Vec::new() };
        let Ok(got) = process_serial_data(text(row, "line3"), &mut camera);
        let want_reads: Vec<&str> =
            row["reads"].as_array().unwrap().iter().map(|r| r.as_str().unwrap()).collect();
        assert_eq!(camera.reads, want_reads, "{name}: node reads");
        let want_msg = match Tv::parse(&row["serial_msg"]) {
            Tv::List(items) if items.is_empty() => None,
            Tv::Str(cps) => Some(cps),
            other => panic!("{name}: unexpected serial_msg {other:?}"),
        };
        assert_eq!(
            got.serial_msg.map(|m| m.code_points().to_vec()),
            want_msg,
            "{name}: serial_msg"
        );
        let Tv::Int(want_count) = Tv::parse(&row["frame_count"]) else {
            panic!("{name}: frame_count")
        };
        assert_eq!(i128::from(got.frame_count), want_count, "{name}: frame_count");
        if got.serial_msg.is_some() {
            decoded += 1;
            assert!(got.frame_count >= 0, "{name}");
        } else {
            assert_eq!(got, SerialDecode::NONE, "{name}");
        }
        if got.serial_msg.is_some_and(|m| m.has_lone_surrogate()) {
            surrogates += 1;
        }
        if got.serial_msg.is_some_and(|m| m.is_empty()) {
            empty_strings += 1;
        }

        // Byte level: the NUL-terminated surrogateescape model.
        if let Some(raw_hex) = row.get("raw_bytes") {
            assert!(tags.contains(&"raw_model"), "{name}");
            let raw = hex::decode(raw_hex.as_str().unwrap()).unwrap();
            let from_raw =
                SerialText::from_c_string(&raw).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(from_raw.code_points(), data.as_slice(), "{name}: byte model of {raw:02x?}");
            raw_cases += 1;
            if tags.contains(&"nul_truncation") {
                nul_cases += 1;
                assert!(raw.contains(&0) && from_raw.len() < raw.len(), "{name}");
            }
        } else {
            assert!(!tags.contains(&"raw_model"), "{name}");
        }
    }
    assert_eq!(raw_cases, 430);
    assert!(nul_cases >= 4, "{nul_cases} NUL truncation cases");
    assert!(
        decoded > 300 && surrogates > 50 && empty_strings > 0,
        "{decoded} {surrogates} {empty_strings}"
    );

    // The documented consequence of the model: count 128 decodes as 0.
    let case = rows
        .iter()
        .find(|row| {
            row.get("raw_bytes").and_then(Value::as_str) == Some(&hex::encode(encode_count(128)))
        })
        .expect("the fixture has the count-128 chunk");
    assert_eq!(Tv::parse(&case["frame_count"]), Tv::Int(0));
    assert_eq!(Tv::parse(&case["serial_msg"]), Tv::str(""));
}

// ---------------------------------------------------------------------------
// throttled_print with a scripted clock
// ---------------------------------------------------------------------------

#[test]
fn throttled_print_matches_the_oracle_closure() {
    let cases = jsonl(&golden_dir().join("throttle.jsonl"));
    assert!(cases.len() >= 70);
    let (mut printed, mut suppressed, mut suffixed) = (0, 0, 0);
    for case in &cases {
        let name = text(case, "name");
        let mut printer = ThrottledPrinter::new();
        for (n, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            // `count: null` is a counter key that does not exist (`.get(type, 0)`).
            let count = step["count"].as_u64().unwrap_or(0);
            let got =
                printer.poll(text(step, "type"), float(step, "now"), || count, text(step, "msg"));
            let want = step["out"].as_str();
            assert_eq!(got.as_deref(), want, "{name} step {n}: {step}");
            match want {
                Some(line) => {
                    printed += 1;
                    suffixed += usize::from(line.ends_with(" total)"));
                }
                None => suppressed += 1,
            }
        }
    }
    assert!(
        printed > 300 && suppressed > 300 && suffixed > 100,
        "{printed} {suppressed} {suffixed}"
    );
}

// ---------------------------------------------------------------------------
// _fire_diagnostic_once
// ---------------------------------------------------------------------------

thread_local! {
    /// Set while a test bus panics on purpose, to keep the test output clean.
    static EXPECTED_PANIC: Cell<bool> = const { Cell::new(false) };
}

fn quiet_expected_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !EXPECTED_PANIC.with(Cell::get) {
                previous(info);
            }
        }));
    });
}

/// The Python test callback: records the envelope, then raises if told to.
#[derive(Default)]
struct ScriptedBus {
    received: Mutex<Vec<DiagnosticEnvelope>>,
    raise_next: Mutex<Option<String>>,
}

impl StatusBus for ScriptedBus {
    fn publish_status(&self, _event: StatusEvent) {
        panic!("a diagnostic must not publish a status");
    }

    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        self.received.lock().push(envelope);
        if let Some(message) = self.raise_next.lock().take() {
            EXPECTED_PANIC.with(|flag| flag.set(true));
            std::panic::panic_any(message);
        }
    }
}

#[test]
fn fire_diagnostic_once_matches_the_oracle() {
    quiet_expected_panics();
    let cases = jsonl(&golden_dir().join("fire_once.jsonl"));
    let (mut fires, mut published, mut raised, mut clears) = (0, 0, 0, 0);
    for case in &cases {
        let name = text(case, "name");
        let bus = Arc::new(ScriptedBus::default());
        let console = Arc::new(CaptureConsole::new());
        let once = DiagnosticsOnce::new(bus.clone(), console.clone());
        let has_callback = text(case, "callback") != "none";
        for (n, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let context = format!("{name} step {n}");
            if text(step, "op") == "clear" {
                once.clear();
                clears += 1;
                continue;
            }
            fires += 1;
            let mut diagnostic = Diagnostic::new(
                level(text(step, "level")),
                text(step, "code"),
                text(step, "message"),
            );
            if !step["details"].is_null() {
                let Tv::Dict(entries) = Tv::parse(&step["details"]) else {
                    panic!("{context}: details")
                };
                diagnostic.details =
                    entries.iter().map(|(k, v)| (k.as_string(), v.to_diag())).collect();
            }
            if let Some(steps) = step["remediation"].as_array() {
                diagnostic.remediation =
                    steps.iter().map(|s| s.as_str().unwrap().to_owned()).collect();
            }
            let raises = step["raises"].as_str();
            *bus.raise_next.lock() = raises.map(str::to_owned);
            let before = bus.received.lock().len();

            let outcome = once.fire(text(step, "serial"), diagnostic);
            EXPECTED_PANIC.with(|flag| flag.set(false));

            let received: Vec<DiagnosticEnvelope> = bus.received.lock()[before..].to_vec();
            if !has_callback {
                // Python has no callback at all: nothing observable happens.
                assert!(step["envelope"].is_null() && text(step, "stdout").is_empty(), "{context}");
                assert!(console.take().is_empty(), "{context}");
                continue;
            }
            match &step["envelope"] {
                Value::Null => {
                    assert_eq!(outcome, FireOutcome::Suppressed, "{context}");
                    assert!(received.is_empty(), "{context}: unexpected envelope {received:?}");
                }
                golden => {
                    assert_eq!(received.len(), 1, "{context}: expected one envelope");
                    assert_envelope(&received[0], golden, &context);
                    published += 1;
                    let want = if raises.is_some() {
                        FireOutcome::CallbackFailed
                    } else {
                        FireOutcome::Published
                    };
                    assert_eq!(outcome, want, "{context}");
                    raised += usize::from(raises.is_some());
                }
            }
            assert_eq!(console.stdout(), text(step, "stdout"), "{context}: stdout");
            console.take();
        }
    }
    assert!(
        fires >= 40 && published >= 30 && raised >= 3 && clears >= 5,
        "{fires} {published} {raised} {clears}"
    );
}

// ---------------------------------------------------------------------------
// The grab loop's exception handler and the other fire sites (Appendix C.2)
// ---------------------------------------------------------------------------

#[test]
fn grab_exception_matches_the_oracle_handler() {
    let cases = jsonl(&golden_dir().join("grab_error.jsonl"));
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for case in &cases {
        let name = text(case, "name");
        let (serial, err_text) = (text(case, "serial"), text(case, "err_text"));
        assert_eq!(int(case, "exceptions_after"), int(case, "exceptions_before") + 1, "{name}");

        // The throttled print that precedes the classification.
        let throttled = case["throttled"].as_array().unwrap();
        assert_eq!(throttled[0], ErrorType::Exceptions.as_str(), "{name}");
        assert_eq!(throttled[1], line::failed_to_get_image(serial, err_text).as_str(), "{name}");

        let action = errors::grab_exception(serial, err_text);
        let ends = match text(case, "outcome") {
            "break" => true,
            "continue" => false,
            other => panic!("{name}: outcome {other}"),
        };
        assert_eq!(action.ends_stream(), ends, "{name}: break/continue");
        assert_eq!(int(case, "end_of_stream_puts"), i64::from(ends), "{name}");
        let slept: Vec<f64> = case["slept"].as_array().unwrap().iter().map(float_bits).collect();
        let backoff: Vec<f64> = action.backoff().iter().map(|d| d.as_secs_f64()).collect();
        assert_eq!(backoff, slept, "{name}: sleep");
        assert!(errors::ENGINE_CODES.contains(&action.diagnostic.code.as_str()), "{name}");
        *kinds.entry(format!("{:?}", action.kind)).or_default() += 1;
        if action.kind == GrabErrorKind::Classified {
            assert!(classify_spinnaker_error(err_text).is_some(), "{name}");
        }
        assert_envelope(&action.diagnostic.into_envelope(serial), &case["envelope"], name);
    }
    for kind in ["Disconnected", "StreamAborted", "Classified", "Other"] {
        assert!(kinds.get(kind).copied().unwrap_or(0) >= 5, "{kind}: {kinds:?}");
    }
}

#[test]
fn diagnostic_sites_match_the_oracle() {
    let rows = jsonl(&golden_dir().join("diag_sites.jsonl"));
    let mut sites: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for row in &rows {
        let site = text(row, "site");
        let args = &row["args"];
        let context = format!("{site} {args}");
        let (serial, diagnostic) = match site {
            "camera_status_unreadable" => {
                (UNKNOWN_SERIAL, Some(errors::camera_status_unreadable(text(args, "error"))))
            }
            "camera_handle_dead_at_start" => {
                (UNKNOWN_SERIAL, Some(errors::camera_handle_dead_at_start(text(args, "error"))))
            }
            "configure_init_failure" => {
                (UNKNOWN_SERIAL, errors::configure_init_failure(text(args, "error")))
            }
            "interface_arrival" => (
                text(args, "serial"),
                errors::interface_arrival(text(args, "serial"), text(args, "interface_id")),
            ),
            "interface_removal" => (
                text(args, "serial"),
                errors::interface_removal(text(args, "serial"), text(args, "interface_id")),
            ),
            other => panic!("unknown diagnostic site {other}"),
        };
        let entry = sites.entry(site).or_default();
        match (&row["envelope"], diagnostic) {
            (Value::Null, None) => entry.1 += 1,
            (golden, Some(diagnostic)) if !golden.is_null() => {
                assert!(errors::ENGINE_CODES.contains(&diagnostic.code.as_str()), "{context}");
                assert_envelope(&diagnostic.into_envelope(serial), golden, &context);
                entry.0 += 1;
            }
            (golden, got) => panic!("{context}: got {got:?}, oracle says {golden}"),
        }
    }
    assert_eq!(sites.len(), 5, "{sites:?}");
    assert!(sites.values().all(|&(fired, _)| fired >= 2), "{sites:?}");
    // The "fire nothing" branches are exercised too.
    for site in ["configure_init_failure", "interface_arrival", "interface_removal"] {
        assert!(sites[site].1 >= 1, "{site}: {sites:?}");
    }
}

// ---------------------------------------------------------------------------
// Console lines
// ---------------------------------------------------------------------------

fn py_items(value: &Value) -> Vec<PyItem<'_>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| match item {
            Value::String(s) => PyItem::Str(s),
            other => PyItem::Int(other.as_i64().unwrap()),
        })
        .collect()
}

fn count(row: &Value, key: &str) -> usize {
    usize::try_from(int(row, key)).unwrap()
}

/// Format the console line `id` from the golden's arguments. Multi-line
/// helpers return their lines joined as Python wrote them (each ending in
/// `"\n"`); single lines are returned without a terminator.
fn console_line(id: &str, a: &Value) -> String {
    let lines_text =
        |lines: Vec<String>| lines.iter().flat_map(|l| [l.as_str(), "\n"]).collect::<String>();
    match id {
        "update_cameras" => line::update_cameras(boolean(a, "changed")),
        "missing_camera_ids" => line::missing_camera_ids(&py_items(&a["invalid_ids"])),
        "no_config_selecting" => line::no_config_selecting(int(a, "num_cams")),
        "initializing" => line::initializing(text(a, "serial")),
        "flipping_image" => line::flipping_image(text(a, "serial")),
        "invalid_line_setting" => {
            line::invalid_line_setting(u8::try_from(int(a, "line")).unwrap(), text(a, "value"))
        }
        "writing_fps" => line::writing_fps(float(a, "acquisition_fps")),
        "finished_writing" => line::finished_writing(text(a, "serial"), float(a, "fps")),
        "timestamps_aligned" => line::timestamps_aligned(),
        "timestamps_max_spread" => line::timestamps_max_spread(float(a, "max_spread_ms")),
        "ptp_jump_outlier" => line::ptp_jump_outlier(text(a, "serial"), float(a, "filtered_ms")),
        "timestamp_std" => line::timestamp_std(float(a, "std_max"), float(a, "std_min")),
        "ptp_jump_summary" => {
            let jumps: Vec<PtpJump<'_>> = a["events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| PtpJump {
                    camera_serial: text(e, "camera_serial"),
                    frame_idx: int(e, "frame_idx"),
                    direction: text(e, "direction"),
                    jump_ms: float(e, "jump_ms"),
                })
                .collect();
            lines_text(line::ptp_jump_summary(&jumps))
        }
        "frame_skip_summary" => {
            let skips: Vec<FrameSkip<'_>> = a["events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| FrameSkip {
                    camera_serial: text(e, "camera_serial"),
                    frame_idx: int(e, "frame_idx"),
                    gap_size: int(e, "gap_size"),
                    recovered: boolean(e, "recovered"),
                })
                .collect();
            lines_text(line::frame_skip_summary(&skips))
        }
        "config_hash_bumped" => line::config_hash_bumped(a["reason"].as_str(), text(a, "new_hash")),
        "setting_status" => line::setting_status(text(a, "status")),
        "diagnostics_callback_raised" => {
            line::diagnostics_callback_raised(text(a, "serial"), text(a, "code"), text(a, "error"))
        }
        "event_handler_register_failed" => {
            line::event_handler_register_failed(text(a, "interface_id"), text(a, "error"))
        }
        "event_handler_unregister_failed" => {
            line::event_handler_unregister_failed(text(a, "error"))
        }
        "queue_size" => line::queue_size(text(a, "name"), count(a, "size")),
        "cameras_not_synchronized" => line::cameras_not_synchronized(),
        "requested_cameras" => match &a["requested_cameras"] {
            list @ Value::Array(_) => {
                line::requested_cameras(CameraSelection::Ids(&py_items(list)))
            }
            n => line::requested_cameras(CameraSelection::Count(n.as_i64().unwrap())),
        },
        "using_interface" => {
            let (index, in_use) = (count(a, "index"), boolean(a, "in_use"));
            match &a["selected_cams"] {
                list @ Value::Array(_) => {
                    line::using_interface(index, CameraSelection::Ids(&py_items(list)), in_use)
                }
                n => line::using_interface(
                    index,
                    CameraSelection::Count(n.as_i64().unwrap()),
                    in_use,
                ),
            }
        }
        "chunk_data_variables" => {
            let chunk: Vec<&str> =
                a["chunk_data"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
            line::chunk_data_variables(&chunk)
        }
        "stop_frame" => line::stop_frame(opt_int(a, "stop_frame")),
        "trial_config_hash" => line::trial_config_hash(a["hash"].as_str(), boolean(a, "salt_set")),
        "rates_header" => line::rates_header(),
        "camera_rates" => line::camera_rates(
            text(a, "serial"),
            float(a, "acquisition"),
            float(a, "resulting"),
            float(a, "exposure"),
            int(a, "throughput"),
        ),
        "frame_size" => line::frame_size(int(a, "width"), int(a, "height")),
        "packet_size" => line::packet_size(int(a, "packet_size"), int(a, "packet_delay")),
        "serial_queue_count" => line::serial_queue_count(int(a, "count")),
        "stopping_recording" => {
            line::stopping_recording(text(a, "serial"), int(a, "frame_idx"), int(a, "stop_frame"))
        }
        "starting_segment" => {
            line::starting_segment(int(a, "frame_idx"), text(a, "serial"), text(a, "filename"))
        }
        "image_incomplete" => line::image_incomplete(text(a, "serial"), text(a, "description")),
        "skip_gap_warning" => line::skip_gap_warning(
            text(a, "serial"),
            int(a, "gap"),
            int(a, "prev_frame_id"),
            int(a, "frame_id"),
        ),
        "failed_to_get_image" => line::failed_to_get_image(text(a, "serial"), text(a, "error")),
        "image_none" => line::image_none(text(a, "serial")),
        "bad_frame" => line::bad_frame(text(a, "serial"), text(a, "error")),
        "setting_stop_frame" => line::setting_stop_frame(),
        "cleaning_up" => {
            line::cleaning_up(int(a, "frame_idx"), int(a, "stop_frame"), int(a, "max_frames"))
        }
        "exiting_metadata_loop" => line::exiting_metadata_loop(),
        "finished_recording" => line::finished_recording(),
        "restore_defaults_before" => {
            line::restore_defaults_before(text(a, "serial"), opt_int(a, "before"))
        }
        "restore_defaults_executed" => line::restore_defaults_executed(text(a, "serial")),
        "restore_defaults_after" => line::restore_defaults_after(
            text(a, "serial"),
            opt_int(a, "before"),
            opt_int(a, "after"),
        ),
        "reopening_and_resetting" => line::reopening_and_resetting(),
        "resetting_cameras" => line::resetting_cameras(count(a, "n_cams")),
        "opening_and_resetting" => line::opening_and_resetting(text(a, "serial")),
        "reset_failed" => line::reset_failed(text(a, "serial"), text(a, "error")),
        "reset_failures_warning" => {
            line::reset_failures_warning(count(a, "failed"), count(a, "n_cams"))
        }
        "closing_camera" => line::closing_camera(text(a, "serial")),
        "deinit_raised" => line::deinit_raised(text(a, "serial"), text(a, "error")),
        "close_raised" => line::close_raised(text(a, "serial"), text(a, "error")),
        "pyspin_system_released" => line::pyspin_system_released(),
        other => panic!("console line `{other}` has a golden but no formatter in console::line"),
    }
}

/// The error type under which the grab loop throttles a line.
fn throttle_type(id: &str) -> Option<ErrorType> {
    match id {
        "image_incomplete" => Some(ErrorType::IncompleteFrames),
        "failed_to_get_image" => Some(ErrorType::Exceptions),
        "image_none" => Some(ErrorType::ImageNone),
        "bad_frame" => Some(ErrorType::BadFrames),
        _ => None,
    }
}

#[test]
fn console_lines_match_the_oracle_prints() {
    let rows = jsonl(&golden_dir().join("console_lines.jsonl"));
    let mut ids: BTreeMap<&str, usize> = BTreeMap::new();
    for row in &rows {
        let id = text(row, "id");
        let got = console_line(id, &row["args"]);
        assert_eq!(got, text(row, "text"), "{id} {}", row["args"]);
        match (throttle_type(id), row.get("error_type")) {
            (Some(kind), Some(want)) => assert_eq!(kind.as_str(), want.as_str().unwrap(), "{id}"),
            (None, None) => {}
            (got, want) => panic!("{id}: throttle type {got:?}, oracle {want:?}"),
        }
        *ids.entry(id).or_default() += 1;
    }
    // One formatter per print site of the engine; the generator fails if the
    // oracle has a print that is neither covered nor listed as uncovered.
    // 54 formatters: 61 call sites, minus the two extra invalid-line sites, the two
    // repeated serial-queue prints, the two extra prints inside each summary helper
    // (4 sites, 2 formatters) and the write inside throttled_print.
    assert_eq!(ids.len(), 54, "{:?}", ids.keys().collect::<Vec<_>>());
    let manifest = json(&golden_dir().join("MANIFEST.json"));
    let coverage = &manifest["console_coverage"];
    assert_eq!(
        int(coverage, "covered")
            + i64::try_from(coverage["uncovered"].as_object().unwrap().len()).unwrap(),
        int(coverage, "print_sites_in_oracle")
    );
    assert_eq!(coverage["uncovered"].as_object().unwrap().len(), 4, "{coverage}");
}

/// `repr(str)` is exact for every code point up to U+00FF (the generator feeds
/// all 256 through the `reason={reason!r}` line).
#[test]
fn str_repr_covers_latin_1() {
    let rows = jsonl(&golden_dir().join("console_lines.jsonl"));
    let mut seen = [false; 256];
    for row in rows.iter().filter(|row| text(row, "id") == "config_hash_bumped") {
        if let Some(reason) = row["args"]["reason"].as_str() {
            for c in reason.chars().filter(|&c| u32::from(c) < 256) {
                seen[u32::from(c) as usize] = true;
            }
        }
    }
    assert!(seen.iter().all(|&s| s), "the goldens do not cover all of Latin-1");
}
