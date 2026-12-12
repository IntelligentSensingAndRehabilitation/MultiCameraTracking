//! WP11 golden tests: config, naming and config metadata against the Python
//! oracle (plan §11 WP11 acceptance).
//!
//! Fixture sets read:
//!
//! * `fixtures/pure/update_filename` (WP03): rollover names, E0, including
//!   ties to even (K11), calendar rollovers and every error class;
//! * `fixtures/pure/hash` (WP03): the hash of all 55 camera configs under
//!   every exclusion subset and salt, through this crate's own load path
//!   (exclusion before hash, K16);
//! * `fixtures/pure/system_info` (WP03): `get_system_info`;
//! * `fixtures/sidecar/cases/*/case.json` (WP04): the `config_metadata` O's
//!   `_prepare_config_metadata` returned for continuous, max-frame and
//!   no-config trials;
//! * `tests/wp11/goldens` (`tests/wp11/gen_goldens.py`): the configure parse,
//!   `_prepare_config_metadata` over all production configs and malformed
//!   documents (results, exception classes and texts), the text-decoding
//!   model of `/proc/cpuinfo`, and the trial base names of `fastapi.py`.
//!
//! No expected value here is computed by the Rust code under test.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use acquisition_core::config::{AcquisitionSettings, CameraConfig, ConfigError};
use acquisition_core::config_meta::{
    detailed_processor_info, prepare_config_metadata, ConfigMetadata, MetadataInputs, Platform,
    SystemInfo,
};
use acquisition_core::naming::{self, TrialNames};
use chrono::{NaiveDate, NaiveDateTime};
use pycompat::pyjson::{dumps, loads, Profile, PyInt, PyStr, PyValue};

// ---------------------------------------------------------------------------
// Fixture access
// ---------------------------------------------------------------------------

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn pure(rel: &str) -> PathBuf {
    workspace().join("fixtures/pure").join(rel)
}

fn wp11(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/wp11/goldens").join(rel)
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// One JSON document per line. `pyjson::loads` keeps key order and reads
/// integers of any size.
fn jsonl(path: &Path) -> Vec<PyValue> {
    read(path)
        .lines()
        .enumerate()
        .map(|(i, line)| loads(line).unwrap_or_else(|e| panic!("{}:{}: {e:?}", path.display(), i + 1)))
        .collect()
}

fn field<'a>(row: &'a PyValue, key: &str) -> &'a PyValue {
    row.get(key).unwrap_or_else(|| panic!("fixture row has no `{key}`: {row:?}"))
}

fn text<'a>(row: &'a PyValue, key: &str) -> &'a str {
    field(row, key).as_str().unwrap_or_else(|| panic!("`{key}` is not a string"))
}

fn int(row: &PyValue, key: &str) -> i64 {
    field(row, key).as_i64().unwrap_or_else(|| panic!("`{key}` is not an integer"))
}

fn items<'a>(row: &'a PyValue, key: &str) -> &'a [PyValue] {
    field(row, key).as_list().unwrap_or_else(|| panic!("`{key}` is not a list"))
}

fn strings(row: &PyValue, key: &str) -> Vec<String> {
    items(row, key).iter().map(|v| v.as_str().expect("a string").to_owned()).collect()
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex")).collect()
}

fn f64_from_hex(hex: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(hex, 16).expect("16 hex digits"))
}

/// Decode a "typed value" of `oracle/gen_pure.py` (`tv`): `{"i": decimal}`,
/// `{"f": bits}`, `{"u": [code points]}`, `{"d": [[key, value], ...]}`.
fn typed(value: &PyValue) -> PyValue {
    match value {
        PyValue::List(list) => PyValue::List(list.iter().map(typed).collect()),
        PyValue::Dict(pairs) => {
            assert_eq!(pairs.len(), 1, "typed value wrapper: {value:?}");
            let (tag, payload) = &pairs[0];
            match tag.as_str().expect("typed value tag") {
                "i" => PyValue::Int(PyInt::parse_decimal(payload.as_str().unwrap()).unwrap()),
                "f" => PyValue::Float(f64_from_hex(payload.as_str().unwrap())),
                "u" => {
                    let points: Vec<u32> = payload
                        .as_list()
                        .unwrap()
                        .iter()
                        .map(|p| u32::try_from(p.as_i64().unwrap()).unwrap())
                        .collect();
                    PyValue::Str(PyStr::from_code_points(&points).unwrap())
                }
                "d" => PyValue::Dict(
                    payload
                        .as_list()
                        .unwrap()
                        .iter()
                        .map(|pair| {
                            let pair = pair.as_list().unwrap();
                            (typed(&pair[0]), typed(&pair[1]))
                        })
                        .collect(),
                ),
                other => panic!("unknown typed value tag `{other}`"),
            }
        }
        scalar => scalar.clone(),
    }
}

/// Decode the value encoding of `fixtures/sidecar` (`$intkeys`, `$f64`).
fn sidecar_value(value: &PyValue) -> PyValue {
    match value {
        PyValue::List(list) => PyValue::List(list.iter().map(sidecar_value).collect()),
        PyValue::Dict(pairs) => {
            if let [(tag, payload)] = pairs.as_slice() {
                if tag.as_str() == Some("$intkeys") {
                    return PyValue::Dict(
                        payload
                            .as_dict()
                            .unwrap()
                            .iter()
                            .map(|(k, v)| {
                                let key = PyInt::parse_decimal(k.as_str().unwrap()).unwrap();
                                (PyValue::Int(key), sidecar_value(v))
                            })
                            .collect(),
                    );
                }
            }
            if let Some(bits) = value.get("$f64") {
                return PyValue::Float(f64_from_hex(bits.as_str().unwrap()));
            }
            PyValue::Dict(pairs.iter().map(|(k, v)| (k.clone(), sidecar_value(v))).collect())
        }
        scalar => scalar.clone(),
    }
}

/// Structural identity as Python's `json.dump` can see it: same types, same
/// order, floats by bit pattern. All NaNs count as one value: PyYAML's `.nan`
/// has the sign bit set and `pycompat`'s does not, and both print as `NaN`.
fn identical(a: &PyValue, b: &PyValue) -> bool {
    match (a, b) {
        (PyValue::Float(x), PyValue::Float(y)) => x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
        (PyValue::List(x), PyValue::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| identical(p, q))
        }
        (PyValue::Dict(x), PyValue::Dict(y)) => {
            x.len() == y.len()
                && x.iter().zip(y).all(|((k1, v1), (k2, v2))| identical(k1, k2) && identical(v1, v2))
        }
        (PyValue::Float(_) | PyValue::List(_) | PyValue::Dict(_), _)
        | (_, PyValue::Float(_) | PyValue::List(_) | PyValue::Dict(_)) => false,
        _ => a == b,
    }
}

#[track_caller]
fn assert_identical(actual: &PyValue, expected: &PyValue, what: &str) {
    assert!(identical(actual, expected), "{what}\n  actual:   {actual:?}\n  expected: {expected:?}");
}

/// Compare an error with a fixture `{"err": class, "err_str": text}`.
#[track_caller]
fn assert_python_error(error: &ConfigError, expected: &PyValue, what: &str) {
    assert_eq!(error.python_exception(), Some(text(expected, "err")), "{what}: {error}");
    assert_eq!(error.to_string(), text(expected, "err_str"), "{what}");
}

/// The document of a `tests/wp11` row: a config copy, inline text, or bytes.
fn document(row: &PyValue) -> Option<Vec<u8>> {
    if let Some(rel) = row.get("config") {
        let path = pure("hash/configs").join(rel.as_str().unwrap());
        Some(std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
    } else if let Some(yaml) = row.get("yaml") {
        Some(yaml.as_str().unwrap().as_bytes().to_vec())
    } else {
        row.get("yaml_hex").map(|hex| unhex(hex.as_str().unwrap()))
    }
}

fn system_info_from(dict: &PyValue) -> SystemInfo {
    SystemInfo {
        system: text(dict, "system").to_owned(),
        hostname: text(dict, "hostname").to_owned(),
        release: text(dict, "release").to_owned(),
        version: text(dict, "version").to_owned(),
        architecture: text(dict, "architecture").to_owned(),
        processor: text(dict, "processor").to_owned(),
    }
}

// ---------------------------------------------------------------------------
// update_filename (E0, K9/K10/K11)
// ---------------------------------------------------------------------------

#[test]
fn update_filename_goldens() {
    let cases = jsonl(&pure("update_filename/cases.jsonl"));
    assert_eq!(cases.len(), 109, "the WP03 set has 109 cases");
    let (mut ties, mut errors, mut names_checked) = (0, 0, 0);
    for case in &cases {
        let name = text(case, "name");
        let recording_path = text(case, "recording_path");
        let segment_len = int(case, "video_segment_len");
        let fps = match typed(field(case, "fps")) {
            PyValue::Float(fps) => fps,
            // `int / int` is the same correctly rounded quotient for small ints.
            #[allow(clippy::cast_precision_loss)]
            PyValue::Int(fps) => fps.to_i64().unwrap() as f64,
            other => panic!("{name}: fps {other:?}"),
        };
        let steps = usize::try_from(int(case, "steps")).unwrap();
        let expected = strings(case, "names");
        let expected_error = case.get("err").map(|e| e.as_str().unwrap());
        if strings(case, "tags").iter().any(|t| t == "K11") {
            ties += 1;
        }

        let trial = TrialNames::from_recording_path(recording_path);
        assert_eq!(trial.video_root, text(case, "video_root"), "{name}: video_root");
        assert_eq!(trial.video_path, text(case, "video_path"), "{name}: video_path");

        let mut current = recording_path.to_owned();
        let mut produced = Vec::new();
        let mut failure = None;
        for _ in 0..steps {
            match trial.update_filename(&current, segment_len, fps) {
                Ok(next) => {
                    produced.push(next.clone());
                    current = next;
                }
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        assert_eq!(produced, expected, "{name}: names");
        names_checked += produced.len();
        match (failure, expected_error) {
            (None, None) => assert_eq!(produced.len(), steps, "{name}"),
            (Some(error), Some(class)) => {
                errors += 1;
                assert_eq!(error.python_exception(), class, "{name}: {error}");
            }
            (failure, expected) => panic!("{name}: got {failure:?}, the oracle {expected:?}"),
        }
    }
    assert_eq!(ties, 13, "K11 cases");
    assert_eq!(errors, 14, "error cases");
    assert!(names_checked > 300, "{names_checked}");
}

// ---------------------------------------------------------------------------
// Hash: exclusion before hash (K16), through CameraConfig
// ---------------------------------------------------------------------------

#[test]
fn hash_goldens_through_the_config_loader() {
    let rows = jsonl(&pure("hash/cases.jsonl"));
    assert_eq!(rows.len(), 55, "one line per camera config");
    let (mut subsets, mut hashes) = (0, 0);
    let mut known = None;
    for row in &rows {
        let rel = text(row, "config");
        let path = pure("hash/configs").join(rel);
        let cameras = strings(row, "cameras");
        for case in items(row, "cases") {
            let excluded = strings(case, "excluded");
            let config = CameraConfig::load_file(&path, &excluded)
                .unwrap_or_else(|e| panic!("{rel} without {excluded:?}: {e}"));
            subsets += 1;

            let remaining: Vec<String> =
                cameras.iter().filter(|c| !excluded.contains(c)).cloned().collect();
            assert_eq!(config.requested_serials(), remaining, "{rel} without {excluded:?}");

            for pair in items(case, "hashes") {
                let pair = pair.as_list().unwrap();
                let (salt, expected) = (pair[0].as_str().unwrap(), pair[1].as_str().unwrap());
                assert_eq!(config.hash(salt).unwrap(), expected, "{rel} without {excluded:?}, salt {salt:?}");
                hashes += 1;
                if rel == "cotton_lab_config_12_cam.yaml" && excluded.is_empty() && salt.is_empty() {
                    known = Some(expected.to_owned());
                }
            }
        }
    }
    assert_eq!((subsets, hashes), (898, 3592));
    assert_eq!(known.as_deref(), Some("70fa5e403b"), "plan §7.4 verified case");
}

// ---------------------------------------------------------------------------
// _prepare_config_metadata: the WP04 sidecar cases
// ---------------------------------------------------------------------------

/// Compare the dict of a `ConfigMetadata` with the leading entries of a
/// golden `config_metadata`, and check that the golden continues with the
/// first key `start_acquisition` attaches.
#[track_caller]
fn assert_metadata_prefix(meta: &ConfigMetadata, golden: &PyValue, what: &str) {
    let actual = meta.to_pyvalue();
    let actual_pairs = actual.as_dict().unwrap();
    let golden_pairs = golden.as_dict().unwrap();
    assert!(golden_pairs.len() > actual_pairs.len(), "{what}");
    let actual_keys: Vec<&str> = actual_pairs.iter().map(|(k, _)| k.as_str().unwrap()).collect();
    let golden_keys: Vec<&str> =
        golden_pairs[..actual_pairs.len()].iter().map(|(k, _)| k.as_str().unwrap()).collect();
    assert_eq!(actual_keys, golden_keys, "{what}: key set and order");
    assert_eq!(actual_keys, meta.keys(), "{what}: keys()");
    assert_eq!(
        golden_pairs[actual_pairs.len()].0.as_str(),
        Some("frame_skip_events"),
        "{what}: the next golden key is the first live one"
    );
    for ((key, value), (_, expected)) in actual_pairs.iter().zip(golden_pairs) {
        assert_identical(value, expected, &format!("{what}: {}", key.as_str().unwrap()));
    }
}

#[test]
fn sidecar_case_config_metadata() {
    let root = workspace().join("fixtures/sidecar/cases");
    let mut names: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    assert_eq!(names.len(), 56, "the WP04 set has 56 cases");

    let mut branches = BTreeSet::new();
    for name in &names {
        let name = name.to_str().unwrap();
        let case = loads(&read(&root.join(name).join("case.json"))).unwrap();
        let golden = sidecar_value(field(&case, "config_metadata"));
        let cam_serials = strings(&case, "cam_serials");
        let salt = text(&case, "config_hash_salt");
        let system_info = system_info_from(field(&golden, "system_info"));

        let config = match field(&case, "camera_config_yaml").as_str() {
            Some(yaml) => {
                // The operator's exclusions are the cameras of the file that
                // did not take part in the trial.
                let all = CameraConfig::load_bytes(yaml.as_bytes(), &[] as &[&str]).unwrap();
                let excluded: Vec<String> =
                    all.requested_serials().into_iter().filter(|s| !cam_serials.contains(s)).collect();
                CameraConfig::load_bytes(yaml.as_bytes(), &excluded).unwrap()
            }
            None => CameraConfig::no_config(),
        };
        let settings = config.settings().unwrap();

        // gen_sidecar.py: `requested_max = self.rows if not self.continuous
        // else 1000`. The row count is the number of rows the writer gets
        // (one for the zero-row case, whose only row is never delivered).
        let continuous = golden.get("acquisition_type").and_then(PyValue::as_str) == Some("continuous");
        let rows = items(&case, "events")
            .iter()
            .filter(|e| text(e, "kind") == "json_get" && !field(e, "item").is_none())
            .count();
        let max_frames = if continuous { 1000 } else { i64::try_from(rows.max(1)).unwrap() };

        let meta = prepare_config_metadata(MetadataInputs::new(
            &config, &settings, salt, max_frames, &cam_serials, system_info,
        ))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_metadata_prefix(&meta, &golden, name);
        assert_eq!(meta.is_continuous(), continuous, "{name}");
        if continuous {
            assert_ne!(meta.segment_len(), Ok(max_frames), "{name}: the YAML value wins");
        } else {
            assert_eq!(meta.segment_len(), Ok(max_frames), "{name}");
        }
        branches.insert(match (config.is_configured(), continuous) {
            (false, _) => "no-config",
            (true, true) => "continuous",
            (true, false) => "max-frame",
        });
    }
    assert_eq!(
        branches.into_iter().collect::<Vec<_>>(),
        ["continuous", "max-frame", "no-config"],
        "all three branches have goldens"
    );
}

// ---------------------------------------------------------------------------
// _prepare_config_metadata: all production configs and malformed documents
// ---------------------------------------------------------------------------

fn manifest() -> PyValue {
    loads(&read(&wp11("MANIFEST.json"))).unwrap()
}

/// The rows of a `tests/wp11` set, checked against the MANIFEST's count so a
/// truncated file cannot pass.
fn wp11_rows(set: &str) -> Vec<PyValue> {
    let rows = jsonl(&wp11(&format!("{set}.jsonl")));
    let expected = int(field(&manifest(), "counts"), set);
    assert_eq!(i64::try_from(rows.len()).unwrap(), expected, "{set}.jsonl row count");
    rows
}

#[test]
fn config_meta_goldens() {
    let rows = wp11_rows("config_meta");
    let system_info = system_info_from(field(&manifest(), "system_info"));
    let (mut ok, mut failed) = (0, 0);
    let mut key_sets = BTreeSet::new();
    for row in &rows {
        let name = text(row, "name");
        let excluded = strings(row, "excluded");
        let what = format!("{name} without {excluded:?}");
        let config = match document(row) {
            Some(bytes) => CameraConfig::load_bytes(&bytes, &excluded).unwrap_or_else(|e| panic!("{what}: {e}")),
            None => {
                assert_eq!(field(row, "no_config"), &PyValue::Bool(true));
                CameraConfig::no_config()
            }
        };
        let cam_serials = strings(row, "cam_serials");
        let chunk_data = typed(field(row, "chunk_data"));
        let result = prepare_config_metadata(MetadataInputs {
            config: &config,
            salt: text(row, "salt"),
            max_frames: int(row, "max_frames"),
            cam_serials: &cam_serials,
            chunk_data: &chunk_data,
            serial_enabled: field(row, "serial_enabled").as_bool().unwrap(),
            system_info: system_info.clone(),
        });
        match (result, row.get("result")) {
            (Ok(meta), Some(expected)) => {
                ok += 1;
                let expected = typed(expected);
                let actual = meta.to_pyvalue();
                assert_identical(&actual, &expected, &what);
                assert_eq!(dumps(&actual, &Profile::SIDECAR).unwrap(), text(row, "sidecar"), "{what}");
                let attrs = field(row, "attrs");
                assert_identical(&meta.acquisition_type, &typed(field(attrs, "acquisition_type")), &what);
                assert_identical(&meta.video_segment_len, &typed(field(attrs, "video_segment_len")), &what);
                key_sets.insert(meta.keys().join(","));
            }
            (Err(error), None) => {
                failed += 1;
                assert_python_error(&error, row, &what);
            }
            (Ok(meta), None) => panic!("{what}: the oracle raised {}, got {meta:?}", text(row, "err")),
            (Err(error), Some(_)) => panic!("{what}: the oracle succeeded, got {error}"),
        }
    }
    assert_eq!(ok + failed, rows.len());
    assert!(ok >= 250 && failed >= 150, "ok {ok}, failed {failed}");
    assert_eq!(key_sets.len(), 2, "the config and the no-config key sets: {key_sets:?}");
}

// ---------------------------------------------------------------------------
// Configure: load, exclusion, requested cameras, B-11 parse, flip_image
// ---------------------------------------------------------------------------

fn assert_settings(settings: &AcquisitionSettings, expected: &PyValue, what: &str) {
    assert_identical(&settings.exposure_time, &typed(field(expected, "exposure_time")), what);
    assert_identical(&settings.frame_rate, &typed(field(expected, "frame_rate")), what);
    assert_identical(&settings.gpio_settings, &typed(field(expected, "gpio_settings")), what);
    assert_identical(&settings.chunk_data, &typed(field(expected, "chunk_data")), what);
    assert_identical(&settings.camera_info, &typed(field(expected, "camera_info")), what);
    assert_eq!(settings.serial_enabled, field(expected, "serial_enabled").as_bool().unwrap(), "{what}");
    assert_eq!(Some(settings.binning), typed(field(expected, "binning")).as_i64(), "{what}: binning");
    assert_eq!(settings.chunk_enabled(), typed(field(expected, "chunk_data")).is_truthy(), "{what}");
}

#[test]
fn configure_parse_goldens() {
    let rows = wp11_rows("configure_parse");
    let (mut yaml_errors, mut load_errors, mut parse_errors, mut parsed, mut flips) = (0, 0, 0, 0, 0);
    for row in &rows {
        let name = text(row, "name");
        let excluded = strings(row, "excluded");
        let what = format!("{name} without {excluded:?}");
        let loaded = match document(row) {
            Some(bytes) => CameraConfig::load_bytes(&bytes, &excluded),
            None => Ok(CameraConfig::no_config()),
        };

        if let Some(class) = row.get("yaml_err") {
            // PyYAML's own error classes derive from YAMLError.
            let expected = match class.as_str().unwrap() {
                "UnicodeDecodeError" => "UnicodeDecodeError",
                _ => "YAMLError",
            };
            let error = loaded.expect_err(&what);
            assert_eq!(error.python_exception(), Some(expected), "{what}: {error}");
            assert!(!error.is_fail_closed(), "{what}");
            yaml_errors += 1;
            continue;
        }
        if let Some(expected) = row.get("load") {
            assert_python_error(&loaded.expect_err(&what), expected, &what);
            load_errors += 1;
            continue;
        }
        let config = loaded.unwrap_or_else(|e| panic!("{what}: {e}"));
        let requested = typed(field(row, "requested"));
        assert_identical(&PyValue::List(config.requested_cameras()), &requested, &what);
        assert_eq!(config.is_configured(), field(row, "truthy").as_bool().unwrap(), "{what}");

        let expected = field(row, "parse");
        if expected.get("err").is_some() {
            assert_python_error(&config.settings().expect_err(&what), expected, &what);
            parse_errors += 1;
            continue;
        }
        let settings = config.settings().unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_settings(&settings, expected, &what);
        parsed += 1;

        for flip in items(row, "flips") {
            let flip = flip.as_list().unwrap();
            let serial = flip[0].as_str().unwrap();
            let what = format!("{what}: flip_image({serial:?})");
            match (&flip[1], settings.flip_image(serial)) {
                (PyValue::Bool(expected), Ok(actual)) => assert_eq!(actual, *expected, "{what}"),
                (expected @ PyValue::Dict(_), Err(error)) => assert_python_error(&error, expected, &what),
                (expected, actual) => panic!("{what}: got {actual:?}, the oracle {expected:?}"),
            }
            flips += 1;
        }
    }
    assert_eq!(yaml_errors + load_errors + parse_errors + parsed, rows.len());
    assert!(yaml_errors >= 3 && load_errors >= 20 && parse_errors >= 200 && parsed >= 250,
        "yaml {yaml_errors}, load {load_errors}, parse {parse_errors}, parsed {parsed}");
    assert!(flips > 3000, "{flips}");
}

// ---------------------------------------------------------------------------
// get_system_info
// ---------------------------------------------------------------------------

fn platform_from(dict: &PyValue) -> Platform {
    Platform {
        system: text(dict, "system").to_owned(),
        node: text(dict, "node").to_owned(),
        release: text(dict, "release").to_owned(),
        version: text(dict, "version").to_owned(),
        machine: text(dict, "machine").to_owned(),
    }
}

#[test]
fn system_info_goldens() {
    let rows = jsonl(&pure("system_info/cases.jsonl"));
    assert_eq!(rows.len(), 24);
    for row in &rows {
        let name = text(row, "name");
        let cpuinfo = field(row, "cpuinfo");
        let bytes = if let Some(content) = cpuinfo.get("text") {
            Some(content.as_str().unwrap().as_bytes().to_vec())
        } else if let Some(hex) = cpuinfo.get("bytes_hex") {
            Some(unhex(hex.as_str().unwrap()))
        } else {
            assert!(cpuinfo.get("raise").is_some(), "{name}");
            None
        };
        let info = SystemInfo::from_parts(platform_from(field(row, "platform")), bytes.as_deref());
        assert_identical(&info.to_pyvalue(), field(row, "result"), name);
        assert_eq!(dumps(&info.to_pyvalue(), &Profile::SIDECAR).unwrap(), text(row, "sidecar"), "{name}");
    }
}

#[test]
fn cpuinfo_decoding_goldens() {
    let rows = wp11_rows("cpuinfo");
    for row in &rows {
        let name = text(row, "name");
        let bytes = unhex(text(row, "cpuinfo_hex"));
        let expected = field(row, "result");
        assert_eq!(detailed_processor_info(Some(&bytes)), text(expected, "processor"), "{name}");
        let info = SystemInfo::from_parts(platform_from(field(row, "platform")), Some(&bytes));
        assert_identical(&info.to_pyvalue(), expected, name);
    }
}

// ---------------------------------------------------------------------------
// Trial base and session directory (fastapi.py)
// ---------------------------------------------------------------------------

#[test]
fn trial_name_goldens() {
    let rows = wp11_rows("names");
    for row in &rows {
        match text(row, "kind") {
            "trial_base" => {
                let now = NaiveDateTime::parse_from_str(text(row, "now"), "%Y-%m-%dT%H:%M:%S%.6f").unwrap();
                let base = naming::trial_base(text(row, "recording_dir"), text(row, "recording_filename"), &now)
                    .unwrap();
                assert_eq!(base, text(row, "recording_path"), "{row:?}");
            }
            "session_dir" => {
                let date = NaiveDate::parse_from_str(text(row, "date"), "%Y-%m-%d").unwrap();
                let dir = naming::session_dir(text(row, "recording_base"), text(row, "subject_id"), date).unwrap();
                assert_eq!(dir, text(row, "session_dir"), "{row:?}");
            }
            other => panic!("unknown row kind {other}"),
        }
    }
}
