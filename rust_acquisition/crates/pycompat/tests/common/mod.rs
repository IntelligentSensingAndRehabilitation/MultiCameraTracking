//! Shared helpers for the fixture-driven tests: fixture paths, the typed-value
//! encoding of `fixtures/pure/README.md` §2, and bit-exact value comparison.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

use pycompat::pyjson::{PyInt, PyStr, PyValue};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// `rust_acquisition/fixtures/pure` (the B1 goldens of WP03).
pub fn pure_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/pure")
}

/// `crates/pycompat/tests/fixtures` (the supplementary goldens of this crate).
pub fn local_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Reads a fixture file after checking its sha256 against the `files` table
/// of the MANIFEST next to it, so a truncated or edited golden cannot pass.
pub fn read_verified(dir: &Path, name: &str) -> String {
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(dir.join("MANIFEST.json")).expect("MANIFEST.json is readable"),
    )
    .expect("MANIFEST.json is JSON");
    let bytes = fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let entry = &manifest["files"][name];
    let expected = entry["sha256"]
        .as_str()
        .or_else(|| entry.as_str())
        .unwrap_or_else(|| panic!("{name} is not listed in the MANIFEST"));
    assert_eq!(sha256_hex(&bytes), expected, "{name} does not match its MANIFEST hash");
    String::from_utf8(bytes).expect("fixtures are ASCII")
}

/// All shards `<stem>_NN.jsonl` of a set, in name order, verified.
pub fn read_shards(dir: &Path, sub: &str, stem: &str) -> Vec<String> {
    let folder = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
    let mut names: Vec<String> = fs::read_dir(&folder)
        .expect("fixture directory exists")
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.starts_with(stem) && name.ends_with(".jsonl"))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no {stem} shards in {}", folder.display());
    names
        .iter()
        .map(|name| {
            let relative = if sub.is_empty() { name.clone() } else { format!("{sub}/{name}") };
            read_verified(dir, &relative)
        })
        .collect()
}

pub fn parse_line(line: &str) -> Value {
    serde_json::from_str(line).unwrap_or_else(|e| panic!("bad fixture line: {e}: {line:.200}"))
}

/// Decodes a typed value. Returns `None` for `{"x": ...}` (a Python object
/// outside the JSON model) anywhere inside.
pub fn typed(value: &Value) -> Option<PyValue> {
    Some(match value {
        Value::Null => PyValue::None,
        Value::Bool(flag) => PyValue::Bool(*flag),
        Value::String(text) => PyValue::from(text.as_str()),
        Value::Array(items) => PyValue::List(items.iter().map(typed).collect::<Option<_>>()?),
        Value::Object(map) => {
            assert_eq!(map.len(), 1, "typed value objects have one member: {value}");
            let (tag, payload) = map.iter().next().unwrap();
            match tag.as_str() {
                "i" => PyValue::Int(PyInt::parse_decimal(payload.as_str().unwrap()).expect("decimal int")),
                "f" => PyValue::Float(f64::from_bits(
                    u64::from_str_radix(payload.as_str().unwrap(), 16).expect("16 hex digits"),
                )),
                "u" => {
                    let points: Vec<u32> = payload
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| u32::try_from(p.as_u64().unwrap()).unwrap())
                        .collect();
                    PyValue::Str(PyStr::from_code_points(&points).expect("code points"))
                }
                "d" => PyValue::Dict(
                    payload
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|pair| Some((typed(&pair[0])?, typed(&pair[1])?)))
                        .collect::<Option<_>>()?,
                ),
                "x" => return None,
                other => panic!("unknown typed value tag {other:?}"),
            }
        }
        Value::Number(_) => panic!("typed values never hold bare numbers: {value}"),
    })
}

/// The Python exception class of an `{"err": ...}` result, if it is one.
pub fn err_class(value: &Value) -> Option<&str> {
    value.as_object().filter(|m| m.len() == 1)?.get("err")?.as_str()
}

/// Structural equality with Python types kept apart (`1` is not `1.0` is not
/// `True`) and floats compared by bits, except that every NaN equals every
/// NaN: no output path can tell NaN payloads apart.
pub fn same(a: &PyValue, b: &PyValue) -> bool {
    match (a, b) {
        (PyValue::Float(x), PyValue::Float(y)) => (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(),
        (PyValue::List(x), PyValue::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (PyValue::Dict(x), PyValue::Dict(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|((k1, v1), (k2, v2))| same(k1, k2) && same(v1, v2))
        }
        (PyValue::None, PyValue::None) => true,
        (PyValue::Bool(x), PyValue::Bool(y)) => x == y,
        (PyValue::Int(x), PyValue::Int(y)) => x == y,
        (PyValue::Str(x), PyValue::Str(y)) => x == y,
        _ => false,
    }
}

/// SplitMix64 as specified in `fixtures/pure/README.md`.
pub struct SplitMix64 {
    state: u64,
}

pub fn mix64(x: u64) -> u64 {
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl SplitMix64 {
    pub fn new(state: u64) -> Self {
        Self { state }
    }

    pub fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}
