//! Shared helpers for the golden tests: fixture loading (WP03's
//! `fixtures/pure/sysmon`), tree construction, the typed-value encoding, and a
//! test-side renderer of Python's `json.dumps`.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use serde_json::{json, Value as Json};
use sysmon::monitor::fs::{MemFs, MemNode};
use sysmon::monitor::{SysmonError, Value};

/// The parsed lines of `fixtures/pure/sysmon/<name>.jsonl`.
pub fn load(name: &str, expected_cases: usize) -> Vec<Json> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/pure/sysmon")
        .join(format!("{name}.jsonl"));
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    let cases: Vec<Json> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("fixture line"))
        .collect();
    // Guards against a truncated or regenerated-empty fixture passing silently.
    assert_eq!(
        cases.len(),
        expected_cases,
        "{name}.jsonl: case count changed; update the test"
    );
    cases
}

pub fn name(case: &Json) -> &str {
    case["name"].as_str().expect("case name")
}

/// A fixture tree node as a `MemNode`.
pub fn mem_node(node: &Json) -> MemNode {
    match node["type"].as_str().expect("node type") {
        "dir" => MemNode::Dir(
            node["entries"]
                .as_array()
                .expect("dir entries")
                .iter()
                .map(|entry| {
                    (
                        entry[0].as_str().expect("entry name").to_string(),
                        mem_node(&entry[1]),
                    )
                })
                .collect(),
        ),
        "file" => MemNode::File(file_bytes(node)),
        "error" => match node["exception"].as_str().expect("exception name") {
            "PermissionError" => MemNode::permission_error(),
            "OSError" => MemNode::io_error(),
            other => panic!("fixture uses an unknown scripted error {other}"),
        },
        other => panic!("unknown node type {other}"),
    }
}

fn file_bytes(node: &Json) -> Vec<u8> {
    match node.get("bytes_hex") {
        Some(hex) => {
            let hex = hex.as_str().expect("bytes_hex");
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
                .collect()
        }
        None => node["text"]
            .as_str()
            .expect("file text")
            .as_bytes()
            .to_vec(),
    }
}

/// True if the tree has a scripted read error (which no real directory can reproduce).
pub fn has_error_node(node: &Json) -> bool {
    match node["type"].as_str() {
        Some("error") => true,
        Some("dir") => node["entries"]
            .as_array()
            .is_some_and(|entries| entries.iter().any(|e| has_error_node(&e[1]))),
        _ => false,
    }
}

/// The same tree on a real directory.
pub struct RealTree {
    pub dir: tempfile::TempDir,
}

impl RealTree {
    pub fn new(tree: &Json) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        write_node(dir.path(), tree);
        Self { dir }
    }

    pub fn path(&self, path: &str) -> PathBuf {
        self.dir.path().join(path.trim_start_matches('/'))
    }

    /// `[path, node]` replaces or creates; `[path, null]` removes.
    pub fn set(&self, path: &str, node: &Json) {
        let target = self.path(path);
        if target.is_dir() {
            std::fs::remove_dir_all(&target).expect("remove dir");
        } else if target.exists() {
            std::fs::remove_file(&target).expect("remove file");
        }
        if !node.is_null() {
            std::fs::create_dir_all(target.parent().expect("parent")).expect("create parents");
            write_node(&target, node);
        }
    }
}

fn write_node(path: &Path, node: &Json) {
    match node["type"].as_str().expect("node type") {
        "dir" => {
            std::fs::create_dir_all(path).expect("create dir");
            for entry in node["entries"].as_array().expect("dir entries") {
                write_node(
                    &path.join(entry[0].as_str().expect("entry name")),
                    &entry[1],
                );
            }
        }
        "file" => std::fs::write(path, file_bytes(node)).expect("write file"),
        other => panic!("cannot materialise a {other} node"),
    }
}

/// A `MemFs` holding the fixture tree.
pub fn mem_fs(tree: &Json) -> MemFs {
    MemFs::new(mem_node(tree))
}

/// The oracle's typed-value encoding (`tv` in `gen_pure.py`) of a snapshot view.
pub fn typed(value: &Value) -> Json {
    match value {
        Value::Float(x) => json!({ "f": format!("{:016x}", x.to_bits()) }),
        Value::Int(i) => json!({ "i": i.to_string() }),
        Value::Dict(items) => {
            json!({ "d": items.iter().map(|(k, v)| json!([k, typed(v)])).collect::<Vec<_>>() })
        }
    }
}

/// The typed encoding of a Python `dict[str, int]`.
pub fn typed_int_dict<'a>(
    items: impl Iterator<Item = (&'static str, &'a sysmon::monitor::PyInt)>,
) -> Json {
    json!({ "d": items.map(|(k, v)| json!([k, { "i": v.to_string() }])).collect::<Vec<_>>() })
}

/// The oracle's encoding of a raised exception.
pub fn typed_err(err: &SysmonError) -> Json {
    json!({ "err": err.python_exception() })
}

/// `json.dumps(value)` with Python's defaults, for the sidecar goldens. The
/// production writer is `pycompat::pyjson`; this renderer only serves the tests.
pub fn py_json(value: &Value) -> String {
    match value {
        Value::Float(x) => py_float_repr(*x),
        Value::Int(i) => i.to_string(),
        Value::Dict(items) => {
            let body: Vec<String> = items
                .iter()
                .map(|(k, v)| format!("\"{k}\": {}", py_json(v)))
                .collect();
            format!("{{{}}}", body.join(", "))
        }
    }
}

pub fn py_json_list(values: &[Value]) -> String {
    format!(
        "[{}]",
        values.iter().map(py_json).collect::<Vec<_>>().join(", ")
    )
}

/// `repr(x)` of a finite Python float: the shortest digits that round-trip,
/// in fixed notation for decimal exponents in -4..16 and as `d.ddde±XX`
/// otherwise.
pub fn py_float_repr(x: f64) -> String {
    assert!(
        x.is_finite(),
        "json.dumps of a non-finite float is not exercised"
    );
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent value");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let body = if (-4..16).contains(&exponent) {
        if exponent < 0 {
            format!("0.{}{}", "0".repeat((-exponent - 1) as usize), digits)
        } else if digits.len() as i32 <= exponent + 1 {
            format!(
                "{}{}.0",
                digits,
                "0".repeat((exponent + 1) as usize - digits.len())
            )
        } else {
            let (int, frac) = digits.split_at((exponent + 1) as usize);
            format!("{int}.{frac}")
        }
    } else {
        let (first, rest) = digits.split_at(1);
        let mantissa = if rest.is_empty() {
            first.to_string()
        } else {
            format!("{first}.{rest}")
        };
        format!(
            "{mantissa}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        )
    };
    format!("{sign}{body}")
}
