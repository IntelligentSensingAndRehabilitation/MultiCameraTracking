//! The YAML loader against PyYAML 6.0.3 `yaml.safe_load`
//! (`tests/fixtures/yaml_scalars.jsonl`, `yaml_docs_NN.jsonl`).
//!
//! Every case states what the loader must do (see `gen/gen_fixtures.py`):
//!
//! * `value`: return exactly PyYAML's object;
//! * `fail_closed`: PyYAML returns a value, but the document uses an ambiguous
//!   YAML 1.1 scalar or an unsupported construct, so the loader must refuse
//!   with a fail-closed error kind and never return a value;
//! * `error`: PyYAML raises, so the loader must fail.
//!
//! The scalar set is the "ambiguous-scalar fuzz set" of plan §7.4 / WP10.

mod common;

use std::collections::BTreeMap;

use common::{local_dir, parse_line, read_shards, read_verified, same, typed};
use pycompat::yaml::{load_str, YamlErrorKind};
use serde_json::Value;

/// Checks one case; returns a description of the disagreement, if any.
fn check(row: &Value) -> Result<(), String> {
    let text = row["text"].as_str().unwrap();
    let got = load_str(text);
    match row["expect"].as_str().unwrap() {
        "value" => {
            let expected = typed(&row["py"]).ok_or("a 'value' case holds a non-JSON object")?;
            match got {
                Ok(value) if same(&value, &expected) => Ok(()),
                Ok(value) => Err(format!("returned {value:?}, PyYAML returns {expected:?}")),
                Err(error) => Err(format!("failed ({:?}: {error}), PyYAML returns {expected:?}", error.kind())),
            }
        }
        "fail_closed" => match got {
            Err(error) if error.is_fail_closed() => Ok(()),
            Err(error) => Err(format!(
                "failed with {:?} ({error}); PyYAML accepts the document, so only a fail-closed kind is right",
                error.kind()
            )),
            Ok(value) => Err(format!("returned {value:?} for a document that must be refused")),
        },
        "error" => match got {
            Err(_) => Ok(()),
            Ok(value) => Err(format!("returned {value:?}, PyYAML raises {}", row["py"]["err"])),
        },
        other => Err(format!("unknown expectation {other:?}")),
    }
}

fn run(lines: impl Iterator<Item = String>) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for line in lines {
        let row = parse_line(&line);
        let source = row["src"].as_str().unwrap().split('/').next().unwrap().to_owned();
        let expect = row["expect"].as_str().unwrap().to_owned();
        *counts.entry(format!("{source}:{expect}")).or_default() += 1;
        if let Err(problem) = check(&row) {
            if failures.len() < 25 {
                failures.push(format!("[{}] {:.300?}: {problem:.400}", row["src"], row["text"].as_str().unwrap()));
            } else {
                failures.push(String::new());
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} YAML cases disagree with PyYAML:\n{}",
        failures.len(),
        failures.iter().filter(|f| !f.is_empty()).cloned().collect::<Vec<_>>().join("\n")
    );
    counts
}

/// The per-class counts the generator recorded, so a truncated run or a
/// loader that refuses everything cannot pass.
fn manifest_counts(set: &str) -> BTreeMap<String, usize> {
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(local_dir().join("MANIFEST.json")).unwrap()).unwrap();
    manifest["sets"][set]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key.contains(':'))
        .map(|(key, count)| (key.clone(), usize::try_from(count.as_u64().unwrap()).unwrap()))
        .collect()
}

#[test]
fn ambiguous_scalar_fuzz_set() {
    let text = read_verified(&local_dir(), "yaml_scalars.jsonl");
    let counts = run(text.lines().map(str::to_owned));
    assert_eq!(counts, manifest_counts("yaml_scalars"));
    assert!(counts["scalar:fail_closed"] > 3000 && counts["scalar:value"] > 15_000, "{counts:?}");
}

#[test]
fn ambiguous_scalars_report_the_ambiguous_kind() {
    // In the scalar set every refusal is about the scalar itself, so the
    // error kind must be AmbiguousScalar (not a generic "unsupported").
    let text = read_verified(&local_dir(), "yaml_scalars.jsonl");
    let mut refused = 0;
    for line in text.lines() {
        let row = parse_line(line);
        if row["expect"] == "fail_closed" {
            let error = load_str(row["text"].as_str().unwrap()).expect_err("refused");
            // The one other refusal a single scalar can trigger: `.nan` as
            // a mapping key in the flow context.
            let nan_key = row["scalar"].as_str().unwrap().eq_ignore_ascii_case(".nan");
            let expected = if nan_key { YamlErrorKind::Unsupported } else { YamlErrorKind::AmbiguousScalar };
            assert_eq!(error.kind(), expected, "{}: {error}", row["text"]);
            refused += 1;
        }
    }
    assert!(refused > 3000);
}

#[test]
fn documents_match_pyyaml() {
    let shards = read_shards(&local_dir(), "", "yaml_docs_");
    let counts = run(shards.iter().flat_map(|shard| shard.lines().map(str::to_owned)));
    assert_eq!(counts, manifest_counts("yaml_docs"));
    // Every real config and stub scenario loads to PyYAML's value.
    assert_eq!(counts["corpus:value"], 88);
    assert!(!counts.contains_key("corpus:fail_closed") && !counts.contains_key("corpus:error"));
}

/// Extra random cases from `gen_fixtures.py --extra-yaml N --seed S --out FILE`,
/// for hunting scanner differences beyond the committed set:
///
/// ```text
/// PYCOMPAT_EXTRA_YAML=FILE cargo test -p pycompat --test yaml_fixtures -- --ignored
/// ```
#[test]
#[ignore = "needs PYCOMPAT_EXTRA_YAML=<file from gen_fixtures.py --extra-yaml>"]
fn extra_yaml_cases_from_env() {
    let path = std::env::var("PYCOMPAT_EXTRA_YAML").expect("PYCOMPAT_EXTRA_YAML is set");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let counts = run(text.lines().map(str::to_owned));
    println!("{counts:#?}");
    assert!(counts.values().sum::<usize>() > 0);
}
