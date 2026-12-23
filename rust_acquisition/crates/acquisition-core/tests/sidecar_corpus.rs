//! Corpus test of the sidecar writer (work package WP13, plan §8 "Corpus
//! gate"): every in-scope production sidecar, reconstructed into a case by
//! `oracle/corpus_to_trace.py`, is re-emitted by the Rust writer and must be
//! byte-identical to the production file.
//!
//! The corpus is PHI and lives outside the repository. Nothing derived from
//! it is written anywhere except a private temp directory that is removed
//! again, and messages name a case only by its id (`c_<first 16 hex digits of
//! the file's SHA-256>`, the identification `corpus_scope.json` uses).
//!
//! Gating:
//!
//! * `MCT_CORPUS_DIR` unset: the test reports that it was skipped and passes.
//! * `MCT_CORPUS_DIR=/data`: the cases under `$MCT_CORPUS_DIR/rust-acq-test/corpus`
//!   (or `MCT_CORPUS_CASES`) are run; at least one must exist.
//! * `MCT_CORPUS_GATE=1` in addition: the directory must be set, and every
//!   file that `fixtures/sidecar/corpus_scope.json` lists as in scope must
//!   have a case and pass, so the gate cannot pass on a partial corpus.
//!
//! The cases are produced (and the oracle's own reproduction is verified) by
//!
//! ```text
//! MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py --gate
//! MCT_CORPUS_DIR=/data MCT_CORPUS_GATE=1 \
//!     cargo test -p acquisition-core --test sidecar_corpus -- --nocapture
//! ```
//!
//! A reconstructed case is a one-file trial whose `local_times` are the
//! parsed `real_times`, so its records' `recording_timestamp` and `duration`
//! are the oracle's values for the reconstruction, not the original trial's.

mod sidecar_support;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use sidecar_support::run_case;

fn scope() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sidecar/corpus_scope.json");
    serde_json::from_str(&fs::read_to_string(path).expect("corpus_scope.json"))
        .expect("corpus_scope.json is JSON")
}

#[test]
fn in_scope_corpus_sidecars_are_byte_identical() {
    let gate = env::var("MCT_CORPUS_GATE").is_ok_and(|v| v == "1");
    let Some(corpus_dir) = env::var_os("MCT_CORPUS_DIR").map(PathBuf::from) else {
        assert!(!gate, "MCT_CORPUS_GATE=1 requires MCT_CORPUS_DIR");
        println!("sidecar corpus: skipped (MCT_CORPUS_DIR is not set)");
        return;
    };
    let cases_dir = env::var_os("MCT_CORPUS_CASES")
        .map(PathBuf::from)
        .unwrap_or_else(|| corpus_dir.join("rust-acq-test/corpus"));

    let mut ids: Vec<String> = fs::read_dir(&cases_dir)
        .unwrap_or_else(|e| {
            panic!(
                "the reconstructed corpus cases are missing ({}); run \
                 `oracle/corpus_to_trace.py --gate` first",
                e.kind()
            )
        })
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("c_"))
        .collect();
    ids.sort();
    assert!(!ids.is_empty(), "no reconstructed corpus case was found");

    let scope = scope();
    let in_scope: BTreeSet<&str> = scope["in_scope"]
        .as_array()
        .expect("corpus_scope.json lists in_scope")
        .iter()
        .map(|entry| entry["sha256"].as_str().expect("sha256"))
        .collect();

    let mut failures = Vec::new();
    let mut reproduced = BTreeSet::new();
    let (mut rows, mut bytes) = (0, 0);
    for id in &ids {
        let dir = cases_dir.join(id);
        let expected: Value = match fs::read_to_string(dir.join("expected.json"))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
        {
            Some(value) => value,
            None => {
                failures.push(format!("{id}: expected.json is missing or not JSON"));
                continue;
            }
        };
        let original = expected["original_sha256"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        if !original.starts_with(&id[2..]) {
            failures.push(format!(
                "{id}: the case id does not match its original_sha256"
            ));
            continue;
        }
        match run_case(&dir) {
            // One file per reconstructed case, and its bytes are the
            // production file's bytes.
            Ok(report) if report.sha256 == [original.clone()] => {
                rows += report.rows;
                bytes += report.bytes;
                reproduced.insert(original);
            }
            Ok(_) => failures.push(format!("{id}: output is not the original production file")),
            Err(failure) => failures.push(format!("{id}: {failure}")),
        }
    }

    println!(
        "sidecar corpus: {} cases, {} reproduced byte for byte ({rows} rows, {bytes} bytes), \
         {} failure(s); scope lists {} in-scope files",
        ids.len(),
        reproduced.len(),
        failures.len(),
        in_scope.len()
    );
    assert!(
        failures.is_empty(),
        "corpus cases that differ:\n{}",
        failures.join("\n")
    );

    if gate {
        let want = scope["in_scope_count"].as_u64().expect("in_scope_count") as usize;
        assert_eq!(in_scope.len(), want, "corpus_scope.json is inconsistent");
        let missing: Vec<String> = in_scope
            .iter()
            .filter(|sha| !reproduced.contains(**sha))
            .map(|sha| format!("c_{}", &sha[..16]))
            .collect();
        assert!(
            missing.is_empty(),
            "in-scope corpus files without a passing case: {}",
            missing.join(", ")
        );
        assert!(
            reproduced.len() >= want,
            "fewer cases than the scope's in_scope_count"
        );
    }
}
