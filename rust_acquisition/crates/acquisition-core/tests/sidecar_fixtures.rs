//! B2 golden test of the sidecar writer (work package WP13, plan §8 L-B,
//! Appendix A): every case of `rust_acquisition/fixtures/sidecar/cases/` is
//! replayed through [`acquisition_core::sidecar::Writer`] and must give the
//! bytes, records, live views (K8) and console text that the Python oracle's
//! `write_metadata_queue` produced.
//!
//! The goldens come from the oracle (`oracle/gen_sidecar.py`), never from
//! this writer. The test also checks that the case directories are exactly
//! the ones `MANIFEST.json` lists, with the listed hashes, so that a missing
//! or stale fixture cannot pass unnoticed.
//!
//! ```text
//! cargo test -p acquisition-core --test sidecar_fixtures
//! ```

mod sidecar_support;

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use sidecar_support::{run_case, sha256_hex};

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/sidecar")
}

fn manifest() -> Value {
    let text = fs::read_to_string(fixture_root().join("MANIFEST.json")).expect("MANIFEST.json");
    serde_json::from_str(&text).expect("MANIFEST.json is JSON")
}

fn manifest_cases(manifest: &Value) -> Vec<&Value> {
    manifest["cases"]
        .as_array()
        .expect("MANIFEST.json lists cases")
        .iter()
        .collect()
}

#[test]
fn every_b2_case_is_byte_identical_with_equal_records() {
    let manifest = manifest();
    let cases = manifest_cases(&manifest);
    assert!(
        cases.len() >= 56,
        "the B2 matrix has at least 56 cases, found {}",
        cases.len()
    );

    // The directory holds exactly the manifest's cases.
    let listed: BTreeSet<String> = cases
        .iter()
        .map(|c| c["name"].as_str().expect("case name").to_owned())
        .collect();
    let on_disk: BTreeSet<String> = fs::read_dir(fixture_root().join("cases"))
        .expect("fixtures/sidecar/cases")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .into_string()
                .expect("UTF-8 name")
        })
        .collect();
    assert_eq!(
        on_disk, listed,
        "case directories and MANIFEST.json disagree"
    );

    let mut failures = Vec::new();
    let (mut files, mut rows, mut bytes, mut zero_row_cases) = (0, 0, 0, 0);
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let dir = fixture_root().join("cases").join(name);

        // The input is the one the manifest describes.
        let case_bytes = fs::read(dir.join("case.json")).expect("case.json");
        assert_eq!(
            sha256_hex(&case_bytes),
            case["case_sha256"].as_str().expect("case_sha256"),
            "{name}: case.json does not match MANIFEST.json"
        );

        match run_case(&dir) {
            Ok(report) => {
                // The bytes this writer produced carry the manifest's hashes.
                let listed: BTreeSet<&str> = case["file_sha256"]
                    .as_object()
                    .expect("file_sha256")
                    .values()
                    .map(|v| v.as_str().expect("sha256"))
                    .collect();
                let produced: BTreeSet<&str> = report.sha256.iter().map(String::as_str).collect();
                if produced != listed || report.files as u64 != case["files"].as_u64().unwrap() {
                    failures.push(format!("{name}: files differ from MANIFEST.json"));
                }
                // MANIFEST.json spells Python's outcome `ok` or `raises <exception>`;
                // run_case accepts `raises` only for K37's `UnboundLocalError`.
                let outcome = match report.python_outcome.as_str() {
                    "raises" => "raises UnboundLocalError",
                    other => other,
                };
                if outcome != case["outcome"].as_str().unwrap() {
                    failures.push(format!("{name}: outcome differs from MANIFEST.json"));
                }
                files += report.files;
                rows += report.rows;
                bytes += report.bytes;
                zero_row_cases += usize::from(report.python_outcome == "raises");
            }
            Err(failure) => failures.push(format!("{name}: {failure}")),
        }
    }

    println!(
        "sidecar B2: {} cases, {files} files, {rows} rows, {bytes} bytes compared; \
         {zero_row_cases} zero-row case(s) checked against DV1; {} failure(s)",
        cases.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "B2 cases that differ from the oracle:\n{}",
        failures.join("\n")
    );
    let listed_files: usize = cases
        .iter()
        .map(|c| c["file_sha256"].as_object().expect("file_sha256").len())
        .sum();
    assert_eq!(
        files, listed_files,
        "not every sidecar file of MANIFEST.json was compared"
    );
    assert!(
        files >= 94,
        "the B2 matrix has at least 94 sidecar files, compared {files}"
    );
    assert_eq!(
        zero_row_cases, 1,
        "exactly the K37 case has Python's `raises` outcome"
    );
}

/// The matrix dimensions the acceptance row names are present among the
/// cases that were just compared: the compaction and presence rules of
/// Appendix A, live-reference semantics (K8), the zero-row path (K37/DV1) and
/// the one-row shapes.
#[test]
fn the_matrix_covers_the_acceptance_dimensions() {
    let manifest = manifest();
    let cases = manifest_cases(&manifest);
    let covering = |tag: &str| {
        cases
            .iter()
            .filter(|c| {
                c["covers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_str() == Some(tag))
            })
            .count()
    };
    for tag in ["A.1", "A.2", "A.3", "K8", "K37"] {
        assert!(covering(tag) > 0, "no B2 case covers {tag}");
    }
    let names: BTreeSet<&str> = cases.iter().map(|c| c["name"].as_str().unwrap()).collect();
    for name in [
        "zero_rows_raises",
        "single_row",
        "nan_spread_single_row_placeholder",
        "one_camera",
        "empty_diag_lists_1file",
        "late_writer_partial_teardown",
        "record_count_after_dump",
    ] {
        assert!(names.contains(name), "B2 case `{name}` is missing");
    }
}
