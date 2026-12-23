//! The supplementary oracle goldens replayed at E0.
//!
//! `tests/fixtures/oracle_supplement.json` is computed by the unmodified
//! Python `health.py` (`tests/gen/gen_supplement.py`; `--check` verifies the
//! committed file is reproducible). It covers what the Python test suite, and
//! therefore the B6 set, does not reach:
//!
//! * the per-check **timeout placeholders** of `run_health_check`: a source
//!   that outlives its check's timeout must yield the placeholder section
//!   and finding, with Python's float text for the timeout;
//! * `check_host_network` and `check_power` over their whole input space;
//! * `check_dhcp_server` branches (runner errors with the real `OSError`
//!   texts, an unreadable lease file, mtime boundaries, no interface);
//! * the two default enumerators on a table-driven stand-in SDK, the oracle
//!   for `spin_camera_enumerator` and `spin_wrong_subnet_enumerator`;
//! * corner inputs of the parsers, `HealthConfig.from_env`,
//!   `_snapshot_from_recorder` and `check_camera_reachability`.
//!
//! Every result must be byte-identical to the recorded JSON, and the replay
//! checks the source calls as well (see `common::replay`).

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use serde_json::Value;

use common::compact;
use common::replay::replay;

fn supplement() -> Value {
    common::read_json(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/oracle_supplement.json"),
    )
}

fn is_timeout_case(case: &Value) -> bool {
    case["sources"]
        .as_object()
        .is_some_and(|roles| roles.values().flat_map(|calls| calls.as_array().into_iter().flatten()).any(|c| c.get("delay_s").is_some()))
}

/// Replay one case in its own scratch directory; `Some(description)` when it
/// differs from the oracle.
fn difference(case: &Value) -> Option<String> {
    let id = case["id"].as_str().expect("id");
    let tmp = tempfile::tempdir().expect("tempdir");
    let expected = compact(&case["result"]);
    match replay(case, tmp.path()) {
        Ok(actual) if actual == expected => None,
        Ok(actual) => Some(format!("{id}\n  expected {expected}\n  actual   {actual}")),
        Err(error) => Some(format!("{id}\n  {error}")),
    }
}

#[test]
fn every_supplement_case_is_e0() {
    let fixture = supplement();
    let cases = fixture["cases"].as_array().expect("cases");

    // The cases with a slow source wait out real timeouts (up to the fixed
    // 2 s of the power check); they run side by side. Each has its own
    // sources and scratch directory, so they do not interact.
    let (slow, fast): (Vec<&Value>, Vec<&Value>) = cases.iter().partition(|c| is_timeout_case(c));
    let failures = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for case in &slow {
            let failures = &failures;
            scope.spawn(move || {
                if let Some(text) = difference(case) {
                    failures.lock().unwrap().push(text);
                }
            });
        }
        for case in &fast {
            if let Some(text) = difference(case) {
                failures.lock().unwrap().push(text);
            }
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n"));
}

/// The fixture has the breadth its header claims. A regenerated file that
/// lost a family of cases (or every slow source) fails here instead of
/// passing with less coverage.
#[test]
fn the_supplement_covers_every_family() {
    let fixture = supplement();
    let cases = fixture["cases"].as_array().expect("cases");

    let mut by_function: BTreeMap<&str, usize> = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for case in cases {
        *by_function.entry(case["function"].as_str().expect("function")).or_default() += 1;
        assert!(ids.insert(case["id"].as_str().expect("id")), "duplicate id {}", case["id"]);
    }
    let functions: Vec<&str> = by_function.keys().copied().collect();
    assert_eq!(
        functions,
        [
            "HealthConfig.from_env",
            "_default_camera_enumerator",
            "_default_wrong_subnet_enumerator",
            "_int_to_ipv4",
            "_parse_interface_ipv4",
            "_parse_lease_file",
            "_snapshot_from_recorder",
            "check_camera_reachability",
            "check_dhcp_server",
            "check_host_network",
            "check_power",
            "run_health_check",
        ]
    );

    // Every per-check timeout placeholder occurs in some recorded result.
    let all_codes: BTreeSet<String> = cases
        .iter()
        .filter(|c| c["function"] == "run_health_check")
        .flat_map(|c| c["result"]["findings"].as_array().expect("findings").iter())
        .map(|f| f["code"].as_str().expect("code").to_owned())
        .collect();
    for code in ["dhcp_check_timeout", "camera_check_timeout", "host_network_check_timeout", "power_check_timeout"] {
        assert!(all_codes.contains(code), "no supplement case produces {code}");
    }
    assert!(cases.iter().filter(|c| is_timeout_case(c)).count() >= 4);
}

/// The supplement and the B6 set were computed from the same `health.py`:
/// regenerating one without the other fails here.
#[test]
fn the_supplement_and_b6_share_one_oracle_source() {
    let fixture = supplement();
    let manifest = common::read_json(&common::workspace_root().join("fixtures/health/MANIFEST.json"));
    assert_eq!(
        fixture["oracle"]["health_py_sha256"],
        manifest["oracle"]["sources_sha256"]["multi_camera/acquisition/health.py"],
        "regenerate with tests/gen/gen_supplement.py (and fixtures/health with oracle/export_health_cases.py)"
    );
}
