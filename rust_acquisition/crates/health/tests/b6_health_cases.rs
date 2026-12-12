//! B6: every case of `fixtures/health/cases.json` replayed at E0.
//!
//! The cases were exported by WP06 from the Python oracle while it ran all
//! `tests/acquisition/test_health_*.py` (`oracle/export_health_cases.py`).
//! Each case holds the arguments of one health-function call, every data
//! source the function consulted (with the answer it got) and the result as
//! the JSON the API serves. Here the same call is made against the Rust
//! port with the sources replayed, and the result must be **byte-identical**
//! to the recorded JSON (codes, messages, details, remediation, field
//! order). The replay also checks the sources themselves: a call the oracle
//! did not make, a recorded call that is not made, or different arguments
//! fail the case.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use common::replay::replay;
use common::{compact, str_list};

fn fixture(name: &str) -> Value {
    common::read_json(&common::workspace_root().join("fixtures/health").join(name))
}

#[test]
fn every_b6_case_is_e0() {
    let cases = fixture("cases.json");
    let cases = cases["cases"].as_array().expect("cases");
    let mut failures = Vec::new();
    let mut by_function: BTreeMap<String, u64> = BTreeMap::new();

    for case in cases {
        let id = case["id"].as_str().expect("id");
        *by_function.entry(case["function"].as_str().expect("function").to_owned()).or_default() += 1;
        // One scratch directory per case: lease files of different cases share names.
        let tmp = tempfile::tempdir().expect("tempdir");
        let expected = compact(&case["result"]);
        match replay(case, tmp.path()) {
            Ok(actual) if actual == expected => {}
            Ok(actual) => failures.push(format!("{id}\n  expected {expected}\n  actual   {actual}")),
            Err(error) => failures.push(format!("{id}\n  {error}")),
        }
    }

    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n"));

    // The whole fixture set was replayed: totals as the generator recorded them.
    let manifest = fixture("MANIFEST.json");
    assert_eq!(cases.len() as u64, manifest["cases"]["total"].as_u64().expect("total"));
    let recorded: BTreeMap<String, u64> = manifest["cases"]["by_function"]
        .as_object()
        .expect("by_function")
        .iter()
        .map(|(k, v)| (k.clone(), v.as_u64().expect("count")))
        .collect();
    assert_eq!(by_function, recorded);
}

/// Every `test_health_*` test of the Python suite is accounted for: it has
/// replayed cases, or it is one of the tests this crate ports by hand
/// (`tests/poller.rs`, `tests/poller_busy_states.rs`, `tests/cache.rs`,
/// `tests/models.rs`), or
/// it exercises the HTTP layer or the recorder, which other packages cover.
#[test]
fn every_python_health_test_is_accounted_for() {
    let tests = fixture("tests.json");
    let case_ids: BTreeSet<String> = fixture("cases.json")["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| c["id"].as_str().expect("id").to_owned())
        .collect();

    let mut without_cases = BTreeSet::new();
    for test in tests["tests"].as_array().expect("tests") {
        assert_eq!(test["outcome"], "passed", "{}", test["id"]);
        let ids = str_list(&test["cases"]);
        for id in &ids {
            assert!(case_ids.contains(id), "{id} is listed but not in cases.json");
        }
        if ids.is_empty() {
            // Parametrised ids end in `[...]`; group them by function.
            let id = test["id"].as_str().expect("id");
            without_cases.insert(id.split('[').next().expect("name").to_owned());
        }
    }

    let hand_ported_here = [
        // tests/poller.rs
        "test_health_poller.py::TestHealthIdlePoller::test_runs_when_not_recording",
        "test_health_poller.py::TestHealthIdlePoller::test_runs_unconditionally",
        "test_health_poller.py::TestHealthIdlePoller::test_tracks_previous_report_between_polls",
        "test_health_poller.py::TestHealthIdlePoller::test_survives_run_check_exception",
        "test_health_poller.py::TestHealthIdlePoller::test_start_is_idempotent",
        "test_health_poller.py::TestHealthIdlePoller::test_stop_is_safe_if_never_started",
    ];
    let hand_ported_here = hand_ported_here.into_iter().chain([
        // tests/models.rs
        "test_health_dhcp.py::TestDhcpServerStatusShape::test_severity_property",
    ]);
    // These live in test_health_cameras.py but exercise `flir_recording_api.py`
    // (`classify_spinnaker_error`, `FlirRecorder.bump_config_hash` /
    // `set_config_hash_salt`, the post-trial `_read_*` readers), not
    // `health.py`: no health function is called, so there is nothing for
    // this crate to port. They belong to the engine packages.
    let recorder_tests_in_health_files = [
        "test_health_cameras.py::TestBumpConfigHash::test_bump_changes_hash",
        "test_health_cameras.py::TestBumpConfigHash::test_consecutive_bumps_keep_changing",
        "test_health_cameras.py::TestBumpConfigHash::test_set_salt_empty_clears",
        "test_health_cameras.py::TestBumpConfigHash::test_set_salt_restores_bumped_hash",
        "test_health_cameras.py::TestBumpConfigHash::test_unsalted_hash_is_unchanged_from_pre_bump",
        "test_health_cameras.py::TestClassifySpinnakerError::test_accepts_exception_object",
        "test_health_cameras.py::TestClassifySpinnakerError::test_bare_incompatible_does_not_match",
        "test_health_cameras.py::TestClassifySpinnakerError::test_device_serial_not_readable",
        "test_health_cameras.py::TestClassifySpinnakerError::test_incompatible_device_classifies_as_wrong_subnet",
        "test_health_cameras.py::TestClassifySpinnakerError::test_linemode_rejected",
        "test_health_cameras.py::TestClassifySpinnakerError::test_ptp_node_not_writable",
        "test_health_cameras.py::TestClassifySpinnakerError::test_pyspin_system_uninitialized",
        "test_health_cameras.py::TestClassifySpinnakerError::test_unrecognized_returns_none",
        "test_health_cameras.py::TestClassifySpinnakerError::test_wrong_subnet",
        "test_health_cameras.py::TestPostTrialStatReadersSkipDeadHandles::test_read_camera_stats_skips_dead_handle",
        "test_health_cameras.py::TestPostTrialStatReadersSkipDeadHandles::test_read_camera_temperatures_skips_dead_handle",
        "test_health_cameras.py::TestPostTrialStatReadersSkipDeadHandles::test_read_ptp_offsets_skips_dead_handle",
    ];
    let covered_elsewhere = [
        // Recorder behaviour (engine packages) and route guards / poller start
        // (api-server packages; fixtures/api/transcripts/matrix_409.json,
        // health_poller.json).
        "test_health_poller_busy_states.py::TestFlirRecorderConfigureCameras::test_configure_cameras_flips_to_configuring_before_pyspin_work",
        "test_health_poller_busy_states.py::TestFlirRecorderConfigureCameras::test_reset_cameras_does_not_read_attributes_off_self_cams",
        "test_health_poller_busy_states.py::TestOperatorActionGuards::test_restart_acquisition_409",
        "test_health_poller_busy_states.py::TestOperatorActionGuards::test_restore_camera_defaults_409",
        "test_health_poller_busy_states.py::TestOperatorActionGuards::test_set_camera_excluded_409",
        "test_health_poller_busy_states.py::TestPollerDeferredStart::test_update_config_with_a_yaml_starts_the_poller",
        "test_health_poller_busy_states.py::TestPollerDeferredStart::test_update_config_empty_string_does_not_start_the_poller",
    ];
    let known: BTreeSet<String> =
        hand_ported_here
            .chain(covered_elsewhere)
            .chain(recorder_tests_in_health_files)
            .map(str::to_owned)
            .collect();
    let unaccounted: Vec<&String> = without_cases.difference(&known).collect();
    assert!(unaccounted.is_empty(), "Python tests with no cases and no port: {unaccounted:#?}");
    let stale: Vec<&String> = known.difference(&without_cases).collect();
    assert!(stale.is_empty(), "listed as case-less but they have cases (or do not exist): {stale:#?}");
}
