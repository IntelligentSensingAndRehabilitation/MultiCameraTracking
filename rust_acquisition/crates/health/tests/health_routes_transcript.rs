//! The `/health*` bodies of the Python oracle's `health_routes` transcript,
//! reproduced byte for byte through the cache and `run_health_check`.
//!
//! `fixtures/api/transcripts/health_routes.json` (WP06) is the unmodified
//! Python app driven through one report per host, DHCP and camera condition
//! of plan Appendix C.5, with the TTL cache, the forced refresh, the
//! BUSY skip and the nothing-to-enumerate skip. The HTTP layer is WP45a's;
//! this test replays the scenario's `control` steps against the health crate
//! alone and compares what each `/health*` request would serve.
//!
//! The scenario's initial state (`_lib.yaml`: `health.default`,
//! `recorders.configured_two`, clock `2026-03-07T14:05:09.123456`, monotonic
//! 1000.0) is transcribed in `common`; everything after it comes from the
//! transcript.

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use serde_json::Value;

use common::{FakeRecorder, ScenarioHealth, TestContext};
use health::cache::HealthCache;
use health::config::HealthConfig;
use health::models::{DeploymentMode, HealthCheckReport, ToJson};
use health::run::{request_for, run_health_check};

struct Clock {
    utc: DateTime<Utc>,
    monotonic: f64,
}

fn write_lease_file(path: &Path, lease: &Value, now: DateTime<Utc>) {
    if lease.is_null() {
        if path.exists() {
            std::fs::remove_file(path).expect("unlink");
        }
        return;
    }
    let age = lease.get("age_s").and_then(Value::as_f64).unwrap_or(0.0);
    common::write_with_mtime(path, lease["text"].as_str().unwrap_or(""), now - common::seconds(age));
}

#[test]
fn health_routes_transcript_bodies_are_e0() {
    let transcript =
        common::read_json(&common::workspace_root().join("fixtures/api/transcripts/health_routes.json"));
    assert_eq!(transcript["id"], "health_routes");

    let workdir = tempfile::tempdir().expect("tempdir");
    let lease_path = workdir.path().join("dhcpd.leases");
    let clock = Arc::new(Mutex::new(Clock {
        utc: "2026-03-07T14:05:09.123456Z".parse().expect("clock"),
        monotonic: 1000.0,
    }));

    // Initial state: _lib.yaml health.default + recorders.configured_two.
    let health = ScenarioHealth::all_green();
    let sources = health.sources();
    let recorder = Arc::new(FakeRecorder::new(common::scenario_cams_two()));
    let context = TestContext::new(Some("Uninitialized"), &["20000001", "20000002"], Some(recorder.clone()));
    write_lease_file(
        &lease_path,
        &serde_json::json!({"text": common::SCENARIO_LEASES, "age_s": 10}),
        clock.lock().unwrap().utc,
    );
    let mut config = HealthConfig { dhcp_lease_file: lease_path.clone(), ..HealthConfig::default() };

    let cache_clock = clock.clone();
    let cache = HealthCache::with_clock(Box::new(move || cache_clock.lock().unwrap().monotonic));

    let mut compared = 0;
    let mut routes = BTreeSet::new();
    for event in transcript["events"].as_array().expect("events") {
        let step = &event["step"];
        match event["kind"].as_str().expect("kind") {
            "control" => {
                for (key, value) in event["control"].as_object().expect("control") {
                    match key.as_str() {
                        "clock_advance_s" => {
                            let s = value.as_f64().expect("seconds");
                            let mut clock = clock.lock().unwrap();
                            clock.utc += common::seconds(s);
                            clock.monotonic += s;
                        }
                        "health" => {
                            health.update(value);
                            if let Some(lease) = value.get("lease_file") {
                                write_lease_file(&lease_path, lease, clock.lock().unwrap().utc);
                            }
                        }
                        "recorder" => {
                            for (k, v) in value.as_object().expect("recorder") {
                                match k.as_str() {
                                    "cams" => {
                                        *recorder.cams.lock().unwrap() = v
                                            .as_array()
                                            .expect("cams")
                                            .iter()
                                            .map(FakeRecorder::cam_from_scenario)
                                            .collect();
                                    }
                                    // The stub recorder always has the attribute (a set).
                                    "excluded_serials" => {
                                        *recorder.excluded.lock().unwrap() =
                                            Some(common::str_list(v).into_iter().collect());
                                    }
                                    "camera_config" => {
                                        assert!(v.is_null(), "step {step}: only `camera_config: null` is used");
                                        context.expected.lock().unwrap().clear();
                                    }
                                    other => panic!("step {step}: recorder control {other}"),
                                }
                            }
                        }
                        "state" => {
                            for (k, v) in value.as_object().expect("state") {
                                match k.as_str() {
                                    "recording_status" => context.set_status(v.as_str()),
                                    "deployment_mode" => {
                                        config.deployment_mode =
                                            DeploymentMode::parse(v.as_str().expect("mode")).expect("mode");
                                    }
                                    other => panic!("step {step}: state control {other}"),
                                }
                            }
                        }
                        other => panic!("step {step}: control {other}"),
                    }
                }
            }
            "http" => {
                let request = &event["request"];
                let target = request["target"].as_str().expect("target");
                let method = request["method"].as_str().expect("method");
                let route = target.strip_prefix("/api/v1").expect("prefix");
                let force_refresh = route == "/health/refresh";
                assert_eq!(method, if force_refresh { "POST" } else { "GET" }, "step {step}");

                // `_get_health_report`: the route layer passes the frozen
                // wall clock; everything else is the crate's own path.
                let report: Arc<HealthCheckReport> = cache
                    .get_or_compute(config.cache_ttl_s, force_refresh, || {
                        let mut check = request_for(&*context);
                        check.now = Some(clock.lock().unwrap().utc);
                        run_health_check(&config, &check, &sources)
                    })
                    .unwrap_or_else(|e| panic!("step {step}: {e}"));

                let body = match route {
                    "/health" | "/health/refresh" => report.to_json(),
                    "/health/dhcp" => report.dhcp.to_json(),
                    "/health/cameras" => report.cameras.to_json(),
                    "/health/host_network" => report.host_network.to_json(),
                    other => panic!("step {step}: route {other}"),
                };
                let body = common::retoken(&body, workdir.path(), "<workdir>");
                let expected = event["response"]["body"].as_str().expect("body");
                assert_eq!(event["response"]["status"], 200, "step {step}");
                assert_eq!(body, expected, "step {step} {method} {target} ({})", event["note"]);
                compared += 1;
                routes.insert(route.to_owned());
            }
            other => panic!("step {step}: event kind {other}"),
        }
    }

    // The whole transcript was replayed, over every route of the family.
    assert_eq!(compared, 22);
    assert_eq!(
        routes.into_iter().collect::<Vec<_>>(),
        ["/health", "/health/cameras", "/health/dhcp", "/health/host_network", "/health/refresh"]
    );
    // Fresh enumerations happened only where the scenario has no held
    // cameras and is not busy (steps 24, 27 and 31); never while `Recording`
    // (step 29), from the cache (step 25) or with nothing configured (step 33).
    assert_eq!(health.enumerator_calls.load(std::sync::atomic::Ordering::SeqCst), 3);
}
