//! `HealthIdlePoller` and `severity_changed`.
//!
//! The first group ports `tests/acquisition/test_health_poller.py`
//! (`TestHealthIdlePoller`, same names; `TestSeverityChanged` is replayed
//! from the B6 cases). The rest covers start/stop semantics and the
//! broadcast rule against the oracle's `health_poller` transcript.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde_json::Value;

use common::{FakeRecorder, ScenarioHealth, TestContext};
use health::config::HealthConfig;
use health::models::{
    CameraReachabilityReport, DeploymentMode, DhcpServerStatus, Finding, HealthCheckReport,
    HostNetworkStatus, PowerStatus, Severity,
};
use health::poller::{poll_broadcast, severity_changed, HealthIdlePoller, OnPoll, RunCheck};
use health::run::{request_for, run_health_check};

/// `_make_report` of the Python tests.
fn make_report(severity: Severity) -> HealthCheckReport {
    HealthCheckReport {
        generated_at: Utc::now(),
        deployment_mode: DeploymentMode::Laptop,
        overall: severity,
        dhcp: DhcpServerStatus::new(true),
        cameras: CameraReachabilityReport {
            expected: vec![],
            detected: vec![],
            missing: vec![],
            extra: vec![],
            cameras: vec![],
            enumerated: true,
            wrong_subnet: vec![],
            findings: vec![],
        },
        host_network: HostNetworkStatus::new("enp5s0", true),
        power: PowerStatus::default(),
        recording_state: "Idle".to_owned(),
        findings: vec![Finding::new(severity, "x", "x")],
    }
}

fn config(idle_poll_s: f64) -> HealthConfig {
    HealthConfig { idle_poll_s, ..HealthConfig::default() }
}

fn poller(idle_poll_s: f64, run_check: Box<RunCheck>, on_poll: Box<OnPoll>) -> HealthIdlePoller {
    HealthIdlePoller::new(&config(idle_poll_s), run_check, on_poll)
}

fn ok_check() -> Box<RunCheck> {
    Box::new(|| Ok(make_report(Severity::Ok)))
}

fn ignore() -> Box<OnPoll> {
    Box::new(|_, _| {})
}

// --- TestHealthIdlePoller ---------------------------------------------------

#[test]
fn test_runs_when_not_recording() {
    let (polled_tx, polled) = mpsc::channel();
    let reports = Mutex::new(vec![make_report(Severity::Ok), make_report(Severity::Error)]);
    let p = poller(
        0.05,
        Box::new(move || {
            let mut reports = reports.lock().unwrap();
            Ok(if reports.is_empty() { make_report(Severity::Ok) } else { reports.remove(0) })
        }),
        Box::new(move |_, _| {
            let _ = polled_tx.send(());
        }),
    );
    p.start();
    let ran = polled.recv_timeout(Duration::from_secs(1));
    p.stop();
    assert!(ran.is_ok(), "poller never ran a check");
}

#[test]
fn test_runs_unconditionally() {
    // The poller does not gate on recording state; adapting is run_check's job.
    let (done_tx, done) = mpsc::channel();
    let calls = AtomicUsize::new(0);
    let p = poller(
        0.05,
        Box::new(move || {
            if calls.fetch_add(1, Ordering::SeqCst) + 1 >= 2 {
                let _ = done_tx.send(());
            }
            Ok(make_report(Severity::Ok))
        }),
        ignore(),
    );
    p.start();
    let fired = done.recv_timeout(Duration::from_secs(1));
    p.stop();
    assert!(fired.is_ok(), "poller stopped firing");
}

#[test]
fn test_tracks_previous_report_between_polls() {
    let reports =
        Mutex::new(vec![make_report(Severity::Ok), make_report(Severity::Error), make_report(Severity::Error)]);
    let observed = Arc::new(Mutex::new(Vec::new()));
    let (done_tx, done) = mpsc::channel();
    let seen = observed.clone();
    let p = poller(
        0.05,
        Box::new(move || {
            let mut reports = reports.lock().unwrap();
            Ok(if reports.is_empty() { make_report(Severity::Ok) } else { reports.remove(0) })
        }),
        Box::new(move |new, previous| {
            let mut seen = seen.lock().unwrap();
            seen.push((new.overall, previous.map(|p| p.overall)));
            if seen.len() >= 3 {
                let _ = done_tx.send(());
            }
        }),
    );
    p.start();
    let finished = done.recv_timeout(Duration::from_secs(2));
    p.stop();
    assert!(finished.is_ok());
    let observed = observed.lock().unwrap();
    assert_eq!(observed[0], (Severity::Ok, None));
    assert_eq!(observed[1], (Severity::Error, Some(Severity::Ok)));
    assert_eq!(observed[2], (Severity::Error, Some(Severity::Error)));
}

#[test]
fn test_survives_run_check_exception() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (done_tx, done) = mpsc::channel();
    let counter = calls.clone();
    let p = poller(
        0.05,
        Box::new(move || {
            if counter.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err("boom".to_owned());
            }
            Ok(make_report(Severity::Ok))
        }),
        Box::new(move |_, _| {
            let _ = done_tx.send(());
        }),
    );
    p.start();
    let polled = done.recv_timeout(Duration::from_secs(2));
    p.stop();
    assert!(polled.is_ok(), "poller died after run_check raised");
    assert!(calls.load(Ordering::SeqCst) >= 2);
}

#[test]
fn test_start_is_idempotent() {
    // Python compares thread identity; here: a second start adds no second
    // poll loop (the call rate stays that of one thread).
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let p = poller(
        0.1,
        Box::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(make_report(Severity::Ok))
        }),
        ignore(),
    );
    p.start();
    assert!(p.is_started());
    p.start();
    p.start();
    std::thread::sleep(Duration::from_millis(350));
    p.stop();
    assert!(!p.is_started());
    let n = calls.load(Ordering::SeqCst);
    assert!((2..=4).contains(&n), "one loop polls about three times in 350 ms, saw {n}");
}

#[test]
fn test_stop_is_safe_if_never_started() {
    let p = poller(0.05, ok_check(), ignore());
    p.stop(); // must not panic
    assert!(!p.is_started());
    assert!(p.last_report().is_none());
}

// --- further poller semantics -------------------------------------------------

#[test]
fn a_constructed_poller_does_not_poll_until_started() {
    // The server builds the poller at startup and starts it only after the
    // first successful non-empty configure.
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let p = poller(
        0.02,
        Box::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(make_report(Severity::Ok))
        }),
        ignore(),
    );
    std::thread::sleep(Duration::from_millis(120));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    p.start();
    std::thread::sleep(Duration::from_millis(120));
    p.stop();
    assert!(calls.load(Ordering::SeqCst) >= 1);
}

#[test]
fn the_first_check_runs_one_interval_after_start_and_stop_is_prompt() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let p = poller(
        30.0,
        Box::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(make_report(Severity::Ok))
        }),
        ignore(),
    );
    p.start();
    std::thread::sleep(Duration::from_millis(100));
    let started = Instant::now();
    assert!(p.stop_within(Duration::from_secs(2)), "the waiting thread wakes on stop");
    assert!(started.elapsed() < Duration::from_secs(1), "stop does not wait out the 30 s interval");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "no check before the first interval elapsed");
}

#[test]
fn stop_then_start_polls_again_and_keeps_the_last_report() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let p = poller(
        0.03,
        Box::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(make_report(Severity::Warn))
        }),
        ignore(),
    );
    p.start();
    std::thread::sleep(Duration::from_millis(150));
    p.stop();
    let after_first_run = calls.load(Ordering::SeqCst);
    assert!(after_first_run >= 1);
    assert_eq!(p.last_report().expect("report").overall, Severity::Warn);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(calls.load(Ordering::SeqCst), after_first_run, "no polling while stopped");
    p.start();
    std::thread::sleep(Duration::from_millis(150));
    p.stop();
    assert!(calls.load(Ordering::SeqCst) > after_first_run);
}

#[test]
fn a_check_in_flight_does_not_hold_up_stop_beyond_its_bound() {
    let (entered_tx, entered) = mpsc::channel();
    let p = poller(
        0.01,
        Box::new(move || {
            let _ = entered_tx.send(());
            std::thread::sleep(Duration::from_millis(600));
            Ok(make_report(Severity::Ok))
        }),
        ignore(),
    );
    p.start();
    entered.recv_timeout(Duration::from_secs(2)).expect("check started");
    let started = Instant::now();
    assert!(!p.stop_within(Duration::from_millis(50)), "the thread is still inside its check");
    assert!(started.elapsed() < Duration::from_millis(400));
    assert!(!p.is_started());
}

#[test]
fn panics_in_run_check_and_on_poll_do_not_kill_the_loop() {
    let checks = Arc::new(AtomicUsize::new(0));
    let polls = Arc::new(AtomicUsize::new(0));
    let (check_counter, poll_counter) = (checks.clone(), polls.clone());
    let p = poller(
        0.02,
        Box::new(move || {
            if check_counter.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("check exploded");
            }
            Ok(make_report(Severity::Ok))
        }),
        Box::new(move |_, _| {
            if poll_counter.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("callback exploded");
            }
        }),
    );
    p.start();
    let deadline = Instant::now() + Duration::from_secs(3);
    while polls.load(Ordering::SeqCst) < 3 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    p.stop();
    assert!(polls.load(Ordering::SeqCst) >= 3, "the loop survived both panics");
    // The report of the poll whose callback panicked was still recorded.
    assert!(p.last_report().is_some());
}

// --- broadcast rule -----------------------------------------------------------

#[test]
fn severity_changed_truth_table() {
    use Severity::{Error, Ok, Unknown, Warn};
    for (new, previous, changed) in [
        (Ok, None, false),
        (Warn, None, true),
        (Error, None, true),
        (Unknown, None, true),
        (Ok, Some(Ok), false),
        (Warn, Some(Warn), false),
        (Error, Some(Ok), true),
        (Ok, Some(Error), true),
        (Warn, Some(Error), true),
    ] {
        let new_report = make_report(new);
        let previous_report = previous.map(make_report);
        assert_eq!(severity_changed(&new_report, previous_report.as_ref()), changed, "{new} after {previous:?}");
    }
}

#[test]
fn broadcast_without_findings_uses_the_status_change_code() {
    let mut report = make_report(Severity::Warn);
    report.findings.clear();
    report.cameras.missing = vec!["222".to_owned()];
    report.dhcp.service_active = Some(false);
    let b = poll_broadcast(&report, None).expect("broadcast");
    assert_eq!(b.code, "health_status_change");
    assert_eq!(b.message, "Health is now warn");
    assert_eq!(b.overall, Severity::Warn);
    assert_eq!(b.missing_cameras, ["222"]);
    assert!(b.dhcp_applicable);
    assert_eq!(b.dhcp_service_active, Some(false));
    assert!(poll_broadcast(&report, Some(&report)).is_none());
}

/// The `health_report` envelopes of the oracle's `health_poller` transcript
/// (`fixtures/api/transcripts/health_poller.json`): the poller broadcasts
/// only on a change of overall severity, the first time because the state is
/// not ok, with the top finding's code and message.
#[test]
fn health_poller_transcript_broadcasts() {
    let transcript =
        common::read_json(&common::workspace_root().join("fixtures/api/transcripts/health_poller.json"));

    // Scenario state after `POST /current_config`: default health with the
    // scenario's `link_state` override, two configured and held cameras.
    let dir = tempfile::tempdir().expect("tempdir");
    let lease_file = dir.path().join("dhcpd.leases");
    std::fs::write(&lease_file, common::SCENARIO_LEASES).expect("lease");
    let health = ScenarioHealth::all_green();
    health.update(&serde_json::json!({"link_state": {"present": true, "carrier": false, "mtu": 9000}}));
    let sources = health.sources();
    let context = TestContext::new(
        Some("Idle"),
        &["20000001", "20000002"],
        Some(Arc::new(FakeRecorder::new(common::scenario_cams_two()))),
    );
    let config = HealthConfig { dhcp_lease_file: lease_file, idle_poll_s: 0.4, ..HealthConfig::default() };

    let mut previous: Option<HealthCheckReport> = None;
    let mut broadcasts: Vec<Value> = Vec::new();
    // Three polls per state: only the first after a change may broadcast.
    let mut poll_three_times = |broadcasts: &mut Vec<Value>| {
        for _ in 0..3 {
            let report = run_health_check(&config, &request_for(&*context), &sources).expect("report");
            if let Some(b) = poll_broadcast(&report, previous.as_ref()) {
                broadcasts.push(serde_json::json!({
                    "level": b.overall.as_str(),
                    "code": b.code,
                    "message": b.message,
                    "details": {
                        "overall": b.overall.as_str(),
                        "missing_cameras": b.missing_cameras,
                        "dhcp_applicable": b.dhcp_applicable,
                        "dhcp_service_active": b.dhcp_service_active,
                    },
                }));
            }
            previous = Some(report);
        }
    };

    let mut expected: Vec<Value> = Vec::new();
    let mut configured = false;
    for event in transcript["events"].as_array().expect("events") {
        match event["kind"].as_str().expect("kind") {
            "http" => {
                assert_eq!(event["request"]["target"], "/api/v1/current_config");
                configured = true;
                poll_three_times(&mut broadcasts);
            }
            "control" => {
                assert!(configured);
                health.update(&event["control"]["health"]);
                poll_three_times(&mut broadcasts);
            }
            "ws_collect" => {
                for message in event["messages"].as_array().expect("messages") {
                    let envelope: Value =
                        serde_json::from_str(message["text"].as_str().expect("text")).expect("envelope");
                    assert_eq!(envelope["type"], "health_report");
                    // `post_configure_refresh` is sent by the route, not the poller.
                    if envelope["code"] != "post_configure_refresh" {
                        expected.push(serde_json::json!({
                            "level": envelope["level"],
                            "code": envelope["code"],
                            "message": envelope["message"],
                            "details": envelope["details"],
                        }));
                    }
                }
            }
            "ws_open" | "snapshot" | "sleep" => {}
            other => panic!("event kind {other}"),
        }
    }
    assert_eq!(expected.len(), 3);
    assert_eq!(common::compact(&Value::Array(broadcasts)), common::compact(&Value::Array(expected)));
}
