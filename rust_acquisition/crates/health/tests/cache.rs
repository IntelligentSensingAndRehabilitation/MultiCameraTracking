//! The TTL cache (`_get_health_report`, `fa:616-651`) and the request glue.
//!
//! The first group ports `tests/acquisition/test_health_integration.py` at
//! the level this crate owns (the functions keep the Python names; the HTTP
//! half of each test is in `fixtures/api/transcripts/health_routes.json`,
//! replayed by `health_routes_transcript.rs` here and by the API packages).

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};

use common::{FakeRecorder, ScenarioHealth, TestContext};
use health::cache::{get_health_report, HealthCache};
use health::config::HealthConfig;
use health::models::{HealthCheckReport, Severity};
use health::run::{request_for, run_health_check, HealthSources, BUSY_PYSPIN_STATES};

/// The Python fixture `configured_backend`: laptop mode, one live lease,
/// expected serials 111 and 222 with no held handles, an enumerator that
/// finds both, a healthy host, `cache_ttl_s = 0.5`.
struct Backend {
    _dir: tempfile::TempDir,
    config: HealthConfig,
    health: Arc<ScenarioHealth>,
    sources: HealthSources,
    context: Arc<TestContext>,
    monotonic: Arc<Mutex<f64>>,
    cache: HealthCache,
}

fn configured_backend() -> Backend {
    let dir = tempfile::tempdir().expect("tempdir");
    let lease_file = dir.path().join("dhcpd.leases");
    std::fs::write(&lease_file, "lease 192.168.1.50 {\n  ends 1 2099/01/01 12:00:00;\n}\n").expect("lease");
    let health = ScenarioHealth::all_green();
    health.update(&serde_json::json!({
        "host_subnet": null,
        "power": {"ac_online": null, "battery_percent": null, "power_profile": null},
        "enumerated": [
            {"serial": "111", "ip": "192.168.1.51", "link_speed_mbps": 1000},
            {"serial": "222", "ip": "192.168.1.52", "link_speed_mbps": 1000},
        ],
    }));
    let monotonic = Arc::new(Mutex::new(50.0));
    let clock = monotonic.clone();
    Backend {
        _dir: dir,
        config: HealthConfig { dhcp_lease_file: lease_file, cache_ttl_s: 0.5, ..HealthConfig::default() },
        sources: health.sources(),
        health,
        context: TestContext::new(Some("Idle"), &["111", "222"], Some(Arc::new(FakeRecorder::default()))),
        monotonic,
        cache: HealthCache::with_clock(Box::new(move || *clock.lock().unwrap())),
    }
}

impl Backend {
    fn get(&self) -> Arc<HealthCheckReport> {
        get_health_report(&self.cache, &self.config, &*self.context, &self.sources, false).expect("report")
    }
    fn refresh(&self) -> Arc<HealthCheckReport> {
        get_health_report(&self.cache, &self.config, &*self.context, &self.sources, true).expect("report")
    }
    fn advance(&self, seconds: f64) {
        *self.monotonic.lock().unwrap() += seconds;
        // `generated_at` has microsecond resolution; make reports distinguishable.
        std::thread::sleep(Duration::from_millis(2));
    }
    fn enumerations(&self) -> usize {
        self.health.enumerator_calls.load(Ordering::SeqCst)
    }
}

#[test]
fn test_get_health_returns_ok_when_all_green() {
    let b = configured_backend();
    let report = b.get();
    assert_eq!(report.overall, Severity::Ok);
    assert_eq!(report.dhcp.service_active, Some(true));
    assert!(report.cameras.missing.is_empty());
    assert_eq!(report.recording_state, "Idle");
}

#[test]
fn test_get_health_dhcp_narrow() {
    let b = configured_backend();
    let report = b.get();
    assert!(report.dhcp.applicable);
    assert_eq!(report.dhcp.service_active, Some(true));
}

#[test]
fn test_get_health_cameras_narrow() {
    let b = configured_backend();
    let report = b.get();
    assert!(report.cameras.missing.is_empty());
    assert_eq!(report.cameras.detected, ["111", "222"]);
}

#[test]
fn test_cache_returns_identical_report_within_ttl() {
    let b = configured_backend();
    let r1 = b.get();
    b.advance(0.49);
    let r2 = b.get();
    assert_eq!(r1.generated_at, r2.generated_at);
    assert!(Arc::ptr_eq(&r1, &r2), "the cached report itself is served");
    assert_eq!(b.enumerations(), 1);
}

#[test]
fn test_refresh_bypasses_cache() {
    let b = configured_backend();
    let r1 = b.get();
    // Simulate a camera disappearing; a forced refresh must see the change.
    b.health.update(&serde_json::json!({
        "enumerated": [{"serial": "111", "ip": "192.168.1.51", "link_speed_mbps": 1000}],
    }));
    let r2 = b.refresh();
    assert!(r1.cameras.missing.is_empty());
    assert_eq!(r2.cameras.missing, ["222"]);
    assert_eq!(r2.overall, Severity::Warn);
    // The refreshed report replaces the cache entry.
    assert!(Arc::ptr_eq(&b.get(), &r2));
}

#[test]
fn test_cache_expires_after_ttl() {
    let b = configured_backend();
    let r1 = b.get();
    b.advance(0.5 + 0.1);
    let r2 = b.get();
    assert_ne!(r1.generated_at, r2.generated_at);
    assert_eq!(b.enumerations(), 2);
}

#[test]
fn the_ttl_boundary_is_exclusive() {
    // `now - ts < ttl`: an entry exactly `ttl` old is stale.
    let b = configured_backend();
    let r1 = b.get();
    b.advance(0.5);
    let r2 = b.get();
    assert!(!Arc::ptr_eq(&r1, &r2));
}

#[test]
fn enumeration_is_skipped_in_every_busy_state() {
    let b = configured_backend();
    for status in BUSY_PYSPIN_STATES {
        b.context.set_status(Some(status));
        let report = b.refresh();
        assert_eq!(report.recording_state, status);
        assert!(!report.cameras.enumerated);
        assert_eq!(report.cameras.detected, ["111", "222"], "{status}: expected is echoed as detected");
        assert!(report.cameras.findings.is_empty() && report.cameras.cameras.is_empty());
        // DHCP and host-network arms still ran.
        assert_eq!(report.dhcp.findings[0].code, "dhcp_ok");
        assert_eq!(report.host_network.findings[0].code, "host_network_ok");
    }
    assert_eq!(b.enumerations(), 0, "no enumerator call while busy");
    assert_eq!(b.health.wrong_subnet_calls.load(Ordering::SeqCst), 0);

    for status in [Some("Idle"), Some("Uninitialized"), Some(""), None] {
        b.context.set_status(status);
        let report = b.refresh();
        assert!(report.cameras.enumerated, "{status:?}");
        assert_eq!(report.recording_state, status.filter(|s| !s.is_empty()).unwrap_or("Idle"));
    }
    assert_eq!(b.enumerations(), 4);
}

#[test]
fn nothing_to_enumerate_skips_the_camera_check() {
    let b = configured_backend();
    b.context.expected.lock().unwrap().clear();
    let report = b.refresh();
    // The skip placeholder, not the `cameras_not_configured` finding: the
    // camera check does not run at all (so wrong-subnet cameras are not
    // reported in this state, as the oracle behaves).
    assert!(report.cameras.findings.is_empty());
    assert!(!report.cameras.enumerated);
    assert_eq!(b.enumerations(), 0);
    assert_eq!(b.health.wrong_subnet_calls.load(Ordering::SeqCst), 0);

    // Held cameras alone are enough to run the check (from the handles).
    let recorder = Arc::new(FakeRecorder::new(common::scenario_cams_two()));
    *b.context.recorder.lock().unwrap() = Some(recorder.clone());
    let report = b.refresh();
    assert_eq!(report.cameras.extra, ["20000001", "20000002"]);
    assert_eq!(b.enumerations(), 0, "held handles are read instead of enumerating");
    assert_eq!(recorder.reads.load(Ordering::SeqCst), 8);
    assert_eq!(b.health.wrong_subnet_calls.load(Ordering::SeqCst), 1);
}

fn stub_report(at: DateTime<Utc>) -> HealthCheckReport {
    let health = ScenarioHealth::all_green();
    let config = HealthConfig {
        dhcp_lease_file: "/nonexistent/mct/dhcpd.leases".into(),
        ..HealthConfig::default()
    };
    let mut request = request_for(&*TestContext::new(None, &[], None));
    request.now = Some(at);
    run_health_check(&config, &request, &health.sources()).expect("report")
}

#[test]
fn concurrent_callers_share_one_result() {
    let cache = Arc::new(HealthCache::new());
    let computations = Arc::new(AtomicUsize::new(0));
    let callers = 8;
    let barrier = Arc::new(Barrier::new(callers));
    let handles: Vec<_> = (0..callers)
        .map(|_| {
            let (cache, computations, barrier) = (cache.clone(), computations.clone(), barrier.clone());
            std::thread::spawn(move || {
                barrier.wait();
                cache
                    .get_or_compute(60.0, false, || {
                        computations.fetch_add(1, Ordering::SeqCst);
                        // Long enough for every other caller to queue on the lock.
                        std::thread::sleep(Duration::from_millis(150));
                        Ok::<_, String>(stub_report(Utc::now()))
                    })
                    .expect("report")
            })
        })
        .collect();
    let reports: Vec<Arc<HealthCheckReport>> = handles.into_iter().map(|h| h.join().expect("join")).collect();
    assert_eq!(computations.load(Ordering::SeqCst), 1, "one check serves all concurrent callers");
    assert!(reports.iter().all(|r| Arc::ptr_eq(r, &reports[0])));
}

#[test]
fn age_is_measured_from_the_start_of_the_computation() {
    // Python stores the monotonic time taken *before* the check.
    let monotonic = Arc::new(Mutex::new(100.0));
    let clock = monotonic.clone();
    let cache = HealthCache::with_clock(Box::new(move || *clock.lock().unwrap()));
    let at = Utc::now();
    let computed = AtomicUsize::new(0);
    let compute = |slow_by: f64| {
        cache
            .get_or_compute(2.0, false, || {
                computed.fetch_add(1, Ordering::SeqCst);
                *monotonic.lock().unwrap() += slow_by; // the check itself takes time
                Ok::<_, String>(stub_report(at))
            })
            .expect("report")
    };
    compute(1.5); // started at 100.0, finished at 101.5
    *monotonic.lock().unwrap() = 101.9;
    compute(0.0);
    assert_eq!(computed.load(Ordering::SeqCst), 1, "1.9 s after the start: still fresh");
    *monotonic.lock().unwrap() = 102.0;
    compute(0.0);
    assert_eq!(computed.load(Ordering::SeqCst), 2, "2.0 s after the start: stale");
}

#[test]
fn a_failed_computation_keeps_the_previous_entry() {
    let monotonic = Arc::new(Mutex::new(0.0));
    let clock = monotonic.clone();
    let cache = HealthCache::with_clock(Box::new(move || *clock.lock().unwrap()));
    assert!(cache.peek().is_none());
    let first = cache.get_or_compute(1.0, false, || Ok::<_, String>(stub_report(Utc::now()))).expect("report");

    let failed = cache.get_or_compute(1.0, true, || Err::<HealthCheckReport, _>("boom".to_owned()));
    assert_eq!(failed.unwrap_err(), "boom");
    let again = cache
        .get_or_compute(1.0, false, || -> Result<HealthCheckReport, String> { panic!("must be served from the cache") })
        .expect("report");
    assert!(Arc::ptr_eq(&first, &again));

    cache.clear();
    assert!(cache.peek().is_none());
    let fresh = cache.get_or_compute(1.0, false, || Ok::<_, String>(stub_report(Utc::now()))).expect("report");
    assert!(!Arc::ptr_eq(&first, &fresh));
    assert!(Arc::ptr_eq(&cache.peek().expect("entry"), &fresh));
}

#[test]
fn a_zero_or_negative_ttl_never_serves_from_the_cache() {
    let cache = HealthCache::new();
    let computed = AtomicUsize::new(0);
    for ttl in [0.0, -1.0, f64::NAN] {
        for _ in 0..2 {
            cache
                .get_or_compute(ttl, false, || {
                    computed.fetch_add(1, Ordering::SeqCst);
                    Ok::<_, String>(stub_report(Utc::now()))
                })
                .expect("report");
        }
    }
    assert_eq!(computed.load(Ordering::SeqCst), 6);
}
