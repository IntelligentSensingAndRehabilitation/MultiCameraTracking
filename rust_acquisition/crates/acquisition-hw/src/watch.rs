//! The run watchdog of `rs_engine` (plan §9.3 "PTP gate" / "Watchdog", §9.5).
//!
//! * [`PtpWatchdog`] is a port of `harness/watchdog.py: PtpWatchdog`: the
//!   between-run PTP rules with the convergence gate. With an engine the
//!   readings are taken on the engine's own camera handles: its
//!   `get_camera_status()` executes `GevIEEE1588DataSetLatch` per camera,
//!   and inside [`crate::spin_real::InitGate::begin_ptp_sample`] each latch
//!   is followed by a read of `GevIEEE1588Status` and the latched offset
//!   (the three accesses of `watchdog.read_ptp`). Without an engine they
//!   come from [`crate::session::ptp_status`]. No extra GVCP read is made
//!   during a recorded trial; the offsets the engine reads anyway at its
//!   start and end are judged afterwards ([`PtpWatchdog::check_run`]).
//! * [`AbortLatch`] keeps the first abort reason of a run.
//! * [`RunWatchdog`] evaluates the camera-free abort conditions every
//!   interval through [`Gate::watch`] (the Python harness's own checks) and
//!   applies the `rx_dropped` growth rule; a violation latches the abort,
//!   which the stop watch turns into `stop_acquisition()`.
//! * [`write_aborted_json`] writes `ABORTED.json` in the format of
//!   `watchdog.write_aborted_json`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use acquisition_core::{Clock, SystemClock};
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::gate::Gate;
use crate::spin_real::{PTP_STATUS_MASTER, PTP_STATUS_SLAVE};

/// `watchdog.PTP_OFFSET_LIMIT_NS`.
pub const PTP_OFFSET_LIMIT_NS: i64 = 1_000_000;
/// `watchdog.CONVERGENCE_SAMPLES`.
pub const CONVERGENCE_SAMPLES: u32 = 3;
/// `watchdog.RX_DROPPED_LIMIT` per [`WATCH_INTERVAL`].
pub const RX_DROPPED_LIMIT: i64 = 1000;
/// How often [`RunWatchdog`] evaluates its checks.
pub const WATCH_INTERVAL: Duration = Duration::from_secs(10);
/// `watchdog.ABORTED_NAME`.
pub const ABORTED_NAME: &str = "ABORTED.json";

/// One between-run read of a camera's PTP state (`watchdog.PtpReading`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtpReading {
    /// `GevIEEE1588Status`, or `None` if it could not be read.
    pub status: Option<String>,
    /// `GevIEEE1588OffsetFromMasterLatched` after a latch, or `None`.
    pub offset_ns: Option<i64>,
}

impl PtpReading {
    /// The JSON form (`rs_engine status`).
    pub fn to_json(&self) -> Value {
        json!({"status": self.status, "offset_ns": self.offset_ns})
    }
}

fn py_repr(value: Option<&str>) -> String {
    value.map_or_else(|| "None".to_owned(), |text| format!("'{text}'"))
}

/// The PTP rules with the convergence gate (`watchdog.PtpWatchdog`).
#[derive(Debug, Clone, PartialEq)]
pub struct PtpWatchdog {
    serials: Vec<String>,
    limit_ns: i64,
    convergence_samples: u32,
    /// serial → consecutive good between-run samples while its gate is armed.
    converging: BTreeMap<String, u32>,
    master_seen: bool,
    /// Cameras that may read `Master` (`--allow-ptp-master`); empty by default.
    allow_master: std::collections::BTreeSet<String>,
    /// The allowed cameras that did read `Master`.
    master_allowed_seen: std::collections::BTreeSet<String>,
    samples: Vec<Value>,
}

impl PtpWatchdog {
    /// A watchdog for the allowlisted `serials`.
    pub fn new<I, S>(serials: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut serials: Vec<String> = serials.into_iter().map(Into::into).collect();
        serials.sort();
        serials.dedup();
        Self {
            serials,
            limit_ns: PTP_OFFSET_LIMIT_NS,
            convergence_samples: CONVERGENCE_SAMPLES,
            converging: BTreeMap::new(),
            master_seen: false,
            allow_master: std::collections::BTreeSet::new(),
            master_allowed_seen: std::collections::BTreeSet::new(),
            samples: Vec::new(),
        }
    }

    /// Accept `GevIEEE1588Status == Master` on `serials` (`--allow-ptp-master`,
    /// `watchdog.PtpWatchdog(allow_master=...)`): an explicit override by the
    /// rig's owner. `master_seen` is latched all the same, so the PTP gate
    /// stays closed for the rest of the run.
    pub fn allow_master<I, S>(&mut self, serials: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allow_master = serials.into_iter().map(Into::into).collect();
    }

    /// `REPORT.json: ptp_master_override`.
    pub fn master_override(&self) -> Value {
        json!({ "allowed": self.allow_master, "seen_master": self.master_allowed_seen })
    }

    /// Judge only the cameras in `held` from now on: the cameras of the test
    /// config that the engine holds after configure. As the Python arm, whose
    /// watchdog is built from `serials_in_config` (`run_python_engine.py`):
    /// an allocated camera that is not part of the run is not held, is never
    /// latched and so has no reading; it is not a violation. A camera of the
    /// run that gives no reading still is.
    pub fn scope_to<I, S>(&mut self, held: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let held: std::collections::BTreeSet<String> = held.into_iter().map(Into::into).collect();
        self.serials.retain(|serial| held.contains(serial));
    }

    /// Arm the convergence gate of `serials` after an IEEE1588 enable.
    pub fn note_ptp_enabled<I, S>(&mut self, serials: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for serial in serials {
            self.converging.insert(serial.into(), 0);
        }
    }

    /// Whether the convergence gate of `serial` is armed.
    pub fn converging(&self, serial: &str) -> bool {
        self.converging.contains_key(serial)
    }

    /// A camera read `Master`.
    pub fn master_seen(&self) -> bool {
        self.master_seen
    }

    /// Every sample taken, in order (`REPORT.json: ptp_samples`).
    pub fn samples(&self) -> &[Value] {
        &self.samples
    }

    /// Judge one between-run sample of every allowlisted camera, read at
    /// `read_at` (epoch seconds); returns the violations.
    pub fn sample_between_runs(
        &mut self,
        readings: &BTreeMap<String, PtpReading>,
        read_at: f64,
    ) -> Vec<String> {
        let mut violations = Vec::new();
        for serial in self.serials.clone() {
            let reading = readings.get(&serial);
            self.samples.push(json!({
                "kind": "between_runs", "t": read_at, "serial": serial,
                "status": reading.and_then(|r| r.status.clone()),
                "offset_ns": reading.and_then(|r| r.offset_ns),
                "converging": self.converging(&serial),
            }));
            let Some(reading) = reading else {
                violations.push(format!("camera {serial} has no PTP reading"));
                continue;
            };
            let status = reading.status.as_deref();
            if status == Some(PTP_STATUS_MASTER) {
                self.master_seen = true;
                if self.allow_master.contains(&serial) {
                    self.master_allowed_seen.insert(serial.clone());
                } else {
                    violations.push(format!(
                        "camera {serial} is PTP Master (it may be the grandmaster of the shared domain)"
                    ));
                }
            } else if status != Some(PTP_STATUS_SLAVE) {
                violations.push(format!(
                    "camera {serial} PTP status is {}, not '{PTP_STATUS_SLAVE}'",
                    py_repr(status)
                ));
            }
            let good = reading.offset_ns.is_some_and(|offset| offset.abs() < self.limit_ns);
            if let Some(count) = self.converging.get_mut(&serial) {
                *count = if good { *count + 1 } else { 0 };
                if *count >= self.convergence_samples {
                    self.converging.remove(&serial);
                }
            } else {
                match reading.offset_ns {
                    None => violations.push(format!("camera {serial} PTP offset cannot be read")),
                    Some(offset) if offset.abs() > self.limit_ns => violations.push(format!(
                        "camera {serial} PTP offset jumped to {offset} ns (limit {} ns)",
                        self.limit_ns
                    )),
                    Some(_) => {}
                }
            }
        }
        violations
    }

    /// Judge the offsets the engine itself read at the start and the end of
    /// a run (`watchdog.PtpWatchdog.check_run`; the sidecar's
    /// `ptp_offset_start` / `ptp_offset_end`), at `read_at` (epoch seconds).
    ///
    /// In-run reads never count towards convergence, and a camera whose gate
    /// is armed is not judged. A missing value is not a violation here: the
    /// engine skips a camera it cannot read and reports it elsewhere.
    pub fn check_run(
        &mut self,
        offsets_start: &BTreeMap<String, i64>,
        offsets_end: &BTreeMap<String, i64>,
        read_at: f64,
    ) -> Vec<String> {
        let mut violations = Vec::new();
        for (label, offsets) in [("ptp_offset_start", offsets_start), ("ptp_offset_end", offsets_end)] {
            for serial in &self.serials {
                let Some(offset) = offsets.get(serial).copied() else { continue };
                let converging = self.converging.contains_key(serial);
                self.samples.push(json!({
                    "kind": label, "t": read_at, "serial": serial, "offset_ns": offset,
                    "converging": converging,
                }));
                if !converging && offset.unsigned_abs() > self.limit_ns.unsigned_abs() {
                    violations
                        .push(format!("camera {serial} {label} is {offset} ns (limit {} ns)", self.limit_ns));
                }
            }
        }
        violations
    }
}

/// Seconds since the Unix epoch.
pub fn epoch_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// The first abort reason of a run.
#[derive(Debug, Default)]
pub struct AbortLatch {
    reason: Mutex<Option<String>>,
    set: AtomicBool,
}

impl AbortLatch {
    /// A latch that is not set.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Latch `reason` unless a reason is already latched. Returns whether
    /// this call set it.
    pub fn abort(&self, reason: impl Into<String>) -> bool {
        let mut slot = self.reason.lock();
        if slot.is_some() {
            return false;
        }
        let reason = reason.into();
        eprintln!("rs_engine: ABORT: {reason}");
        *slot = Some(reason);
        self.set.store(true, Ordering::Release);
        true
    }

    /// Whether an abort is latched.
    pub fn aborted(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }

    /// The latched reason.
    pub fn reason(&self) -> Option<String> {
        self.reason.lock().clone()
    }
}

/// The `rx_dropped` growth rule: more than [`RX_DROPPED_LIMIT`] between two
/// consecutive samples.
fn rx_dropped_violation(previous: Option<i64>, now: Option<i64>) -> Option<String> {
    match (previous, now) {
        (Some(before), Some(now)) if now - before > RX_DROPPED_LIMIT => Some(format!(
            "rx_dropped grew by {} between two watchdog samples (limit {RX_DROPPED_LIMIT})",
            now - before
        )),
        _ => None,
    }
}

/// The camera-free abort conditions, evaluated on their own thread until the
/// watchdog is dropped.
pub struct RunWatchdog {
    done: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    rounds: Arc<Mutex<Vec<Value>>>,
}

impl RunWatchdog {
    /// Start watching. `baseline` and `rx_dropped` come from the start
    /// report of the gate. A failed evaluation (the helper cannot run) is a
    /// violation.
    pub fn spawn(
        gate: Arc<dyn Gate>,
        root: PathBuf,
        baseline: Value,
        rx_dropped: Option<i64>,
        interval: Duration,
        latch: Arc<AbortLatch>,
    ) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let rounds = Arc::new(Mutex::new(Vec::new()));
        let (finished, log) = (Arc::clone(&done), Arc::clone(&rounds));
        let thread = std::thread::Builder::new()
            .name("run-watchdog".to_owned())
            .spawn(move || {
                let mut last_dropped = rx_dropped;
                let mut due = Instant::now() + interval;
                while !finished.load(Ordering::Acquire) {
                    if Instant::now() < due {
                        std::thread::sleep(Duration::from_millis(20).min(interval));
                        continue;
                    }
                    let report = gate.watch(&root, &baseline);
                    let mut failures = report.failures();
                    failures.extend(rx_dropped_violation(last_dropped, report.rx_dropped()));
                    last_dropped = report.rx_dropped().or(last_dropped);
                    log.lock().push(json!({"t": epoch_now(), "ok": failures.is_empty(), "failures": failures}));
                    if !failures.is_empty() {
                        latch.abort(format!("watchdog: {}", failures.join("; ")));
                    }
                    due = Instant::now() + interval;
                }
            })
            .ok();
        Self { done, thread, rounds }
    }

    /// Whether the watchdog thread could be started.
    pub fn running(&self) -> bool {
        self.thread.is_some()
    }

    /// Stop the thread and return what every round found.
    pub fn finish(mut self) -> Vec<Value> {
        self.stop();
        std::mem::take(&mut *self.rounds.lock())
    }

    fn stop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for RunWatchdog {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Write `<run_dir>/ABORTED.json` atomically (`watchdog.write_aborted_json`:
/// schema `mct-hw-aborted`, `reason`, `at`, `pid`, then `details`).
///
/// # Errors
///
/// The I/O error of the write or the rename.
pub fn write_aborted_json(run_dir: &Path, reason: &str, details: &Value) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(run_dir)?;
    let path = run_dir.join(ABORTED_NAME);
    let mut body = json!({
        "schema": "mct-hw-aborted", "version": 1, "reason": reason,
        "at": SystemClock.utc_now().format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string(),
        "pid": std::process::id(),
    });
    if let (Some(body), Some(details)) = (body.as_object_mut(), details.as_object()) {
        for (key, value) in details {
            body.insert(key.clone(), value.clone());
        }
    }
    let temporary = run_dir.join(format!("{ABORTED_NAME}.tmp"));
    std::fs::write(&temporary, serde_json::to_string_pretty(&body).unwrap_or_default() + "\n")?;
    std::fs::rename(&temporary, &path)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "24000001";
    const B: &str = "24000002";

    fn reading(status: &str, offset: i64) -> PtpReading {
        PtpReading { status: Some(status.to_owned()), offset_ns: Some(offset) }
    }

    fn both(a: PtpReading, b: PtpReading) -> BTreeMap<String, PtpReading> {
        BTreeMap::from([(A.to_owned(), a), (B.to_owned(), b)])
    }

    /// Hardware 2026-12-09: a 1-camera `record` under a 12-camera allocation
    /// aborted with "camera ... has no PTP reading" for the 11 cameras the
    /// run never held.
    #[test]
    fn only_the_cameras_of_the_run_are_judged_after_scoping() {
        let mut dog = PtpWatchdog::new([A, B, "3"]);
        dog.scope_to([A, "not-allocated"]);
        let one = BTreeMap::from([(A.to_owned(), reading("Slave", 10))]);
        assert!(dog.sample_between_runs(&one, 1.0).is_empty());
        assert_eq!(dog.samples().len(), 1);
        // A camera of the run without a reading is still a violation, and a
        // serial outside the allocation never enters the scope.
        assert_eq!(dog.sample_between_runs(&BTreeMap::new(), 2.0), [format!("camera {A} has no PTP reading")]);
    }

    /// `--allow-ptp-master`: only the named camera may read Master, and the
    /// latch that closes the PTP gate is set all the same.
    #[test]
    fn an_allowed_master_is_no_violation_and_still_latches() {
        let mut dog = PtpWatchdog::new([A, B]);
        dog.allow_master([A]);
        assert!(dog.sample_between_runs(&both(reading("Master", 0), reading("Slave", 5)), 1.0).is_empty());
        assert!(dog.master_seen());
        assert_eq!(dog.master_override(), json!({"allowed": [A], "seen_master": [A]}));
        let violations = dog.sample_between_runs(&both(reading("Slave", 0), reading("Master", 0)), 2.0);
        assert_eq!(violations, [format!("camera {B} is PTP Master (it may be the grandmaster of the shared domain)")]);
    }

    /// `watchdog.py: test_ptp_status_rules` and `test_ptp_offset_jump_rule`.
    #[test]
    fn status_and_offset_rules() {
        let mut dog = PtpWatchdog::new([B, A]);
        assert!(dog.sample_between_runs(&both(reading("Slave", 100), reading("Slave", -200)), 1.0).is_empty());
        let violations = dog.sample_between_runs(&both(reading("Master", 0), reading("Listening", 5)), 2.0);
        assert_eq!(
            violations,
            [
                format!("camera {A} is PTP Master (it may be the grandmaster of the shared domain)"),
                format!("camera {B} PTP status is 'Listening', not 'Slave'"),
            ]
        );
        assert!(dog.master_seen());
        let violations = dog.sample_between_runs(
            &BTreeMap::from([(A.to_owned(), reading("Slave", -2_000_000))]),
            3.0,
        );
        assert_eq!(
            violations,
            [
                format!("camera {A} PTP offset jumped to -2000000 ns (limit 1000000 ns)"),
                format!("camera {B} has no PTP reading"),
            ]
        );
        let unreadable = PtpReading { status: None, offset_ns: None };
        let violations = dog.sample_between_runs(&both(unreadable, reading("Slave", 1)), 4.0);
        assert_eq!(
            violations,
            [
                format!("camera {A} PTP status is None, not 'Slave'"),
                format!("camera {A} PTP offset cannot be read"),
            ]
        );
        assert_eq!(dog.samples().len(), 8);
        assert_eq!(dog.samples()[0]["kind"], "between_runs");
    }

    /// `watchdog.py: test_convergence_gate_needs_three_consecutive_good_between_run_samples`.
    #[test]
    fn the_convergence_gate_needs_three_consecutive_good_samples() {
        let mut dog = PtpWatchdog::new([A]);
        dog.note_ptp_enabled([A]);
        let one = |offset: i64| BTreeMap::from([(A.to_owned(), reading("Slave", offset))]);
        assert!(dog.sample_between_runs(&one(5_000_000), 1.0).is_empty(), "the offset rule is suspended");
        assert!(dog.sample_between_runs(&one(10), 2.0).is_empty());
        assert!(dog.sample_between_runs(&one(10), 3.0).is_empty());
        assert!(dog.sample_between_runs(&one(3_000_000), 4.0).is_empty(), "a bad sample resets the count");
        for t in 0..3 {
            assert!(dog.converging(A));
            assert!(dog.sample_between_runs(&one(10), 5.0 + f64::from(t)).is_empty());
        }
        assert!(!dog.converging(A));
        assert_eq!(dog.sample_between_runs(&one(3_000_000), 9.0).len(), 1, "the rule applies again");
        // The status rules apply while converging.
        dog.note_ptp_enabled([A]);
        let master = BTreeMap::from([(A.to_owned(), reading("Master", 0))]);
        assert_eq!(dog.sample_between_runs(&master, 10.0).len(), 1);
    }

    /// `watchdog.py: test_check_run_uses_the_engines_own_offsets` and the
    /// in-run part of the convergence test.
    #[test]
    fn check_run_judges_the_engines_own_offsets() {
        let offsets = |a: i64, b: i64| BTreeMap::from([(A.to_owned(), a), (B.to_owned(), b)]);
        let mut dog = PtpWatchdog::new([A, B]);
        assert!(dog.check_run(&offsets(100, -200), &offsets(1_000_000, -1_000_000), 1.0).is_empty());
        let bad = dog.check_run(&offsets(100, 2_000_000), &offsets(-3_000_000, 5), 2.0);
        assert_eq!(
            bad,
            [
                format!("camera {B} ptp_offset_start is 2000000 ns (limit 1000000 ns)"),
                format!("camera {A} ptp_offset_end is -3000000 ns (limit 1000000 ns)"),
            ]
        );
        assert_eq!(dog.samples().len(), 8);
        assert!(dog.samples().iter().all(|s| s["kind"] == "ptp_offset_start" || s["kind"] == "ptp_offset_end"));
        // A camera the engine could not read, and a serial that is not allowlisted.
        let only_other = BTreeMap::from([("24100001".to_owned(), 9_000_000_i64)]);
        assert!(dog.check_run(&only_other, &BTreeMap::new(), 3.0).is_empty());
        assert_eq!(dog.samples().len(), 8);
        // In-run offsets are not judged while converging and do not count towards it.
        dog.note_ptp_enabled([A]);
        assert!(dog.check_run(&offsets(100, 100), &offsets(90_000_000, 100), 4.0).is_empty());
        assert!(dog.converging(A));
        assert_eq!(dog.samples().last().unwrap()["converging"], false, "{B} is not converging");
        assert_eq!(dog.check_run(&offsets(100, i64::MIN), &BTreeMap::new(), 5.0).len(), 1, "no overflow");
    }

    #[test]
    fn the_latch_keeps_the_first_reason() {
        let latch = AbortLatch::new();
        assert!(!latch.aborted() && latch.reason().is_none());
        assert!(latch.abort("first"));
        assert!(!latch.abort("second"));
        assert!(latch.aborted());
        assert_eq!(latch.reason().as_deref(), Some("first"));
    }

    #[test]
    fn rx_dropped_growth() {
        assert!(rx_dropped_violation(Some(10), Some(1010)).is_none());
        assert!(rx_dropped_violation(Some(10), Some(1011)).unwrap().contains("grew by 1001"));
        assert!(rx_dropped_violation(None, Some(5000)).is_none());
        assert!(rx_dropped_violation(Some(5), None).is_none());
    }

    #[test]
    fn aborted_json_has_the_harness_format() {
        let dir = tempfile::tempdir().unwrap();
        let run_dir = dir.path().join("run");
        let path = write_aborted_json(
            &run_dir,
            "PTP watchdog (before the run): camera 1 is PTP Master",
            &json!({"run_id": "r1", "released": true, "found_state": {}}),
        )
        .unwrap();
        assert_eq!(path, run_dir.join("ABORTED.json"));
        let body: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(body["schema"], "mct-hw-aborted");
        assert_eq!(body["version"], 1);
        assert!(body["reason"].as_str().unwrap().contains("PTP Master"));
        assert_eq!(body["pid"], std::process::id());
        assert_eq!(body["run_id"], "r1");
        assert_eq!(body["released"], true);
        assert!(body["at"].as_str().unwrap().ends_with("+00:00"));
        assert!(!run_dir.join("ABORTED.json.tmp").exists());
    }
}
