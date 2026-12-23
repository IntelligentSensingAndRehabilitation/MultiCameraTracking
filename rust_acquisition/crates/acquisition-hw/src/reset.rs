//! `rs_engine reset`: the camera part of `FlirRecorder.reset_cameras`
//! (`flir_recording_api.py` `fra:2470-2535`, Rust `maintenance::reset_all_cameras`)
//! scoped to named, allocated, `expendable` cameras, followed by a
//! re-enumeration poll.
//!
//! What it does, in order, and how that relates to Python:
//!
//! 1. One system reference and one enumeration (`system.GetCameras()`).
//! 2. `Resetting {n} cameras.`, then per **selected** camera, in parallel,
//!    [`maintenance::reset_one`]: read the transport-layer serial, `Init`,
//!    execute `DeviceReset`, `DeInit` - the exact calls of
//!    `reset_cam_by_index`. Python resets *every* camera the system sees
//!    (K25); here a camera that is not selected is never `Init`ed (the
//!    production rig shares the network). Failures are printed with
//!    Python's lines and never raise.
//! 3. The handles are dropped and the reference released (Python's
//!    `finally: cams.Clear(); system.ReleaseInstance()`).
//! 4. Python then sleeps a fixed 15 s and takes a new system reference
//!    (`_get_pyspin_system`), with no check that the cameras are back. Here a
//!    new reference polls the enumeration instead, until at least
//!    `--reset-settle-s` (default 15, Python's) has passed **and** every reset
//!    camera has been seen gone and back with an open `DeviceAccessStatus`, or
//!    `--reset-timeout-s`. The reconfigure is a separate `rs_engine` command.
//!
//! Every camera access goes through the run's [`crate::spin_real::GatedSpin`]
//! (pre-Init gate, found-state check) and its test-mode `SafetyPolicy`
//! (`DeviceReset` needs `allow_destructive`, which only this command grants,
//! `expendable` and the PTP window).

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use acquisition_core::console::{line, Console};
use acquisition_core::maintenance::{reset_one, ResetResult};
use serde_json::{json, Value};
use spin_api::{Discover, NodeMapKind, NodeValue, RawCamera, SpinApi, SpinError, SpinResult};

use crate::spin_real::{read_named, ACCESS_OK};

/// The timing of the re-enumeration poll.
#[derive(Debug, Clone, Copy)]
pub struct ResetTiming {
    /// The minimum wait after the release (Python's 15 s sleep).
    pub settle: Duration,
    /// The longest wait after the release.
    pub timeout: Duration,
    /// The period of the enumeration poll.
    pub poll: Duration,
}

/// One camera's re-enumeration, in seconds after the release.
#[derive(Debug, Clone, Default)]
struct Back {
    gone_s: Option<f64>,
    back_s: Option<f64>,
    ready_s: Option<f64>,
    access: Option<String>,
    ip: Option<String>,
    present: bool,
}

impl Back {
    fn to_json(&self) -> Value {
        json!({
            "gone_s": self.gone_s, "back_s": self.back_s, "ready_s": self.ready_s,
            "access": self.access, "ip": self.ip, "never_gone": self.gone_s.is_none(),
        })
    }
}

fn tl_string<C: RawCamera>(camera: &C, name: &str) -> Option<String> {
    let map = camera.node_map(NodeMapKind::TlDevice).ok()?;
    match read_named(&map, name)? {
        NodeValue::Str(text) if !text.is_empty() => Some(text),
        NodeValue::Int(value) if name == "GevDeviceIPAddress" => {
            let v = u32::try_from(value).ok()?;
            Some(std::net::Ipv4Addr::from(v).to_string())
        }
        _ => None,
    }
}

fn seconds(since: Instant) -> f64 {
    (since.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
}

/// Reset `targets` and wait for them to re-enumerate. `open` takes a new
/// (gated) system reference. Returns the report and the verdict (every reset
/// succeeded and every camera is back and accessible).
///
/// # Errors
///
/// Opening the system or the first enumeration.
pub fn reset_and_wait<S: SpinApi>(
    open: &dyn Fn() -> SpinResult<S>,
    targets: &BTreeSet<String>,
    console: &dyn Console,
    stop: &dyn Fn() -> bool,
    timing: ResetTiming,
) -> SpinResult<(Value, bool)> {
    let started = Instant::now();
    console.line(&line::reopening_and_resetting());
    let spin = open()?;
    let enumerated = spin.cameras(Discover::PYSPIN_SYSTEM);
    let cams = match enumerated {
        Ok(cams) => cams,
        Err(error) => {
            let _ = spin.release_instance();
            return Err(error);
        }
    };
    let mut selected = Vec::new();
    let mut found = BTreeSet::new();
    for (index, camera) in cams.into_iter().enumerate() {
        match tl_string(&camera, "DeviceSerialNumber") {
            Some(serial) if targets.contains(&serial) => {
                found.insert(serial);
                selected.push((index, camera));
            }
            // Not selected: dropped without Init.
            _ => drop(camera),
        }
    }
    let missing: Vec<String> = targets.difference(&found).cloned().collect();
    console.line(&line::resetting_cameras(selected.len()));
    let n_cams = selected.len();
    let results: Vec<(ResetResult, f64)> = std::thread::scope(|scope| {
        let workers: Vec<_> = selected
            .into_iter()
            .map(|(index, camera)| {
                scope.spawn(move || {
                    let t = Instant::now();
                    let result = reset_one(index, camera, console);
                    (result, seconds(t))
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| {
                worker.join().unwrap_or_else(|_| {
                    (("?".to_owned(), Some("the reset worker panicked".to_owned())), 0.0)
                })
            })
            .collect()
    });
    let failures: Vec<&ResetResult> = results.iter().map(|(r, _)| r).filter(|(_, e)| e.is_some()).collect();
    for (serial, error) in &failures {
        console.line(&line::reset_failed(serial, error.as_deref().unwrap_or_default()));
    }
    if !failures.is_empty() {
        console.line(&line::reset_failures_warning(failures.len(), n_cams));
    }
    let reset_failed = !failures.is_empty();
    let resets: serde_json::Map<String, Value> = results
        .iter()
        .map(|((serial, error), took)| {
            (serial.clone(), json!({"ok": error.is_none(), "error": error, "init_reset_deinit_s": took}))
        })
        .collect();
    let release = spin.release_instance();
    drop(spin);
    release?;
    let released_at = Instant::now();
    let reset_s = seconds(started);
    console.line("Reset complete. Waiting to reconfigure.");

    // The re-enumeration poll on a new system reference.
    let reset_ok: BTreeSet<String> =
        results.iter().filter(|((_, e), _)| e.is_none()).map(|((s, _), _)| s.clone()).collect();
    let mut back: BTreeMap<String, Back> = found.iter().map(|s| (s.clone(), Back::default())).collect();
    let mut polls = 0_u64;
    let mut poll_errors: Vec<String> = Vec::new();
    let mut stopped = false;
    let poll_spin = open();
    let mut ready_all_s = None;
    if let Ok(poll_spin) = &poll_spin {
        loop {
            if stop() {
                stopped = true;
                break;
            }
            let now_s = seconds(released_at);
            polls += 1;
            match poll_spin.cameras(Discover::PYSPIN_SYSTEM) {
                Ok(cams) => {
                    let mut seen: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
                    for camera in &cams {
                        if let Some(serial) = tl_string(camera, "DeviceSerialNumber") {
                            if back.contains_key(&serial) {
                                let access = tl_string(camera, "DeviceAccessStatus");
                                let ip = tl_string(camera, "GevDeviceIPAddress");
                                seen.insert(serial, (access, ip));
                            }
                        }
                    }
                    drop(cams);
                    for (serial, state) in &mut back {
                        match seen.remove(serial) {
                            None => {
                                state.present = false;
                                if state.gone_s.is_none() {
                                    state.gone_s = Some(now_s);
                                }
                                state.back_s = None;
                                state.ready_s = None;
                            }
                            Some((access, ip)) => {
                                state.present = true;
                                if state.gone_s.is_some() && state.back_s.is_none() {
                                    state.back_s = Some(now_s);
                                }
                                let open_access = access.as_deref().is_some_and(|a| ACCESS_OK.contains(&a));
                                let returned = state.back_s.is_some()
                                    || (state.gone_s.is_none() && now_s >= timing.settle.as_secs_f64());
                                if open_access && returned && state.ready_s.is_none() {
                                    state.ready_s = Some(now_s);
                                }
                                if !open_access {
                                    state.ready_s = None;
                                }
                                state.access = access;
                                state.ip = ip;
                            }
                        }
                    }
                }
                Err(error) => poll_errors.push(format!("{now_s:.3}s: {error}")),
            }
            let all_ready = back.values().all(|b| b.present && b.ready_s.is_some());
            if all_ready && now_s >= timing.settle.as_secs_f64() {
                ready_all_s = back.values().filter_map(|b| b.ready_s).reduce(f64::max).or(Some(now_s));
                break;
            }
            if released_at.elapsed() >= timing.timeout {
                break;
            }
            std::thread::sleep(timing.poll);
        }
        if let Err(error) = poll_spin.release_instance() {
            poll_errors.push(format!("release: {error}"));
        }
    }
    let poll_open_error = poll_spin.err().map(|e: SpinError| e.to_string());
    let not_back: Vec<&String> =
        back.iter().filter(|(_, b)| !(b.present && b.ready_s.is_some())).map(|(s, _)| s).collect();
    let never_gone: Vec<&String> =
        back.iter().filter(|(s, b)| b.gone_s.is_none() && reset_ok.contains(*s)).map(|(s, _)| s).collect();
    let ok = !reset_failed && missing.is_empty() && not_back.is_empty() && !stopped && poll_open_error.is_none();
    let value = json!({
        "targets": targets,
        "missing": missing,
        "reset": resets,
        "reset_phase_s": reset_s,
        "settle_s": timing.settle.as_secs_f64(),
        "timeout_s": timing.timeout.as_secs_f64(),
        "poll_s": timing.poll.as_secs_f64(),
        "polls": polls,
        "poll_errors": poll_errors,
        "poll_open_error": poll_open_error,
        "stopped": stopped,
        "reenumeration": back.iter().map(|(s, b)| (s.clone(), b.to_json())).collect::<serde_json::Map<_, _>>(),
        "not_back": not_back,
        "never_gone": never_gone,
        "all_ready_after_release_s": ready_all_s,
        "total_s": seconds(started),
        "ok": ok,
    });
    Ok((value, ok))
}
