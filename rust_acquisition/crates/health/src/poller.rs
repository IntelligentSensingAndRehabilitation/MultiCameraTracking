//! `HealthIdlePoller` (`h:1505-1569`) and `severity_changed` (`h:1572-1579`).
//!
//! A background thread that runs a health check every `idle_poll_s` seconds
//! and hands each report, with the previous one, to a callback. The poller
//! itself never looks at the recorder state: `run_check` adapts (it skips
//! camera enumeration while the recorder is busy, see
//! [`HealthIdlePoller::for_context`]), and the callback decides whether to
//! broadcast ([`poll_broadcast`]: only on a change of overall severity).
//!
//! The server constructs the poller at startup and starts it after the first
//! successful non-empty `/current_config`.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use crate::config::HealthConfig;
use crate::models::{HealthCheckReport, Severity};
use crate::run::{request_for, run_health_check, HealthContext, HealthSources};

/// Runs one check. An `Err` is logged and the loop continues.
pub type RunCheck = dyn Fn() -> Result<HealthCheckReport, String> + Send + Sync;

/// Receives `(new_report, previous_report)` after every completed check.
pub type OnPoll = dyn Fn(&Arc<HealthCheckReport>, Option<&Arc<HealthCheckReport>>) + Send + Sync;

/// `threading.Event`, one per started thread.
#[derive(Default)]
struct StopEvent {
    set: Mutex<bool>,
    changed: Condvar,
}

impl StopEvent {
    fn set(&self) {
        *self.set.lock() = true;
        self.changed.notify_all();
    }

    /// `Event.wait(timeout)`: true when the event is set.
    fn wait(&self, timeout: Option<Duration>) -> bool {
        let mut set = self.set.lock();
        match timeout {
            Some(timeout) => {
                self.changed.wait_while_for(&mut set, |set| !*set, timeout);
            }
            None => self.changed.wait_while(&mut set, |set| !*set),
        }
        *set
    }
}

struct Running {
    stop: Arc<StopEvent>,
    handle: JoinHandle<()>,
    /// Closed when the thread's loop returns: a join with a timeout.
    finished: Receiver<()>,
}

struct Shared {
    run_check: Box<RunCheck>,
    on_poll: Box<OnPoll>,
    last_report: Mutex<Option<Arc<HealthCheckReport>>>,
}

/// The idle health poller.
pub struct HealthIdlePoller {
    idle_poll_s: f64,
    shared: Arc<Shared>,
    running: Mutex<Option<Running>>,
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_owned())
}

impl HealthIdlePoller {
    /// A stopped poller. `config.idle_poll_s` is the interval.
    pub fn new(config: &HealthConfig, run_check: Box<RunCheck>, on_poll: Box<OnPoll>) -> Self {
        Self {
            idle_poll_s: config.idle_poll_s,
            shared: Arc::new(Shared { run_check, on_poll, last_report: Mutex::new(None) }),
            running: Mutex::new(None),
        }
    }

    /// The poller the server builds at startup (`fa:482-500`): each poll runs
    /// [`run_health_check`] on a request derived from the current state, so
    /// it makes **no discovery call while the recorder is busy** or when no
    /// camera is configured or held; DHCP, host-network and power checks
    /// always run. The poller does not use the route cache.
    pub fn for_context(
        config: HealthConfig,
        context: Arc<dyn HealthContext>,
        sources: Arc<HealthSources>,
        on_poll: Box<OnPoll>,
    ) -> Self {
        let check_config = config.clone();
        let run_check: Box<RunCheck> = Box::new(move || {
            run_health_check(&check_config, &request_for(&*context), &sources)
                .map_err(|e| e.to_string())
        });
        Self::new(&config, run_check, on_poll)
    }

    /// The report of the most recent completed poll.
    pub fn last_report(&self) -> Option<Arc<HealthCheckReport>> {
        self.shared.last_report.lock().clone()
    }

    /// Whether a poll thread is attached (started and not yet stopped).
    pub fn is_started(&self) -> bool {
        self.running.lock().is_some()
    }

    /// Start the thread (`health_idle_poller`). A second call while started
    /// does nothing. The first check runs one interval after the start.
    pub fn start(&self) {
        let mut running = self.running.lock();
        if running.is_some() {
            return;
        }
        let stop = Arc::new(StopEvent::default());
        let (finished_tx, finished) = mpsc::channel::<()>();
        let interval = Duration::try_from_secs_f64(self.idle_poll_s).ok();
        let never = self.idle_poll_s.is_infinite() && self.idle_poll_s > 0.0;
        let shared = self.shared.clone();
        let thread_stop = stop.clone();
        let spawned = std::thread::Builder::new().name("health_idle_poller".to_owned()).spawn(
            move || {
                let _finished_tx = finished_tx;
                let wait = if never { None } else { Some(interval.unwrap_or(Duration::ZERO)) };
                poll_loop(&shared, &thread_stop, wait);
            },
        );
        match spawned {
            Ok(handle) => *running = Some(Running { stop, handle, finished }),
            Err(e) => tracing::error!("could not start the idle health poller: {e}"),
        }
    }

    /// Stop the thread and wait for it up to `idle_poll_s + 2` seconds, as
    /// Python does. Safe when never started.
    pub fn stop(&self) {
        let timeout = Duration::try_from_secs_f64(self.idle_poll_s + 2.0)
            .unwrap_or(Duration::from_secs(2));
        self.stop_within(timeout);
    }

    /// Stop the thread and wait for it up to `timeout` (the server's
    /// shutdown sequence allows two seconds). Returns whether the thread
    /// ended in time; one that did not is detached and ends after the check
    /// it is running.
    pub fn stop_within(&self, timeout: Duration) -> bool {
        let Some(running) = self.running.lock().take() else {
            return true;
        };
        running.stop.set();
        match running.finished.recv_timeout(timeout) {
            // The sender is only ever dropped, at thread exit.
            Err(RecvTimeoutError::Disconnected) | Ok(()) => {
                let _ = running.handle.join();
                true
            }
            Err(RecvTimeoutError::Timeout) => false,
        }
    }
}

impl Drop for HealthIdlePoller {
    fn drop(&mut self) {
        // Signal only: never block a drop on a check in flight.
        if let Some(running) = self.running.lock().take() {
            running.stop.set();
        }
    }
}

fn poll_loop(shared: &Shared, stop: &StopEvent, interval: Option<Duration>) {
    while !stop.wait(interval) {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (shared.run_check)()));
        let new_report = match outcome {
            Ok(Ok(report)) => Arc::new(report),
            Ok(Err(e)) => {
                tracing::error!("Idle health check failed: {e}");
                continue;
            }
            Err(payload) => {
                tracing::error!("Idle health check failed: {}", panic_text(&*payload));
                continue;
            }
        };
        let previous = shared.last_report.lock().replace(new_report.clone());
        let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (shared.on_poll)(&new_report, previous.as_ref());
        }));
        if let Err(payload) = called {
            tracing::error!("on_poll callback raised: {}", panic_text(&*payload));
        }
    }
}

/// `severity_changed`: true iff the overall severity differs between the new
/// and the previous report; the first report counts as a change unless it is
/// `ok`.
pub fn severity_changed(new_report: &HealthCheckReport, previous: Option<&HealthCheckReport>) -> bool {
    match previous {
        None => new_report.overall != Severity::Ok,
        Some(previous) => new_report.overall != previous.overall,
    }
}

/// The content of the `health_report` envelope the poller broadcasts on a
/// severity change (`_on_idle_health_poll`, `fa:306-331`; plan Appendix C.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthBroadcast {
    /// Envelope `level` and `details.overall`.
    pub overall: Severity,
    /// The top finding's code, or `health_status_change` without findings.
    pub code: String,
    /// The top finding's message, or `Health is now {overall}`.
    pub message: String,
    /// `details.missing_cameras`.
    pub missing_cameras: Vec<String>,
    /// `details.dhcp_applicable`.
    pub dhcp_applicable: bool,
    /// `details.dhcp_service_active`.
    pub dhcp_service_active: Option<bool>,
}

/// What `_on_idle_health_poll` broadcasts for a poll: `None` when the
/// overall severity did not change.
pub fn poll_broadcast(
    new_report: &HealthCheckReport,
    previous: Option<&HealthCheckReport>,
) -> Option<HealthBroadcast> {
    if !severity_changed(new_report, previous) {
        return None;
    }
    let top = new_report.findings.first();
    Some(HealthBroadcast {
        overall: new_report.overall,
        code: top.map_or_else(|| "health_status_change".to_owned(), |f| f.code.clone()),
        message: top
            .map_or_else(|| format!("Health is now {}", new_report.overall), |f| f.message.clone()),
        missing_cameras: new_report.cameras.missing.clone(),
        dhcp_applicable: new_report.dhcp.applicable,
        dhcp_service_active: new_report.dhcp.service_active,
    })
}
