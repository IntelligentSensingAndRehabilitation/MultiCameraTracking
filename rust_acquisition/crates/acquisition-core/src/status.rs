//! The engine's status: the state machine of plan §4.5 and the status and
//! progress callbacks of `FlirRecorder` (`fra:1037-1047`, B-1, B-2).
//!
//! ```text
//! Uninitialized → Configuring → [Synchronizing] → Synchronized → Idle ⇄ Recording
//! Resetting → "Reset complete. Waiting to reconfigure." → Configuring ...
//! ```
//!
//! In Python the status is a plain string attribute: `set_status(s)` prints
//! `setting status:  {s}`, stores `s` and calls the status callback, and
//! nothing validates a transition. The backend relies on that (it sets
//! `Starting` and forces `Idle` after a failed trial through the same call),
//! so [`StatusReporter`] stores **any** string as well. [`EngineStatus`] names
//! the strings the engine and the backend use and documents the transitions
//! the engine itself makes; it is a vocabulary, not a gate.
//!
//! Python's configure left the status at the last one it set on failure
//! (K19), so recovery routes answered 409 until `POST /current_config`. That
//! wedge is capture-system#148 and is deliberately not reproduced: a failed
//! configure, reset or trial puts back a non-busy status through
//! [`StatusRollbackGuard`].
//!
//! # Ordering
//!
//! [`StatusReporter::set_status`] and [`StatusReporter::set_progress`] publish
//! under one lock, so the bus sees events in the order the status was stored
//! (`Recording → progress… → Idle` cannot be reordered, plan §4.2 rule 7).
//! [`StatusReporter::status`] never takes that lock: a read from a route or a
//! health check cannot wait behind a publication.
//!
//! # First-pass lane-failure rule (plan §14.2 X4)
//!
//! [`NeedsRestart`] is the process-wide latch that the engine sets when a
//! thread join exceeds its bound at teardown (a thread it could not stop may
//! still hold camera or encoder state). Configure refuses with
//! [`NeedsRestart::refusal_message`] while it is set; only a process restart
//! clears it. Quarantine and wedge detection (DV27) are deferred and would
//! replace this latch.

use std::fmt;
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use crate::console::{line, Console};
use crate::engine_handle::{is_busy_state, StatusBus, StatusEvent};

/// The status strings of the acquisition system (plan §4.5).
///
/// The first six are set by the engine; `Starting` is set by the backend
/// before it runs a trial (K18), and the two reset strings by the backend's
/// `/reset_cameras` route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineStatus {
    /// Set by the constructor (B-1); no camera handle is held.
    Uninitialized,
    /// First statement of `configure_cameras` (B-6).
    Configuring,
    /// PTP was off on at least one camera and is being enabled (B-14).
    Synchronizing,
    /// Always published after the PTP step, with or without the wait (B-14).
    Synchronized,
    /// Cameras are configured and no trial is running.
    Idle,
    /// A trial is running (B-15).
    Recording,
    /// Backend only: a trial was requested and has not started yet (K18).
    Starting,
    /// Backend only: `/reset_cameras` is running.
    Resetting,
    /// Backend only: the reset finished; the next step is a configure.
    ResetComplete,
}

impl EngineStatus {
    /// Every status, in the order of the diagram in the module docs.
    pub const ALL: [Self; 9] = [
        Self::Uninitialized,
        Self::Configuring,
        Self::Synchronizing,
        Self::Synchronized,
        Self::Idle,
        Self::Recording,
        Self::Starting,
        Self::Resetting,
        Self::ResetComplete,
    ];

    /// The string Python stores and sends on `/ws`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uninitialized => "Uninitialized",
            Self::Configuring => "Configuring",
            Self::Synchronizing => "Synchronizing",
            Self::Synchronized => "Synchronized",
            Self::Idle => "Idle",
            Self::Recording => "Recording",
            Self::Starting => "Starting",
            Self::Resetting => "Resetting",
            Self::ResetComplete => "Reset complete. Waiting to reconfigure.",
        }
    }

    /// Inverse of [`EngineStatus::as_str`]; `None` for any other string.
    pub fn parse(status: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.as_str() == status)
    }

    /// `true` if the status is in the backend's `_BUSY_PYSPIN_STATES`
    /// (`fa:1386-1396`): everything except `Uninitialized` and `Idle`.
    pub fn is_busy(self) -> bool {
        is_busy_state(self.as_str())
    }

    /// The statuses a successful `configure_cameras` publishes, in order
    /// (plan §4.2 rule 7): `Synchronizing` only when PTP had to be enabled.
    pub fn configure_sequence(ptp_was_off: bool) -> Vec<Self> {
        let mut sequence = vec![Self::Configuring];
        if ptp_was_off {
            sequence.push(Self::Synchronizing);
        }
        sequence.extend([Self::Synchronized, Self::Idle]);
        sequence
    }

    /// `true` if the engine or the backend moves from `self` to `next` in
    /// normal operation or on a documented failure path. Used by tests and
    /// debug assertions only: Python validates nothing, and neither does
    /// [`StatusReporter`].
    ///
    /// `Configuring` is reachable from every status (the backend's K21 routes
    /// are unguarded), `Idle` from every busy status (the backend forces it
    /// after a failed trial), and `Uninitialized` from every busy status and
    /// `Idle` (rollback of a failed configure/reset, and `reset()`).
    pub fn may_precede(self, next: Self) -> bool {
        use EngineStatus::{
            Configuring, Idle, Recording, ResetComplete, Resetting, Starting, Synchronized,
            Synchronizing, Uninitialized,
        };
        match next {
            // A failed configure or reset rolls back to `Uninitialized`
            // (capture-system#148), as does `reset()`.
            Uninitialized => self.is_busy() || self == Idle,
            Configuring | Resetting => true,
            Synchronizing => self == Configuring,
            Synchronized => matches!(self, Configuring | Synchronizing),
            Idle => self.is_busy() || self == Idle,
            Starting => self == Idle,
            Recording => matches!(self, Idle | Starting),
            ResetComplete => self == Resetting,
        }
    }
}

impl fmt::Display for EngineStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Puts a non-busy status back when an operation that set a busy one ends
/// without reaching its own final status: an `Err` return, an early `?`, or a
/// panic (capture-system#148). Dropped armed, it sets the fallback
/// (`Uninitialized` unless changed) if the status is still busy; a status the
/// operation or someone else already made non-busy is left alone.
pub struct StatusRollbackGuard<'a> {
    status: &'a StatusReporter,
    fallback: EngineStatus,
    armed: bool,
}

impl<'a> StatusRollbackGuard<'a> {
    /// An armed guard with fallback `Uninitialized`.
    pub fn new(status: &'a StatusReporter) -> Self {
        Self { status, fallback: EngineStatus::Uninitialized, armed: true }
    }

    /// An armed guard with the given fallback.
    pub fn with_fallback(status: &'a StatusReporter, fallback: EngineStatus) -> Self {
        Self { status, fallback, armed: true }
    }

    /// The status to set if the guard drops armed.
    pub fn set_fallback(&mut self, fallback: EngineStatus) {
        self.fallback = fallback;
    }

    /// The operation reached its own final status: do nothing on drop.
    pub fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for StatusRollbackGuard<'_> {
    fn drop(&mut self) {
        if self.armed && self.status.is_busy() {
            tracing::warn!(
                target: "mct::rust_only",
                condition = "status_rollback",
                "an operation ended in busy status {:?}; rolling back to {}",
                self.status.status(),
                self.fallback
            );
            self.status.set(self.fallback);
        }
    }
}

/// `FlirRecorder.status` with its two setters: the current status string, the
/// status callback and the `setting status:` console line.
pub struct StatusReporter {
    status: RwLock<String>,
    /// Serializes "store, then publish", see the module docs.
    publish: Mutex<()>,
    bus: Arc<dyn StatusBus>,
    console: Arc<dyn Console>,
}

impl fmt::Debug for StatusReporter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatusReporter").field("status", &*self.status.read()).finish_non_exhaustive()
    }
}

impl StatusReporter {
    /// The end of `FlirRecorder.__init__`: `set_status("Uninitialized")`
    /// (B-1), which prints the line and publishes the status.
    pub fn new(bus: Arc<dyn StatusBus>, console: Arc<dyn Console>) -> Self {
        let reporter =
            Self { status: RwLock::new(String::new()), publish: Mutex::new(()), bus, console };
        reporter.set(EngineStatus::Uninitialized);
        reporter
    }

    /// `get_acquisition_status()`.
    pub fn status(&self) -> String {
        self.status.read().clone()
    }

    /// The current status as an [`EngineStatus`], if it is one of the known
    /// strings.
    pub fn current(&self) -> Option<EngineStatus> {
        EngineStatus::parse(&self.status.read())
    }

    /// `true` while the status is one of the backend's busy states.
    pub fn is_busy(&self) -> bool {
        is_busy_state(&self.status.read())
    }

    /// `set_status(status)` (B-2): print `setting status:  {status}`, store
    /// it, call the status callback. Any string is accepted, as in Python.
    pub fn set_status(&self, status: &str) {
        let _order = self.publish.lock();
        self.console.line(&line::setting_status(status));
        status.clone_into(&mut self.status.write());
        self.bus.publish_status(StatusEvent { status: status.to_owned(), progress: None });
    }

    /// [`set_status`](Self::set_status) with one of the known statuses.
    pub fn set(&self, status: EngineStatus) {
        self.set_status(status.as_str());
    }

    /// `set_progress(progress)` (B-2): call the status callback with the
    /// current status and the progress. Prints nothing.
    pub fn set_progress(&self, progress: f64) {
        let _order = self.publish.lock();
        let status = self.status.read().clone();
        self.bus.publish_status(StatusEvent { status, progress: Some(progress) });
    }
}

/// The process-wide "restart needed" latch of the first pass (plan §14.2 X4).
///
/// Set by the engine when a thread join exceeded its bound; never cleared.
/// Cloning shares the latch.
#[derive(Debug, Clone, Default)]
pub struct NeedsRestart {
    reason: Arc<Mutex<Option<String>>>,
}

impl NeedsRestart {
    /// A latch that is not set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the latch. `reason` names what did not stop (for example
    /// `grab thread of camera 24000001 did not exit within 30 s`); the first
    /// reason is kept.
    pub fn set(&self, reason: impl Into<String>) {
        let mut slot = self.reason.lock();
        if slot.is_none() {
            let reason = reason.into();
            tracing::error!(target: "mct::rust_only", condition = "needs_restart", "{reason}");
            *slot = Some(reason);
        }
    }

    /// `true` once [`set`](Self::set) was called.
    pub fn is_set(&self) -> bool {
        self.reason.lock().is_some()
    }

    /// The reason given to the first [`set`](Self::set).
    pub fn reason(&self) -> Option<String> {
        self.reason.lock().clone()
    }

    /// The operator-facing text configure refuses with, or `None` while the
    /// latch is not set. Rust-only wording.
    pub fn refusal_message(&self) -> Option<String> {
        self.reason.lock().as_ref().map(|reason| {
            format!(
                "The acquisition server must be restarted before cameras can be configured \
                 again: {reason}. Restart the acquisition application, then load the camera \
                 config."
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console::CaptureConsole;
    use crate::engine_handle::{BusEvent, RecordingStatusBus, BUSY_STATES};

    fn reporter() -> (StatusReporter, Arc<RecordingStatusBus>, Arc<CaptureConsole>) {
        let bus = Arc::new(RecordingStatusBus::new());
        let console = Arc::new(CaptureConsole::new());
        (StatusReporter::new(bus.clone(), console.clone()), bus, console)
    }

    #[test]
    fn construction_publishes_uninitialized() {
        let (reporter, bus, console) = reporter();
        assert_eq!(reporter.status(), "Uninitialized");
        assert_eq!(reporter.current(), Some(EngineStatus::Uninitialized));
        assert!(!reporter.is_busy());
        assert_eq!(bus.statuses(), ["Uninitialized"]);
        // print("setting status: ", status): two spaces.
        assert_eq!(console.lines(), ["setting status:  Uninitialized"]);
    }

    #[test]
    fn set_status_prints_stores_and_publishes_any_string() {
        let (reporter, bus, console) = reporter();
        reporter.set(EngineStatus::Configuring);
        assert!(reporter.is_busy());
        reporter.set_status("Reset complete. Waiting to reconfigure.");
        assert_eq!(reporter.current(), Some(EngineStatus::ResetComplete));
        reporter.set_status("something the backend invented");
        assert_eq!(reporter.status(), "something the backend invented");
        assert_eq!(reporter.current(), None);
        assert!(!reporter.is_busy());
        assert_eq!(
            bus.statuses(),
            [
                "Uninitialized",
                "Configuring",
                "Reset complete. Waiting to reconfigure.",
                "something the backend invented"
            ]
        );
        assert_eq!(console.lines().len(), 4);
        assert_eq!(console.lines()[1], "setting status:  Configuring");
    }

    #[test]
    fn progress_carries_the_current_status_and_prints_nothing() {
        let (reporter, bus, console) = reporter();
        reporter.set(EngineStatus::Recording);
        let printed = console.lines().len();
        reporter.set_progress(0.25);
        reporter.set(EngineStatus::Idle);
        assert_eq!(console.lines().len(), printed + 1);
        let events = bus.events();
        assert_eq!(
            events[2],
            BusEvent::Status(StatusEvent { status: "Recording".into(), progress: Some(0.25) })
        );
        assert_eq!(bus.statuses(), ["Uninitialized", "Recording", "Idle"]);
    }

    #[test]
    fn concurrent_setters_publish_in_storage_order() {
        let (reporter, bus, _console) = reporter();
        std::thread::scope(|scope| {
            for worker in 0..4 {
                let reporter = &reporter;
                scope.spawn(move || {
                    for i in 0..200 {
                        reporter.set_status(&format!("w{worker}-{i}"));
                    }
                });
            }
        });
        // The last published status is the stored one.
        assert_eq!(bus.statuses().last(), Some(&reporter.status()));
        assert_eq!(bus.statuses().len(), 801);
    }

    #[test]
    fn names_round_trip_and_busy_set_matches_the_backend() {
        for status in EngineStatus::ALL {
            assert_eq!(EngineStatus::parse(status.as_str()), Some(status));
            assert_eq!(status.to_string(), status.as_str());
        }
        assert_eq!(EngineStatus::parse("idle"), None);
        let busy: Vec<&str> =
            EngineStatus::ALL.into_iter().filter(|s| s.is_busy()).map(EngineStatus::as_str).collect();
        let mut want = BUSY_STATES.to_vec();
        want.sort_unstable();
        let mut got = busy.clone();
        got.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn documented_transitions() {
        use EngineStatus::*;
        for ptp_was_off in [false, true] {
            let sequence = EngineStatus::configure_sequence(ptp_was_off);
            assert_eq!(sequence.contains(&Synchronizing), ptp_was_off);
            assert!(Uninitialized.may_precede(sequence[0]));
            assert!(sequence.windows(2).all(|pair| pair[0].may_precede(pair[1])), "{sequence:?}");
        }
        // The diagram of plan §4.5.
        for (from, to) in [
            (Idle, Recording),
            (Recording, Idle),
            (Idle, Starting),
            (Starting, Recording),
            (Starting, Idle),
            (Idle, Resetting),
            (Resetting, ResetComplete),
            (ResetComplete, Configuring),
            (Configuring, Configuring),
            (Synchronized, Configuring),
            // capture-system#148: rollback of a failed configure/reset, reset().
            (Configuring, Uninitialized),
            (Synchronized, Uninitialized),
            (Resetting, Uninitialized),
            (ResetComplete, Uninitialized),
            (Idle, Uninitialized),
        ] {
            assert!(from.may_precede(to), "{from} -> {to}");
        }
        for (from, to) in [
            (Uninitialized, Idle),
            (Uninitialized, Recording),
            (Configuring, Recording),
            (Idle, Synchronized),
            (Synchronized, Synchronizing),
            (Idle, ResetComplete),
            (Uninitialized, Uninitialized),
        ] {
            assert!(!from.may_precede(to), "{from} -> {to}");
        }
    }

    #[test]
    fn rollback_guard_restores_a_busy_status_on_drop() {
        let (reporter, bus, _console) = reporter();
        reporter.set(EngineStatus::Configuring);
        drop(StatusRollbackGuard::new(&reporter));
        assert_eq!(reporter.current(), Some(EngineStatus::Uninitialized));
        reporter.set(EngineStatus::Recording);
        drop(StatusRollbackGuard::with_fallback(&reporter, EngineStatus::Idle));
        assert_eq!(reporter.current(), Some(EngineStatus::Idle));
        assert_eq!(bus.statuses(), ["Uninitialized", "Configuring", "Uninitialized", "Recording", "Idle"]);
    }

    #[test]
    fn rollback_guard_leaves_non_busy_and_disarmed_alone() {
        let (reporter, bus, _console) = reporter();
        reporter.set(EngineStatus::Idle);
        drop(StatusRollbackGuard::new(&reporter));
        assert_eq!(reporter.current(), Some(EngineStatus::Idle));
        reporter.set(EngineStatus::Configuring);
        StatusRollbackGuard::new(&reporter).disarm();
        assert_eq!(reporter.current(), Some(EngineStatus::Configuring));
        let mut guard = StatusRollbackGuard::new(&reporter);
        guard.set_fallback(EngineStatus::Idle);
        drop(guard);
        assert_eq!(reporter.current(), Some(EngineStatus::Idle));
        assert_eq!(bus.statuses(), ["Uninitialized", "Idle", "Configuring", "Idle"]);
    }

    #[test]
    fn rollback_guard_runs_during_a_panic() {
        let (reporter, _bus, _console) = reporter();
        reporter.set(EngineStatus::Synchronizing);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = StatusRollbackGuard::new(&reporter);
            panic!("configure panicked");
        }));
        assert!(result.is_err());
        assert_eq!(reporter.current(), Some(EngineStatus::Uninitialized));
    }

    #[test]
    fn needs_restart_latches_the_first_reason() {
        let latch = NeedsRestart::new();
        assert!(!latch.is_set());
        assert_eq!(latch.refusal_message(), None);
        let shared = latch.clone();
        shared.set("grab thread of camera 24000001 did not exit within 30 s");
        shared.set("a later reason");
        assert!(latch.is_set());
        assert_eq!(
            latch.reason().as_deref(),
            Some("grab thread of camera 24000001 did not exit within 30 s")
        );
        let message = latch.refusal_message().unwrap();
        assert!(message.contains("must be restarted"), "{message}");
        assert!(message.contains("grab thread of camera 24000001"), "{message}");
    }
}
