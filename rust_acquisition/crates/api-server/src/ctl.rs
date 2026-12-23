//! [`ControlPlane`]: the control lock `ctl` and the camera-status cache
//! (plan §4.2 "Responsive control plane"). Type frozen by WP00; replaces the
//! round-2 `LoopGate`. The file passes to WP43, which wires it into the routes.
//!
//! # The control lock
//!
//! An async, FIFO mutex held for the whole of every operation that creates,
//! reconfigures or destroys camera handles or runs the engine (rule 2):
//! `POST /current_config`, `/reset_cameras`, restart, exclude/include,
//! `restore_defaults`, `force_ip`, and the engine run of `/new_trial`,
//! `/preview` and `/validate_sync` (from before `Starting` until after the
//! done-callback). Read routes and engine threads never take it (rule 5).
//!
//! Waiters are served in arrival order, which is how the unguarded K21 routes
//! "queue and then run" (rule 4). A BUSY-guarded route first answers its 409
//! from the status string, and only then acquires the lock and re-checks its
//! guards under it (rule 3): [`ControlPlane::acquire_guarded`]. The K21 routes
//! use [`ControlPlane::acquire_queued`].
//!
//! The guard is owned (`'static`), because `/new_trial` returns its response
//! while the trial, and therefore the lock, lives on in a background task.
//!
//! # The camera-status cache (rule 6)
//!
//! `GET /camera_status` must answer immediately even while handles are being
//! created or destroyed, when no node may be read:
//!
//! * While a [`ControlOp::ChangesHandles`] operation holds the lock,
//!   [`ControlPlane::camera_status_source`] returns the cached snapshot.
//! * Otherwise (idle, or a [`ControlOp::EngineRun`] in progress) it returns
//!   [`CameraStatusSource::Live`] with a token. The route reads the nodes
//!   through the engine and stores the result with
//!   [`ControlPlane::store_camera_status`].
//! * [`ControlPlane::clear_camera_status`] empties the snapshot when handles
//!   are released (`close`/`reset`): Python answers `[]` with no cameras.
//!
//! A live read that was overtaken by a handle-changing operation or a clear
//! carries a stale token, and its result is discarded instead of resurrecting
//! cameras that no longer exist.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use acquisition_core::{CameraStatus, BUSY_STATES};
use parking_lot::RwLock;
use tokio::sync::{Mutex, OwnedMutexGuard};

use crate::errors::ApiError;

/// What an operation holding the control lock does to camera handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlOp {
    /// Creates, reconfigures or destroys handles (configure, reset,
    /// `reset_cameras`, restart, exclude/include, `restore_defaults`, force
    /// IP). `/camera_status` is served from the cache meanwhile.
    ChangesHandles,
    /// Runs the engine on existing handles (`/new_trial`, `/preview`,
    /// `/validate_sync`). `/camera_status` keeps reading live, under the
    /// engine's per-camera locks.
    EngineRun,
}

/// How `GET /camera_status` must be answered right now.
#[derive(Debug, Clone)]
pub enum CameraStatusSource {
    /// Read the nodes through the engine, then call
    /// [`ControlPlane::store_camera_status`] with this token.
    Live(LiveReadToken),
    /// Answer with this snapshot; do not touch any node.
    Cached(Arc<[CameraStatus]>),
}

/// Proof that a live read started while no handle-changing operation was
/// running. It expires when one starts or the cache is cleared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveReadToken {
    generation: u64,
}

#[derive(Debug)]
struct Shared {
    /// `true` while a `ChangesHandles` operation holds the lock.
    handles_changing: AtomicBool,
    /// Bumped whenever earlier live reads become stale.
    generation: AtomicU64,
    snapshot: RwLock<Arc<[CameraStatus]>>,
}

/// The control lock and the camera-status cache. Cheap to clone; clones share
/// one lock and one cache.
#[derive(Debug, Clone)]
pub struct ControlPlane {
    ctl: Arc<Mutex<()>>,
    shared: Arc<Shared>,
}

/// Holds the control lock. Dropping it releases the lock and, for a
/// [`ControlOp::ChangesHandles`] operation, switches `/camera_status` back to
/// live reads.
#[derive(Debug)]
pub struct ControlGuard {
    op: ControlOp,
    shared: Arc<Shared>,
    // Declared last: the lock is released after `Drop for ControlGuard` ran.
    _lock: OwnedMutexGuard<()>,
}

impl ControlPlane {
    /// A free lock and an empty snapshot.
    pub fn new() -> Self {
        Self {
            ctl: Arc::new(Mutex::new(())),
            shared: Arc::new(Shared {
                handles_changing: AtomicBool::new(false),
                generation: AtomicU64::new(0),
                snapshot: RwLock::new(Arc::from(Vec::new())),
            }),
        }
    }

    /// Acquire the control lock, waiting behind earlier callers in arrival
    /// order.
    pub async fn acquire(&self, op: ControlOp) -> ControlGuard {
        let lock = Arc::clone(&self.ctl).lock_owned().await;
        self.enter(op, lock)
    }

    /// Acquire the control lock only if it is free right now.
    pub fn try_acquire(&self, op: ControlOp) -> Option<ControlGuard> {
        let lock = Arc::clone(&self.ctl).try_lock_owned().ok()?;
        Some(self.enter(op, lock))
    }

    fn enter(&self, op: ControlOp, lock: OwnedMutexGuard<()>) -> ControlGuard {
        if op == ControlOp::ChangesHandles {
            // Order matters: a reader that still sees `handles_changing ==
            // false` afterwards gets a token of the new generation only if it
            // loads the generation after this bump, and such a read cannot
            // exist, because the flag is set first.
            self.shared.handles_changing.store(true, Ordering::SeqCst);
            self.shared.generation.fetch_add(1, Ordering::SeqCst);
        }
        ControlGuard {
            op,
            shared: Arc::clone(&self.shared),
            _lock: lock,
        }
    }

    /// `true` while any operation holds the control lock.
    pub fn is_held(&self) -> bool {
        self.ctl.try_lock().is_err()
    }

    /// Decide how `/camera_status` is answered right now. Never waits.
    pub fn camera_status_source(&self) -> CameraStatusSource {
        // Load the generation before the flag: if a handle-changing operation
        // starts in between, the flag check below sees it; if it starts after
        // both loads, its generation bump invalidates this token.
        let generation = self.shared.generation.load(Ordering::SeqCst);
        if self.shared.handles_changing.load(Ordering::SeqCst) {
            CameraStatusSource::Cached(self.cached_camera_status())
        } else {
            CameraStatusSource::Live(LiveReadToken { generation })
        }
    }

    /// The cached snapshot (`[]` until the first live read, and after a clear).
    pub fn cached_camera_status(&self) -> Arc<[CameraStatus]> {
        Arc::clone(&self.shared.snapshot.read())
    }

    /// Store the result of a live read. Returns `false`, and stores nothing,
    /// if the token is stale.
    pub fn store_camera_status(&self, token: LiveReadToken, status: Vec<CameraStatus>) -> bool {
        let mut snapshot = self.shared.snapshot.write();
        // Checked under the write lock, which `clear_camera_status` also
        // takes, so a clear cannot slip between the check and the store.
        if self.shared.generation.load(Ordering::SeqCst) != token.generation
            || self.shared.handles_changing.load(Ordering::SeqCst)
        {
            return false;
        }
        *snapshot = Arc::from(status);
        true
    }

    /// Empty the snapshot: the handles were released. Live reads in flight
    /// become stale.
    pub fn clear_camera_status(&self) {
        let mut snapshot = self.shared.snapshot.write();
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        *snapshot = Arc::from(Vec::new());
    }
}

impl Default for ControlPlane {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlGuard {
    /// What the holder declared it does.
    pub fn op(&self) -> ControlOp {
        self.op
    }
}

impl Drop for ControlGuard {
    fn drop(&mut self) {
        if self.op == ControlOp::ChangesHandles {
            self.shared.handles_changing.store(false, Ordering::SeqCst);
        }
    }
}

/// The BUSY-guarded routes (rule 3) and the text of their busy 409.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BusyGuard {
    /// `POST /new_trial` (`fa:1049`).
    NewTrial,
    /// `POST /preview` (`fa:1184`); Python reuses the trial's wording.
    Preview,
    /// `POST /cameras/{serial}/exclude` and `/include` (`fa:1496`).
    CameraExclusion,
    /// `POST /cameras/{serial}/restore_defaults` (`fa:1566`).
    RestoreDefaults,
    /// `POST /cameras/{mac}/force_ip` (`fa:1678`). Its deployment-mode guard
    /// comes first in Python and is checked by the route before this one.
    ForceIp,
    /// `POST /restart_acquisition` (`fa:1750`).
    RestartAcquisition,
}

impl BusyGuard {
    /// The `detail` of the 409, with the status the guard saw.
    pub fn detail(self, status: &str) -> String {
        match self {
            BusyGuard::NewTrial | BusyGuard::Preview => {
                format!("Cannot start a trial while the system is busy (state: {status}).")
            }
            BusyGuard::CameraExclusion => {
                format!(
                    "Cannot change camera exclusion while the system is busy (state: {status})."
                )
            }
            BusyGuard::RestoreDefaults => {
                format!(
                    "Cannot restore camera defaults while the system is busy (state: {status})."
                )
            }
            BusyGuard::ForceIp => {
                format!("Cannot Force IP while the system is busy (status={status}).")
            }
            BusyGuard::RestartAcquisition => {
                format!("Cannot restart acquisition while the system is busy (state: {status}).")
            }
        }
    }

    /// The 409 itself.
    pub fn conflict(self, status: &str) -> ApiError {
        ApiError::conflict(self.detail(status))
    }
}

/// The status `reset_cameras` leaves while it waits to reconfigure.
pub const RESET_COMPLETE: &str = "Reset complete. Waiting to reconfigure.";

impl ControlPlane {
    /// Rule 3, for a BUSY-guarded route.
    ///
    /// 1. If `status()` is in `_BUSY_PYSPIN_STATES`, fail **now** with the
    ///    route's 409 (the status at arrival), without touching the lock.
    /// 2. Otherwise wait for the lock in arrival order. This only waits
    ///    through windows in which Python would also have deferred the
    ///    request without refusing it (a `POST /current_config ""`, whose
    ///    `reset()` sets no status).
    /// 3. Under the lock, check BUSY again and then `guards` (the route's
    ///    remaining guards, e.g. "no cameras configured"), in Python's order.
    ///
    /// On success the caller holds the lock and its guards hold.
    ///
    /// # Errors
    ///
    /// The busy 409, or whatever `guards` returns; the lock is released.
    pub async fn acquire_guarded(
        &self,
        op: ControlOp,
        guard: BusyGuard,
        status: impl Fn() -> String,
        guards: impl FnOnce() -> Result<(), ApiError>,
    ) -> Result<ControlGuard, ApiError> {
        let at_arrival = status();
        if BUSY_STATES.contains(&at_arrival.as_str()) {
            return Err(self.busy_conflict(op, guard, &at_arrival, "arrival"));
        }
        let held = self.acquire(op).await;
        let under_lock = status();
        if BUSY_STATES.contains(&under_lock.as_str()) {
            return Err(self.busy_conflict(op, guard, &under_lock, "under_lock"));
        }
        guards()?;
        Ok(held)
    }

    /// The busy 409 of `guard`, logged (capture-system#148).
    fn busy_conflict(&self, op: ControlOp, guard: BusyGuard, status: &str, at: &str) -> ApiError {
        let detail = guard.detail(status);
        tracing::warn!(
            guard = ?guard,
            op = ?op,
            recording_status = %status,
            ctl_held = self.is_held(),
            at,
            detail = %detail,
            "409 Conflict: busy"
        );
        ApiError::conflict(detail)
    }

    /// A recovery route (`/restart_acquisition`): like
    /// [`ControlPlane::acquire_guarded`] with no further guards, but a busy
    /// status that **no operation owns** does not refuse (capture-system#148):
    ///
    /// - `Reset complete. Waiting to reconfigure.` is never refused: it is
    ///   the status a reset leaves while waiting for exactly this;
    /// - any other busy status is refused only while the control lock is
    ///   held (an operation is running); with the lock free it is orphaned;
    /// - once this route holds the lock no other operation runs, so a busy
    ///   status seen then is orphaned too, and is overridden.
    ///
    /// # Errors
    ///
    /// The busy 409 while another operation holds the lock.
    pub async fn acquire_recovery(
        &self,
        op: ControlOp,
        guard: BusyGuard,
        status: impl Fn() -> String,
    ) -> Result<ControlGuard, ApiError> {
        let at_arrival = status();
        if BUSY_STATES.contains(&at_arrival.as_str())
            && at_arrival != RESET_COMPLETE
            && self.is_held()
        {
            return Err(self.busy_conflict(op, guard, &at_arrival, "arrival"));
        }
        let held = self.acquire(op).await;
        let under_lock = status();
        if BUSY_STATES.contains(&under_lock.as_str()) {
            tracing::warn!(
                guard = ?guard,
                recording_status = %under_lock,
                "busy status with no operation running: overriding for recovery"
            );
        }
        Ok(held)
    }

    /// Rule 4, for the unguarded K21 routes (`POST /current_config`,
    /// `/reset_cameras`, `/validate_sync`): queue in arrival order, then run.
    /// Never refuses.
    pub async fn acquire_queued(&self, op: ControlOp) -> ControlGuard {
        self.acquire(op).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn cam(serial: &str) -> CameraStatus {
        CameraStatus::not_initialized(serial)
    }

    fn live(plane: &ControlPlane) -> LiveReadToken {
        match plane.camera_status_source() {
            CameraStatusSource::Live(token) => token,
            CameraStatusSource::Cached(_) => panic!("expected a live read"),
        }
    }

    fn cached(plane: &ControlPlane) -> Vec<String> {
        match plane.camera_status_source() {
            CameraStatusSource::Cached(s) => s.iter().map(|c| c.serial_number.clone()).collect(),
            CameraStatusSource::Live(_) => panic!("expected the cached snapshot"),
        }
    }

    #[tokio::test]
    async fn lock_is_exclusive_and_released_on_drop() {
        let plane = ControlPlane::new();
        assert!(!plane.is_held());
        let guard = plane.acquire(ControlOp::EngineRun).await;
        assert_eq!(guard.op(), ControlOp::EngineRun);
        assert!(plane.is_held());
        assert!(plane.try_acquire(ControlOp::ChangesHandles).is_none());
        drop(guard);
        assert!(!plane.is_held());
        assert!(plane
            .clone()
            .try_acquire(ControlOp::ChangesHandles)
            .is_some());
    }

    /// Rule 4: unguarded routes queue on `ctl` and run in arrival order.
    #[tokio::test]
    async fn waiters_run_in_arrival_order() {
        let plane = ControlPlane::new();
        let first = plane.acquire(ControlOp::ChangesHandles).await;
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut tasks = Vec::new();
        for i in 0..8u32 {
            let (plane, tx) = (plane.clone(), tx.clone());
            tasks.push(tokio::spawn(async move {
                let _guard = plane.acquire(ControlOp::ChangesHandles).await;
                tx.send(i).unwrap();
            }));
            // Let task i reach the lock queue before task i + 1 is spawned.
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            rx.try_recv().is_err(),
            "no waiter may run while the lock is held"
        );
        drop(first);
        for t in tasks {
            t.await.unwrap();
        }
        let order: Vec<u32> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(order, (0..8).collect::<Vec<_>>());
    }

    /// Rule 6: cached while handles change, live otherwise.
    #[tokio::test]
    async fn camera_status_is_cached_only_while_handles_change() {
        let plane = ControlPlane::new();
        assert!(plane.cached_camera_status().is_empty());

        // Idle: live read, then refresh the snapshot.
        let token = live(&plane);
        assert!(plane.store_camera_status(token, vec![cam("1"), cam("2")]));

        // An engine run keeps reads live.
        let run = plane.acquire(ControlOp::EngineRun).await;
        let token = live(&plane);
        assert!(plane.store_camera_status(token, vec![cam("1"), cam("2"), cam("3")]));
        drop(run);

        // A handle-changing operation serves the snapshot without node access.
        let configure = plane.acquire(ControlOp::ChangesHandles).await;
        assert_eq!(cached(&plane), ["1", "2", "3"]);
        // close()/reset() inside the operation: Python's answer is [].
        plane.clear_camera_status();
        assert!(cached(&plane).is_empty());
        drop(configure);

        // The first live read after configure refreshes the snapshot.
        let token = live(&plane);
        assert!(plane.store_camera_status(token, vec![cam("9")]));
        assert_eq!(plane.cached_camera_status()[0].serial_number, "9");
    }

    /// A live read overtaken by a handle change must not resurrect cameras.
    #[tokio::test]
    async fn stale_live_reads_are_discarded() {
        let plane = ControlPlane::new();

        // Overtaken by a handle-changing operation that is still running.
        let token = live(&plane);
        let reset = plane.acquire(ControlOp::ChangesHandles).await;
        plane.clear_camera_status();
        assert!(!plane.store_camera_status(token, vec![cam("old")]));
        assert!(plane.cached_camera_status().is_empty());
        drop(reset);
        // Still stale after the operation finished.
        assert!(!plane.store_camera_status(token, vec![cam("old")]));
        assert!(plane.cached_camera_status().is_empty());

        // Overtaken by a clear alone.
        let token = live(&plane);
        plane.clear_camera_status();
        assert!(!plane.store_camera_status(token, vec![cam("old")]));

        // A fresh read works again.
        let token = live(&plane);
        assert!(plane.store_camera_status(token, vec![cam("new")]));
        assert_eq!(plane.cached_camera_status().len(), 1);
    }

    /// The guard outlives the request that took it (`/new_trial`).
    #[tokio::test]
    async fn guard_is_owned_and_can_move_to_a_blocking_thread() {
        let plane = ControlPlane::new();
        let guard = plane.acquire(ControlOp::EngineRun).await;
        let p2 = plane.clone();
        tokio::task::spawn_blocking(move || {
            assert!(p2.is_held());
            drop(guard);
        })
        .await
        .unwrap();
        assert!(!plane.is_held());
    }
}

/// The §4.2 rules as the routes use them.
#[cfg(test)]
mod route_rule_tests {
    use super::*;
    use crate::state::AppState;
    use http::StatusCode;
    use std::sync::Arc;
    use std::time::Duration;

    fn detail(error: &ApiError) -> (StatusCode, String) {
        match error {
            ApiError::Http { status, detail } => (*status, detail.as_str().unwrap().to_owned()),
            other => panic!("not an HTTP exception: {other:?}"),
        }
    }

    async fn settle() {
        for _ in 0..50 {
            tokio::task::yield_now().await;
        }
    }

    #[test]
    fn busy_texts_are_pythons() {
        assert_eq!(
            BusyGuard::NewTrial.detail("Recording"),
            "Cannot start a trial while the system is busy (state: Recording)."
        );
        assert_eq!(
            BusyGuard::Preview.detail("Configuring"),
            "Cannot start a trial while the system is busy (state: Configuring)."
        );
        assert_eq!(
            BusyGuard::CameraExclusion.detail("Synchronizing"),
            "Cannot change camera exclusion while the system is busy (state: Synchronizing)."
        );
        assert_eq!(
            BusyGuard::RestoreDefaults.detail("Starting"),
            "Cannot restore camera defaults while the system is busy (state: Starting)."
        );
        assert_eq!(
            BusyGuard::ForceIp.detail("Recording"),
            "Cannot Force IP while the system is busy (status=Recording)."
        );
        assert_eq!(
            BusyGuard::RestartAcquisition.detail("Resetting"),
            "Cannot restart acquisition while the system is busy (state: Resetting)."
        );
    }

    /// Rule 3(a): every BUSY state refuses at once, even while another
    /// operation holds the lock (the request does not queue).
    #[tokio::test]
    async fn busy_routes_409_immediately() {
        let state = AppState::new();
        let _held = state.ctl.acquire(ControlOp::EngineRun).await;
        for busy in BUSY_STATES {
            state.set_status_silently(busy);
            let s = state.clone();
            let attempt = state.ctl.acquire_guarded(
                ControlOp::EngineRun,
                BusyGuard::NewTrial,
                move || s.recording_status(),
                || panic!("the route's other guards are not reached"),
            );
            // Completes on its first poll: no waiting on the lock.
            let result =
                futures_util::FutureExt::now_or_never(attempt).expect("answered immediately");
            let error = result.expect_err("refused");
            assert_eq!(
                detail(&error),
                (
                    StatusCode::CONFLICT,
                    format!("Cannot start a trial while the system is busy (state: {busy}).")
                )
            );
        }
        // Not busy: the same call waits for the lock instead.
        state.set_status_silently("Idle");
        let s = state.clone();
        let attempt = state.ctl.acquire_guarded(
            ControlOp::EngineRun,
            BusyGuard::NewTrial,
            move || s.recording_status(),
            || Ok(()),
        );
        assert!(
            futures_util::FutureExt::now_or_never(attempt).is_none(),
            "a non-busy request queues"
        );
    }

    /// Rule 3(b): a guarded route that arrived in a non-BUSY window waits,
    /// then evaluates its guards under the lock, with the state of that
    /// moment.
    #[tokio::test]
    async fn guarded_routes_queue_and_recheck_under_the_lock() {
        let state = AppState::new();
        state.set_status_silently("Idle");
        // 1. Still not busy at release: the guards run under the lock.
        let held = state.ctl.acquire(ControlOp::ChangesHandles).await;
        let (s, s2) = (state.clone(), state.clone());
        let waiter = tokio::spawn(async move {
            s.ctl
                .acquire_guarded(
                    ControlOp::EngineRun,
                    BusyGuard::Preview,
                    || s.recording_status(),
                    || {
                        assert!(s2.ctl.is_held(), "guards run under the lock");
                        if s2.recorder().camera_serials().is_empty() {
                            return Err(ApiError::conflict(
                                "No cameras configured — select a config before previewing.",
                            ));
                        }
                        Ok(())
                    },
                )
                .await
                .map(|guard| guard.op())
        });
        settle().await;
        assert!(!waiter.is_finished(), "queued behind the holder");
        drop(held);
        let error = waiter
            .await
            .unwrap()
            .expect_err("the no-cameras guard fails under the lock");
        assert_eq!(
            detail(&error).1,
            "No cameras configured — select a config before previewing."
        );
        assert!(!state.ctl.is_held(), "a refused request releases the lock");

        // 2. The status became BUSY while it waited: the busy 409, with the
        //    status seen under the lock.
        let held = state.ctl.acquire(ControlOp::ChangesHandles).await;
        let s = state.clone();
        let waiter = tokio::spawn(async move {
            s.ctl
                .acquire_guarded(
                    ControlOp::ChangesHandles,
                    BusyGuard::RestartAcquisition,
                    || s.recording_status(),
                    || Ok(()),
                )
                .await
                .map(|guard| guard.op())
        });
        settle().await;
        state.set_status_silently("Configuring");
        drop(held);
        let error = waiter.await.unwrap().expect_err("busy under the lock");
        assert_eq!(
            detail(&error).1,
            "Cannot restart acquisition while the system is busy (state: Configuring)."
        );

        // 3. All guards hold: the caller owns the lock.
        state.set_status_silently("Idle");
        let s = state.clone();
        let guard = state
            .ctl
            .acquire_guarded(
                ControlOp::ChangesHandles,
                BusyGuard::CameraExclusion,
                move || s.recording_status(),
                || Ok(()),
            )
            .await
            .unwrap();
        assert_eq!(guard.op(), ControlOp::ChangesHandles);
        assert!(state.ctl.is_held());
    }

    /// Rules 3(b) and 4: K21 routes never refuse, whatever the status, and
    /// guarded and K21 requests run in arrival order.
    #[tokio::test]
    async fn k21_and_guarded_routes_queue_fifo() {
        let state = AppState::new();
        state.set_status_silently("Idle");
        let order = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let held = state.ctl.acquire(ControlOp::ChangesHandles).await;
        let mut tasks = Vec::new();
        for (index, kind) in ["k21", "guarded", "k21", "guarded", "k21"]
            .into_iter()
            .enumerate()
        {
            let (s, order) = (state.clone(), Arc::clone(&order));
            tasks.push(tokio::spawn(async move {
                let guard = if kind == "k21" {
                    s.ctl.acquire_queued(ControlOp::ChangesHandles).await
                } else {
                    let s2 = s.clone();
                    s.ctl
                        .acquire_guarded(
                            ControlOp::EngineRun,
                            BusyGuard::NewTrial,
                            move || s2.recording_status(),
                            || Ok(()),
                        )
                        .await
                        .unwrap()
                };
                order.lock().push(index);
                tokio::task::yield_now().await;
                drop(guard);
            }));
            // Make arrival order unambiguous.
            settle().await;
        }
        assert!(
            order.lock().is_empty(),
            "everything queued behind the holder"
        );
        drop(held);
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(*order.lock(), [0, 1, 2, 3, 4]);

        // A K21 route queues even when the status is BUSY (no new 409).
        state.set_status_silently("Recording");
        let held = state.ctl.acquire(ControlOp::EngineRun).await;
        let s = state.clone();
        let k21 =
            tokio::spawn(async move { s.ctl.acquire_queued(ControlOp::ChangesHandles).await.op() });
        settle().await;
        assert!(!k21.is_finished());
        drop(held);
        assert_eq!(k21.await.unwrap(), ControlOp::ChangesHandles);
    }

    /// Rules 5 and 6: read paths never wait on the lock. While a
    /// handle-changing operation holds it, status reads answer and
    /// `/camera_status` is served from the cache; the cache is emptied when
    /// the handles are closed.
    #[tokio::test]
    async fn read_routes_never_take_the_lock_and_camera_status_is_cached() {
        let state = AppState::new();
        let cam = |serial: &str| CameraStatus::not_initialized(serial);
        // Idle: a live read refreshes the cache.
        let CameraStatusSource::Live(token) = state.ctl.camera_status_source() else {
            panic!("live when idle")
        };
        assert!(state
            .ctl
            .store_camera_status(token, vec![cam("20000001"), cam("20000002")]));

        // A configure holds the lock for 10 s (never released in this test
        // until the end): every read below answers without awaiting anything.
        let held = state.ctl.acquire_queued(ControlOp::ChangesHandles).await;
        state.set_status("Configuring", None);
        let reads = async {
            assert_eq!(state.recording_status(), "Configuring");
            assert!(state.is_busy());
            assert!(state.current_session.read().is_none());
            assert_eq!(state.recorder().status(), "Uninitialized");
            match state.ctl.camera_status_source() {
                CameraStatusSource::Cached(snapshot) => {
                    let serials: Vec<_> =
                        snapshot.iter().map(|c| c.serial_number.clone()).collect();
                    assert_eq!(serials, ["20000001", "20000002"]);
                }
                CameraStatusSource::Live(_) => panic!("no node access while handles change"),
            }
        };
        tokio::time::timeout(Duration::from_millis(50), reads)
            .await
            .expect("reads do not wait for ctl");
        assert!(state.ctl.is_held());

        // close()/reset() released the handles: Python answers [].
        state.ctl.clear_camera_status();
        assert!(
            matches!(state.ctl.camera_status_source(), CameraStatusSource::Cached(s) if s.is_empty())
        );
        drop(held);
        // After the operation the next read is live again and refills it.
        let CameraStatusSource::Live(token) = state.ctl.camera_status_source() else {
            panic!("live after configure")
        };
        assert!(state.ctl.cached_camera_status().is_empty());
        assert!(state.ctl.store_camera_status(token, vec![cam("20000003")]));
        assert_eq!(state.ctl.cached_camera_status().len(), 1);

        // During an engine run (Recording) handles are stable: reads are live.
        let _run = state.ctl.acquire(ControlOp::EngineRun).await;
        assert!(matches!(
            state.ctl.camera_status_source(),
            CameraStatusSource::Live(_)
        ));
    }
}
