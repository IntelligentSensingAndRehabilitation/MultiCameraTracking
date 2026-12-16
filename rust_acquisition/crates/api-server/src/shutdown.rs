//! Graceful shutdown (plan §4.6, R13) and the serving loop.
//!
//! On SIGTERM or SIGINT the server does, in this order, each step bounded:
//!
//! 1. **Stop accepting** connections; requests already being handled get up
//!    to 5 s to finish.
//! 2. **Close the WebSocket hubs**: every `/ws`, `/ws/diagnostics` and
//!    `/video_ws` connection receives a close frame with code 1001 (Python's
//!    loops exit on `AppStatus.should_exit`).
//! 3. **Stop the health poller** and join it (≤ 2 s).
//! 4. **Stop a running trial**, preview or sync validation: set the stop
//!    latch and wait for the engine run to end (it holds the control lock
//!    until its done-callback has run). Draining and finalizing files is the
//!    engine's part, bounded there; this step has one overall bound.
//! 5. **Close the engine** (`acquisition.close()`: release encoders, DeInit
//!    cameras, release the SDK instance; steps 5 and 6 of the plan).
//!
//! A step that exceeds its bound is logged and skipped, and the process then
//! exits non-zero. If step 4 timed out the engine is still running, so step
//! 5 is skipped: handles in use are never released under a running thread.
//!
//! The health poller belongs to another package; it registers how to stop
//! itself as a [`ShutdownHooks`] service on the [`AppState`].

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use axum::Router;
use parking_lot::Mutex;
use tokio::net::TcpListener;
use tokio::sync::Notify;

use crate::ctl::ControlOp;
use crate::state::AppState;

/// The number of HTTP requests being handled. Cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct InFlight {
    inner: Arc<InFlightInner>,
}

#[derive(Debug, Default)]
struct InFlightInner {
    count: AtomicUsize,
    idle: Notify,
}

/// One request being handled; dropping it ends the request.
#[derive(Debug)]
pub struct InFlightGuard {
    inner: Arc<InFlightInner>,
}

impl InFlight {
    /// Count one more request until the guard is dropped.
    pub fn enter(&self) -> InFlightGuard {
        self.inner.count.fetch_add(1, Ordering::SeqCst);
        InFlightGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Requests being handled now.
    pub fn count(&self) -> usize {
        self.inner.count.load(Ordering::SeqCst)
    }

    /// Wait until no request is being handled.
    pub async fn wait_idle(&self) {
        loop {
            let notified = self.inner.idle.notified();
            if self.count() == 0 {
                return;
            }
            notified.await;
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.inner.count.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.inner.idle.notify_waiters();
        }
    }
}

/// Middleware: count the request in [`AppState::in_flight`] while its
/// handler runs. A WebSocket handshake counts only until the 101 is
/// produced; the connection itself is closed by step 2.
pub async fn track_in_flight(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let _guard = state.in_flight.enter();
    next.run(request).await
}

/// How to stop collaborators owned by other packages. Registered with
/// [`AppState::insert_service`].
#[derive(Default)]
pub struct ShutdownHooks {
    health_poller: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl std::fmt::Debug for ShutdownHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShutdownHooks")
            .field("health_poller", &self.health_poller.lock().is_some())
            .finish()
    }
}

impl ShutdownHooks {
    /// No hooks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register the health poller's stop-and-join. It runs on a blocking
    /// thread and should return within 2 s.
    pub fn set_health_poller(&self, stop_and_join: impl FnOnce() + Send + 'static) {
        *self.health_poller.lock() = Some(Box::new(stop_and_join));
    }
}

/// The bound of each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShutdownBounds {
    /// Step 1: requests in flight (5 s).
    pub in_flight: Duration,
    /// Step 2: WebSocket connections to end after their close frame (2 s).
    pub websockets: Duration,
    /// Step 3: the health poller (2 s).
    pub health_poller: Duration,
    /// Step 4: a running engine operation. The default is
    /// `shutdown.max_drain_s` (120 s) plus 10 s for the grab threads, the
    /// aligner and the done-callback; the compose `stop_grace_period` must
    /// exceed it (D23).
    pub trial: Duration,
    /// Step 5: `close()` (30 s).
    pub close: Duration,
}

impl Default for ShutdownBounds {
    fn default() -> Self {
        Self {
            in_flight: Duration::from_secs(5),
            websockets: Duration::from_secs(2),
            health_poller: Duration::from_secs(2),
            trial: Duration::from_secs(130),
            close: Duration::from_secs(30),
        }
    }
}

/// How a step ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// Done within its bound.
    Completed,
    /// Nothing to do (no poller registered, no trial running).
    NotNeeded,
    /// The bound was exceeded; the step was abandoned.
    TimedOut,
    /// Not attempted because an earlier step left it unsafe.
    Skipped,
    /// The step ran and reported an error.
    Failed,
}

/// One step of the sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepReport {
    /// `stop_accepting`, `close_websockets`, `stop_health_poller`,
    /// `stop_trial`, `close_engine`.
    pub name: &'static str,
    /// How it ended.
    pub outcome: StepOutcome,
    /// How long it took.
    pub elapsed: Duration,
}

/// What the shutdown sequence did.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShutdownReport {
    /// The steps, in execution order.
    pub steps: Vec<StepReport>,
}

impl ShutdownReport {
    /// 0 if every step completed (or was not needed), 1 otherwise.
    pub fn exit_code(&self) -> i32 {
        let clean = self
            .steps
            .iter()
            .all(|s| matches!(s.outcome, StepOutcome::Completed | StepOutcome::NotNeeded));
        i32::from(!clean)
    }

    /// The outcome of a step by name.
    pub fn outcome(&self, name: &str) -> Option<StepOutcome> {
        self.steps
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.outcome)
    }

    fn push(&mut self, name: &'static str, outcome: StepOutcome, started: Instant) {
        let elapsed = started.elapsed();
        match outcome {
            StepOutcome::Completed | StepOutcome::NotNeeded => {
                tracing::info!("shutdown: {name}: {outcome:?} in {elapsed:.3?}");
            }
            _ => tracing::error!("shutdown: {name}: {outcome:?} after {elapsed:.3?}"),
        }
        self.steps.push(StepReport {
            name,
            outcome,
            elapsed,
        });
    }
}

/// Run the shutdown sequence. `stop_accepting` makes the listener stop
/// accepting connections (it is called first).
pub async fn shutdown_sequence(
    state: &AppState,
    stop_accepting: impl FnOnce(),
    bounds: &ShutdownBounds,
) -> ShutdownReport {
    let mut report = ShutdownReport::default();

    // 1. Stop accepting; in-flight requests get their bound.
    let started = Instant::now();
    stop_accepting();
    let outcome = match tokio::time::timeout(bounds.in_flight, state.in_flight.wait_idle()).await {
        Ok(()) => StepOutcome::Completed,
        Err(_) => StepOutcome::TimedOut,
    };
    report.push("stop_accepting", outcome, started);

    // 2. Close the WebSocket hubs with 1001.
    let started = Instant::now();
    state.shutdown.cancel();
    let hubs = &state.ws;
    let open = || {
        hubs.status.connection_count()
            + hubs.diagnostics.connection_count()
            + hubs.video_viewer_count()
    };
    let all_closed = async {
        while open() > 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let outcome = match tokio::time::timeout(bounds.websockets, all_closed).await {
        Ok(()) => StepOutcome::Completed,
        Err(_) => StepOutcome::TimedOut,
    };
    report.push("close_websockets", outcome, started);

    // 3. Stop the health poller.
    let started = Instant::now();
    let hook = state
        .service::<ShutdownHooks>()
        .and_then(|hooks| hooks.health_poller.lock().take());
    let outcome = match hook {
        None => StepOutcome::NotNeeded,
        Some(stop_and_join) => match tokio::time::timeout(
            bounds.health_poller,
            tokio::task::spawn_blocking(stop_and_join),
        )
        .await
        {
            Ok(Ok(())) => StepOutcome::Completed,
            Ok(Err(_)) => StepOutcome::Failed,
            Err(_) => StepOutcome::TimedOut,
        },
    };
    report.push("stop_health_poller", outcome, started);

    // 4. Stop whatever holds the control lock (a trial, preview, sync
    //    validation, or a configure that is still running).
    let started = Instant::now();
    let recorder = state.recorder();
    let (outcome, guard) = match state.ctl.try_acquire(ControlOp::ChangesHandles) {
        Some(guard) => (StepOutcome::NotNeeded, Some(guard)),
        None => {
            recorder.stop_acquisition();
            match tokio::time::timeout(bounds.trial, state.ctl.acquire(ControlOp::ChangesHandles))
                .await
            {
                Ok(guard) => (StepOutcome::Completed, Some(guard)),
                Err(_) => (StepOutcome::TimedOut, None),
            }
        }
    };
    report.push("stop_trial", outcome, started);

    // 5. Close the engine, unless it is still running.
    let started = Instant::now();
    let outcome = match guard {
        None => StepOutcome::Skipped,
        Some(guard) => {
            let close = tokio::task::spawn_blocking(move || {
                let result = recorder.close();
                drop(guard);
                result
            });
            match tokio::time::timeout(bounds.close, close).await {
                Ok(Ok(Ok(()))) => {
                    state.ctl.clear_camera_status();
                    StepOutcome::Completed
                }
                Ok(Ok(Err(error))) => {
                    tracing::error!(
                        "shutdown: close() failed: {}: {error}",
                        error.exception_type
                    );
                    StepOutcome::Failed
                }
                Ok(Err(_)) => StepOutcome::Failed,
                Err(_) => StepOutcome::TimedOut,
            }
        }
    };
    report.push("close_engine", outcome, started);
    report
}

/// Resolves on SIGTERM or SIGINT.
///
/// # Errors
///
/// If the signal handlers cannot be installed.
pub fn termination_signal() -> std::io::Result<impl Future<Output = ()> + Send> {
    use tokio::signal::unix::{signal, SignalKind};
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    Ok(async move {
        tokio::select! {
            _ = terminate.recv() => tracing::info!("Exit signal detected: SIGTERM"),
            _ = interrupt.recv() => tracing::info!("Exit signal detected: SIGINT"),
        }
    })
}

/// Serve `app` on `listener` until `signal` resolves, then run the shutdown
/// sequence and return its report.
///
/// # Errors
///
/// If the server stops by itself (an accept error) before the signal.
pub async fn serve(
    listener: TcpListener,
    app: Router,
    state: AppState,
    signal: impl Future<Output = ()> + Send,
    bounds: ShutdownBounds,
) -> std::io::Result<ShutdownReport> {
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stop_rx.await;
            })
            .await
    });
    tokio::select! {
        () = signal => {}
        ended = &mut server => {
            return match ended {
                Ok(Ok(())) => Err(std::io::Error::other("the server stopped before a shutdown signal")),
                Ok(Err(error)) => Err(error),
                Err(join) => Err(std::io::Error::other(join)),
            };
        }
    }
    let report = shutdown_sequence(
        &state,
        move || {
            let _ = stop_tx.send(());
        },
        &bounds,
    )
    .await;
    // Connections are closed by now; do not let a stuck one hold the exit.
    if tokio::time::timeout(Duration::from_secs(1), &mut server)
        .await
        .is_err()
    {
        tracing::warn!(
            "shutdown: connections still open after the sequence; aborting the listener task"
        );
        server.abort();
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::simple;
    use crate::app::with_contract_layers;
    use crate::mock_engine::{load_scenario, MockEngine};
    use crate::static_assets::test_support::fixture_path;
    use crate::{static_assets, ws};
    use acquisition_core::{EngineHandle, TrialRequest};
    use axum::routing::get;
    use futures_util::StreamExt;
    use std::net::SocketAddr;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
    use tokio_tungstenite::tungstenite::Message;

    /// This package's own handlers plus the three WebSocket endpoints and a
    /// slow probe, behind the contract layers.
    fn app(state: &AppState) -> Router {
        let router = static_assets::router()
            .route("/api/v1/ws", get(ws::endpoints::status))
            .route("/api/v1/ws/diagnostics", get(ws::endpoints::diagnostics))
            .route("/api/v1/video_ws", get(ws::endpoints::video))
            .route(
                "/api/v1/recording_status",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    "\"slow\""
                }),
            );
        with_contract_layers(router, state.clone())
    }

    struct Running {
        addr: SocketAddr,
        state: AppState,
        engine: Arc<MockEngine>,
        stop: tokio::sync::oneshot::Sender<()>,
        report: tokio::task::JoinHandle<std::io::Result<ShutdownReport>>,
        _dir: tempfile::TempDir,
    }

    /// A server on an ephemeral port with a scripted engine whose trial runs
    /// until it is stopped.
    async fn start(bounds: ShutdownBounds) -> Running {
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(
            fixture_path("stub_scenarios/_lib.yaml"),
            dir.path().join("_lib.yaml"),
        )
        .unwrap();
        let path = dir.path().join("shutdown.yaml");
        std::fs::write(
            &path,
            "schema: 1\nid: shutdown\nrecorder:\n  initial: {cams: \"@cams.two\", config_file: /configs/rig2.yaml, status: Idle}\n  methods:\n    start_acquisition:\n      - {status: Recording}\n      - {wait_stop: 60}\n      - {status: Idle}\n      - {return: []}\n",
        )
        .unwrap();
        let state = AppState::new();
        let engine = MockEngine::install(
            &load_scenario(&path, None).unwrap(),
            &state,
            dir.path(),
            1.0,
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert_ne!(addr.port(), 8000);
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let report = tokio::spawn(serve(
            listener,
            app(&state),
            state.clone(),
            async move {
                let _ = stopped.await;
            },
            bounds,
        ));
        Running {
            addr,
            state,
            engine,
            stop,
            report,
            _dir: dir,
        }
    }

    /// The trial as `/new_trial` runs it: under the control lock, on a
    /// blocking thread, released after the engine returns.
    async fn start_trial(state: &AppState) -> tokio::task::JoinHandle<()> {
        let guard = state.ctl.acquire(ControlOp::EngineRun).await;
        let recorder = state.recorder();
        let handle = tokio::task::spawn_blocking(move || {
            recorder
                .start_acquisition(&TrialRequest::default(), None)
                .unwrap();
            drop(guard);
        });
        while state.recording_status() != "Recording" {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        handle
    }

    async fn close_code(
        mut socket: tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    ) -> Option<u16> {
        loop {
            match tokio::time::timeout(Duration::from_secs(5), socket.next())
                .await
                .expect("a close frame arrives")
            {
                Some(Ok(Message::Close(frame))) => return frame.map(|f| u16::from(f.code)),
                Some(Ok(_)) => {}
                Some(Err(_)) | None => return None,
            }
        }
    }

    /// §4.6 steps 1–5 with the mock engine: order, 1001 on every WebSocket,
    /// the in-flight request answered, the trial stopped before the engine
    /// is closed, exit code 0.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sequence_with_a_running_trial() {
        let running = start(ShutdownBounds::default()).await;
        let Running {
            addr,
            state,
            engine,
            stop,
            report,
            _dir,
        } = running;
        let order = Arc::new(Mutex::new(Vec::new()));
        let hooks = Arc::new(ShutdownHooks::new());
        {
            let (order, state) = (Arc::clone(&order), state.clone());
            hooks.set_health_poller(move || {
                // Step 3 runs after the hubs are closed and before the trial is stopped.
                order.lock().push(format!(
                    "health_poller_stopped ws_open={} trial_running={}",
                    state.ws.status.connection_count()
                        + state.ws.diagnostics.connection_count()
                        + state.ws.video.viewer_count(),
                    state.ctl.is_held()
                ));
            });
        }
        state.insert_service(hooks);

        let mut sockets = Vec::new();
        for path in ["/api/v1/ws", "/api/v1/ws/diagnostics", "/api/v1/video_ws"] {
            let (socket, response) = tokio_tungstenite::connect_async(format!("ws://{addr}{path}"))
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), 101);
            sockets.push(socket);
        }
        while state.ws.status.connection_count()
            + state.ws.diagnostics.connection_count()
            + state.ws.video.viewer_count()
            < 3
        {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        // capture-system#148: the /ws client is greeted with the status.
        let Some(Ok(Message::Text(greeting))) = sockets[0].next().await else {
            panic!("no greeting")
        };
        assert_eq!(greeting, r#"{"status":"Idle"}"#);
        let trial = start_trial(&state).await;
        // The /ws client saw the trial start, live.
        let Some(Ok(Message::Text(first))) = sockets[0].next().await else {
            panic!("no status frame")
        };
        assert_eq!(first, r#"{"status":"Recording"}"#);

        // A request in flight when the signal arrives is still answered.
        let slow =
            tokio::spawn(
                async move { simple(addr, "GET", "/api/v1/recording_status", None).await },
            );
        while state.in_flight.count() == 0 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let begun = Instant::now();
        stop.send(()).unwrap();
        let report = report.await.unwrap().unwrap();

        let slow = slow.await.unwrap();
        assert_eq!((slow.status, slow.text().as_str()), (200, "\"slow\""));
        let names: Vec<_> = report.steps.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            [
                "stop_accepting",
                "close_websockets",
                "stop_health_poller",
                "stop_trial",
                "close_engine"
            ]
        );
        assert!(
            report
                .steps
                .iter()
                .all(|s| s.outcome == StepOutcome::Completed),
            "{report:?}"
        );
        assert_eq!(report.exit_code(), 0);
        assert!(
            report.steps[0].elapsed >= Duration::from_millis(200),
            "step 1 waited for the request in flight"
        );
        assert!(
            begun.elapsed() < Duration::from_secs(10),
            "did not wait out the trial's 60 s"
        );

        // Step 2: every client got a close frame with code 1001; the status
        // client first drains what was published before it.
        for socket in sockets {
            assert_eq!(close_code(socket).await, Some(1001));
        }
        assert_eq!(u16::from(CloseCode::Away), 1001);
        assert_eq!(
            *order.lock(),
            ["health_poller_stopped ws_open=0 trial_running=true"]
        );

        // Steps 4 and 5: the stop latch, then the trial ended, then close().
        trial.await.unwrap();
        let calls: Vec<_> = engine.calls().into_iter().map(|c| c.method).collect();
        assert_eq!(calls, ["start_acquisition", "stop_acquisition", "close"]);
        assert_eq!(state.recording_status(), "Idle");
        assert!(
            engine.camera_serials().is_empty(),
            "close() released the cameras"
        );
        assert!(!state.ctl.is_held());

        // The listener is gone.
        assert!(
            tokio::net::TcpStream::connect(addr).await.is_err(),
            "no new connections after shutdown"
        );
    }

    /// With nothing running: steps that have nothing to do say so, the
    /// engine is closed, exit code 0.
    #[tokio::test]
    async fn idle_shutdown() {
        let Running {
            addr,
            state,
            engine,
            stop,
            report,
            _dir,
        } = start(ShutdownBounds::default()).await;
        assert_eq!(simple(addr, "GET", "/docs", None).await.status, 200);
        stop.send(()).unwrap();
        let report = report.await.unwrap().unwrap();
        assert_eq!(
            report.outcome("stop_accepting"),
            Some(StepOutcome::Completed)
        );
        assert_eq!(
            report.outcome("close_websockets"),
            Some(StepOutcome::Completed)
        );
        assert_eq!(
            report.outcome("stop_health_poller"),
            Some(StepOutcome::NotNeeded)
        );
        assert_eq!(report.outcome("stop_trial"), Some(StepOutcome::NotNeeded));
        assert_eq!(report.outcome("close_engine"), Some(StepOutcome::Completed));
        assert_eq!(report.exit_code(), 0);
        assert!(state.shutdown.is_cancelled());
        assert_eq!(
            engine
                .calls()
                .into_iter()
                .map(|c| c.method)
                .collect::<Vec<_>>(),
            ["close"]
        );
    }

    /// A step past its bound is abandoned, the following steps still run,
    /// and the exit code is non-zero. An engine that will not stop is not
    /// closed under its own feet.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn exceeded_bounds_are_skipped_and_reported() {
        let bounds = ShutdownBounds {
            in_flight: Duration::from_millis(50),
            websockets: Duration::from_millis(500),
            health_poller: Duration::from_millis(50),
            trial: Duration::from_millis(100),
            close: Duration::from_secs(5),
        };
        let Running {
            addr,
            state,
            engine,
            stop,
            report,
            _dir,
        } = start(bounds).await;
        let release = Arc::new((Mutex::new(false), parking_lot::Condvar::new()));
        let hooks = Arc::new(ShutdownHooks::new());
        {
            let release = Arc::clone(&release);
            hooks.set_health_poller(move || {
                let mut done = release.0.lock();
                while !*done {
                    release.1.wait(&mut done);
                }
            });
        }
        state.insert_service(hooks);
        // Something other than a stoppable trial holds the control lock
        // (a configure stuck in the SDK).
        let stuck = state.ctl.acquire(ControlOp::ChangesHandles).await;
        // The slow probe (300 ms) outlives the 50 ms bound of step 1.
        let slow =
            tokio::spawn(
                async move { simple(addr, "GET", "/api/v1/recording_status", None).await },
            );
        while state.in_flight.count() == 0 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        stop.send(()).unwrap();
        let report = report.await.unwrap().unwrap();
        let outcomes: Vec<_> = report.steps.iter().map(|s| (s.name, s.outcome)).collect();
        assert_eq!(
            outcomes,
            [
                ("stop_accepting", StepOutcome::TimedOut),
                ("close_websockets", StepOutcome::Completed),
                ("stop_health_poller", StepOutcome::TimedOut),
                ("stop_trial", StepOutcome::TimedOut),
                ("close_engine", StepOutcome::Skipped),
            ]
        );
        assert_eq!(report.exit_code(), 1);
        // The stop latch was set, but close() was never called.
        assert_eq!(
            engine
                .calls()
                .into_iter()
                .map(|c| c.method)
                .collect::<Vec<_>>(),
            ["stop_acquisition"]
        );
        assert_eq!(engine.camera_serials().len(), 2);
        drop(stuck);
        *release.0.lock() = true;
        release.1.notify_all();
        let _ = slow.await;
    }

    #[tokio::test]
    async fn in_flight_counts_and_wakes() {
        let in_flight = InFlight::default();
        in_flight.wait_idle().await;
        let a = in_flight.enter();
        let b = in_flight.enter();
        assert_eq!(in_flight.count(), 2);
        let waiter = {
            let in_flight = in_flight.clone();
            tokio::spawn(async move { in_flight.wait_idle().await })
        };
        tokio::task::yield_now().await;
        drop(a);
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        drop(b);
        waiter.await.unwrap();
        assert_eq!(in_flight.count(), 0);
    }
}
