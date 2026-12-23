//! capture-system#148: the server half of the 409 state-machine fixes.
//!
//! Every test runs against the scripted [`MockEngine`] (no cameras) on an
//! in-process router or an ephemeral loopback port.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::Router;
use futures_util::StreamExt;
use http::Request;
use http_body_util::BodyExt;
use parking_lot::Mutex;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;
use tower::ServiceExt;

use crate::app::build_router;
use crate::ctl::{BusyGuard, ControlOp, ControlPlane, RESET_COMPLETE};
use crate::mock_engine::{load_scenario, MockEngine};
use crate::state::AppState;
use crate::static_assets::test_support::fixture_path;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Server {
    app: Router,
    state: AppState,
    engine: Arc<MockEngine>,
    _dir: tempfile::TempDir,
}

/// A router over a mock engine scripted by `recorder` (the YAML of the
/// scenario's `recorder:` mapping, indented by two spaces).
fn server(recorder: &str) -> Server {
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(fixture_path("stub_scenarios/_lib.yaml"), dir.path().join("_lib.yaml")).unwrap();
    let path = dir.path().join("issue148.yaml");
    std::fs::write(&path, format!("schema: 1\nid: issue148\nrecorder:\n{recorder}")).unwrap();
    let state = AppState::new();
    let engine = MockEngine::install(&load_scenario(&path, None).unwrap(), &state, dir.path(), 1.0);
    Server { app: build_router(state.clone()), state, engine, _dir: dir }
}

async fn call(app: &Router, method: &str, path: &str, body: &str) -> (u16, String) {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn wait_for(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !condition() {
        assert!(tokio::time::Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A `tracing` writer into a shared buffer.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Captured {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock()).into_owned()
    }
}

impl std::io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Captured {
    type Writer = Captured;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Serializes the tests that capture logs: `tracing` caches each callsite's
/// interest globally, and a concurrent test without a subscriber could
/// otherwise cache "never" for a line this test waits for.
static CAPTURE: Mutex<()> = parking_lot::const_mutex(());

/// A thread-local subscriber capturing WARN and above, plus the lock above.
struct Capture {
    captured: Captured,
    _default: tracing::subscriber::DefaultGuard,
    _serial: parking_lot::MutexGuard<'static, ()>,
}

impl Capture {
    fn text(&self) -> String {
        self.captured.text()
    }
}

fn capture_warnings() -> Capture {
    let serial = CAPTURE.lock();
    let captured = Captured::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(captured.clone())
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .finish();
    let default = tracing::subscriber::set_default(subscriber);
    tracing::callsite::rebuild_interest_cache();
    Capture { captured, _default: default, _serial: serial }
}

const IDLE_TWO: &str = "  initial: {cams: \"@cams.two\", config_file: /configs/rig2.yaml, status: Idle}\n";

// ---------------------------------------------------------------------------
// Bug #6: /ws greets with the current status
// ---------------------------------------------------------------------------

#[test]
fn a_status_client_is_greeted_with_the_current_status_first() {
    let state = AppState::new();
    // Nothing was ever set: no greeting (Python's `if recording_status:`).
    let mut silent = state.register_status_client();
    assert!(silent.drain().is_empty());

    state.set_status("Idle", None);
    let mut conn = state.register_status_client();
    state.set_status("Recording", None);
    assert_eq!(conn.drain(), [r#"{"status":"Idle"}"#, r#"{"status":"Recording"}"#]);
    assert_eq!(silent.drain(), [r#"{"status":"Idle"}"#, r#"{"status":"Recording"}"#]);
}

#[test]
fn the_greeting_is_never_lost_or_reordered_under_concurrent_setters() {
    let state = AppState::new();
    state.set_status("s-start", None);
    std::thread::scope(|scope| {
        let writer = {
            let state = state.clone();
            scope.spawn(move || {
                for i in 0..500 {
                    state.set_status(&format!("s-{i}"), None);
                }
            })
        };
        for _ in 0..50 {
            let mut conn = state.register_status_client();
            writer.is_finished();
            let frames = conn.drain();
            // The frames a client sees are a contiguous suffix of the
            // published sequence, starting with its greeting.
            let numbers: Vec<i64> = frames
                .iter()
                .map(|f| {
                    let value: serde_json::Value = serde_json::from_str(f).unwrap();
                    let status = value["status"].as_str().unwrap().to_owned();
                    status.strip_prefix("s-").and_then(|n| n.parse().ok()).unwrap_or(-1)
                })
                .collect();
            assert!(!numbers.is_empty());
            assert!(numbers.windows(2).all(|w| w[1] == w[0] + 1), "{numbers:?}");
        }
        writer.join().unwrap();
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_ws_endpoint_sends_the_status_on_connect() {
    let server = server(IDLE_TWO);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    assert_ne!(addr.port(), 8000);
    let app = server.app.clone();
    let serving = tokio::spawn(async move { axum::serve(listener, app).await });
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/api/v1/ws")).await.unwrap();
    let first = tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("a greeting arrives")
        .unwrap()
        .unwrap();
    assert_eq!(first, Message::Text(r#"{"status":"Idle"}"#.into()));
    drop(socket);
    serving.abort();
}

// ---------------------------------------------------------------------------
// Bug #5: /stop clears an orphaned busy status; restart is a recovery route
// ---------------------------------------------------------------------------

#[tokio::test]
async fn stop_with_nothing_running_clears_an_orphaned_busy_status() {
    let server = server("  initial: {cams: \"@cams.two\", config_file: /configs/rig2.yaml, status: Recording}\n");
    assert!(server.state.is_busy());
    let captured = capture_warnings();
    let (code, body) = call(&server.app, "POST", "/api/v1/stop", "").await;
    assert_eq!((code, body.as_str()), (200, "{}"));
    assert_eq!(server.state.recording_status(), "Idle");
    assert!(server.engine.stop_requested());
    assert!(captured.text().contains("busy status with no operation running"), "{}", captured.text());
    // The guarded routes answer again.
    let (code, _) = call(&server.app, "POST", "/api/v1/preview", "{\"max_frames\": 1}").await;
    assert_ne!(code, 409);
}

#[tokio::test]
async fn stop_without_cameras_resets_to_uninitialized() {
    let server = server("  initial: {status: Configuring}\n");
    let (code, _) = call(&server.app, "POST", "/api/v1/stop", "").await;
    assert_eq!(code, 200);
    assert_eq!(server.state.recording_status(), "Uninitialized");
}

#[tokio::test]
async fn stop_leaves_a_busy_status_that_an_operation_owns() {
    let server = server("  initial: {cams: \"@cams.two\", status: Recording}\n");
    let held = server.state.ctl.acquire(ControlOp::EngineRun).await;
    let (code, _) = call(&server.app, "POST", "/api/v1/stop", "").await;
    assert_eq!(code, 200);
    assert_eq!(server.state.recording_status(), "Recording");
    drop(held);
}

#[tokio::test]
async fn stop_when_idle_changes_nothing() {
    let server = server(IDLE_TWO);
    let mut ws = server.state.ws.status.register();
    let (code, _) = call(&server.app, "POST", "/api/v1/stop", "").await;
    assert_eq!(code, 200);
    assert_eq!(server.state.recording_status(), "Idle");
    assert!(ws.drain().is_empty());
}

#[tokio::test]
async fn restart_is_allowed_after_a_reset_and_on_an_orphaned_busy_status() {
    for status in [RESET_COMPLETE, "Configuring", "Recording"] {
        let server = server(&format!(
            "  initial: {{cams: \"@cams.two\", config_file: /configs/rig2.yaml, status: \"{status}\"}}\n  methods:\n    reset: []\n    configure_cameras: [{{use: configure_two}}]\n"
        ));
        let (code, body) = call(&server.app, "POST", "/api/v1/restart_acquisition", "").await;
        assert_eq!(code, 200, "{status}: {body}");
        assert_eq!(server.state.recording_status(), "Idle", "{status}");
    }
}

#[tokio::test]
async fn restart_is_refused_while_an_operation_runs() {
    let server = server("  initial: {cams: \"@cams.two\", config_file: /configs/rig2.yaml, status: Recording}\n");
    let held = server.state.ctl.acquire(ControlOp::EngineRun).await;
    let (code, body) = call(&server.app, "POST", "/api/v1/restart_acquisition", "").await;
    assert_eq!(code, 409, "{body}");
    drop(held);
}

#[tokio::test]
async fn acquire_recovery_rules() {
    let ctl = ControlPlane::new();
    let op = ControlOp::ChangesHandles;
    let guard = BusyGuard::RestartAcquisition;
    // Free lock: every busy status is orphaned.
    for status in [RESET_COMPLETE, "Recording", "Configuring", "Idle"] {
        let held = ctl.acquire_recovery(op, guard, || status.to_owned()).await;
        assert!(held.is_ok(), "{status}");
    }
    // Held lock: a running operation owns the status, except the reset's.
    let running = ctl.acquire(ControlOp::EngineRun).await;
    let refused = ctl.acquire_recovery(op, guard, || "Recording".to_owned()).await;
    assert!(refused.is_err());
    let waiting = {
        let ctl = ctl.clone();
        tokio::spawn(async move { ctl.acquire_recovery(op, guard, || RESET_COMPLETE.to_owned()).await.is_ok() })
    };
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!waiting.is_finished(), "queues behind the running operation");
    drop(running);
    assert!(waiting.await.unwrap());
}

// ---------------------------------------------------------------------------
// Bug #3: a cancelled /preview stops the run and keeps the lock until it ends
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_preview_stops_the_engine_run() {
    let server = server(&format!(
        "{IDLE_TWO}  methods:\n    start_acquisition:\n      - {{status: Recording}}\n      - {{wait_stop: 60}}\n      - {{status: Idle}}\n      - {{return: []}}\n"
    ));
    let request = {
        let app = server.app.clone();
        tokio::spawn(async move { call(&app, "POST", "/api/v1/preview", "{\"max_frames\": 100000}").await })
    };
    let state = server.state.clone();
    wait_for("Recording", || state.recording_status() == "Recording").await;
    assert!(server.state.ctl.is_held());
    // The client goes away: the handler future is dropped.
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    let engine = Arc::clone(&server.engine);
    wait_for("the stop request", || engine.stop_requested()).await;
    let state = server.state.clone();
    wait_for("the engine run to end", || !state.ctl.is_held()).await;
    assert_eq!(server.state.recording_status(), "Idle");
    // The next preview is not refused.
    let (code, body) = call(&server.app, "POST", "/api/v1/stop", "").await;
    assert_eq!((code, body.as_str()), (200, "{}"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_completed_preview_does_not_send_a_stop() {
    let server = server(&format!(
        "{IDLE_TWO}  methods:\n    start_acquisition:\n      - {{status: Recording}}\n      - {{status: Idle}}\n      - {{return: []}}\n"
    ));
    let (code, body) = call(&server.app, "POST", "/api/v1/preview", "{\"max_frames\": 10}").await;
    assert_eq!((code, body.as_str()), (200, "{}"));
    assert!(!server.engine.stop_requested());
    assert!(!server.state.ctl.is_held());
}

// ---------------------------------------------------------------------------
// Bug #7: every 409 is logged with the state behind it
// ---------------------------------------------------------------------------

#[tokio::test]
async fn busy_conflicts_are_logged_with_the_status() {
    let server = server("  initial: {cams: \"@cams.two\", config_file: /configs/rig2.yaml, status: Recording}\n");
    let captured = capture_warnings();
    let (code, body) = call(&server.app, "POST", "/api/v1/preview", "{\"max_frames\": 1}").await;
    assert_eq!(code, 409, "{body}");
    let text = captured.text();
    assert!(text.contains("409 Conflict: busy"), "{text}");
    assert!(text.contains("recording_status=Recording"), "{text}");
    assert!(text.contains("guard=Preview"), "{text}");
    assert!(text.contains("ctl_held=false"), "{text}");
    // The response-level line as well.
    assert!(text.contains("status=409"), "{text}");
}

#[tokio::test]
async fn no_camera_conflicts_are_logged_with_the_camera_count() {
    let server = server("  initial: {status: Idle}\n");
    let captured = capture_warnings();
    let (code, body) = call(&server.app, "POST", "/api/v1/preview", "{\"max_frames\": 1}").await;
    assert_eq!(code, 409, "{body}");
    let text = captured.text();
    assert!(text.contains("409 Conflict: no cameras"), "{text}");
    assert!(text.contains("cams_len=0"), "{text}");
    assert!(text.contains("recording_status=Idle"), "{text}");
}
