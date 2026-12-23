//! `dj_proxy` routes (plan Appendix B, §5): the five DataJoint/SMPL routes,
//! reverse-proxied to the Python DJ bridge
//! (`multi_camera/backend/dj_bridge.py`), and the client for the bridge's
//! internal endpoints.
//!
//! # Proxied routes
//!
//! `POST /api/v1/calibrate`, `POST /api/v1/process_session`,
//! `GET /api/v1/mesh`, `GET /api/v1/smpl_trials` and `GET /api/v1/smpl` are
//! forwarded to the same path on the bridge (§5.3 "Proxy behaviour"):
//!
//! * the method, the raw query string, the body and the `content-type` go
//!   upstream unchanged (the bridge validates; its 422 envelopes are relayed);
//! * the status, the `content-type` and the body bytes come back unchanged;
//! * CORS headers are added by the contract layer as for every other route,
//!   except on an upstream text 500, which is Python's unhandled-exception
//!   response and never carries them (K20);
//! * there is no timeout (`/process_session` runs for minutes);
//! * an unreachable bridge is `500 Internal Server Error`, text/plain, which
//!   is what Python answers when DataJoint is unreachable.
//!
//! The proxy is plain async I/O: it never blocks a reactor thread, so status
//! reads and WebSockets stay live for as long as the bridge takes (DV10).
//!
//! # Internal endpoints
//!
//! Other route packages reach the bridge through three functions:
//!
//! | Function | Bridge endpoint | Used for |
//! |---|---|---|
//! | [`synchronize_to_datajoint`] | `POST /internal/synchronize_to_datajoint` | startup sync in the background (DV7) |
//! | [`session_summary`] | `GET /internal/session_summary` | the body of `/health/session_summary` |
//! | [`session_insights`] | `POST /internal/session_insights` | post-trial insights; the set difference and the broadcast stay in Rust |
//!
//! # Startup
//!
//! [`spawn_startup`] waits for the bridge, logs the real path of
//! `data/recordings.db` (both processes log it, and they must agree: the
//! working-directory contract of §5.3), and runs the DataJoint
//! synchronisation in the background. A failure is logged as
//! `Could not synchronize to datajoint: …` and never stops the server.
//! Until `main.rs` calls it, the entrypoint arms the same task through
//! `MCT_DJ_STARTUP_SYNC=1` (see [`router`]).
//!
//! # Configuration
//!
//! The bridge address is the [`BridgeClient`] registered as a service of
//! [`AppState`], or else `MCT_DJ_BRIDGE_URL` (default
//! `http://127.0.0.1:8010`). With the `test-control` feature the answers
//! scripted through `POST /__test/bridge` replace the bridge (see
//! [`StubCursor`]).

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use http::{header, HeaderValue, Method, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use pycompat::pyjson::{self, PyValue};
use tokio_util::sync::CancellationToken;

use crate::errors::{internal_server_error, SkipCors};
use crate::state::AppState;
use crate::wire::{self, Profile};

/// Where the bridge listens unless `MCT_DJ_BRIDGE_URL` says otherwise.
pub const DEFAULT_BRIDGE_URL: &str = "http://127.0.0.1:8010";
/// Environment variable with the bridge's base URL (`http://host:port`).
pub const BRIDGE_URL_ENV: &str = "MCT_DJ_BRIDGE_URL";
/// `MCT_DJ_STARTUP_SYNC=1` arms the startup task from [`router`].
pub const STARTUP_SYNC_ENV: &str = "MCT_DJ_STARTUP_SYNC";
/// Seconds the startup task waits for the bridge (default 120).
pub const BRIDGE_WAIT_ENV: &str = "MCT_DJ_BRIDGE_WAIT_S";
/// The SQLite database, relative to the working directory (§5.3, §6.3).
pub const RECORDING_DB: &str = "data/recordings.db";

/// The five proxied routes: method and full path.
pub const PROXIED: [(&str, &str); 5] = [
    ("POST", "/api/v1/calibrate"),
    ("POST", "/api/v1/process_session"),
    ("GET", "/api/v1/mesh"),
    ("GET", "/api/v1/smpl_trials"),
    ("GET", "/api/v1/smpl"),
];

const JSON: &str = "application/json";
const DEFAULT_BRIDGE_WAIT: Duration = Duration::from_secs(120);
const BRIDGE_POLL: Duration = Duration::from_millis(250);

/// The routes of this group.
///
/// Building the router also arms the startup task when
/// `MCT_DJ_STARTUP_SYNC=1` (once per process, only inside a tokio runtime).
/// The entrypoint sets that variable; tests never do.
pub fn router() -> Router<AppState> {
    arm_startup_from_env();
    Router::new()
        .route("/api/v1/calibrate", post(proxy))
        .route("/api/v1/process_session", post(proxy))
        .route("/api/v1/mesh", get(proxy))
        .route("/api/v1/smpl_trials", get(proxy))
        .route("/api/v1/smpl", get(proxy))
}

// ---------------------------------------------------------------------------
// The bridge client
// ---------------------------------------------------------------------------

/// Why a bridge call produced no response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeError {
    /// The configured base URL is not `http://host[:port]`.
    BadUrl(String),
    /// No response: connection refused, reset, or a malformed reply.
    Unreachable(String),
    /// The bridge answered, but not with what the internal contract promises.
    Protocol(String),
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BridgeError::BadUrl(text) => write!(f, "bad DJ bridge URL: {text}"),
            BridgeError::Unreachable(text) => write!(f, "DJ bridge unreachable: {text}"),
            BridgeError::Protocol(text) => write!(f, "unexpected DJ bridge answer: {text}"),
        }
    }
}

impl std::error::Error for BridgeError {}

/// What the bridge answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeResponse {
    /// Status code.
    pub status: StatusCode,
    /// The `content-type` header, if the bridge sent one.
    pub content_type: Option<HeaderValue>,
    /// The body bytes.
    pub body: Bytes,
}

impl BridgeResponse {
    /// Python's unhandled-exception response: status 500 with a text body.
    /// It is relayed without CORS headers (K20).
    pub fn is_text_500(&self) -> bool {
        self.status == StatusCode::INTERNAL_SERVER_ERROR
            && self
                .content_type
                .as_ref()
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.trim_start().starts_with("text/plain"))
    }

    /// The response the acquisition server sends for this bridge answer:
    /// `content-length`, then `content-type`, in Starlette's order.
    pub fn into_response(self) -> Response {
        let text_500 = self.is_text_500();
        let mut response = Response::new(Body::from(self.body.clone()));
        *response.status_mut() = self.status;
        let headers = response.headers_mut();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from(self.body.len()));
        if let Some(content_type) = self.content_type {
            headers.insert(header::CONTENT_TYPE, content_type);
        }
        if text_500 {
            response.extensions_mut().insert(SkipCors);
        }
        response
    }
}

/// HTTP client for the DJ bridge. Cheap to share behind an [`Arc`].
///
/// Every call opens its own connection: calls are rare, the bridge is on
/// loopback, and a pooled connection that uvicorn closed while idle would
/// turn into a spurious 500.
#[derive(Debug, Clone)]
pub struct BridgeClient {
    base: String,
    client: Client<HttpConnector, Full<Bytes>>,
}

impl BridgeClient {
    /// A client for the bridge at `base_url` (`http://host[:port]`, an
    /// optional trailing `/` is ignored).
    ///
    /// # Errors
    ///
    /// [`BridgeError::BadUrl`] when `base_url` is not a plain `http` origin.
    pub fn new(base_url: &str) -> Result<Self, BridgeError> {
        let base = base_url.trim().trim_end_matches('/').to_owned();
        let uri: http::Uri = base
            .parse()
            .map_err(|e| BridgeError::BadUrl(format!("{base_url:?}: {e}")))?;
        let plain_origin = uri.scheme_str() == Some("http")
            && uri.authority().is_some()
            && matches!(uri.path(), "" | "/")
            && uri.query().is_none();
        if !plain_origin {
            return Err(BridgeError::BadUrl(format!(
                "{base_url:?}: expected http://host[:port]"
            )));
        }
        let client = Client::builder(TokioExecutor::new())
            .pool_max_idle_per_host(0)
            .build_http();
        Ok(Self { base, client })
    }

    /// The client for `MCT_DJ_BRIDGE_URL`, or for [`DEFAULT_BRIDGE_URL`] when
    /// the variable is unset or unusable (which is logged).
    pub fn from_env() -> Self {
        let configured = std::env::var(BRIDGE_URL_ENV).ok();
        if let Some(url) = configured.as_deref().filter(|u| !u.trim().is_empty()) {
            match Self::new(url) {
                Ok(client) => return client,
                Err(error) => {
                    tracing::error!("{BRIDGE_URL_ENV}: {error}; using {DEFAULT_BRIDGE_URL}");
                }
            }
        }
        Self::new(DEFAULT_BRIDGE_URL).unwrap_or_else(|e| unreachable!("default URL: {e}"))
    }

    /// The client registered in `state`, registering [`Self::from_env`] on
    /// first use.
    pub fn for_state(state: &AppState) -> Arc<Self> {
        if let Some(client) = state.service::<Self>() {
            return client;
        }
        let client = Arc::new(Self::from_env());
        state.insert_service(Arc::clone(&client));
        client
    }

    /// The base URL (no trailing slash).
    pub fn base_url(&self) -> &str {
        &self.base
    }

    /// Send one request and read the whole response. No timeout.
    ///
    /// `path_and_query` is sent as given (`/api/v1/mesh?filename=a%20b`).
    ///
    /// # Errors
    ///
    /// [`BridgeError::Unreachable`] when no complete response arrived.
    pub async fn request(
        &self,
        method: Method,
        path_and_query: &str,
        content_type: Option<HeaderValue>,
        body: Bytes,
    ) -> Result<BridgeResponse, BridgeError> {
        let uri = format!("{}{}", self.base, path_and_query);
        let mut builder = http::Request::builder().method(method).uri(&uri);
        if let Some(content_type) = content_type {
            builder = builder.header(header::CONTENT_TYPE, content_type);
        }
        let request = builder
            .body(Full::new(body))
            .map_err(|e| BridgeError::Unreachable(format!("{uri}: {e}")))?;
        let response = self
            .client
            .request(request)
            .await
            .map_err(|e| BridgeError::Unreachable(format!("{uri}: {}", error_chain(&e))))?;
        let (parts, body) = response.into_parts();
        let body = body
            .collect()
            .await
            .map_err(|e| BridgeError::Unreachable(format!("{uri}: {}", error_chain(&e))))?
            .to_bytes();
        Ok(BridgeResponse {
            status: parts.status,
            content_type: parts.headers.get(header::CONTENT_TYPE).cloned(),
            body,
        })
    }
}

fn error_chain(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(inner) = source {
        text.push_str(": ");
        text.push_str(&inner.to_string());
        source = inner.source();
    }
    text
}

/// One call to the bridge on behalf of `state`: the scripted answer of a
/// `test-control` build if there is one, the real bridge otherwise.
///
/// # Errors
///
/// As [`BridgeClient::request`].
pub async fn call_bridge(
    state: &AppState,
    method: Method,
    path_and_query: &str,
    content_type: Option<HeaderValue>,
    body: Bytes,
) -> Result<BridgeResponse, BridgeError> {
    #[cfg(feature = "test-control")]
    if let Some(scripted) = stub::answer(state, &method, path_and_query).await {
        return scripted;
    }
    BridgeClient::for_state(state)
        .request(method, path_and_query, content_type, body)
        .await
}

// ---------------------------------------------------------------------------
// The proxied routes
// ---------------------------------------------------------------------------

/// Relay one request to the bridge (module documentation).
async fn proxy(State(state): State<AppState>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map_or_else(|| parts.uri.path().to_owned(), |pq| pq.as_str().to_owned());
    let content_type = parts.headers.get(header::CONTENT_TYPE).cloned();
    // Python reads the whole body before validating it; there is no limit.
    let body = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(body) => body,
        Err(error) => {
            tracing::error!("{} {path_and_query}: request body: {error}", parts.method);
            return internal_server_error();
        }
    };
    match call_bridge(
        &state,
        parts.method.clone(),
        &path_and_query,
        content_type,
        body,
    )
    .await
    {
        Ok(answer) => answer.into_response(),
        Err(error) => {
            tracing::error!("{} {path_and_query}: {error} (500)", parts.method);
            internal_server_error()
        }
    }
}

// ---------------------------------------------------------------------------
// Internal endpoints
// ---------------------------------------------------------------------------

/// What the json_parser detectors found in one session directory
/// (`POST /internal/session_insights`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionInsights {
    /// `false` when the detectors could not run (no sidecars yet, or an
    /// error): Python logs `Could not run diagnostics` and broadcasts nothing.
    pub found: bool,
    /// Number of trials in the session.
    pub n_trials: i64,
    /// Session-scope insights (`diagnose_session_issues`), in order.
    pub session: Vec<String>,
    /// Per-trial findings (`diagnose_sync_issues`), in order.
    pub per_trial: Vec<String>,
    /// The detector error text when `found` is `false`.
    pub error: Option<String>,
}

fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn parse_json(answer: &BridgeResponse, what: &str) -> Result<PyValue, BridgeError> {
    if answer.status != StatusCode::OK {
        return Err(BridgeError::Protocol(format!(
            "{what}: status {} ({})",
            answer.status.as_u16(),
            String::from_utf8_lossy(&answer.body[..answer.body.len().min(200)])
        )));
    }
    pyjson::loads_bytes(&answer.body)
        .map_err(|e| BridgeError::Protocol(format!("{what}: body is not JSON: {e:?}")))
}

fn string_list(value: Option<&PyValue>, what: &str) -> Result<Vec<String>, BridgeError> {
    let items = value
        .and_then(PyValue::as_list)
        .ok_or_else(|| BridgeError::Protocol(format!("{what}: not a list")))?;
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| BridgeError::Protocol(format!("{what}: not a list of strings")))
        })
        .collect()
}

/// Startup synchronisation of the SQLite database with DataJoint
/// (`recording_db.synchronize_to_datajoint`, run by the bridge).
///
/// A `test-control` build first consults `POST /__test/sync_dj`: `noop`
/// (the default there) returns `Ok` without a call, `raise` returns its text.
///
/// # Errors
///
/// The text Python would log after `Could not synchronize to datajoint: `:
/// the exception text the bridge reports, or why the bridge gave no answer.
pub async fn synchronize_to_datajoint(state: &AppState) -> Result<(), String> {
    #[cfg(feature = "test-control")]
    if let Some(overrides) = state.service::<crate::test_control::TestOverrides>() {
        use crate::test_control::SyncDjMode;
        let mode = overrides.sync_dj.lock().clone();
        match mode {
            SyncDjMode::Noop => return Ok(()),
            SyncDjMode::Raise { text, .. } => return Err(text),
            SyncDjMode::Real => {}
        }
    }
    let answer = call_bridge(
        state,
        Method::POST,
        "/internal/synchronize_to_datajoint",
        None,
        Bytes::new(),
    )
    .await
    .map_err(|e| e.to_string())?;
    let value = parse_json(&answer, "synchronize_to_datajoint").map_err(|e| e.to_string())?;
    if value.get("ok").and_then(PyValue::as_bool) == Some(true) {
        return Ok(());
    }
    Err(value.get("error").and_then(PyValue::as_str).map_or_else(
        || "the DJ bridge reported a failure".to_owned(),
        str::to_owned,
    ))
}

/// The `SessionSummaryReport` JSON for `session_dir`, serialized by the
/// bridge exactly as Python's `/health/session_summary` serializes it. The
/// caller relays the body; the 404 `No current session` is the caller's.
///
/// `generated_at` (ISO 8601) replaces the bridge's own clock, so a server
/// with an injected clock stamps the report itself.
///
/// # Errors
///
/// As [`BridgeClient::request`].
pub async fn session_summary(
    state: &AppState,
    session_dir: &str,
    generated_at: Option<&str>,
) -> Result<BridgeResponse, BridgeError> {
    let mut target = format!(
        "/internal/session_summary?session_dir={}",
        percent_encode(session_dir)
    );
    if let Some(stamp) = generated_at {
        target.push_str("&generated_at=");
        target.push_str(&percent_encode(stamp));
    }
    call_bridge(state, Method::GET, &target, None, Bytes::new()).await
}

/// Run the json_parser detectors over `session_dir` in the bridge
/// (`fa:_broadcast_new_session_insights`, detector half).
///
/// # Errors
///
/// [`BridgeError::Unreachable`], or [`BridgeError::Protocol`] when the answer
/// is not the documented object.
pub async fn session_insights(
    state: &AppState,
    session_dir: &str,
) -> Result<SessionInsights, BridgeError> {
    let request = PyValue::Dict(vec![(
        PyValue::from("session_dir"),
        PyValue::from(session_dir),
    )]);
    let body = wire::dumps(&request, Profile::Ws)
        .map_err(|e| BridgeError::Protocol(format!("session_dir is not serializable: {e}")))?;
    let answer = call_bridge(
        state,
        Method::POST,
        "/internal/session_insights",
        Some(HeaderValue::from_static(JSON)),
        Bytes::from(body),
    )
    .await?;
    let value = parse_json(&answer, "session_insights")?;
    let found = value
        .get("found")
        .and_then(PyValue::as_bool)
        .ok_or_else(|| BridgeError::Protocol("session_insights: no boolean 'found'".to_owned()))?;
    if !found {
        return Ok(SessionInsights {
            error: value
                .get("error")
                .and_then(PyValue::as_str)
                .map(str::to_owned),
            ..SessionInsights::default()
        });
    }
    Ok(SessionInsights {
        found,
        n_trials: value
            .get("n_trials")
            .and_then(PyValue::as_i64)
            .ok_or_else(|| {
                BridgeError::Protocol("session_insights: no integer 'n_trials'".to_owned())
            })?,
        session: string_list(value.get("session"), "session_insights.session")?,
        per_trial: string_list(value.get("per_trial"), "session_insights.per_trial")?,
        error: None,
    })
}

// ---------------------------------------------------------------------------
// Startup: working-directory contract and background sync (DV7)
// ---------------------------------------------------------------------------

/// How the startup synchronisation ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncOutcome {
    /// `synchronize_to_datajoint` returned.
    Synchronized,
    /// It failed; the text was logged after `Could not synchronize to datajoint: `.
    Failed(String),
    /// The server shut down before the bridge answered.
    Cancelled,
}

/// What the startup task found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupReport {
    /// `realpath("data/recordings.db")` in this process, if the file exists.
    pub db_realpath: Option<PathBuf>,
    /// The same path as the bridge resolved it, if the bridge answered.
    pub bridge_db_realpath: Option<String>,
    /// The synchronisation result.
    pub sync: SyncOutcome,
}

impl StartupReport {
    /// Both processes resolved `data/recordings.db` to the same file.
    pub fn same_database(&self) -> bool {
        match (&self.db_realpath, &self.bridge_db_realpath) {
            (Some(ours), Some(theirs)) => ours == Path::new(theirs),
            _ => false,
        }
    }
}

/// The start-up log line both processes print (plan §5.3). The bridge prints
/// the same `realpath=` field.
pub fn db_realpath_line(realpath: Option<&Path>) -> String {
    let cwd = std::env::current_dir().map_or_else(|_| "?".to_owned(), |p| p.display().to_string());
    match realpath {
        Some(path) => format!("recording database realpath={} (cwd={cwd})", path.display()),
        None => format!("recording database {RECORDING_DB} does not exist yet (cwd={cwd})"),
    }
}

fn bridge_wait_from_env() -> Duration {
    std::env::var(BRIDGE_WAIT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s >= 0.0)
        .map_or(DEFAULT_BRIDGE_WAIT, Duration::from_secs_f64)
}

/// Wait up to `wait` for the bridge's `/internal/health`; `None` on
/// cancellation or when the bridge never answered (the last error is logged).
async fn wait_for_bridge(
    state: &AppState,
    wait: Duration,
    cancel: &CancellationToken,
) -> Option<Result<PyValue, BridgeError>> {
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        let attempt = call_bridge(state, Method::GET, "/internal/health", None, Bytes::new())
            .await
            .and_then(|answer| parse_json(&answer, "health"));
        match attempt {
            Ok(value) => return Some(Ok(value)),
            Err(error) if tokio::time::Instant::now() >= deadline => return Some(Err(error)),
            Err(_) => {}
        }
        tokio::select! {
            () = cancel.cancelled() => return None,
            () = tokio::time::sleep(BRIDGE_POLL) => {}
        }
    }
}

/// The startup sequence (module documentation): wait for the bridge, log and
/// compare the database path, synchronise. Runs to completion in the
/// background; nothing in it can fail the server.
pub async fn startup(state: AppState, wait: Duration) -> StartupReport {
    let cancel = state.shutdown.clone();
    let health = wait_for_bridge(&state, wait, &cancel).await;
    let db_realpath = std::fs::canonicalize(RECORDING_DB).ok();
    tracing::info!("{}", db_realpath_line(db_realpath.as_deref()));
    let mut report = StartupReport {
        db_realpath,
        bridge_db_realpath: None,
        sync: SyncOutcome::Cancelled,
    };
    match health {
        None => return report,
        Some(Err(error)) => {
            // Python logs the exception of the failed connection the same way.
            let text = error.to_string();
            tracing::error!("Could not synchronize to datajoint: {text}");
            report.sync = SyncOutcome::Failed(text);
            return report;
        }
        Some(Ok(health)) => {
            report.bridge_db_realpath = health
                .get("db_realpath")
                .and_then(PyValue::as_str)
                .map(str::to_owned);
        }
    }
    // A scripted bridge (test-control) reports no path; a real one must agree.
    if report.bridge_db_realpath.is_some() && !report.same_database() {
        tracing::error!(
            "working-directory contract violated: this server uses {:?} but the DJ bridge uses {:?}; \
             both must run in the same directory (plan 5.3)",
            report.db_realpath,
            report.bridge_db_realpath
        );
    }
    report.sync = match synchronize_to_datajoint(&state).await {
        Ok(()) => {
            tracing::info!("synchronized the recording database with DataJoint");
            SyncOutcome::Synchronized
        }
        Err(text) => {
            tracing::error!("Could not synchronize to datajoint: {text}");
            SyncOutcome::Failed(text)
        }
    };
    report
}

/// Run [`startup`] in the background (DV7: Python blocks its startup on the
/// synchronisation; this server answers requests meanwhile). Call once, from
/// inside the runtime, after the database has been opened.
pub fn spawn_startup(state: &AppState) -> tokio::task::JoinHandle<StartupReport> {
    tokio::spawn(startup(state.clone(), bridge_wait_from_env()))
}

/// Arm [`startup`] from the environment: with `MCT_DJ_STARTUP_SYNC=1`, once
/// per process, when called inside a tokio runtime. The task uses its own
/// state (the bridge client from `MCT_DJ_BRIDGE_URL`) and ends with the
/// runtime.
fn arm_startup_from_env() {
    static ARMED: Once = Once::new();
    if std::env::var(STARTUP_SYNC_ENV).ok().as_deref() != Some("1") {
        return;
    }
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    ARMED.call_once(|| {
        let state = AppState::new();
        state.insert_service(Arc::new(BridgeClient::from_env()));
        runtime.spawn(startup(state, bridge_wait_from_env()));
    });
}

// ---------------------------------------------------------------------------
// Scripted bridge answers (test-control builds)
// ---------------------------------------------------------------------------

/// Positions in the scripted answer sequences of `POST /__test/bridge`.
///
/// The hook stores `{"<METHOD> <path>": answer}`, where `<path>` is the
/// bridge path without the query (`POST /api/v1/calibrate`,
/// `POST /internal/session_insights`). An answer is an object with
///
/// * `status` (default 200), `content_type` (default `application/json`),
/// * `body` (text) or `json` (any value, serialized compactly),
/// * `delay` (seconds to wait before answering),
/// * `unreachable: true` (the call fails as if the bridge were down),
///
/// or a list of such objects: call *n* gets entry *n*, and the last entry
/// repeats. Routes without an entry reach the real bridge.
#[cfg(feature = "test-control")]
#[derive(Debug, Default)]
pub struct StubCursor {
    calls: parking_lot::Mutex<std::collections::HashMap<String, usize>>,
}

#[cfg(feature = "test-control")]
mod stub {
    use super::{
        AppState, Arc, BridgeError, BridgeResponse, Bytes, Duration, HeaderValue, Method, Profile,
        PyValue, StatusCode, StubCursor, JSON,
    };
    use crate::test_control::TestOverrides;

    fn number(value: Option<&PyValue>) -> Option<f64> {
        let value = value?;
        value.as_f64().or_else(|| value.as_i64().map(|i| i as f64))
    }

    /// The scripted answer for this call, if one is stored.
    pub(super) async fn answer(
        state: &AppState,
        method: &Method,
        path_and_query: &str,
    ) -> Option<Result<BridgeResponse, BridgeError>> {
        let overrides = state.service::<TestOverrides>()?;
        let path = path_and_query.split('?').next().unwrap_or(path_and_query);
        let key = format!("{method} {path}");
        let scripted = TestOverrides::lookup(&overrides.bridge, &key)?;
        let entry = match scripted.as_list() {
            Some([]) => return None,
            Some(entries) => {
                let cursor = state.service::<StubCursor>().unwrap_or_else(|| {
                    let cursor = Arc::new(StubCursor::default());
                    state.insert_service(Arc::clone(&cursor));
                    cursor
                });
                let mut calls = cursor.calls.lock();
                let index = calls.entry(key.clone()).or_insert(0);
                let entry = entries[(*index).min(entries.len() - 1)].clone();
                *index += 1;
                entry
            }
            None => scripted,
        };
        if let Some(delay) = number(entry.get("delay")).filter(|d| d.is_finite() && *d > 0.0) {
            tokio::time::sleep(Duration::from_secs_f64(delay)).await;
        }
        if entry.get("unreachable").and_then(PyValue::as_bool) == Some(true) {
            return Some(Err(BridgeError::Unreachable(format!("{key}: scripted"))));
        }
        let status = entry
            .get("status")
            .and_then(PyValue::as_i64)
            .and_then(|s| u16::try_from(s).ok())
            .and_then(|s| StatusCode::from_u16(s).ok())
            .unwrap_or(StatusCode::OK);
        let content_type = entry
            .get("content_type")
            .and_then(PyValue::as_str)
            .unwrap_or(JSON);
        let body = match (
            entry.get("body").and_then(PyValue::as_str),
            entry.get("json"),
        ) {
            (Some(text), _) => text.to_owned(),
            (None, Some(value)) => match crate::wire::dumps(value, Profile::Ws) {
                Ok(text) => text,
                Err(error) => {
                    return Some(Err(BridgeError::Protocol(format!(
                        "{key}: scripted json: {error}"
                    ))))
                }
            },
            (None, None) => String::new(),
        };
        Some(Ok(BridgeResponse {
            status,
            content_type: HeaderValue::from_str(content_type).ok(),
            body: Bytes::from(body),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use axum::extract::{Request, State};
    use axum::response::Response;
    use axum::routing::{any, get};
    use axum::Router;
    use bytes::Bytes;
    use http::{header, HeaderValue, StatusCode};
    use parking_lot::Mutex;

    use super::*;
    use crate::app::test_support::{raw_request, simple, spawn, RawResponse};
    use crate::app::with_contract_layers;
    use crate::errors::json_ok;
    use crate::static_assets::test_support::fixture_json;

    /// One request as the fake bridge received it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Seen {
        method: String,
        target: String,
        content_type: Option<String>,
        origin: Option<String>,
        body: Vec<u8>,
    }

    /// What the fake bridge answers.
    #[derive(Debug, Clone)]
    struct Canned {
        status: u16,
        content_type: Option<String>,
        body: Vec<u8>,
        delay: Duration,
    }

    impl Canned {
        fn json(status: u16, body: &str) -> Self {
            Self {
                status,
                content_type: Some(JSON.to_owned()),
                body: body.as_bytes().to_vec(),
                delay: Duration::ZERO,
            }
        }

        fn text_500() -> Self {
            Self {
                status: 500,
                content_type: Some("text/plain; charset=utf-8".to_owned()),
                body: b"Internal Server Error".to_vec(),
                delay: Duration::ZERO,
            }
        }
    }

    type Script = Arc<dyn Fn(&Seen) -> Canned + Send + Sync>;

    #[derive(Clone)]
    struct FakeBridge {
        seen: Arc<Mutex<Vec<Seen>>>,
        script: Script,
    }

    async fn fake_handler(State(fake): State<FakeBridge>, request: Request) -> Response {
        let (parts, body) = request.into_parts();
        let header_text = |name: header::HeaderName| {
            parts
                .headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        };
        let seen = Seen {
            method: parts.method.to_string(),
            target: parts
                .uri
                .path_and_query()
                .map(|p| p.as_str().to_owned())
                .unwrap(),
            content_type: header_text(header::CONTENT_TYPE),
            origin: header_text(header::ORIGIN),
            body: axum::body::to_bytes(body, usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        };
        let canned = (fake.script)(&seen);
        fake.seen.lock().push(seen);
        if !canned.delay.is_zero() {
            tokio::time::sleep(canned.delay).await;
        }
        let mut response = Response::new(Body::from(canned.body));
        *response.status_mut() = StatusCode::from_u16(canned.status).unwrap();
        if let Some(content_type) = canned.content_type {
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_str(&content_type).unwrap(),
            );
        }
        response
    }

    /// A stand-in for the Python bridge on an ephemeral loopback port.
    async fn fake_bridge(script: Script) -> (SocketAddr, Arc<Mutex<Vec<Seen>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let fake = FakeBridge {
            seen: Arc::clone(&seen),
            script,
        };
        let app = Router::new().fallback(any(fake_handler)).with_state(fake);
        (spawn(app).await, seen)
    }

    /// A loopback port nothing listens on.
    async fn closed_port() -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr
    }

    fn state_for(bridge: SocketAddr) -> AppState {
        let state = AppState::new();
        state.insert_service(Arc::new(
            BridgeClient::new(&format!("http://{bridge}")).unwrap(),
        ));
        state
    }

    async fn recording_status(State(state): State<AppState>) -> Response {
        json_ok(
            &PyValue::from(state.recording_status().as_str()),
            Profile::RestJsonable,
        )
    }

    /// The proxy routes plus a local status route, behind the contract layers.
    fn app(state: &AppState) -> Router {
        let router = router().route("/api/v1/recording_status", get(recording_status));
        with_contract_layers(router, state.clone())
    }

    fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    fn without_date(response: &RawResponse) -> Vec<(String, String)> {
        response
            .headers
            .iter()
            .filter(|(k, _)| k != "date")
            .cloned()
            .collect()
    }

    #[test]
    fn route_table_lists_the_five_proxied_routes() {
        for (method, path) in PROXIED {
            let info = crate::app::route_info(&method.parse().unwrap(), path)
                .unwrap_or_else(|| panic!("{method} {path} is not in the route table"));
            assert!(info.effective, "{method} {path}");
        }
    }

    #[test]
    fn client_accepts_only_plain_http_origins() {
        assert_eq!(
            BridgeClient::new("http://127.0.0.1:8010/")
                .unwrap()
                .base_url(),
            "http://127.0.0.1:8010"
        );
        for bad in [
            "127.0.0.1:8010",
            "https://127.0.0.1:8010",
            "http://h/x",
            "http://h/?a=1",
            "",
        ] {
            assert!(
                matches!(BridgeClient::new(bad), Err(BridgeError::BadUrl(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn query_values_are_percent_encoded() {
        assert_eq!(
            percent_encode("data/p 1/2026&x=Zoë"),
            "data%2Fp%201%2F2026%26x%3DZo%C3%AB"
        );
        assert_eq!(percent_encode("aZ09-._~"), "aZ09-._~");
    }

    /// Method, raw query, body and content-type go upstream unchanged; the
    /// status, content-type and body come back unchanged, in Starlette's
    /// header order, with CORS added by the contract layer.
    #[tokio::test]
    async fn forwards_and_relays_bytes() {
        let (bridge, seen) = fake_bridge(Arc::new(|seen: &Seen| {
            if seen.method == "POST" {
                Canned::json(200, "{}")
            } else {
                Canned::json(200, r#"{"ids":[0],"meshes":"Zoë"}"#)
            }
        }))
        .await;
        let state = state_for(bridge);
        let addr = spawn(app(&state)).await;

        let body = r#"{"participant":"Zoë","filename":"data/p1/20260307/calib"}"#;
        let got = raw_request(
            addr,
            "POST",
            "/api/v1/calibrate?charuco_flag=yes&x=a%20b",
            &headers(&[
                ("Host", "testserver"),
                ("Origin", "http://localhost:3000"),
                ("Content-Type", "application/json"),
            ]),
            body.as_bytes(),
        )
        .await;
        assert_eq!(got.status, 200);
        assert_eq!(got.body, b"{}");
        assert_eq!(
            without_date(&got),
            headers(&[
                ("server", "uvicorn"),
                ("content-length", "2"),
                ("content-type", "application/json"),
                ("access-control-allow-origin", "http://localhost:3000"),
                ("access-control-allow-credentials", "true"),
                ("vary", "Origin"),
            ])
        );

        let got = simple(addr, "GET", "/api/v1/smpl?filename=walk&model=smpl", None).await;
        assert_eq!(got.status, 200);
        assert_eq!(got.text(), r#"{"ids":[0],"meshes":"Zoë"}"#);
        assert_eq!(got.header("content-length"), Some("27"));

        let seen = seen.lock().clone();
        assert_eq!(
            seen,
            vec![
                Seen {
                    method: "POST".to_owned(),
                    target: "/api/v1/calibrate?charuco_flag=yes&x=a%20b".to_owned(),
                    content_type: Some("application/json".to_owned()),
                    origin: None,
                    body: body.as_bytes().to_vec(),
                },
                Seen {
                    method: "GET".to_owned(),
                    target: "/api/v1/smpl?filename=walk&model=smpl".to_owned(),
                    content_type: None,
                    origin: None,
                    body: Vec::new(),
                },
            ]
        );
    }

    /// K20: an upstream text 500 is relayed without CORS headers; any other
    /// upstream answer (here the 10422 envelope and a JSON 500) gets them.
    #[tokio::test]
    async fn upstream_text_500_has_no_cors() {
        let envelope = r#"{"status_code":10422,"message":"1 validation error","data":null}"#;
        let (bridge, _seen) = fake_bridge(Arc::new(move |seen: &Seen| {
            if seen.target.starts_with("/api/v1/mesh") {
                Canned::text_500()
            } else if seen.target.starts_with("/api/v1/smpl_trials") {
                Canned::json(500, r#"{"detail":"x"}"#)
            } else {
                Canned::json(422, envelope)
            }
        }))
        .await;
        let state = state_for(bridge);
        let addr = spawn(app(&state)).await;
        let origin = Some("http://localhost:3000");

        let got = simple(addr, "GET", "/api/v1/mesh?filename=walk", origin).await;
        assert_eq!(got.status, 500);
        assert_eq!(got.text(), "Internal Server Error");
        assert_eq!(
            without_date(&got),
            headers(&[
                ("server", "uvicorn"),
                ("content-length", "21"),
                ("content-type", "text/plain; charset=utf-8"),
            ])
        );

        let got = simple(addr, "GET", "/api/v1/smpl_trials", origin).await;
        assert_eq!(got.status, 500);
        assert_eq!(got.header("access-control-allow-origin"), origin);

        let got = simple(addr, "POST", "/api/v1/process_session", origin).await;
        assert_eq!(got.status, 422);
        assert_eq!(got.text(), envelope);
        assert_eq!(got.header("access-control-allow-origin"), origin);
        assert_eq!(got.header("vary"), Some("Origin"));
    }

    fn transcript_headers(value: &serde_json::Value) -> Vec<(String, String)> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                (
                    h[0].as_str().unwrap().to_owned(),
                    h[1].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    }

    /// The repository root, which the transcripts record as `<repo>` (the
    /// `repo_root` normaliser of `fixtures/api/MANIFEST.json`; it occurs in
    /// the source location of 10422 messages only).
    fn repo_root() -> String {
        std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."))
            .unwrap()
            .display()
            .to_string()
    }

    fn is_proxied(method: &str, target: &str) -> bool {
        let path = target.split('?').next().unwrap();
        PROXIED.iter().any(|(m, p)| *m == method && *p == path)
    }

    /// Replay every proxied exchange of a golden transcript through the
    /// proxy and compare the response byte for byte, headers in wire order.
    /// Returns the number of exchanges replayed.
    async fn replay_transcript(name: &str, addr: SocketAddr) -> usize {
        let transcript = fixture_json(&format!("api/transcripts/{name}.json"));
        let mut replayed = 0;
        for event in transcript["events"].as_array().unwrap() {
            if event["kind"] != "http" {
                continue;
            }
            let request = &event["request"];
            let method = request["method"].as_str().unwrap();
            let target = request["target"].as_str().unwrap();
            if !is_proxied(method, target) {
                continue;
            }
            let step = event["step"].as_u64().unwrap();
            let body = request["body"].as_str().unwrap_or("");
            let got = raw_request(
                addr,
                method,
                target,
                &transcript_headers(&request["headers"]),
                body.as_bytes(),
            )
            .await;
            let expected = &event["response"];
            assert_eq!(
                u64::from(got.status),
                expected["status"].as_u64().unwrap(),
                "{name} step {step} {method} {target}"
            );
            let got_headers: Vec<(String, String)> = got
                .headers
                .iter()
                .map(|(k, v)| {
                    if k == "date" {
                        (k.clone(), "<date>".to_owned())
                    } else {
                        (k.clone(), v.clone())
                    }
                })
                .collect();
            let expected_body = expected["body"].as_str().unwrap();
            // The recorded content-length counts the oracle's real repository
            // path, the recorded body has `<repo>` in its place.
            let expected_headers: Vec<(String, String)> = transcript_headers(&expected["headers"])
                .into_iter()
                .map(|(k, v)| {
                    if k == "content-length" && expected_body.contains("<repo>") {
                        (k, got.body.len().to_string())
                    } else {
                        (k, v)
                    }
                })
                .collect();
            assert_eq!(
                got_headers, expected_headers,
                "{name} step {step}: headers (wire order)"
            );
            assert_eq!(
                got.text().replace(&repo_root(), "<repo>"),
                expected_body,
                "{name} step {step}: body"
            );
            replayed += 1;
        }
        replayed
    }

    /// A fake bridge that answers each proxied request of `name` with the
    /// status, content-type and body the Python oracle produced for it (what
    /// the real bridge returns; `tests/acquisition/test_dj_bridge.py` checks
    /// that against the real bridge).
    async fn transcript_bridge(name: &str) -> (SocketAddr, Arc<Mutex<Vec<Seen>>>) {
        let transcript = fixture_json(&format!("api/transcripts/{name}.json"));
        let mut answers: Vec<(String, String, Vec<u8>, Canned)> = Vec::new();
        for event in transcript["events"].as_array().unwrap() {
            if event["kind"] != "http" {
                continue;
            }
            let request = &event["request"];
            let (method, target) = (
                request["method"].as_str().unwrap(),
                request["target"].as_str().unwrap(),
            );
            if !is_proxied(method, target) {
                continue;
            }
            let response = &event["response"];
            let content_type = transcript_headers(&response["headers"])
                .into_iter()
                .find(|(k, _)| k == "content-type")
                .map(|(_, v)| v);
            answers.push((
                method.to_owned(),
                target.to_owned(),
                request["body"].as_str().unwrap_or("").as_bytes().to_vec(),
                Canned {
                    status: u16::try_from(response["status"].as_u64().unwrap()).unwrap(),
                    content_type,
                    body: response["body"]
                        .as_str()
                        .unwrap()
                        .replace("<repo>", &repo_root())
                        .into_bytes(),
                    delay: Duration::ZERO,
                },
            ));
        }
        fake_bridge(Arc::new(move |seen: &Seen| {
            answers
                .iter()
                .find(|(m, t, b, _)| *m == seen.method && *t == seen.target && *b == seen.body)
                .map(|(_, _, _, canned)| canned.clone())
                .unwrap_or_else(|| {
                    panic!("the proxy sent a request the transcript does not contain: {seen:?}")
                })
        }))
        .await
    }

    /// Golden transcripts through the proxy, bridge answers as the oracle
    /// produced them: 200s, 10422 envelopes and DataJoint-error text 500s.
    #[tokio::test]
    async fn golden_transcripts_with_a_stubbed_bridge() {
        for (name, exchanges) in [
            ("dj_stubbed", 16),
            ("dj_errors", 5),
            ("dv10_dj_reads_slow", 4),
        ] {
            let (bridge, seen) = transcript_bridge(name).await;
            let state = state_for(bridge);
            let addr = spawn(app(&state)).await;
            assert_eq!(replay_transcript(name, addr).await, exchanges, "{name}");
            let seen = seen.lock();
            assert_eq!(
                seen.len(),
                exchanges,
                "{name}: one upstream call per request"
            );
            assert!(
                seen.iter().all(|s| s.origin.is_none()),
                "{name}: Origin is not forwarded"
            );
        }
    }

    /// `dj_unreachable`: with nothing listening at the bridge address the
    /// five routes answer exactly as Python does with DataJoint unreachable.
    #[tokio::test]
    async fn golden_transcript_with_an_unreachable_bridge() {
        let state = state_for(closed_port().await);
        let addr = spawn(app(&state)).await;
        assert_eq!(replay_transcript("dj_unreachable", addr).await, 5);
    }

    /// Round 3: a slow proxied `/process_session` never blocks the reactor.
    /// The runtime has a single thread, so any blocking in the proxy would
    /// stall the status read and the internal call issued meanwhile.
    #[test]
    fn slow_process_session_does_not_block_the_reactor() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            const SLOW: Duration = Duration::from_millis(1500);
            let (bridge, _seen) = fake_bridge(Arc::new(|seen: &Seen| {
                if seen.target == "/api/v1/process_session" {
                    Canned {
                        delay: SLOW,
                        ..Canned::json(200, "{}")
                    }
                } else if seen.target == "/internal/session_insights" {
                    Canned::json(
                        200,
                        r#"{"found":true,"n_trials":1,"session":[],"per_trial":["x"],"error":null}"#,
                    )
                } else {
                    Canned::text_500()
                }
            }))
            .await;
            let state = state_for(bridge);
            state.set_status_silently("Recording");
            let addr = spawn(app(&state)).await;

            let started = Instant::now();
            let slow = tokio::spawn(async move {
                let got = raw_request(
                    addr,
                    "POST",
                    "/api/v1/process_session",
                    &headers(&[("Host", "testserver"), ("Content-Type", "application/json")]),
                    br#"{"participant_name":"p0","session_date":"2026-03-06","video_project":"CUET"}"#,
                )
                .await;
                (got, started.elapsed())
            });
            tokio::time::sleep(Duration::from_millis(200)).await;
            assert!(!slow.is_finished());

            let before = Instant::now();
            let status = simple(addr, "GET", "/api/v1/recording_status", None).await;
            let insights = session_insights(&state, "data/p1/20260307").await.unwrap();
            let fast = before.elapsed();
            assert_eq!(status.status, 200);
            assert_eq!(status.text(), "\"Recording\"");
            assert_eq!(insights.per_trial, ["x"]);
            assert!(fast < Duration::from_millis(500), "answers took {fast:?}");
            assert!(!slow.is_finished(), "the slow request is still in flight");

            let (got, took) = slow.await.unwrap();
            assert_eq!(got.status, 200);
            assert_eq!(got.body, b"{}");
            assert!(took >= SLOW, "relayed only after the bridge answered ({took:?})");
        });
    }

    #[tokio::test]
    async fn internal_synchronize_reports_the_python_error_text() {
        let (bridge, seen) = fake_bridge(Arc::new(|_seen: &Seen| {
            Canned::json(200, r#"{"ok":true,"error":null}"#)
        }))
        .await;
        assert_eq!(synchronize_to_datajoint(&state_for(bridge)).await, Ok(()));
        assert_eq!(seen.lock()[0].target, "/internal/synchronize_to_datajoint");
        assert_eq!(seen.lock()[0].method, "POST");

        let (bridge, _seen) = fake_bridge(Arc::new(|_seen: &Seen| {
            Canned::json(
                200,
                r#"{"ok":false,"error":"DataJoint disabled in rust_acquisition test context"}"#,
            )
        }))
        .await;
        assert_eq!(
            synchronize_to_datajoint(&state_for(bridge)).await,
            Err("DataJoint disabled in rust_acquisition test context".to_owned())
        );

        let error = synchronize_to_datajoint(&state_for(closed_port().await))
            .await
            .unwrap_err();
        assert!(error.starts_with("DJ bridge unreachable: "), "{error}");
    }

    #[tokio::test]
    async fn internal_session_summary_relays_the_bridge_body() {
        let report = r#"{"n_trials":0,"insights":[],"recommendations":[],"trial_findings":[],"session_header":"Session: p1 — 2026-03-07 (no trials yet)","generated_at":"2026-03-07T20:05:09Z"}"#;
        let (bridge, seen) =
            fake_bridge(Arc::new(move |_seen: &Seen| Canned::json(200, report))).await;
        let state = state_for(bridge);
        let answer = session_summary(
            &state,
            "data/p 1/20260307",
            Some("2026-03-07T20:05:09+00:00"),
        )
        .await
        .unwrap();
        assert_eq!(answer.status, StatusCode::OK);
        assert_eq!(answer.body, Bytes::from(report));
        assert_eq!(
            seen.lock()[0].target,
            "/internal/session_summary?session_dir=data%2Fp%201%2F20260307&generated_at=2026-03-07T20%3A05%3A09%2B00%3A00"
        );
        let answer = session_summary(&state, "data/p1/20260307", None)
            .await
            .unwrap();
        assert_eq!(answer.body, Bytes::from(report));
        assert_eq!(
            seen.lock()[1].target,
            "/internal/session_summary?session_dir=data%2Fp1%2F20260307"
        );
    }

    #[tokio::test]
    async fn internal_session_insights_parses_and_rejects() {
        let (bridge, seen) = fake_bridge(Arc::new(|seen: &Seen| {
            let body = String::from_utf8(seen.body.clone()).unwrap();
            if body.contains("empty") {
                Canned::json(
                    200,
                    r#"{"found":false,"n_trials":0,"session":[],"per_trial":[],"error":"No JSON files found in data/empty"}"#,
                )
            } else if body.contains("broken") {
                Canned::json(200, r#"{"found":true,"n_trials":"two","session":[],"per_trial":[]}"#)
            } else if body.contains("down") {
                Canned::text_500()
            } else {
                Canned::json(
                    200,
                    r#"{"found":true,"n_trials":2,"session":["Camera 2 drifts"],"per_trial":["Repeat offender cameras: cam 20000002: 1/1 trials","Per-camera drift frequency:\n    cam 20000002: 1 / 1 drift trials"],"error":null}"#,
                )
            }
        }))
        .await;
        let state = state_for(bridge);

        let insights = session_insights(&state, "data/Zoë/20260307").await.unwrap();
        assert_eq!(
            insights,
            SessionInsights {
                found: true,
                n_trials: 2,
                session: vec!["Camera 2 drifts".to_owned()],
                per_trial: vec![
                    "Repeat offender cameras: cam 20000002: 1/1 trials".to_owned(),
                    "Per-camera drift frequency:\n    cam 20000002: 1 / 1 drift trials".to_owned(),
                ],
                error: None,
            }
        );
        {
            let seen = seen.lock();
            assert_eq!(seen[0].method, "POST");
            assert_eq!(seen[0].target, "/internal/session_insights");
            assert_eq!(seen[0].content_type.as_deref(), Some("application/json"));
            assert_eq!(
                String::from_utf8(seen[0].body.clone()).unwrap(),
                r#"{"session_dir":"data/Zoë/20260307"}"#
            );
        }

        let empty = session_insights(&state, "data/empty").await.unwrap();
        assert!(!empty.found);
        assert_eq!(
            empty.error.as_deref(),
            Some("No JSON files found in data/empty")
        );
        assert!(empty.session.is_empty() && empty.per_trial.is_empty());

        assert!(matches!(
            session_insights(&state, "broken").await,
            Err(BridgeError::Protocol(_))
        ));
        assert!(matches!(
            session_insights(&state, "down").await,
            Err(BridgeError::Protocol(_))
        ));
        assert!(matches!(
            session_insights(&state_for(closed_port().await), "x").await,
            Err(BridgeError::Unreachable(_))
        ));
    }

    /// DV7: the startup task runs in the background, waits for a bridge that
    /// comes up later, and reports a failed sync without failing anything.
    #[tokio::test]
    async fn startup_waits_for_the_bridge_and_reports_the_sync() {
        // Reserve an address, start the task, then bring the bridge up.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let state = state_for(addr);
        let task = tokio::spawn(startup(state.clone(), Duration::from_secs(20)));
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(!task.is_finished(), "the task waits for the bridge");

        let seen = Arc::new(Mutex::new(Vec::new()));
        let fake = FakeBridge {
            seen: Arc::clone(&seen),
            script: Arc::new(|seen: &Seen| {
                if seen.target == "/internal/health" {
                    Canned::json(
                        200,
                        r#"{"status":"ok","db_realpath":"/elsewhere/data/recordings.db"}"#,
                    )
                } else {
                    Canned::json(
                        200,
                        r#"{"ok":false,"error":"DataJoint disabled in rust_acquisition test context"}"#,
                    )
                }
            }),
        };
        let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
        let bridge = Router::new().fallback(any(fake_handler)).with_state(fake);
        tokio::spawn(async move { axum::serve(listener, bridge).await.unwrap() });

        let report = task.await.unwrap();
        assert_eq!(
            report.sync,
            SyncOutcome::Failed("DataJoint disabled in rust_acquisition test context".to_owned())
        );
        assert_eq!(
            report.bridge_db_realpath.as_deref(),
            Some("/elsewhere/data/recordings.db")
        );
        assert!(!report.same_database());
        let targets: Vec<String> = seen.lock().iter().map(|s| s.target.clone()).collect();
        assert_eq!(
            targets,
            ["/internal/health", "/internal/synchronize_to_datajoint"]
        );
    }

    #[tokio::test]
    async fn startup_gives_up_on_a_missing_bridge_and_stops_on_shutdown() {
        let state = state_for(closed_port().await);
        let report = startup(state, Duration::from_millis(300)).await;
        match report.sync {
            SyncOutcome::Failed(text) => {
                assert!(text.starts_with("DJ bridge unreachable: "), "{text}")
            }
            other => panic!("unexpected outcome {other:?}"),
        }

        let state = state_for(closed_port().await);
        let task = tokio::spawn(startup(state.clone(), Duration::from_secs(60)));
        tokio::time::sleep(Duration::from_millis(100)).await;
        state.shutdown.cancel();
        let report = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("cancellation ends the wait")
            .unwrap();
        assert_eq!(report.sync, SyncOutcome::Cancelled);
    }

    #[test]
    fn db_realpath_line_names_the_path_both_processes_log() {
        let line = db_realpath_line(Some(Path::new("/x/data/recordings.db")));
        assert!(
            line.starts_with("recording database realpath=/x/data/recordings.db (cwd="),
            "{line}"
        );
        assert!(db_realpath_line(None).contains("does not exist yet"));
    }

    #[cfg(feature = "test-control")]
    #[tokio::test]
    async fn test_control_scripts_replace_the_bridge() {
        use crate::test_control::{prepare, SyncDjMode, TestOverrides};

        // No bridge is listening: only scripted routes can answer.
        let state = prepare(state_for(closed_port().await), None, 0);
        let overrides = state.service::<TestOverrides>().unwrap();
        let script = r#"{
            "POST /api/v1/calibrate": {"status": 200, "content_type": "application/json", "body": "{}"},
            "GET /api/v1/mesh": {"status": 500, "content_type": "text/plain; charset=utf-8", "body": "Internal Server Error"},
            "GET /api/v1/smpl": {"unreachable": true},
            "POST /api/v1/process_session": {"json": {}, "delay": 0.2},
            "POST /internal/session_insights": [
                {"json": {"found": false, "n_trials": 0, "session": [], "per_trial": [], "error": "none yet"}},
                {"json": {"found": true, "n_trials": 1, "session": [], "per_trial": ["a"], "error": null}}
            ]
        }"#;
        let PyValue::Dict(entries) = pyjson::loads(script).unwrap() else {
            panic!("script is an object")
        };
        *overrides.bridge.lock() = entries;
        let addr = spawn(app(&state)).await;
        let origin = Some("http://localhost:3000");

        let got = simple(addr, "POST", "/api/v1/calibrate?charuco_flag=true", origin).await;
        assert_eq!((got.status, got.text().as_str()), (200, "{}"));
        assert_eq!(got.header("access-control-allow-origin"), origin);

        let got = simple(addr, "GET", "/api/v1/mesh?filename=walk", origin).await;
        assert_eq!(
            (got.status, got.text().as_str()),
            (500, "Internal Server Error")
        );
        assert_eq!(got.header("access-control-allow-origin"), None);

        let got = simple(addr, "GET", "/api/v1/smpl?filename=walk", origin).await;
        assert_eq!(
            (got.status, got.text().as_str()),
            (500, "Internal Server Error")
        );

        // Unscripted route: the (absent) real bridge.
        let got = simple(addr, "GET", "/api/v1/smpl_trials", origin).await;
        assert_eq!(got.status, 500);

        let before = Instant::now();
        let got = simple(addr, "POST", "/api/v1/process_session", origin).await;
        assert_eq!((got.status, got.text().as_str()), (200, "{}"));
        assert!(before.elapsed() >= Duration::from_millis(200));

        // A list is a sequence; its last entry repeats.
        assert!(!session_insights(&state, "d").await.unwrap().found);
        assert_eq!(
            session_insights(&state, "d").await.unwrap().per_trial,
            ["a"]
        );
        assert_eq!(
            session_insights(&state, "d").await.unwrap().per_trial,
            ["a"]
        );

        // sync_dj: noop by default, raise returns its text, real calls the bridge.
        assert_eq!(synchronize_to_datajoint(&state).await, Ok(()));
        *overrides.sync_dj.lock() = SyncDjMode::Raise {
            class: "RuntimeError".to_owned(),
            text: "db down".to_owned(),
        };
        assert_eq!(
            synchronize_to_datajoint(&state).await,
            Err("db down".to_owned())
        );
        *overrides.sync_dj.lock() = SyncDjMode::Real;
        assert!(synchronize_to_datajoint(&state).await.is_err());
    }

    /// The Rust half of the two-process working-directory test in
    /// `tests/acquisition/test_dj_bridge.py`, which runs this test binary in a
    /// scratch root as "the acquisition server".
    ///
    /// In the current directory it opens (and creates) `data/recordings.db`
    /// through `recdb`, adds the rows of `MCT_WP46_ROWS` (JSON list of
    /// `{participant, date, filename, comment}` with relative file names),
    /// serves the proxy and a status route on an ephemeral port with a
    /// single-threaded runtime, runs the startup task against
    /// `MCT_DJ_BRIDGE_URL`, prints what it did as `MCT_WP46 <key> <value>`
    /// lines and serves until its standard input closes.
    #[test]
    #[ignore = "helper process of tests/acquisition/test_dj_bridge.py (needs MCT_WP46_SERVER=1)"]
    fn cwd_contract_server() {
        use std::io::{Read, Write};

        assert_eq!(
            std::env::var("MCT_WP46_SERVER").as_deref(),
            Ok("1"),
            "run by tests/acquisition/test_dj_bridge.py"
        );
        fn say(key: &str, value: &str) {
            println!("MCT_WP46 {key} {value}");
            std::io::stdout().flush().unwrap();
        }

        let db = recdb::store::RecDb::open(RECORDING_DB).expect("open data/recordings.db");
        let rows = serde_json::from_str::<serde_json::Value>(
            &std::env::var("MCT_WP46_ROWS").unwrap_or_else(|_| "[]".to_owned()),
        )
        .expect("MCT_WP46_ROWS is JSON");
        for row in rows.as_array().expect("a list of rows") {
            let text = |key: &str| {
                row[key]
                    .as_str()
                    .unwrap_or_else(|| panic!("row.{key}"))
                    .to_owned()
            };
            let date = chrono::NaiveDate::parse_from_str(&text("date"), "%Y-%m-%d").unwrap();
            let filename = text("filename");
            let session_path = Path::new(&filename).parent().unwrap().display().to_string();
            db.add_recording(recdb::models::NewRecording {
                participant_name: text("participant"),
                session_date: date,
                session_path,
                filename,
                recording_timestamp: date.and_hms_opt(14, 5, 10).unwrap(),
                config_file: Some("rig2.yaml".to_owned()),
                comment: Some(text("comment")),
                should_process: true,
                timestamp_spread: Some(0.05),
                duration: Some(1.0),
            })
            .expect("add_recording");
        }
        say("rows", &rows.as_array().unwrap().len().to_string());
        let realpath = db.realpath().expect("realpath of the database");
        say("log", &db_realpath_line(Some(&realpath)));

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let state = AppState::new();
            state.insert_service(Arc::new(BridgeClient::from_env()));
            state.set_status_silently("Recording");
            let addr = spawn(app(&state)).await;
            say("listening", &addr.port().to_string());

            let report = spawn_startup(&state).await.unwrap();
            say(
                "bridge_db_realpath",
                report.bridge_db_realpath.as_deref().unwrap_or("-"),
            );
            say("same_database", &report.same_database().to_string());
            match &report.sync {
                SyncOutcome::Synchronized => say("sync", "ok"),
                SyncOutcome::Failed(text) => {
                    say(
                        "sync",
                        &format!("Could not synchronize to datajoint: {text}"),
                    );
                }
                SyncOutcome::Cancelled => say("sync", "cancelled"),
            }

            // Serve until the parent closes our stdin.
            tokio::task::spawn_blocking(|| {
                let mut sink = Vec::new();
                let _ = std::io::stdin().read_to_end(&mut sink);
            })
            .await
            .unwrap();
        });
        drop(db);
    }
}
