//! Router assembly and the HTTP contract around it (plan §7.10, §8 L0).
//!
//! The Python server is uvicorn → `ServerErrorMiddleware` → `CORSMiddleware`
//! → Starlette's router. Each layer leaves visible traces (header order, the
//! 404/405/307 bodies, which responses carry CORS headers), so the same four
//! layers are rebuilt here around the axum router:
//!
//! | Layer (outermost first) | Python | What it fixes |
//! |---|---|---|
//! | [`uvicorn_layer`] | uvicorn | `date`, `server: uvicorn` first; empty body for `HEAD` |
//! | [`server_error_layer`] | `ServerErrorMiddleware` | a panic becomes the K20 text 500, without CORS |
//! | [`crate::cors::middleware`] | `CORSMiddleware` | preflights, `access-control-*`, `vary: Origin` |
//! | [`starlette_router_layer`] | `Router.app` | 404, 405 + `allow`, the trailing-slash 307, WebSocket 403 |
//!
//! Routing decisions are made from [`ROUTES`], the route table of the Python
//! application in registration order (first registration wins, K17), not from
//! whatever handlers happen to be registered: a request the Python server
//! would refuse is refused identically here, and a route of the table whose
//! handler has not been merged yet answers `501` rather than a misleading 404.

use std::net::{Ipv4Addr, SocketAddr};
use std::panic::AssertUnwindSafe;

use axum::extract::Request;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use futures_util::FutureExt;
use http::header::{self, HeaderMap, HeaderValue};
use http::{Method, StatusCode};

use crate::errors::{self, ApiError, SkipCors};
use crate::state::AppState;
use crate::wire::Profile;
use crate::{cors, routes, static_assets};

/// The production port. Bound **only** when `MCT_PRODUCTION=1` (plan §9).
pub const PRODUCTION_PORT: u16 = 8000;
/// The port of every non-production run.
pub const TEST_PORT: u16 = 8001;

/// The address to listen on: `0.0.0.0:8000` with `MCT_PRODUCTION=1` and
/// `0.0.0.0:8001` otherwise, or the port of `MCT_TEST_PORT` (0: any free
/// port). No value of it reaches 8000 without the production flag.
///
/// # Errors
///
/// `test_port` is not a port, is 8000, or is set in production.
pub fn bind_address(production: bool, test_port: Option<&str>) -> Result<SocketAddr, String> {
    let port = match (production, test_port) {
        (true, None) => PRODUCTION_PORT,
        (false, None) => TEST_PORT,
        (true, Some(_)) => return Err("MCT_TEST_PORT is set with MCT_PRODUCTION=1".to_owned()),
        (false, Some(text)) => text
            .parse()
            .ok()
            .filter(|port| *port != PRODUCTION_PORT)
            .ok_or_else(|| format!("MCT_TEST_PORT={text:?} is not a port other than 8000"))?,
    };
    Ok(SocketAddr::new(std::net::IpAddr::V4(Ipv4Addr::UNSPECIFIED), port))
}

/// `true` iff the environment value of `MCT_PRODUCTION` is exactly `1`.
pub fn is_production(mct_production: Option<&str>) -> bool {
    mct_production == Some("1")
}

/// HTTP route or WebSocket route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteKind {
    /// `Route` / `APIRoute`.
    Http,
    /// `APIWebSocketRoute`.
    WebSocket,
}

/// One registration of the Python application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteInfo {
    /// Position in the router's list (matching order).
    pub order: usize,
    /// HTTP or WebSocket.
    pub kind: RouteKind,
    /// Methods (empty for WebSocket routes).
    pub methods: &'static [&'static str],
    /// Path template (`{name}` matches one path segment).
    pub path: &'static str,
    /// The Python handler's function name (appears in 422 messages).
    pub handler: &'static str,
    /// The handler's line in `fastapi.py` (appears in 422 messages); 0 for
    /// FastAPI's own document routes.
    pub line: u32,
    /// The serialization profile of the response (plan §7.10).
    pub profile: Option<Profile>,
    /// `false` for a registration shadowed by an earlier one (K17).
    pub effective: bool,
}

#[allow(clippy::too_many_arguments)]
const fn route(
    order: usize,
    kind: RouteKind,
    methods: &'static [&'static str],
    path: &'static str,
    handler: &'static str,
    line: u32,
    profile: Option<Profile>,
    effective: bool,
) -> RouteInfo {
    RouteInfo {
        order,
        kind,
        methods,
        path,
        handler,
        line,
        profile,
        effective,
    }
}

/// The route table of `multi_camera.backend.fastapi`, in registration order.
/// Checked against `fixtures/golden/routes.json` by the L0 test.
pub static ROUTES: [RouteInfo; 47] = [
    route(
        0,
        RouteKind::Http,
        &["GET", "HEAD"],
        "/openapi.json",
        "openapi",
        0,
        None,
        true,
    ),
    route(
        1,
        RouteKind::Http,
        &["GET", "HEAD"],
        "/docs",
        "swagger_ui_html",
        0,
        None,
        true,
    ),
    route(
        2,
        RouteKind::Http,
        &["GET", "HEAD"],
        "/docs/oauth2-redirect",
        "swagger_ui_redirect",
        0,
        None,
        true,
    ),
    route(
        3,
        RouteKind::Http,
        &["GET", "HEAD"],
        "/redoc",
        "redoc_html",
        0,
        None,
        true,
    ),
    route(
        4,
        RouteKind::Http,
        &["GET"],
        "/",
        "read_root",
        559,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        5,
        RouteKind::Http,
        &["GET"],
        "/api/v1/camera_status",
        "get_camera_status",
        609,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        6,
        RouteKind::Http,
        &["GET"],
        "/api/v1/health",
        "get_health",
        654,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        7,
        RouteKind::Http,
        &["GET"],
        "/api/v1/health/dhcp",
        "get_health_dhcp",
        660,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        8,
        RouteKind::Http,
        &["GET"],
        "/api/v1/health/cameras",
        "get_health_cameras",
        666,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        9,
        RouteKind::Http,
        &["GET"],
        "/api/v1/health/host_network",
        "get_health_host_network",
        672,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        10,
        RouteKind::Http,
        &["POST"],
        "/api/v1/health/refresh",
        "refresh_health",
        678,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        11,
        RouteKind::Http,
        &["GET"],
        "/api/v1/health/session_summary",
        "get_session_summary",
        798,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        12,
        RouteKind::Http,
        &["POST"],
        "/api/v1/stop",
        "stop_recording",
        813,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        13,
        RouteKind::Http,
        &["POST"],
        "/api/v1/session",
        "set_session",
        820,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        14,
        RouteKind::Http,
        &["GET"],
        "/api/v1/session",
        "get_session",
        883,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        15,
        RouteKind::Http,
        &["GET"],
        "/api/v1/participant_by_fin",
        "participant_by_fin",
        891,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        16,
        RouteKind::Http,
        &["POST"],
        "/api/v1/upload_image",
        "upload_image",
        940,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        17,
        RouteKind::Http,
        &["GET"],
        "/api/v1/status",
        "get_status",
        1030,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        18,
        RouteKind::Http,
        &["POST"],
        "/api/v1/new_trial",
        "new_trial",
        1046,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        19,
        RouteKind::Http,
        &["POST"],
        "/api/v1/preview",
        "preview",
        1181,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        20,
        RouteKind::Http,
        &["POST"],
        "/api/v1/stop",
        "stop",
        1213,
        Some(Profile::RestJsonable),
        false,
    ),
    route(
        21,
        RouteKind::Http,
        &["POST"],
        "/api/v1/validate_sync",
        "validate_sync",
        1221,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        22,
        RouteKind::Http,
        &["GET"],
        "/api/v1/prior_recordings",
        "get_prior_recordings",
        1228,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        23,
        RouteKind::Http,
        &["POST"],
        "/api/v1/update_recording",
        "update_recording",
        1265,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        24,
        RouteKind::Http,
        &["POST"],
        "/api/v1/rename_recording",
        "rename_recording",
        1295,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        25,
        RouteKind::Http,
        &["POST"],
        "/api/v1/calibrate",
        "update_recording",
        1307,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        26,
        RouteKind::Http,
        &["POST"],
        "/api/v1/process_session",
        "update_recording",
        1351,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        27,
        RouteKind::Http,
        &["GET"],
        "/api/v1/recording_db",
        "get_recording_db",
        1359,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        28,
        RouteKind::Http,
        &["GET"],
        "/api/v1/configs",
        "get_configs",
        1364,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        29,
        RouteKind::Http,
        &["GET"],
        "/api/v1/current_config",
        "get_current_config",
        1373,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        30,
        RouteKind::Http,
        &["POST"],
        "/api/v1/current_config",
        "update_config",
        1463,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        31,
        RouteKind::Http,
        &["POST"],
        "/api/v1/reset_cameras",
        "reset_cameras",
        1483,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        32,
        RouteKind::Http,
        &["POST"],
        "/api/v1/cameras/{serial}/exclude",
        "exclude_camera",
        1532,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        33,
        RouteKind::Http,
        &["POST"],
        "/api/v1/cameras/{serial}/include",
        "include_camera",
        1546,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        34,
        RouteKind::Http,
        &["POST"],
        "/api/v1/cameras/{serial}/restore_defaults",
        "restore_camera_defaults",
        1554,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        35,
        RouteKind::Http,
        &["POST"],
        "/api/v1/rig/recalibrate",
        "mark_rig_recalibrate",
        1603,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        36,
        RouteKind::Http,
        &["POST"],
        "/api/v1/cameras/{mac}/force_ip",
        "force_camera_ip",
        1651,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        37,
        RouteKind::Http,
        &["POST"],
        "/api/v1/restart_acquisition",
        "restart_acquisition",
        1738,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        38,
        RouteKind::Http,
        &["GET"],
        "/api/v1/camera_status",
        "get_camera_status",
        1784,
        Some(Profile::RestPydantic),
        false,
    ),
    route(
        39,
        RouteKind::WebSocket,
        &[],
        "/api/v1/ws",
        "websocket_endpoint",
        1791,
        None,
        true,
    ),
    route(
        40,
        RouteKind::WebSocket,
        &[],
        "/api/v1/ws/diagnostics",
        "diagnostics_websocket_endpoint",
        1825,
        None,
        true,
    ),
    route(
        41,
        RouteKind::Http,
        &["POST"],
        "/api/v1/select_camera",
        "select_camera",
        1851,
        Some(Profile::RestJsonable),
        true,
    ),
    route(
        42,
        RouteKind::Http,
        &["GET"],
        "/api/v1/recording_status",
        "get_recording_status",
        1858,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        43,
        RouteKind::WebSocket,
        &[],
        "/api/v1/video_ws",
        "video_websocket_endpoint",
        1987,
        None,
        true,
    ),
    route(
        44,
        RouteKind::Http,
        &["GET"],
        "/api/v1/mesh",
        "get_mesh",
        2018,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        45,
        RouteKind::Http,
        &["GET"],
        "/api/v1/smpl_trials",
        "get_smpl_trials",
        2038,
        Some(Profile::RestPydantic),
        true,
    ),
    route(
        46,
        RouteKind::Http,
        &["GET"],
        "/api/v1/smpl",
        "get_smpl",
        2050,
        Some(Profile::RestPydantic),
        true,
    ),
];

impl RouteInfo {
    /// `true` if `path` matches this route's template (Starlette's default
    /// `str` convertor: a parameter matches one non-empty segment).
    pub fn matches_path(&self, path: &str) -> bool {
        let mut template = self.path.split('/');
        let mut actual = path.split('/');
        loop {
            match (template.next(), actual.next()) {
                (None, None) => return true,
                (Some(t), Some(a)) => {
                    let is_param = t.starts_with('{') && t.ends_with('}');
                    if (is_param && a.is_empty()) || (!is_param && t != a) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }

    /// The `allow` header of a 405 from this route.
    pub fn allow(&self) -> String {
        self.methods.join(", ")
    }
}

/// The route that serves `method path`, as Starlette resolves it.
pub fn route_info(method: &Method, path: &str) -> Option<&'static RouteInfo> {
    match resolve(method, path, false) {
        Resolution::Route(info) => Some(info),
        _ => None,
    }
}

/// What Starlette's router does with a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// Dispatch to this route.
    Route(&'static RouteInfo),
    /// A route matches the path but not the method: 405 with its methods.
    MethodNotAllowed(&'static RouteInfo),
    /// `redirect_slashes`: 307 to this path.
    RedirectSlash(String),
    /// 404 `{"detail":"Not Found"}`.
    NotFound,
    /// A WebSocket handshake for a path with no WebSocket route: 403.
    WebSocketRejected,
}

/// `Router.app` (Starlette): the first full match wins; else the first
/// partial match (path only) answers 405; else the path with its trailing
/// slash toggled is tried and redirected to; else 404.
pub fn resolve(method: &Method, path: &str, websocket: bool) -> Resolution {
    if websocket {
        return ROUTES
            .iter()
            .find(|r| r.kind == RouteKind::WebSocket && r.matches_path(path))
            .map_or(Resolution::WebSocketRejected, Resolution::Route);
    }
    let http = || ROUTES.iter().filter(|r| r.kind == RouteKind::Http);
    let mut partial = None;
    for candidate in http().filter(|r| r.matches_path(path)) {
        if candidate.methods.contains(&method.as_str()) {
            return Resolution::Route(candidate);
        }
        partial.get_or_insert(candidate);
    }
    if let Some(candidate) = partial {
        return Resolution::MethodNotAllowed(candidate);
    }
    if path != "/" {
        let toggled = match path.strip_suffix('/') {
            Some(stripped) => stripped.to_owned(),
            None => format!("{path}/"),
        };
        if http().any(|r| r.matches_path(&toggled)) {
            return Resolution::RedirectSlash(toggled);
        }
    }
    Resolution::NotFound
}

/// `true` for a WebSocket handshake as uvicorn recognises it.
fn is_websocket_upgrade(method: &Method, headers: &HeaderMap) -> bool {
    let has = |name: header::HeaderName, token: &str| {
        headers
            .get_all(name)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(','))
            .any(|part| part.trim().eq_ignore_ascii_case(token))
    };
    method == Method::GET && has(header::CONNECTION, "upgrade") && has(header::UPGRADE, "websocket")
}

/// Response extension: uvicorn wrote this response itself (the WebSocket
/// 403), so it carries no `server` header.
#[derive(Debug, Clone, Copy)]
struct NoServerHeader;

/// uvicorn's answer to a WebSocket handshake the application rejects.
fn websocket_rejected() -> Response {
    let mut response = Response::new(axum::body::Body::empty());
    *response.status_mut() = StatusCode::FORBIDDEN;
    let headers = response.headers_mut();
    headers.insert(header::CONNECTION, HeaderValue::from_static("close"));
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(0_usize));
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    response.extensions_mut().insert(NoServerHeader);
    response.extensions_mut().insert(SkipCors);
    response
}

/// Path prefix of the test-control surface (feature `test-control`).
pub const TEST_CONTROL_PREFIX: &str = "/__test/";

/// Starlette's routing decisions; see the module documentation. A request
/// that passes carries its [`RouteInfo`] as a request extension
/// (`Extension<&'static RouteInfo>`), which handlers give to
/// [`crate::extract::Validator::finish`].
pub async fn starlette_router_layer(mut request: Request, next: Next) -> Response {
    let path = request.uri().path().to_owned();
    if cfg!(feature = "test-control") && path.starts_with(TEST_CONTROL_PREFIX) {
        return next.run(request).await;
    }
    let websocket = is_websocket_upgrade(request.method(), request.headers());
    match resolve(request.method(), &path, websocket) {
        Resolution::Route(info) => {
            request.extensions_mut().insert(info);
            next.run(request).await
        }
        Resolution::MethodNotAllowed(info) => errors::method_not_allowed(&info.allow()),
        Resolution::RedirectSlash(new_path) => {
            let host = request
                .headers()
                .get(header::HOST)
                .and_then(|h| h.to_str().ok())
                .unwrap_or("localhost");
            let query = request
                .uri()
                .query()
                .map(|q| format!("?{q}"))
                .unwrap_or_default();
            errors::temporary_redirect(&format!("http://{host}{new_path}{query}"))
        }
        Resolution::NotFound => errors::not_found(),
        Resolution::WebSocketRejected => websocket_rejected(),
    }
}

/// `ServerErrorMiddleware`: a panic in a handler is the K20 500. (Handlers
/// normally return [`ApiError::Internal`], which produces the same response.)
pub async fn server_error_layer(request: Request, next: Next) -> Response {
    match AssertUnwindSafe(next.run(request)).catch_unwind().await {
        Ok(response) => response,
        Err(panic) => {
            let text = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_owned());
            tracing::error!("handler panicked (500): {text}");
            errors::internal_server_error()
        }
    }
}

/// uvicorn's part of every response: `date` and `server: uvicorn` first, the
/// application's headers after them in their order, and no body for `HEAD`.
pub async fn uvicorn_layer(request: Request, next: Next) -> Response {
    let head = request.method() == Method::HEAD;
    let response = next.run(request).await;
    if response.status() == StatusCode::SWITCHING_PROTOCOLS {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let mut headers = HeaderMap::with_capacity(parts.headers.len() + 2);
    let date = chrono::Utc::now()
        .format("%a, %d %b %Y %H:%M:%S GMT")
        .to_string();
    if let Ok(value) = HeaderValue::from_str(&date) {
        headers.insert(header::DATE, value);
    }
    if parts.extensions.get::<NoServerHeader>().is_none() {
        headers.insert(header::SERVER, HeaderValue::from_static("uvicorn"));
    }
    let mut name = None;
    for (key, value) in parts.headers.drain() {
        if key.is_some() {
            name = key;
        }
        match &name {
            Some(n) if *n == header::DATE || *n == header::SERVER => {}
            Some(n) => {
                headers.append(n.clone(), value);
            }
            None => {}
        }
    }
    // hyper moves an explicit `content-length: 0` to the end of the head
    // when the body reports end-of-stream up front; uvicorn writes it where
    // the application put it.
    let empty = headers
        .get(header::CONTENT_LENGTH)
        .is_some_and(|v| v.as_bytes() == b"0");
    parts.headers = headers;
    let body = if head {
        axum::body::Body::empty()
    } else if empty {
        axum::body::Body::new(EmptyBody)
    } else {
        body
    };
    Response::from_parts(parts, body)
}

/// A zero-length body that does not announce end-of-stream before it is
/// polled (see [`uvicorn_layer`]).
#[derive(Debug)]
struct EmptyBody;

impl hyper::body::Body for EmptyBody {
    type Data = axum::body::Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        std::task::Poll::Ready(None)
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        hyper::body::SizeHint::with_exact(0)
    }
}

/// The answer for a route of [`ROUTES`] whose handler is not part of this
/// build (its work package has not landed, or its feature is off).
async fn unimplemented_route(request: Request) -> Response {
    tracing::error!(method = %request.method(), path = request.uri().path(), "route has no handler in this build");
    ApiError::http(StatusCode::NOT_IMPLEMENTED, "Not Implemented").into_response()
}

/// Wrap `router` in the four contract layers and bind `state`.
///
/// [`build_router`] passes the complete application; tests pass routers with
/// extra or replacement handlers.
pub fn with_contract_layers(router: Router<AppState>, state: AppState) -> Router {
    router
        .fallback(unimplemented_route)
        .layer(middleware::from_fn(starlette_router_layer))
        .layer(middleware::from_fn(cors::middleware))
        .layer(middleware::from_fn(server_error_layer))
        .layer(middleware::from_fn(uvicorn_layer))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            crate::shutdown::track_in_flight,
        ))
        .with_state(state)
}

/// Every handler of this build, before the contract layers: the static
/// documents, the route groups (`crate::routes`), and with the
/// `test-control` feature the `/__test/*` surface.
///
/// Route modules declare **full paths** (`/api/v1/...`), so they are merged,
/// never nested. A path registered by two modules makes axum panic here, at
/// startup, rather than shadow silently.
pub fn handlers() -> Router<AppState> {
    let router = static_assets::router().merge(routes::router());
    #[cfg(feature = "test-control")]
    let router = router.merge(crate::test_control::router());
    router
}

/// Build the application.
pub fn build_router(state: AppState) -> Router {
    with_contract_layers(handlers(), state)
}

#[cfg(test)]
pub(crate) mod test_support {
    //! A real server on an ephemeral loopback port and a byte-level HTTP
    //! client, so header order and framing are observed as a browser sees
    //! them.

    use std::net::SocketAddr;

    use axum::Router;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    /// Serve `app` on `127.0.0.1:<ephemeral>` until the test's runtime ends.
    pub async fn spawn(app: Router) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert_ne!(addr.port(), 8000);
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        addr
    }

    /// A response as it appeared on the wire.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct RawResponse {
        pub status: u16,
        /// Header lines in wire order, names as sent.
        pub headers: Vec<(String, String)>,
        pub body: Vec<u8>,
    }

    impl RawResponse {
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }

        pub fn header_names(&self) -> Vec<&str> {
            self.headers.iter().map(|(k, _)| k.as_str()).collect()
        }

        pub fn text(&self) -> String {
            String::from_utf8(self.body.clone()).unwrap()
        }
    }

    /// Send one HTTP/1.1 request with exactly the given headers and read the
    /// response (the body by `content-length`; none for `HEAD`).
    pub async fn raw_request(
        addr: SocketAddr,
        method: &str,
        target: &str,
        headers: &[(String, String)],
        body: &[u8],
    ) -> RawResponse {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let mut request = format!("{method} {target} HTTP/1.1\r\n");
        for (name, value) in headers {
            request.push_str(&format!("{name}: {value}\r\n"));
        }
        if !body.is_empty()
            && !headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        {
            request.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        request.push_str("\r\n");
        stream.write_all(request.as_bytes()).await.unwrap();
        stream.write_all(body).await.unwrap();

        let mut buffer = Vec::new();
        let header_end = loop {
            if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
            let mut chunk = [0_u8; 4096];
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(
                n > 0,
                "connection closed before the response head: {:?}",
                String::from_utf8_lossy(&buffer)
            );
            buffer.extend_from_slice(&chunk[..n]);
        };
        let head = String::from_utf8(buffer[..header_end].to_vec()).unwrap();
        let mut lines = head.split("\r\n");
        let status: u16 = lines
            .next()
            .unwrap()
            .split(' ')
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let headers: Vec<(String, String)> = lines
            .map(|line| {
                let (k, v) = line.split_once(':').unwrap();
                (k.to_owned(), v.trim().to_owned())
            })
            .collect();
        let mut body = buffer[header_end + 4..].to_vec();
        let length: usize = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .map_or(0, |(_, v)| v.parse().unwrap());
        let expected = if method == "HEAD" { 0 } else { length };
        while body.len() < expected {
            let mut chunk = [0_u8; 8192];
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(n > 0, "connection closed mid-body");
            body.extend_from_slice(&chunk[..n]);
        }
        RawResponse {
            status,
            headers,
            body,
        }
    }

    /// `GET`/`POST`… with `Host: testserver` and optional `Origin`.
    pub async fn simple(
        addr: SocketAddr,
        method: &str,
        target: &str,
        origin: Option<&str>,
    ) -> RawResponse {
        let mut headers = vec![("Host".to_owned(), "testserver".to_owned())];
        if let Some(origin) = origin {
            headers.push(("Origin".to_owned(), origin.to_owned()));
        }
        raw_request(addr, method, target, &headers, b"").await
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::static_assets::test_support::{fixture_bytes, fixture_json};
    use axum::routing::{get, post};

    /// L0: the table is the Python application's route list, field by field
    /// (order, methods, handler, source line, wire profile, first-wins).
    #[test]
    fn route_table_matches_the_python_application() {
        let golden = fixture_json("golden/routes.json");
        let routes = golden["routes"].as_array().unwrap();
        assert_eq!(routes.len(), ROUTES.len());
        for (info, expected) in ROUTES.iter().zip(routes) {
            let label = format!("order {}", info.order);
            assert_eq!(
                info.order as u64,
                expected["order"].as_u64().unwrap(),
                "{label}"
            );
            assert_eq!(info.path, expected["path"].as_str().unwrap(), "{label}");
            let kind = if info.kind == RouteKind::WebSocket {
                "websocket"
            } else {
                "http"
            };
            assert_eq!(kind, expected["kind"].as_str().unwrap(), "{label}");
            let methods: Vec<&str> = expected["methods"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| m.as_str().unwrap())
                .collect();
            assert_eq!(info.methods, methods.as_slice(), "{label}");
            assert_eq!(
                info.handler,
                expected["handler"].as_str().unwrap(),
                "{label}"
            );
            let line = expected["source"]
                .as_str()
                .map_or(0, |s| s.rsplit_once(':').unwrap().1.parse::<u32>().unwrap());
            assert_eq!(info.line, line, "{label}");
            assert_eq!(
                info.profile.map(Profile::fixture_name),
                expected["wire_profile"].as_str(),
                "{label}"
            );
            assert_eq!(
                info.effective,
                expected["effective"].as_bool().unwrap(),
                "{label}"
            );
            // The measured first-wins resolution agrees with resolve().
            for (method, resolution) in expected["resolution"].as_object().unwrap() {
                let effective = resolution["effective"].as_bool().unwrap();
                let concrete = info
                    .path
                    .replace("{serial}", "20000001")
                    .replace("{mac}", "00:11:22:33:44:55");
                let resolved = if method == "WEBSOCKET" {
                    resolve(&Method::GET, &concrete, true)
                } else {
                    resolve(
                        &Method::from_bytes(method.as_bytes()).unwrap(),
                        &concrete,
                        false,
                    )
                };
                let Resolution::Route(winner) = resolved else {
                    panic!("{label}: {method} does not resolve")
                };
                assert_eq!(winner.order == info.order, effective, "{label} {method}");
                if let Some(shadow) = resolution["shadowed_by_order"].as_u64() {
                    assert_eq!(winner.order as u64, shadow, "{label} {method}");
                }
            }
        }
        assert_eq!(
            ROUTES.iter().filter(|r| !r.effective).count() as u64,
            golden["duplicates"].as_u64().unwrap_or(2)
        );
    }

    #[test]
    fn resolution_follows_starlette() {
        let r = |m: &str, p: &str| resolve(&Method::from_bytes(m.as_bytes()).unwrap(), p, false);
        assert!(
            matches!(r("GET", "/api/v1/session"), Resolution::Route(i) if i.handler == "get_session")
        );
        assert!(
            matches!(r("POST", "/api/v1/session"), Resolution::Route(i) if i.handler == "set_session")
        );
        // 405 names the first route that matched the path.
        assert!(
            matches!(r("DELETE", "/api/v1/session"), Resolution::MethodNotAllowed(i) if i.allow() == "POST")
        );
        assert!(
            matches!(r("PUT", "/api/v1/current_config"), Resolution::MethodNotAllowed(i) if i.allow() == "GET")
        );
        assert!(matches!(r("HEAD", "/"), Resolution::MethodNotAllowed(i) if i.allow() == "GET"));
        assert!(matches!(r("HEAD", "/docs"), Resolution::Route(_)));
        assert!(
            matches!(r("POST", "/docs"), Resolution::MethodNotAllowed(i) if i.allow() == "GET, HEAD")
        );
        // Path parameters match exactly one non-empty segment.
        assert!(
            matches!(r("POST", "/api/v1/cameras/00:11:22:33:44:55/force_ip"), Resolution::Route(i) if i.line == 1651)
        );
        assert_eq!(r("POST", "/api/v1/cameras//exclude"), Resolution::NotFound);
        assert_eq!(
            r("POST", "/api/v1/cameras/a/b/exclude"),
            Resolution::NotFound
        );
        // Trailing slash: redirect when the toggled path exists, for any method.
        assert_eq!(
            r("GET", "/api/v1/status/"),
            Resolution::RedirectSlash("/api/v1/status".into())
        );
        assert_eq!(
            r("DELETE", "/api/v1/status/"),
            Resolution::RedirectSlash("/api/v1/status".into())
        );
        assert_eq!(
            r("POST", "/api/v1/cameras/1/exclude/"),
            Resolution::RedirectSlash("/api/v1/cameras/1/exclude".into())
        );
        assert_eq!(r("GET", "/api/v1"), Resolution::NotFound);
        assert_eq!(r("GET", "/api/v1/"), Resolution::NotFound);
        // WebSocket routes do not exist for plain HTTP, and vice versa.
        assert_eq!(r("GET", "/api/v1/ws"), Resolution::NotFound);
        assert_eq!(r("GET", "/api/v1/video_ws"), Resolution::NotFound);
        assert!(
            matches!(resolve(&Method::GET, "/api/v1/ws/diagnostics", true), Resolution::Route(i) if i.order == 40)
        );
        assert_eq!(
            resolve(&Method::GET, "/api/v1/status", true),
            Resolution::WebSocketRejected
        );
        assert_eq!(
            resolve(&Method::GET, "/nope", true),
            Resolution::WebSocketRejected
        );
    }

    /// Bind policy: 8000 only with `MCT_PRODUCTION=1`, no exceptions.
    #[test]
    fn bind_policy() {
        let bound = |production, port| bind_address(production, port).map(|a| a.to_string());
        assert_eq!(bound(false, None).unwrap(), "0.0.0.0:8001");
        assert_eq!(bound(true, None).unwrap(), "0.0.0.0:8000");
        assert_eq!(bound(false, Some("0")).unwrap(), "0.0.0.0:0");
        for (production, port) in [(false, "8000"), (false, "x"), (true, "8002")] {
            assert!(bound(production, Some(port)).is_err(), "{production} {port}");
        }
        assert!(is_production(Some("1")));
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("true"),
            Some("yes"),
            Some("01"),
            Some("1 "),
            Some(" 1"),
            Some("TRUE"),
        ] {
            assert!(
                !is_production(value),
                "{value:?} must not select the production port"
            );
            assert_eq!(bind_address(is_production(value), None).unwrap().port(), TEST_PORT);
        }
    }

    /// Handlers of other packages that the transcript needs, standing in so
    /// that layer behaviour around real handlers can be observed.
    fn app_with_probes() -> Router {
        let probes = Router::new()
            .route(
                "/api/v1/recording_status",
                get(|| async {
                    errors::json_ok(
                        &pycompat::pyjson::PyValue::str("Idle"),
                        Profile::RestPydantic,
                    )
                }),
            )
            .route(
                "/api/v1/stop",
                post(|| async { panic!("probe: unhandled exception") }),
            )
            .route(
                "/api/v1/reset_cameras",
                post(|| async { Err::<Response, _>(ApiError::internal("RuntimeError: probe")) }),
            )
            .route(
                "/api/v1/validate_sync",
                post(|| async {
                    Err::<Response, _>(ApiError::conflict(
                        "Cannot validate sync while the system is busy (state: Recording).",
                    ))
                }),
            );
        with_contract_layers(handlers().merge(probes), AppState::new())
    }

    /// The `contract_static` transcript: every event that this package's
    /// layers and static documents answer, compared byte for byte, headers in
    /// wire order.
    #[tokio::test]
    async fn contract_static_transcript() {
        let addr = spawn(build_router(AppState::new())).await;
        let transcript = fixture_json("api/transcripts/contract_static.json");
        let mut replayed = 0;
        let mut needs_other_packages = Vec::new();
        for event in transcript["events"].as_array().unwrap() {
            let step = event["step"].as_u64().unwrap();
            if event["kind"] == "ws_reject" {
                let headers: Vec<(String, String)> = [
                    ("Host", "testserver"),
                    ("Upgrade", "websocket"),
                    ("Connection", "Upgrade"),
                    ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
                    ("Sec-WebSocket-Version", "13"),
                ]
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
                let got =
                    raw_request(addr, "GET", event["path"].as_str().unwrap(), &headers, b"").await;
                assert_eq!(
                    u64::from(got.status),
                    event["status"].as_u64().unwrap(),
                    "step {step}"
                );
                compare_headers(&got, &event["headers"], step);
                assert!(got.body.is_empty(), "step {step}");
                replayed += 1;
                continue;
            }
            let request = &event["request"];
            let method = request["method"].as_str().unwrap();
            let target = request["target"].as_str().unwrap();
            let path = target.split('?').next().unwrap();
            // Events answered by handlers of other work packages.
            if matches!(path, "/api/v1/status" | "/api/v1/select_camera")
                && matches!(event["response"]["status"].as_u64(), Some(200 | 422))
            {
                needs_other_packages.push(step);
                continue;
            }
            let headers: Vec<(String, String)> = request["headers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| {
                    (
                        h[0].as_str().unwrap().to_owned(),
                        h[1].as_str().unwrap().to_owned(),
                    )
                })
                .collect();
            let body = request["body"].as_str().unwrap_or("");
            let got = raw_request(addr, method, target, &headers, body.as_bytes()).await;
            let expected = &event["response"];
            assert_eq!(
                u64::from(got.status),
                expected["status"].as_u64().unwrap(),
                "step {step} {method} {target}"
            );
            compare_headers(&got, &expected["headers"], step);
            match expected["body_golden"].as_str() {
                Some(golden) => assert!(
                    got.body == fixture_bytes(golden),
                    "step {step}: body differs from {golden}"
                ),
                None => assert_eq!(
                    got.text(),
                    expected["body"].as_str().unwrap(),
                    "step {step} {method} {target}"
                ),
            }
            replayed += 1;
        }
        assert_eq!(
            needs_other_packages,
            [22, 23, 24, 25, 26, 27, 28, 29, 30],
            "events left to the route packages"
        );
        assert_eq!(replayed, 24);
    }

    fn compare_headers(got: &RawResponse, expected: &serde_json::Value, step: u64) {
        let expected: Vec<(String, String)> = expected
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                (
                    h[0].as_str().unwrap().to_owned(),
                    h[1].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        let got: Vec<(String, String)> = got
            .headers
            .iter()
            .map(|(k, v)| {
                if k == "date" {
                    // "Wed, 09 Dec 2026 12:00:00 GMT"
                    assert!(
                        v.len() == 29 && v.ends_with(" GMT"),
                        "step {step}: bad date {v:?}"
                    );
                    (k.clone(), "<date>".to_owned())
                } else {
                    (k.clone(), v.clone())
                }
            })
            .collect();
        assert_eq!(got, expected, "step {step}: headers (wire order)");
    }

    /// K20 and CORS around handlers: an unhandled error (returned or
    /// panicked) is the bare text 500; HTTP exceptions and normal responses
    /// carry CORS headers.
    #[tokio::test]
    async fn k20_and_cors_around_handlers() {
        let addr = spawn(app_with_probes()).await;
        let origin = Some("http://localhost:3000");
        for target in ["/api/v1/stop", "/api/v1/reset_cameras"] {
            let got = simple(addr, "POST", target, origin).await;
            assert_eq!(got.status, 500, "{target}");
            assert_eq!(
                got.header_names(),
                ["date", "server", "content-length", "content-type"],
                "{target}"
            );
            assert_eq!(
                got.header("content-type"),
                Some("text/plain; charset=utf-8")
            );
            assert_eq!(got.text(), "Internal Server Error");
        }
        // The server survives a panic.
        let got = simple(addr, "POST", "/api/v1/validate_sync", origin).await;
        assert_eq!(got.status, 409);
        assert_eq!(
            got.header_names(),
            [
                "date",
                "server",
                "content-length",
                "content-type",
                "access-control-allow-origin",
                "access-control-allow-credentials",
                "vary"
            ]
        );
        assert_eq!(
            got.text(),
            r#"{"detail":"Cannot validate sync while the system is busy (state: Recording)."}"#
        );

        let got = simple(addr, "GET", "/api/v1/recording_status", None).await;
        assert_eq!((got.status, got.text().as_str()), (200, "\"Idle\""));
        assert_eq!(
            got.header_names(),
            ["date", "server", "content-length", "content-type", "vary"]
        );
        assert_eq!(got.header("server"), Some("uvicorn"));

        // A preflight never reaches the router, whatever the path.
        let headers: Vec<(String, String)> = [
            ("Host", "testserver"),
            ("Origin", "http://localhost:3000"),
            ("Access-Control-Request-Method", "POST"),
        ]
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
        for target in ["/api/v1/stop", "/nope"] {
            let got = raw_request(addr, "OPTIONS", target, &headers, b"").await;
            assert_eq!((got.status, got.text().as_str()), (200, "OK"), "{target}");
            assert!(got.header("access-control-allow-headers").is_none());
        }
    }

    /// A route of the table with no handler in this build is a visible 501,
    /// not a 404; routes outside the table are 404 even if a handler exists.
    #[tokio::test]
    async fn table_routes_without_handlers_answer_501() {
        let stray = Router::new().route("/not/in/python", get(|| async { "never served" }));
        let addr = spawn(with_contract_layers(
            handlers().merge(stray),
            AppState::new(),
        ))
        .await;
        let got = simple(addr, "GET", "/not/in/python", None).await;
        assert_eq!(
            (got.status, got.text().as_str()),
            (404, r#"{"detail":"Not Found"}"#)
        );
        if routes::GROUPS
            .iter()
            .all(|(_, group)| !group().has_routes())
        {
            let got = simple(addr, "GET", "/api/v1/smpl_trials", None).await;
            assert_eq!(
                (got.status, got.text().as_str()),
                (501, r#"{"detail":"Not Implemented"}"#)
            );
        }
    }

    /// The test-control surface does not exist without its feature (the
    /// release build): its paths are ordinary unknown paths.
    #[cfg(not(feature = "test-control"))]
    #[tokio::test]
    async fn test_control_is_absent_from_default_builds() {
        let addr = spawn(build_router(AppState::new())).await;
        for (method, target) in [
            ("POST", "/__test/recorder"),
            ("POST", "/__test/sync_dj"),
            ("POST", "/__test/health"),
            ("POST", "/__test/clock"),
            ("POST", "/__test/db"),
            ("POST", "/__test/state"),
            ("POST", "/__test/bridge"),
            ("GET", "/__test/calls"),
        ] {
            let got = simple(addr, method, target, None).await;
            assert_eq!(
                (got.status, got.text().as_str()),
                (404, r#"{"detail":"Not Found"}"#),
                "{method} {target}"
            );
        }
    }

    #[test]
    fn every_route_group_is_merged() {
        assert_eq!(routes::GROUPS.len(), 10);
        let mut names: Vec<_> = routes::GROUPS.iter().map(|(name, _)| *name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 10, "duplicate route group");
        // Merging everything must not panic (duplicate paths would).
        let _ = build_router(AppState::new());
    }
}
