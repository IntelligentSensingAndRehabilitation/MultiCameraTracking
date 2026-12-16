//! Error responses with FastAPI's exact bodies (plan §7.10 "Errors",
//! Appendix B).
//!
//! | Python | Rust | Wire |
//! |---|---|---|
//! | `HTTPException(status, detail)` | [`ApiError::Http`] | `{"detail": …}` |
//! | `RequestValidationError` | [`ApiError::Validation`] | 422 `{"status_code":10422,"message":…,"data":null}` (DV8) |
//! | any other exception | [`ApiError::Internal`] | 500 `text/plain` `Internal Server Error`, **without CORS headers** (K20) |
//!
//! A handler returns `Result<Response, ApiError>`; axum's own rejections never
//! reach the wire because handlers only use the infallible extractors of
//! [`crate::extract`].
//!
//! # K20
//!
//! In Starlette an unhandled exception is caught by `ServerErrorMiddleware`,
//! which sits *outside* the CORS middleware, so the 500 has no
//! `access-control-*` and no `vary` header. [`ApiError::Internal`] marks its
//! response with the [`SkipCors`] extension, which [`crate::cors`] honours;
//! handler panics are converted the same way by [`crate::app`].

use std::fmt;
use std::sync::OnceLock;

use axum::body::Body;
use axum::response::{IntoResponse, Response};
use http::{header, HeaderValue, StatusCode};
use parking_lot::RwLock;
use pycompat::pyjson::PyValue;

use crate::app::RouteInfo;
use crate::extract::ValidationItem;
use crate::wire::{self, Profile};

/// Response extension: the CORS layer must not decorate this response (K20).
#[derive(Debug, Clone, Copy)]
pub struct SkipCors;

/// What a handler failed with.
#[derive(Debug)]
pub enum ApiError {
    /// `raise HTTPException(status_code, detail)`.
    Http {
        /// Status code.
        status: StatusCode,
        /// The `detail` value (a string in every Appendix B row).
        detail: PyValue,
    },
    /// Request validation failed (422, DV8).
    Validation {
        /// Pydantic's errors, in FastAPI's order.
        items: Vec<ValidationItem>,
        /// The route, whose Python source location FastAPI appends.
        route: &'static RouteInfo,
    },
    /// An unhandled exception: the K20 text 500. The text is logged, never
    /// sent.
    Internal(String),
}

impl ApiError {
    /// `HTTPException(status, detail)` with a string detail.
    pub fn http(status: StatusCode, detail: impl Into<String>) -> Self {
        ApiError::Http {
            status,
            detail: PyValue::str(detail.into()),
        }
    }

    /// 404 with a string detail.
    pub fn not_found(detail: impl Into<String>) -> Self {
        Self::http(StatusCode::NOT_FOUND, detail)
    }

    /// 409 with a string detail.
    pub fn conflict(detail: impl Into<String>) -> Self {
        Self::http(StatusCode::CONFLICT, detail)
    }

    /// An unhandled Python exception (`type: text`), answered as K20.
    pub fn internal(error: impl fmt::Display) -> Self {
        ApiError::Internal(error.to_string())
    }

    /// The status code this error is answered with.
    pub fn status(&self) -> StatusCode {
        match self {
            ApiError::Http { status, .. } => *status,
            ApiError::Validation { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            ApiError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ApiError::Http { status, detail } => {
                write!(f, "{}: {}", status.as_u16(), wire::py_repr(detail))
            }
            ApiError::Validation { items, route } => {
                write!(
                    f,
                    "422: {}",
                    validation_message(items, route, &validation_source_root())
                )
            }
            ApiError::Internal(text) => write!(f, "500: {text}"),
        }
    }
}

impl std::error::Error for ApiError {}

impl From<acquisition_core::EngineError> for ApiError {
    /// An engine exception that no handler catches is an unhandled exception.
    fn from(error: acquisition_core::EngineError) -> Self {
        ApiError::Internal(format!("{}: {}", error.exception_type, error.message))
    }
}

impl From<wire::WireError> for ApiError {
    /// A response that cannot be serialized (NaN in a `rest-jsonable` body,
    /// a lone surrogate) is an unhandled exception in Python.
    fn from(error: wire::WireError) -> Self {
        ApiError::Internal(format!("{}: {error}", error.python_exception()))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        match self {
            ApiError::Http { status, detail } => {
                if status == StatusCode::CONFLICT {
                    // capture-system#148: every 409 leaves a trace. The
                    // route-level sites add the engine state.
                    tracing::warn!(status = status.as_u16(), detail = ?detail, "409 Conflict");
                }
                let body = PyValue::dict([("detail", detail)]);
                json_response(status, &body, Profile::RestJsonable)
            }
            ApiError::Validation { items, route } => {
                let message = validation_message(&items, route, &validation_source_root());
                // Python prints `request, exc_str` to stdout; keep it in the log.
                tracing::warn!(route = %route.path, "{message}");
                let body = PyValue::dict([
                    ("status_code", PyValue::from(10422_i64)),
                    ("message", PyValue::str(message)),
                    ("data", PyValue::None),
                ]);
                json_response(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    &body,
                    Profile::RestJsonable,
                )
            }
            ApiError::Internal(text) => {
                tracing::error!("unhandled error (500): {text}");
                internal_server_error()
            }
        }
    }
}

/// The K20 response: `500`, `text/plain; charset=utf-8`,
/// `Internal Server Error`, never decorated with CORS headers.
pub fn internal_server_error() -> Response {
    let mut response = bytes_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        "text/plain; charset=utf-8",
        b"Internal Server Error".to_vec(),
    );
    response.extensions_mut().insert(SkipCors);
    response
}

/// A JSON response in `profile`. A value the profile cannot serialize is the
/// K20 500, as in Python.
pub fn json_response(status: StatusCode, value: &PyValue, profile: Profile) -> Response {
    match wire::dumps(value, profile) {
        Ok(text) => bytes_response(status, "application/json", text.into_bytes()),
        Err(error) => {
            tracing::error!(
                "response serialization failed ({}): {error}",
                error.python_exception()
            );
            internal_server_error()
        }
    }
}

/// `200` with a JSON body in `profile`.
pub fn json_ok(value: &PyValue, profile: Profile) -> Response {
    json_response(StatusCode::OK, value, profile)
}

/// A response with explicit `content-length` and `content-type`, in
/// Starlette's header order.
pub fn bytes_response(status: StatusCode, content_type: &'static str, body: Vec<u8>) -> Response {
    let mut response = Response::new(Body::from(body.clone()));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
}

/// Starlette's 404: `{"detail":"Not Found"}`.
pub fn not_found() -> Response {
    ApiError::http(StatusCode::NOT_FOUND, "Not Found").into_response()
}

/// Starlette's 405: `{"detail":"Method Not Allowed"}` with an `allow` header
/// listing the methods of the first route that matched the path.
pub fn method_not_allowed(allow: &str) -> Response {
    let body = br#"{"detail":"Method Not Allowed"}"#.to_vec();
    let mut response = Response::new(Body::from(body.clone()));
    *response.status_mut() = StatusCode::METHOD_NOT_ALLOWED;
    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(allow) {
        headers.insert(header::ALLOW, value);
    }
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

/// Starlette's trailing-slash redirect: 307 with an absolute `location`.
pub fn temporary_redirect(location: &str) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::TEMPORARY_REDIRECT;
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(0_usize));
    if let Ok(value) = HeaderValue::from_str(location) {
        headers.insert(header::LOCATION, value);
    }
    response
}

// ---------------------------------------------------------------------------
// The DV8 message
// ---------------------------------------------------------------------------

/// Where the Python sources live in the image whose messages are reproduced.
/// FastAPI (this version) appends the handler's file and line to the
/// validation message; the production image's checkout is `/Mocap`.
pub const DEFAULT_VALIDATION_SOURCE_ROOT: &str = "/Mocap";

fn source_root_cell() -> &'static RwLock<String> {
    static ROOT: OnceLock<RwLock<String>> = OnceLock::new();
    ROOT.get_or_init(|| {
        RwLock::new(
            std::env::var("MCT_PY_SOURCE_ROOT")
                .unwrap_or_else(|_| DEFAULT_VALIDATION_SOURCE_ROOT.to_owned()),
        )
    })
}

/// The directory prefix used in validation messages
/// (`<root>/multi_camera/backend/fastapi.py`).
pub fn validation_source_root() -> String {
    source_root_cell().read().clone()
}

/// Set the prefix (process-wide). Parity tests set `<repo>`, the placeholder
/// the transcript normaliser `repo_root` uses.
pub fn set_validation_source_root(root: &str) {
    *source_root_cell().write() = root.to_owned();
}

/// `f"{exc}".replace("\n", " ").replace("   ", " ")` for a
/// `RequestValidationError` (`fa:2076`): the error count, each Pydantic error
/// dict in Python `repr`, then the endpoint context FastAPI appends (file,
/// line, function, method and route template).
///
/// The text is built as Python builds it, newlines included, and the two
/// `replace` calls are then applied to the whole string, so an input whose
/// `repr` contains three consecutive spaces is collapsed exactly as it is in
/// Python.
pub fn validation_message(
    items: &[ValidationItem],
    route: &RouteInfo,
    source_root: &str,
) -> String {
    let mut text = format!(
        "{} validation error{}:\n",
        items.len(),
        if items.len() == 1 { "" } else { "s" }
    );
    for item in items {
        text.push_str("  ");
        text.push_str(&item.to_string());
        text.push('\n');
    }
    text.push_str(&format!(
        "\n  File \"{source_root}/multi_camera/backend/fastapi.py\", line {}, in {}\n    {} {}",
        route.line, route.handler, route.methods[0], route.path
    ));
    text.replace('\n', " ").replace("   ", " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::route_info;
    use crate::extract::Loc;
    use http::Method;
    use http_body_util::BodyExt;

    async fn body_text(response: Response) -> String {
        String::from_utf8(
            response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap()
    }

    fn header_names(response: &Response) -> Vec<&str> {
        response
            .headers()
            .keys()
            .map(http::HeaderName::as_str)
            .collect()
    }

    #[tokio::test]
    async fn http_exception_bodies() {
        let response =
            ApiError::conflict("Cannot start a trial while the system is busy (state: Recording).")
                .into_response();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert_eq!(header_names(&response), ["content-length", "content-type"]);
        assert_eq!(response.headers()["content-type"], "application/json");
        assert!(response.extensions().get::<SkipCors>().is_none());
        assert_eq!(
            body_text(response).await,
            r#"{"detail":"Cannot start a trial while the system is busy (state: Recording)."}"#
        );

        let response = not_found();
        assert_eq!(response.headers()["content-length"], "22");
        assert_eq!(body_text(response).await, r#"{"detail":"Not Found"}"#);

        // Non-ASCII details are not escaped.
        let response = ApiError::not_found("No session for Zoë").into_response();
        assert_eq!(
            body_text(response).await,
            "{\"detail\":\"No session for Zoë\"}"
        );
    }

    #[tokio::test]
    async fn method_not_allowed_and_redirect_shapes() {
        let response = method_not_allowed("POST");
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(
            header_names(&response),
            ["allow", "content-length", "content-type"]
        );
        assert_eq!(response.headers()["content-length"], "31");
        assert_eq!(
            body_text(response).await,
            r#"{"detail":"Method Not Allowed"}"#
        );

        let response = temporary_redirect("http://testserver/api/v1/status");
        assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(header_names(&response), ["content-length", "location"]);
        assert_eq!(body_text(response).await, "");
    }

    /// K20: text body, no CORS decoration.
    #[tokio::test]
    async fn unhandled_errors_are_text_500_and_skip_cors() {
        for response in [
            ApiError::internal("RuntimeError: boom").into_response(),
            ApiError::from(acquisition_core::EngineError::runtime("camera gone")).into_response(),
            ApiError::from(wire::WireError::NanNotAllowed).into_response(),
            json_ok(
                &PyValue::dict([("x", PyValue::Float(f64::NAN))]),
                Profile::RestJsonable,
            ),
        ] {
            assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert!(response.extensions().get::<SkipCors>().is_some());
            assert_eq!(header_names(&response), ["content-length", "content-type"]);
            assert_eq!(
                response.headers()["content-type"],
                "text/plain; charset=utf-8"
            );
            assert_eq!(body_text(response).await, "Internal Server Error");
        }
        // The same value is fine in the pydantic profile.
        let ok = json_ok(
            &PyValue::dict([("x", PyValue::Float(f64::NAN))]),
            Profile::RestPydantic,
        );
        assert_eq!(ok.status(), StatusCode::OK);
        assert_eq!(body_text(ok).await, r#"{"x":null}"#);
    }

    #[test]
    fn validation_message_layout() {
        let route = route_info(&Method::POST, "/api/v1/calibrate").unwrap();
        let items = vec![
            ValidationItem::missing(
                vec![Loc::from("query"), Loc::from("charuco_flag")],
                "None".into(),
            ),
            ValidationItem::missing(vec![Loc::from("body")], "None".into()),
        ];
        assert_eq!(
            validation_message(&items, route, "<repo>"),
            "2 validation errors: {'type': 'missing', 'loc': ('query', 'charuco_flag'), 'msg': 'Field required', \
             'input': None} {'type': 'missing', 'loc': ('body',), 'msg': 'Field required', 'input': None}  \
             File \"<repo>/multi_camera/backend/fastapi.py\", line 1307, in update_recording   POST /api/v1/calibrate"
        );
        // Python's replace("   ", " ") also collapses spaces inside an input repr.
        let spaced = vec![ValidationItem {
            kind: "int_parsing".into(),
            loc: vec![Loc::from("query"), Loc::from("downsample")],
            msg: "m".into(),
            input_repr: "'a    b'".into(),
            ctx: Vec::new(),
        }];
        let route = route_info(&Method::GET, "/api/v1/mesh").unwrap();
        assert!(validation_message(&spaced, route, "/Mocap")
            .contains("'input': 'a  b'}  File \"/Mocap/multi_camera"));
    }
}
