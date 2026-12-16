//! Starlette's `CORSMiddleware` as `fastapi.py` configures it
//! (`allow_origins=["*"]`, `allow_credentials=True`, `allow_methods=["*"]`,
//! `allow_headers=["*"]`, `fa:549-556`), header for header.
//!
//! * A **preflight** (`OPTIONS` with `Origin` and
//!   `Access-Control-Request-Method`) is answered here, for any path, with
//!   `200 OK` (or `400 Disallowed CORS …`); the router never sees it.
//! * Every other response gets `vary: Origin` appended, and, when the request
//!   carried an `Origin`, `access-control-allow-origin: <that origin>` and
//!   `access-control-allow-credentials: true`.
//! * A response marked [`SkipCors`] is left alone: in Starlette the K20 500
//!   is produced by `ServerErrorMiddleware`, outside this middleware.

use axum::body::Body;
use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;
use http::header::{self, HeaderMap, HeaderName, HeaderValue};
use http::{Method, StatusCode};

use crate::errors::SkipCors;

/// Starlette's `ALL_METHODS`, in its order (the `allow-methods` value).
pub const ALL_METHODS: [&str; 8] = [
    "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "QUERY",
];

/// `access-control-max-age` (Starlette's default).
pub const MAX_AGE: &str = "600";

const PREFLIGHT_VARY: &str =
    "Origin, Access-Control-Request-Method, Access-Control-Request-Headers, Access-Control-Request-Private-Network";

const ACR_PRIVATE_NETWORK: HeaderName =
    HeaderName::from_static("access-control-request-private-network");

/// The middleware function (`axum::middleware::from_fn(cors::middleware)`).
pub async fn middleware(request: Request, next: Next) -> Response {
    let origin = request.headers().get(header::ORIGIN).cloned();
    if let Some(origin) = &origin {
        if request.method() == Method::OPTIONS
            && request
                .headers()
                .contains_key(header::ACCESS_CONTROL_REQUEST_METHOD)
        {
            return preflight_response(origin, request.headers());
        }
    }
    let mut response = next.run(request).await;
    if response.extensions().get::<SkipCors>().is_none() {
        decorate(response.headers_mut(), origin.as_ref());
    }
    response
}

/// `CORSMiddleware.preflight_response`.
pub fn preflight_response(origin: &HeaderValue, request_headers: &HeaderMap) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::VARY, HeaderValue::from_static(PREFLIGHT_VARY));
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT, QUERY"),
    );
    headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static(MAX_AGE),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
        HeaderValue::from_static("true"),
    );
    // Every origin is allowed, and with credentials it is echoed.
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());

    let mut failures: Vec<&str> = Vec::new();
    let method_allowed = request_headers
        .get(header::ACCESS_CONTROL_REQUEST_METHOD)
        .and_then(|m| m.to_str().ok())
        .is_some_and(|m| ALL_METHODS.contains(&m));
    if !method_allowed {
        failures.push("method");
    }
    // All headers are allowed: mirror the requested ones back.
    if let Some(requested) = request_headers.get(header::ACCESS_CONTROL_REQUEST_HEADERS) {
        headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, requested.clone());
    }
    // allow_private_network is False.
    if request_headers.contains_key(&ACR_PRIVATE_NETWORK) {
        failures.push("private-network");
    }

    let (status, body) = if failures.is_empty() {
        (StatusCode::OK, "OK".to_owned())
    } else {
        (
            StatusCode::BAD_REQUEST,
            format!("Disallowed CORS {}", failures.join(", ")),
        )
    };
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

/// `CORSMiddleware.send` for a non-preflight response.
pub fn decorate(headers: &mut HeaderMap, origin: Option<&HeaderValue>) {
    if let Some(origin) = origin {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_CREDENTIALS,
            HeaderValue::from_static("true"),
        );
    }
    // headers["Vary"] = ", ".join([*headers.getlist("Vary"), "Origin"])
    let mut vary: Vec<String> = headers
        .get_all(header::VARY)
        .iter()
        .filter_map(|v| v.to_str().ok().map(str::to_owned))
        .collect();
    vary.push("Origin".to_owned());
    if let Ok(value) = HeaderValue::from_str(&vary.join(", ")) {
        headers.insert(header::VARY, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(headers: &HeaderMap) -> Vec<(String, String)> {
        headers
            .iter()
            .map(|(k, v)| (k.as_str().to_owned(), v.to_str().unwrap().to_owned()))
            .collect()
    }

    fn request_headers(items: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (k, v) in items {
            map.insert(HeaderName::from_static(k), HeaderValue::from_static(v));
        }
        map
    }

    #[test]
    fn simple_response_with_and_without_origin() {
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("2"));
        decorate(&mut headers, None);
        assert_eq!(
            pairs(&headers),
            [
                ("content-length".into(), "2".into()),
                ("vary".into(), "Origin".into())
            ]
        );

        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("2"));
        decorate(
            &mut headers,
            Some(&HeaderValue::from_static("http://localhost:3000")),
        );
        assert_eq!(
            pairs(&headers),
            [
                ("content-length".into(), "2".into()),
                (
                    "access-control-allow-origin".into(),
                    "http://localhost:3000".into()
                ),
                ("access-control-allow-credentials".into(), "true".into()),
                ("vary".into(), "Origin".into()),
            ]
        );

        // An existing Vary keeps its place and gains ", Origin".
        let mut headers = HeaderMap::new();
        headers.insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("2"));
        decorate(&mut headers, None);
        assert_eq!(
            pairs(&headers)[0],
            ("vary".into(), "Accept-Encoding, Origin".into())
        );
    }

    #[test]
    fn preflight_ok_mirrors_requested_headers() {
        let origin = HeaderValue::from_static("http://localhost:3000");
        let response = preflight_response(
            &origin,
            &request_headers(&[
                ("access-control-request-method", "POST"),
                ("access-control-request-headers", "content-type"),
            ]),
        );
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            pairs(response.headers()),
            [
                ("vary".to_owned(), PREFLIGHT_VARY.to_owned()),
                (
                    "access-control-allow-methods".into(),
                    "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT, QUERY".into()
                ),
                ("access-control-max-age".into(), "600".into()),
                ("access-control-allow-credentials".into(), "true".into()),
                (
                    "access-control-allow-origin".into(),
                    "http://localhost:3000".into()
                ),
                ("access-control-allow-headers".into(), "content-type".into()),
                ("content-length".into(), "2".into()),
                ("content-type".into(), "text/plain; charset=utf-8".into()),
            ]
        );
        assert_eq!(
            ALL_METHODS.join(", "),
            "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT, QUERY"
        );
    }

    #[test]
    fn preflight_failures_are_400() {
        let origin = HeaderValue::from_static("http://x");
        let response = preflight_response(
            &origin,
            &request_headers(&[("access-control-request-method", "TRACE")]),
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()["content-length"], "22"); // "Disallowed CORS method"
        assert!(!response
            .headers()
            .contains_key("access-control-allow-headers"));

        let response = preflight_response(
            &origin,
            &request_headers(&[
                ("access-control-request-method", "GET"),
                ("access-control-request-private-network", "true"),
            ]),
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()["content-length"], "31"); // "Disallowed CORS private-network"
    }
}
