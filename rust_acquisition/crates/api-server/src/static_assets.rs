//! The five documents FastAPI serves itself: the index page and the
//! OpenAPI/Swagger/ReDoc documents (plan §8 L0, D11).
//!
//! The bytes are the Python oracle's goldens (`fixtures/golden/`), embedded
//! at compile time: `GET /` renders a Jinja template with no variables, and
//! the OpenAPI document is frozen because the route set is. The goldens are
//! **provisional** until D11 regenerates them from the production image.

use axum::extract::Request;
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use http::StatusCode;

use crate::errors::bytes_response;
use crate::state::AppState;

const HTML: &str = "text/html; charset=utf-8";
const JSON: &str = "application/json";

/// One embedded document.
#[derive(Debug, Clone, Copy)]
pub struct StaticDoc {
    /// Request path.
    pub path: &'static str,
    /// `content-type` value.
    pub content_type: &'static str,
    /// The golden's file name under `fixtures/golden/`.
    pub golden: &'static str,
    /// The document.
    pub bytes: &'static [u8],
}

/// The documents, in route order.
pub const DOCS: [StaticDoc; 5] = [
    StaticDoc {
        path: "/openapi.json",
        content_type: JSON,
        golden: "openapi.json",
        bytes: include_bytes!("../../../fixtures/golden/openapi.json"),
    },
    StaticDoc {
        path: "/docs",
        content_type: HTML,
        golden: "docs.html",
        bytes: include_bytes!("../../../fixtures/golden/docs.html"),
    },
    StaticDoc {
        path: "/docs/oauth2-redirect",
        content_type: HTML,
        golden: "docs_oauth2_redirect.html",
        bytes: include_bytes!("../../../fixtures/golden/docs_oauth2_redirect.html"),
    },
    StaticDoc {
        path: "/redoc",
        content_type: HTML,
        golden: "redoc.html",
        bytes: include_bytes!("../../../fixtures/golden/redoc.html"),
    },
    StaticDoc {
        path: "/",
        content_type: HTML,
        golden: "index.html",
        bytes: include_bytes!("../../../fixtures/golden/index.html"),
    },
];

fn serve(doc: &'static StaticDoc) -> Response {
    bytes_response(StatusCode::OK, doc.content_type, doc.bytes.to_vec())
}

/// The routes for [`DOCS`]. `HEAD` handling (allowed for the four Starlette
/// document routes, 405 for `/`) is decided by the route table in
/// [`crate::app`]; the body of a `HEAD` response is dropped there too.
pub fn router() -> Router<AppState> {
    DOCS.iter().fold(Router::new(), |router, doc| {
        router.route(doc.path, get(move |_: Request| async move { serve(doc) }))
    })
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Fixture access shared by the unit tests of this crate.

    use std::path::PathBuf;

    use pycompat::pyjson::{PyInt, PyValue};

    /// `rust_acquisition/fixtures/<rel>`.
    pub fn fixture_path(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(rel)
    }

    /// The fixture's bytes.
    pub fn fixture_bytes(rel: &str) -> Vec<u8> {
        let path = fixture_path(rel);
        std::fs::read(&path)
            .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()))
    }

    /// The fixture parsed as JSON (test metadata only; never wire bytes).
    pub fn fixture_json(rel: &str) -> serde_json::Value {
        serde_json::from_slice(&fixture_bytes(rel))
            .unwrap_or_else(|e| panic!("fixture {rel} is not JSON: {e}"))
    }

    /// A fixture value as a Python value. Integers keep full precision
    /// (`serde_json` is built with `arbitrary_precision` off, so integers
    /// beyond 64 bits must be given to [`pycompat::pyjson::loads`] as text
    /// instead; fixtures carry those as `*_json` strings).
    pub fn json_to_py(value: &serde_json::Value) -> PyValue {
        match value {
            serde_json::Value::Null => PyValue::None,
            serde_json::Value::Bool(b) => PyValue::Bool(*b),
            serde_json::Value::Number(n) => {
                if n.is_f64() {
                    PyValue::Float(n.as_f64().unwrap())
                } else {
                    PyValue::Int(PyInt::parse_decimal(&n.to_string()).unwrap())
                }
            }
            serde_json::Value::String(s) => PyValue::str(s.as_str()),
            serde_json::Value::Array(items) => {
                PyValue::List(items.iter().map(json_to_py).collect())
            }
            serde_json::Value::Object(map) => PyValue::Dict(
                map.iter()
                    .map(|(k, v)| (PyValue::str(k.as_str()), json_to_py(v)))
                    .collect(),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    /// L0: the embedded documents are the goldens the manifest lists.
    #[test]
    fn embedded_documents_are_the_goldens() {
        let manifest = fixture_json("golden/MANIFEST.json");
        for doc in &DOCS {
            assert_eq!(
                doc.bytes,
                fixture_bytes(&format!("golden/{}", doc.golden)).as_slice(),
                "{}",
                doc.golden
            );
            assert!(!doc.bytes.is_empty());
        }
        // The manifest marks the set provisional until D11.
        assert!(manifest["status"]
            .as_str()
            .unwrap()
            .starts_with("PROVISIONAL"));
        // Sizes recorded by the contract_static transcript.
        let transcript = fixture_json("api/transcripts/contract_static.json");
        let mut checked = 0;
        for event in transcript["events"].as_array().unwrap() {
            let Some(golden) = event["response"]["body_golden"].as_str() else {
                continue;
            };
            let doc = DOCS
                .iter()
                .find(|d| format!("golden/{}", d.golden) == golden)
                .expect("golden is embedded");
            assert_eq!(event["request"]["target"].as_str().unwrap(), doc.path);
            assert_eq!(
                event["response"]["body_length"].as_u64().unwrap(),
                doc.bytes.len() as u64
            );
            checked += 1;
        }
        assert_eq!(checked, 5);
    }
}
