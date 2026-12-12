//! A `json.dumps`-compatible writer, a `json.loads`-compatible reader, and the
//! Python value model they share.
//!
//! # Value model
//!
//! [`PyValue`] mirrors the Python objects that reach `json.dump` in the
//! acquisition code: `None`, `bool`, arbitrary-precision `int` ([`PyInt`]),
//! `float`, `str` ([`PyStr`], which can hold the lone surrogates a Python
//! `str` can), `list`, and insertion-ordered `dict` with scalar keys of any of
//! those types (YAML camera serials are `int` keys).
//!
//! # Writer profiles
//!
//! | Profile | Python | Used for |
//! |---|---|---|
//! | [`Profile::SIDECAR`] | `json.dump(obj, f)` | sidecar `.json` files (plan §6.2) |
//! | [`Profile::SIDECAR_SORTED`] | `json.dumps(obj, sort_keys=True)` | config-hash pre-image (plan §7.4) |
//! | [`Profile::COMPACT`] | Starlette `WebSocket.send_json` | WebSocket bodies (plan §7.10, K36) |
//! | [`Profile::COMPACT_STRICT`] | Starlette `JSONResponse.render` | REST bodies (plan §7.10, K20) |
//!
//! The writer reproduces CPython's bytes: separators, `ensure_ascii` escapes
//! with lowercase hex and UTF-16 surrogate pairs, `NaN` / `Infinity` /
//! `-Infinity`, float `repr` ([`crate::pyfloat`]), big ints, and stringified
//! non-string keys (`1`, `1.5`, `true`, `null`). Failures correspond to the
//! Python exceptions ([`DumpError::python_exception`]).
//!
//! # Reader
//!
//! [`loads`] accepts what `json.loads` accepts with default arguments,
//! including `NaN`, `Infinity`, `-Infinity`, integers of any size and
//! `\uXXXX` escapes that form lone surrogates, and rejects what it rejects
//! (control characters in strings, trailing data, a leading BOM in text).

mod reader;
mod value;
mod writer;

pub use reader::{loads, loads_bytes, LoadError, MAX_DEPTH};
pub(crate) use value::CanonicalKey;
pub use value::{PyInt, PyStr, PyValue};
pub use writer::{
    dumps, dumps_into, write_float, write_key, write_str, DumpError, Profile,
};
