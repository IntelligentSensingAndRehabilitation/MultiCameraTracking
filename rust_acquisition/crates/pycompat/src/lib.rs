//! `pycompat`: Python-compatible primitives (plan §4.1).
//!
//! Everything whose **bytes** must equal CPython's lives here, so that the
//! sidecar JSON, the REST and WebSocket bodies, the config hash and the SQLite
//! encodings are E0-identical to the Python oracle (plan §2).
//!
//! Module stubs declared by WP00; implemented by WP10:
//!
//! * [`pyjson`] - a `json.dumps`-compatible writer (sidecar and compact
//!   profiles, insertion-ordered dicts, `ensure_ascii`, NaN rules) and a
//!   tolerant reader.
//! * [`pyfloat`] - Python `repr(float)` (`1e+16`, `5.555555555555556e-05`).
//!   Float formatting never goes through `ryu` or `{}`/`{:?}` on an output path.
//! * [`pyround`] - Python `round(x, n)` (correctly rounded, ties to even).
//! * [`isoformat`] - `datetime.isoformat()` and `strftime` helpers, including
//!   the no-fraction case when microseconds are zero (K38).
//! * [`yaml`] - a YAML 1.1 loader with PyYAML `safe_load` semantics that fails
//!   closed on ambiguous scalars.
//! * [`config_hash`] - `camera_config_hash`
//!   (`sha256(json.dumps(cfg, sort_keys=True) [+ "\nsalt=" + salt])[:10]`, B-4).

pub mod config_hash;
pub mod isoformat;
pub mod pyfloat;
pub mod pyjson;
pub mod pyround;
pub mod yaml;
