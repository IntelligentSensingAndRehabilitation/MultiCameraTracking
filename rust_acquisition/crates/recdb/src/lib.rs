//! `recdb`: the acquisition SQLite database `data/recordings.db` (plan §6.3),
//! with DDL, migrations and value encodings identical to what SQLAlchemy
//! produces for `multi_camera/backend/recording_db.py`.
//!
//! Module stubs declared by WP00; implemented by WP40:
//!
//! * [`schema`] - `CREATE TABLE` statements, byte-identical to SQLAlchemy's.
//! * [`migrations`] - `_ensure_session_fin_column`,
//!   `_ensure_recording_metadata_columns`, `_wrap_legacy_comment`.
//! * [`encodings`] - SQLAlchemy's DateTime/Date/JSON/Boolean storage formats.
//! * [`models`] - row and output models (`RecordingOut`, `SessionOut`, ...).
//! * [`crud`] - the queries used by the acquisition routes.
//! * [`store`] - the dedicated database thread and its handle.

pub mod crud;
pub mod encodings;
pub mod migrations;
pub mod models;
pub mod schema;
pub mod store;
