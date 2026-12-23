//! Route modules, one per group of plan Appendix B. Written by WP00.
//!
//! Every module exposes `pub fn router() -> Router<AppState>` and declares the
//! **full path** of each of its routes. WP00 ships them empty; the listed
//! package fills each one without touching this file or `app.rs`.
//!
//! | Module | Package | Routes |
//! |---|---|---|
//! | [`session`] | WP44 | `/session`, `/participant_by_fin`, `/prior_recordings`, `/update_recording`, `/rename_recording` |
//! | [`images`] | WP44 | `/upload_image` |
//! | [`disk`] | WP44 | `/status` |
//! | [`db`] | WP44 | `/recording_db` |
//! | [`trial`] | WP45a | `/new_trial`, `/preview`, `/stop`, `/validate_sync`, `/recording_status`, `/ws` |
//! | [`config`] | WP45a | `/configs`, `/current_config`, `/rig/recalibrate`, `/restart_acquisition` |
//! | [`cameras`] | WP45a | `/camera_status`, `/reset_cameras`, `/cameras/{serial}/...`, `/cameras/{mac}/force_ip`, `/select_camera` |
//! | [`health`] | WP45a | `/health*`, `/ws/diagnostics` |
//! | [`preview_ws`] | WP45a | `/video_ws` |
//! | [`dj_proxy`] | WP46 | `/calibrate`, `/process_session`, `/mesh`, `/smpl`, `/smpl_trials` (proxied to the DJ bridge) |

use axum::Router;

use crate::state::AppState;

pub mod cameras;
pub mod config;
pub mod db;
pub mod disk;
pub mod dj_proxy;
pub mod health;
pub mod images;
pub mod preview_ws;
pub mod session;
pub mod trial;

/// The constructor every route module exposes as `router`.
pub type RouteGroup = fn() -> Router<AppState>;

/// Every route group with its router constructor, in merge order.
pub const GROUPS: [(&str, RouteGroup); 10] = [
    ("session", session::router),
    ("images", images::router),
    ("disk", disk::router),
    ("db", db::router),
    ("trial", trial::router),
    ("config", config::router),
    ("cameras", cameras::router),
    ("health", health::router),
    ("preview_ws", preview_ws::router),
    ("dj_proxy", dj_proxy::router),
];

/// All route groups merged.
pub fn router() -> Router<AppState> {
    GROUPS.iter().fold(Router::new(), |app, (_, group)| app.merge(group()))
}
