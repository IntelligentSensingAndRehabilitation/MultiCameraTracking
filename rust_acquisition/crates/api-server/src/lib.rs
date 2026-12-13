//! `api-server`: the axum REST and WebSocket server that replaces
//! `multi_camera/backend/fastapi.py` with the same wire contract (plan §7.10,
//! Appendix B, Appendix C), so `frontend/acquisition` runs unchanged.
//!
//! Unlike the Python server it stays responsive while cameras are configured,
//! reset or recording (plan §4.2 "Responsive control plane"): nothing blocking
//! runs on a reactor thread, and operations that create or destroy camera
//! handles are serialized by the control lock in [`ctl`].
//!
//! # Written by WP00
//!
//! * [`app`] - builds the router by merging every route module.
//! * [`routes`] - one module per route group, each a stub
//!   `pub fn router() -> Router<AppState>`.
//! * [`ctl`] - the frozen [`ControlPlane`] type (control lock `ctl` plus the
//!   camera-status cache interface).
//!
//! # Module stubs declared by WP00
//!
//! | Module | Package | Content |
//! |---|---|---|
//! | [`state`], [`errors`], [`extract`], [`cors`], [`static_assets`], [`ws`], [`models`], [`wire`], [`mock_engine`], [`shutdown`], `test_control` | WP43 | HTTP core |
//! | [`engine_bridge`] | WP45b | wiring of the routes to the real engine |
//! | [`backend`], `backend_hw` | WP45b | the backend `mct-acq` starts with |
//! | `backend_hw` | WP80 | hardware backend (feature `link-spinnaker`) |
//!
//! The binary is `mct-acq` (`main.rs`, WP43). It binds port 8000 only with
//! `MCT_PRODUCTION=1`; every test uses an ephemeral port or 8001.

pub mod app;
pub mod backend;
pub mod ctl;
pub mod routes;

pub mod cors;
pub mod engine_bridge;
pub mod errors;
pub mod extract;
pub mod mock_engine;
pub mod models;
pub mod preview_h264;
pub mod shutdown;
pub mod state;
pub mod static_assets;
pub mod wire;
pub mod ws;

#[cfg(feature = "link-spinnaker")]
pub mod backend_hw;
#[cfg(feature = "test-control")]
pub mod test_control;

pub use app::build_router;
pub use ctl::{CameraStatusSource, ControlGuard, ControlOp, ControlPlane, LiveReadToken};
pub use state::AppState;
