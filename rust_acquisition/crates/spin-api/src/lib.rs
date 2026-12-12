//! `spin-api`: the pure-Rust abstraction of the Spinnaker SDK (plan §4.1, §7.2).
//!
//! This crate has **no FFI**. It defines the interface that every camera
//! backend implements and that the engine is written against:
//!
//! * [`node`] - the low-level GenICam [`NodeMap`]/[`Node`] traits and their value
//!   types. The `spinnaker` crate implements them over `libSpinnaker_C`;
//!   `acquisition-core::scripted` implements them as a node-level fake that
//!   mirrors the Python oracle's `fake_pyspin`.
//! * [`traits`] - the handle-level traits [`SpinApi`], [`InterfaceOps`],
//!   [`RawCamera`], [`StreamOps`] and [`ImageOps`] (the PySpin pointer surface the
//!   Python recorder uses), and [`SimpleCamOps`], the `simple_pyspin.Camera`
//!   facade the engine calls.
//! * [`error`] - [`SpinError`], whose `Display` equals Python's `str(exception)`.
//!
//! These three modules are **frozen by WP00**. The modules below are filled by
//! WP19 without changing them:
//!
//! * [`simple_cam`] - `SimpleCam`, the single implementation of [`SimpleCamOps`],
//!   generic over [`RawCamera`], so the code proven on scripted cameras is the
//!   code that runs on hardware.
//! * [`policy`] - `SafetyPolicy` and the (nodemap kind, node name) allowlist
//!   loaded from `policy/policy.toml` (plan §9.3).
//! * [`surface`] - the per-pointer-class capability table checked against
//!   `fixtures/pyspin_surface.json`.
//! * [`discovery`] - helpers around the [`Discover`] call descriptors.

pub mod error;
pub mod node;
pub mod traits;

pub mod discovery;
pub mod policy;
pub mod simple_cam;
pub mod surface;

pub use error::{PolicyOp, SpinError, SpinErrorCode, SpinResult};
pub use node::{AccessMode, InterfaceType, Node, NodeMap, NodeMapKind, NodeValue};
pub use traits::{
    ChunkSerial, Discover, DiscoverScope, GrabTimeout, ImageOps, ImageStatus, InterfaceOps,
    LibraryVersion, RawCamera, SimpleCamOps, SpinApi, StreamOps,
};
