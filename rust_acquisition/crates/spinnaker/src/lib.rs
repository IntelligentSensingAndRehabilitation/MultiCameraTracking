//! `spinnaker`: the safe RAII wrapper over `spinnaker-sys` (plan §7.2).
//!
//! It implements the `spin-api` `NodeMap`/`Node` and handle traits over FFI and
//! enforces the `SafetyPolicy` inside every node write, command execute, `Init`
//! and discovery call. It depends on `spin-api` and `spinnaker-sys` only and
//! **never** on `acquisition-core` (plan §4.1).
//!
//! Module stubs declared by WP00; implemented by WP51. Everything that touches
//! the SDK is compiled only with the `link-spinnaker` feature; the default build
//! contains no FFI call.
//!
//! * [`err_lock`] - the process-wide `ERR_LOCK` and `SpinError` construction
//!   from returned codes (the SDK's last-error state is process-global).
//! * [`system`], [`interface`], [`camera`], [`streaming`], [`image`] - the RAII
//!   ownership graph `System(Arc)` → lists → `Interface`/`Camera<Uninit>` →
//!   `Camera<Init>` → `Streaming` → `Image<'s>`.
//! * [`node`] - the FFI implementation of `spin_api::{NodeMap, Node}`.

pub mod camera;
pub mod err_lock;
pub mod image;
pub mod interface;
pub mod node;
pub mod streaming;
pub mod system;
