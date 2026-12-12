//! `acquisition-hw`: the hardware side of the Rust engine (plan §4.1, WP60).
//!
//! It joins `acquisition-core` (engine, no FFI) and `spinnaker` (FFI), which
//! must not depend on each other.
//!
//! * [`spin_real`] - the real `SpinApi` backend: the `spinnaker` system with
//!   the write log as its event sink, behind the pre-Init gate, the
//!   found-state check and the leave-as-found restore; the H2 error samples.
//! * [`write_log`] - the Rust write log of H1.
//! * [`gate`] - the allocation / window gate, evaluated by the Python
//!   harness.
//! * [`rig`] - the backend a run records on: the gated real backend,
//!   measured, with optional SynthSpin lanes (H4m).
//! * [`meter`] - the host-side measurements behind the `REPORT.json` fields
//!   the WP70 gates read.
//! * [`sinks`] - the observed encoder sinks: lane metrics, NVENC session
//!   balance, the raw tap of H6.
//! * [`session`] - the engine wiring and the commands of `rs_engine`.
//! * [`watch`] - the PTP watchdog, the run watchdog and `ABORTED.json`.
//! * [`runner`] - everything `rs_engine` does after parsing, generic over the
//!   backend so that it is tested on `ScriptedSpin`.
//! * [`tap`] - `rs_engine encode-tap` (offline; no camera, no SDK).
//! * [`cli`] - the command line of `rs_engine`.
//!
//! Every module compiles and is tested without the `link-spinnaker` feature:
//! the `spinnaker` crate then has no function table that points into the SDK,
//! so nothing here can reach it. Only `spin_real::open`, which the `rs_engine`
//! binary hands to [`runner::run`], needs the feature.

pub mod cli;
pub mod gate;
pub mod meter;
pub mod reset;
pub mod rig;
pub mod runner;
pub mod session;
pub mod sinks;
pub mod spin_real;
pub mod tap;
pub mod watch;
pub mod write_log;
