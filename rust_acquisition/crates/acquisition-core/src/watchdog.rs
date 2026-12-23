//! The lane watchdog (queue architecture §4.2, §4.7, §4.8).
//!
//! **Deferred (plan §14.2 X2, X4, X18): empty in the first pass.** There is
//! no 1 Hz watchdog thread: no wedge detection (DV27), no L3+ alarm, no L4s
//! shedding, no DV25b, no slow/silent-camera warnings. In the first pass an
//! encoder or I/O error stops that lane's video ([`crate::lane`]), and an
//! encode thread that does not return within its shutdown bound makes the
//! lane report `Stuck` and ask for a process restart.
//!
//! # Extension point
//!
//! The watchdog needs nothing new from the lane to act:
//!
//! * it reads `Lane::observe` (backlog, `lag_s`, the ladder) and the sink's
//!   `LaneHealth` (`in_ffi_since`, `downstream_blocked_since`; frozen as an
//!   empty placeholder in `encoder::sink`);
//! * a wedge or an L4s shed is `LaneStats::fail(reason)`: the grab thread
//!   bypasses the lane from its next frame and a parity push blocked on the
//!   item bound returns within its wake-up, which `tests/lane_runtime.rs`
//!   already exercises through that call;
//! * `LaneAbort::abort_finalize` makes the mux finalize what it has;
//! * the ladder levels beyond L3 are new variants of
//!   [`crate::overflow::Level`] decided in [`crate::overflow::Policy`].
