//! The camera quarantine registry (DV27, queue architecture §4.8 item 4).
//!
//! **Deferred (plan §14.2 X4): empty in the first pass.** Nothing is
//! quarantined. A thread that does not return within its bound is detached,
//! the lane (or, for a grab thread, the engine) sets `needs_restart`, and
//! configure refuses until the process restarts.
//!
//! # Extension point
//!
//! The registry implements the frozen [`crate::types::Quarantine`] trait
//! (today an empty placeholder) and is consumed by the engine's teardown and
//! configure: serials whose handle a detached thread may still touch never
//! see `EndAcquisition`, `DeInit` or `Release` again. GPU quarantine is
//! requested through `EncoderSink::quarantine_gpu()`. The lane side already
//! reports what the registry needs: `LaneOutcome::Stuck` names the lane whose
//! encode thread was detached together with its sink.
