//! The own SPSC lane ring (queue architecture §4.3, Q29).
//!
//! **Deferred (plan §14.2 X6): empty in the first pass.** Lanes run on a
//! `crossbeam-channel` bounded channel ([`crate::lane`]), which gives the
//! semantics the design needs: bounded, a non-blocking `try_send`, and end of
//! stream by dropping the sender, reported to the consumer only after the
//! last buffered item ("EOS, then drain").
//!
//! # Extension point
//!
//! The later pass adds `Ring<LaneItem>` here, written over
//! [`crate::sync_shim`] so that loom explores the real code, with a parked
//! consumer and an out-of-band EOS flag. It replaces two things in
//! [`crate::lane`] and nothing else: the `Sender` inside `LaneTx` (push) and
//! the `recv_timeout` loop of the encode thread (the normative consumer
//! `pop → EOS? → drain → park`). The capacity formula
//! ([`crate::overflow::lane_capacity`]), the parity item bound, the counters
//! and the T3 stress tests (`tests/lane_stress.rs`) carry over unchanged; the
//! loom models are added next to the ring.
