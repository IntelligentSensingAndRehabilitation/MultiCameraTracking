//! `acquisition-core`: the acquisition engine, without any FFI (plan §4.1).
//!
//! A re-implementation of `FlirRecorder`
//! (`multi_camera/acquisition/flir_recording_api.py`) against the `spin-api`
//! traits, so the same engine code runs on scripted cameras (the hardware-free
//! equivalence proof against the Python oracle) and on real cameras (through
//! `acquisition-hw`). Video goes through `encoder::EncoderSink`; the sidecar
//! JSON bytes come from `pycompat`.
//!
//! # Frozen by WP00
//!
//! * [`types`] - [`FrameMeta`], [`SyncedRow`], [`BufferMode`], the abort types
//!   ([`TrialEpoch`], [`CamAbort`], [`HardAbort`]), [`LaneItem`], the pixel
//!   arena signatures ([`Arena`], [`LanePool`], [`SlabRef`]), [`CameraGeometry`]
//!   and the first-pass placeholder [`Quarantine`].
//! * [`engine_handle`] - the [`EngineHandle`] trait (the server's view of the
//!   engine), [`StatusBus`] and their value types.
//! * [`clock`] - [`Clock`], with the system clock and a manual test clock.
//! * [`sync_shim`] - the `cfg(loom)` re-export shim for lock-free code.
//!
//! # Module stubs declared by WP00
//!
//! | Module | Package | Content |
//! |---|---|---|
//! | [`sched`] | WP01b | `Sched`: every interleaving-dependent observation (placeholder) |
//! | [`config`], [`naming`], [`config_meta`] | WP11 | YAML config, `update_filename`, `_prepare_config_metadata` |
//! | [`timespread`] | WP12 | `calculate_timespread_drift` |
//! | [`sidecar`] | WP13 | port of `write_metadata_queue` |
//! | [`errors`], [`console`], [`serial_chunk`], [`diag`] | WP14 | classify, console lines, serial decode, `_fire_diagnostic_once` |
//! | [`scripted`] | WP20 | `ScriptedSpin`, the node-level fake backend |
//! | [`configure`], [`status`] | WP21 | configure, PTP sync, state machine |
//! | [`grab`], [`skip`], [`buffers`], [`eventlog`] | WP22 | grab loop, skip recovery, arenas, event logs |
//! | [`aligner`] | WP23 | port of `process_synchronized_metadata` |
//! | [`engine`], [`teardown`], [`maintenance`], [`validate`], [`camera_status`] | WP24 | orchestration and maintenance |
//! | [`lane`], [`overflow`] | WP26 | lane runtime, L0/L3 overflow policy |
//! | [`synth`] | WP27 | `SynthSpin` |
//! | [`lane_ring`], [`watchdog`], [`quarantine`], [`affinity`] | deferred (§14) | own SPSC ring, lane watchdog, quarantine, cpusets |

pub mod clock;
pub mod engine_handle;
pub mod sync_shim;
pub mod types;

pub mod affinity;
pub mod aligner;
pub mod buffers;
pub mod camera_status;
pub mod config;
pub mod config_meta;
pub mod configure;
pub mod console;
pub mod diag;
pub mod engine;
pub mod errors;
pub mod eventlog;
pub mod grab;
pub mod lane;
pub mod lane_ring;
pub mod maintenance;
pub mod naming;
pub mod overflow;
pub mod quarantine;
pub mod sched;
pub mod scripted;
pub mod serial_chunk;
pub mod sidecar;
pub mod skip;
pub mod status;
pub mod synth;
pub mod teardown;
pub mod timespread;
pub mod validate;
pub mod watchdog;

pub use clock::{Clock, ManualClock, SystemClock};
pub use engine_handle::{
    CameraStatus, ConfigureRequest, DiagLevel, DiagValue, DiagnosticEnvelope, EngineError,
    EngineHandle, ForceIpOutcome, ForceIpRequest, PreviewSink, StatusBus, StatusEvent,
    SyncValidation, TrialRecord, TrialRequest, BUSY_STATES,
};
pub use types::{
    Arena, ArenaError, BufferMode, CamAbort, CameraGeometry, FrameMeta, HardAbort, LaneItem,
    LanePool, MetaItem, PacketKind, Quarantine, SegTag, SerialMsg, SlabRef, SyncedRow, TrialEpoch,
};
