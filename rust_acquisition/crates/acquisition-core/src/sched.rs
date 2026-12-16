//! `Sched`: the seam through which the engine makes every
//! interleaving-dependent observation. Frozen by WP01b together with
//! `rust_acquisition/fixtures/trace_schema.json` (one version number in both:
//! [`TRACE_SCHEMA_VERSION`]) and documented line by line against the Python
//! oracle in `rust_acquisition/docs/TRACE.md`.
//!
//! # Why
//!
//! The multithreaded Python recorder is not deterministic: `queue_depths`,
//! `sync_wait_cycles`, `sync_bottleneck_cameras`, the row a stop lands on, the
//! contents of rollover files and more depend on how the OS interleaved the
//! grab threads, the aligner and the JSON writer (plan §2, Appendix A.4,
//! "E1-R fields"). Those fields are proven equal by **trace replay**: the
//! oracle records every observation that depends on interleaving, and the Rust
//! aligner, JSON writer and grab stop logic, written as state machines over
//! [`Sched`], consume that recording and must produce the same bytes.
//!
//! # The contract
//!
//! * Engine code makes an interleaving-dependent observation **only** by
//!   calling a [`Sched`] method. There is one method per observation kind and
//!   one schema entry per kind ([`ObservationKind`], [`SCHED_METHODS`]); a test
//!   keeps the three sets equal.
//! * [`LiveSched`] answers from the real world (channels, stop latches, the
//!   [`Clock`]) and can record what it answered as a [`Trace`].
//! * [`ReplaySched`] answers from a [`Trace`], recorded by the Python oracle
//!   (`producer: "python-oracle"`) or by a live Rust run (`"rust-live"`,
//!   self-replay). It panics with a [`TraceDivergence`] message as soon as the
//!   engine asks for something the trace does not contain at that point.
//! * The metadata and JSON channels are the newtypes [`MetaChannel`] and
//!   [`JsonChannel`]. They have **no** public observation API (`len`,
//!   `is_empty`, `try_recv`, `recv`, `send`): the only way to look at them is
//!   through a [`Sched`]. A `trybuild` test in this module proves that direct
//!   access does not compile.
//!
//! ```compile_fail,E0599
//! let chan = acquisition_core::sched::MetaChannel::bounded(4);
//! let _ = chan.len(); // no such method: use Sched::row_queue_depths
//! ```
//!
//! ```compile_fail,E0599
//! let chan = acquisition_core::sched::JsonChannel::bounded(4);
//! let _ = chan.is_empty(); // no such method
//! ```
//!
//! # Observation classes
//!
//! | Class | Meaning | Live | Replay |
//! |---|---|---|---|
//! | `input` | A value the engine reads | returns the real value | returns the trace's value |
//! | `check` | An action the engine reports | performs it | verifies it equals the trace |
//! | `marker` | Context for the reader of a trace | performs it | ignored |
//!
//! Some input kinds are **sparse**: they are recorded only when the value is
//! not the default (a timed-out grab wait, a refused frame, an active camera
//! abort). On replay their absence means the default. This keeps a Python
//! trace, which has no such events, replayable by the Rust engine.
//!
//! # What is not on `Sched`
//!
//! Sleeping (`time.sleep(0.1)` in the aligner, K30) goes through
//! [`Clock::sleep`]; a replay supplies a clock that does not block. Lane
//! rings, slab pools and packet rings are not observable through `Sched` and
//! never affect an E1-R field (plan Appendix A.4, queue pass).
//!
//! # Extension points (plan §14)
//!
//! Deferred mechanisms that will need new observation kinds (the overflow
//! ladder beyond L3, DV25b, quarantine) add a variant to the
//! `observation_kinds!` table, a method to the `sched_trait!` list and a schema
//! entry, and bump [`TRACE_SCHEMA_VERSION`]; the equality test fails until all
//! three agree.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::ThreadId;
use std::time::Duration;

use arc_swap::ArcSwapOption;
use chrono::NaiveDateTime;
use crossbeam_channel::{Receiver, RecvTimeoutError, SendTimeoutError, Sender};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::clock::Clock;
use crate::types::{BufferMode, FrameMeta, MetaItem, SegTag, SerialMsg, SyncedRow};

// ---------------------------------------------------------------------------
// Version
// ---------------------------------------------------------------------------

/// The one version number shared by the [`Sched`] trait, the trace file format
/// and `fixtures/trace_schema.json` (`properties.version.const` and
/// `x-sched-version`). Any change to a method signature, an observation kind or
/// a payload field bumps it in all three places.
pub const TRACE_SCHEMA_VERSION: u32 = 1;

/// The `schema` tag of a trace file.
pub const TRACE_SCHEMA_NAME: &str = "mct-acq-trace";

// ---------------------------------------------------------------------------
// Small value types of the contract
// ---------------------------------------------------------------------------

/// A camera, as its index into the trial's `cam_serials` (the aligner's
/// column order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CamIdx(pub u16);

impl CamIdx {
    /// The index as a `usize`.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// The three places where the aligner reads `time.monotonic()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MonoSite {
    /// `wait_start = time.monotonic()` on the first any-empty iteration of a
    /// wait (`fra:2020`).
    WaitStart,
    /// `elapsed = time.monotonic() - wait_start` on later iterations, at
    /// diagnostics level >= 1 (`fra:2022`).
    WaitElapsed,
    /// `wait_start = time.monotonic()` after a timeout event was appended
    /// (`fra:2038`).
    WaitReset,
}

/// Where the stop latches are cleared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopClearSite {
    /// First statements of `start_acquisition` (the K31 fix in the oracle O).
    Start,
    /// After the grab and aligner threads have finished (`fra:2170-2171`).
    Teardown,
}

/// The result of [`Sched::meta_put`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaPutOutcome {
    /// The item is in the camera's metadata channel.
    Sent,
    /// The channel stayed full for the whole timeout. Nothing was sent; the
    /// caller checks its camera abort and tries again.
    TimedOut,
    /// The aligner has exited and dropped its receivers. Nothing was sent; the
    /// grab thread stops publishing and keeps recording (`meta_closed`, K46).
    Closed,
}

/// The admission decision for one grabbed frame (B-33a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Admission {
    /// A slab was acquired; the frame is recorded. The default: parity mode
    /// and Python always admit.
    Admitted,
    /// Production `drop_as_gap`: the lane's arena was exhausted, the frame is
    /// released and later shows up as an ordinary frame-id gap (DV22).
    Refused,
    /// The lane's video has stopped; the frame is admitted without a slab and
    /// its metadata is still published.
    Bypass,
}

/// Why the aligner left its loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignerExit {
    /// `frame_idx` reached `max_frames` (max-frame mode).
    MaxFrames,
    /// `frame_idx == stop_frame` after a stop (`fra:2006-2008`).
    StopFrame,
    /// A popped item was the end marker (Python: `None`, the aligner thread
    /// dies on `TypeError`, K6).
    EndItem,
    /// Stop liveness (DV25): the cameras it was waiting for were silent.
    StopLiveness,
    /// The aligner unwound; see [`AlignerExitGuard`].
    Panic,
}

/// One item of the JSON channel (aligner to JSON writer).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonItem {
    /// One synchronized row.
    Row(Box<SyncedRow>),
    /// End of the trial's rows (Python's `None` sentinel, `fra:2229`).
    End,
}

/// The two wall-clock readings taken when a row is formed
/// (`initialize_frame_metadata`, `fra:1411-1412`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowTimes {
    /// `datetime.utcnow()`.
    pub utc: NaiveDateTime,
    /// `datetime.now()`.
    pub local: NaiveDateTime,
}

/// The six per-camera error counters (`camera_error_counters`,
/// `fra:1689-1698`), in Python's key order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorCounters {
    pub incomplete_frames: u64,
    pub exceptions: u64,
    pub image_none: u64,
    pub bad_frames: u64,
    pub total_acquired: u64,
    pub frame_id_gaps: u64,
}

/// A `config_metadata` key that only exists once teardown has attached it
/// (`fra:2183-2200`). A rollover file contains it only if the JSON writer ran
/// late (K8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LateKey {
    CameraStreamStats,
    SystemSnapshots,
    PtpOffsetEnd,
    CameraTemperatureEnd,
    TimespreadAlerts,
    SyncTimeoutEvents,
}

/// What the JSON writer saw of the **live** `config_metadata` while it
/// serialized one file (K8). Everything else in a file is either row data or
/// fixed at trial start.
///
/// The values are progress points, not opaque JSON: how long the two live event
/// lists were, the counter values, and which teardown keys already existed.
/// The writer builds the file from its own state cut at these points, so replay
/// still exercises the real serialization.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LiveConfig {
    /// Teardown keys present in the file.
    pub present: Vec<LateKey>,
    /// Length of `frame_skip_events` as serialized (a prefix of the trial's
    /// log in [`Sched::skip_event`] slot order).
    pub frame_skip_events: u64,
    /// Length of `ptp_jump_events` as serialized.
    pub ptp_jump_events: u64,
    /// `camera_error_summary` as serialized, in `cam_serials` order.
    pub camera_error_counters: Vec<ErrorCounters>,
}

/// The live list lengths the JSON writer read **after** writing a file, for
/// the console summary and the record (`_print_ptp_jump_summary`,
/// `_print_trial_skips`, `fra:803-804`, `879-880`). They can exceed the
/// lengths in [`LiveConfig`] because the lists keep growing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RecordCounts {
    /// `len(config_metadata["frame_skip_events"])`: the record's
    /// `frame_skip_count`.
    pub frame_skip_events: u64,
    /// `len(config_metadata["ptp_jump_events"])` (console only).
    pub ptp_jump_events: u64,
}

/// `time.monotonic()` as the Python float CPython returns for a
/// `CLOCK_MONOTONIC` reading of `ns` nanoseconds (`_PyTime_AsSecondsDouble`).
/// Float arithmetic on these values (`elapsed`, `round(elapsed, 2)`) is then
/// bit-identical to Python's.
pub fn monotonic_py_float(ns: u64) -> f64 {
    const SEC_TO_NS: u64 = 1_000_000_000;
    if ns.is_multiple_of(SEC_TO_NS) {
        (ns / SEC_TO_NS) as f64
    } else {
        (ns as f64) / 1e9
    }
}

/// The capacity of the metadata and JSON channels (plan §4.4, DV26).
///
/// * parity: `max_frames`, Python's `Queue(max_frames)`. `0` means unbounded,
///   as `Queue(0)` does.
/// * production: `max(max_frames + 1, ceil(meta_capacity_s * fps))`.
pub fn meta_capacity(mode: BufferMode, max_frames: usize, fps: f64, meta_capacity_s: f64) -> usize {
    match mode {
        BufferMode::Parity => max_frames,
        BufferMode::Production => {
            let by_time = (meta_capacity_s * fps).ceil();
            let by_time = if by_time.is_finite() && by_time > 0.0 { by_time as usize } else { 0 };
            by_time.max(max_frames.saturating_add(1))
        }
    }
}

// ---------------------------------------------------------------------------
// SchedValue: an opaque, order-preserving value tree
// ---------------------------------------------------------------------------

/// A JSON-like value with insertion-ordered dicts and exact floats, used for
/// the SystemMonitor snapshots that pass through [`Sched`].
///
/// In a trace file a float is written as `{"$f64": "<16 hex digits>"}` (the
/// IEEE-754 bits, big-endian), optionally with a human-readable `"repr"`.
/// Plain JSON numbers must be integers. This keeps every float, including
/// NaN and infinities, bit-exact across Python and Rust JSON parsers.
#[derive(Debug, Clone, PartialEq)]
pub enum SchedValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<SchedValue>),
    /// Key order is the Python dict's insertion order.
    Dict(Vec<(String, SchedValue)>),
}

impl SchedValue {
    /// Look up a key of a dict.
    pub fn get(&self, key: &str) -> Option<&SchedValue> {
        match self {
            Self::Dict(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The trace-file encoding.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(*b),
            Self::Int(i) => Value::from(*i),
            Self::Float(f) => {
                let mut m = Map::new();
                m.insert("$f64".into(), Value::String(format!("{:016x}", f.to_bits())));
                Value::Object(m)
            }
            Self::Str(s) => Value::String(s.clone()),
            Self::List(items) => Value::Array(items.iter().map(Self::to_json).collect()),
            Self::Dict(items) => {
                Value::Object(items.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
            }
        }
    }

    /// Decode the trace-file encoding.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        Ok(match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => match n.as_i64() {
                Some(i) => Self::Int(i),
                None => {
                    return Err(format!(
                        "number {n} is not an i64; floats must be written as \
                         {{\"$f64\": \"<hex bits>\"}}"
                    ))
                }
            },
            Value::String(s) => Self::Str(s.clone()),
            Value::Array(items) => {
                Self::List(items.iter().map(Self::from_json).collect::<Result<_, _>>()?)
            }
            Value::Object(m) => {
                if let Some(bits) = m.get("$f64") {
                    if m.keys().any(|k| k != "$f64" && k != "repr") {
                        return Err("a \"$f64\" object may only also hold \"repr\"".into());
                    }
                    let text = bits.as_str().ok_or("\"$f64\" must be a string")?;
                    if text.len() != 16 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err(format!("\"$f64\" must be 16 hex digits, got {text:?}"));
                    }
                    let bits = u64::from_str_radix(text, 16).map_err(|e| e.to_string())?;
                    Self::Float(f64::from_bits(bits))
                } else {
                    Self::Dict(
                        m.iter()
                            .map(|(k, v)| Ok((k.clone(), Self::from_json(v)?)))
                            .collect::<Result<_, String>>()?,
                    )
                }
            }
        })
    }
}

impl Serialize for SchedValue {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_json().serialize(s)
    }
}

impl<'de> Deserialize<'de> for SchedValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        Self::from_json(&v).map_err(serde::de::Error::custom)
    }
}

// ---------------------------------------------------------------------------
// The observation kinds
// ---------------------------------------------------------------------------

/// How replay treats an observation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObservationClass {
    /// Replay returns the trace's value.
    Input,
    /// Replay verifies the engine's action against the trace.
    Check,
    /// Replay ignores it.
    Marker,
}

impl ObservationClass {
    /// The schema spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Check => "check",
            Self::Marker => "marker",
        }
    }
}

/// Which state machine makes an observation; one replay stream per role (and
/// per camera for [`Role::Grab`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// `process_synchronized_metadata`.
    Aligner,
    /// `get_camera_image`, one per camera.
    Grab,
    /// `write_metadata_queue`.
    Writer,
    /// Anything else: the API thread, start, teardown.
    Control,
}

impl Role {
    /// The schema spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Aligner => "aligner",
            Self::Grab => "grab",
            Self::Writer => "writer",
            Self::Control => "control",
        }
    }
}

/// Who can produce an observation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Producers {
    /// The Python oracle and the Rust engine.
    Both,
    /// Only the Rust engine (liveness fixes and production buffer mode that
    /// Python does not have). Never present in a `python-oracle` trace.
    RustOnly,
}

macro_rules! observation_kinds {
    ($(
        $(#[$doc:meta])*
        $variant:ident = $name:literal, $class:ident, $role:ident, $producers:ident,
        sparse = $sparse:literal;
    )*) => {
        /// Every kind of interleaving-dependent observation. The names are the
        /// `kind` strings of trace events, the keys of the schema's
        /// `x-observation-kinds` and the method names of [`Sched`].
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum ObservationKind {
            $( $(#[$doc])* $variant, )*
        }

        impl ObservationKind {
            /// All kinds, in the order of the [`Sched`] methods.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            /// The `kind` string.
            pub const fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)* }
            }

            /// How replay treats the kind.
            pub const fn class(self) -> ObservationClass {
                match self { $(Self::$variant => ObservationClass::$class,)* }
            }

            /// The state machine that makes the observation.
            pub const fn role(self) -> Role {
                match self { $(Self::$variant => Role::$role,)* }
            }

            /// Who can produce the kind.
            pub const fn producers(self) -> Producers {
                match self { $(Self::$variant => Producers::$producers,)* }
            }

            /// `true` if the kind is recorded only for a non-default value.
            pub const fn sparse(self) -> bool {
                match self { $(Self::$variant => $sparse,)* }
            }

            /// Parse a `kind` string.
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|k| k.name() == name)
            }
        }
    };
}

observation_kinds! {
    /// Stop latches cleared.
    StopClear = "stop_clear", Marker, Control, Both, sparse = false;
    /// `stop_acquisition()`.
    StopRequest = "stop_request", Marker, Control, Both, sparse = false;
    /// Aligner reads `stop_recording`.
    AlignerStopRecording = "aligner_stop_recording", Input, Aligner, Both, sparse = false;
    /// Aligner reads `stop_frame_set`.
    AlignerStopFrameSet = "aligner_stop_frame_set", Input, Aligner, Both, sparse = false;
    /// Aligner sets the stop frame.
    SetStopFrame = "set_stop_frame", Check, Aligner, Both, sparse = false;
    /// Aligner reads `stop_frame`.
    AlignerStopFrame = "aligner_stop_frame", Input, Aligner, Both, sparse = false;
    /// First `empty()` scan of an aligner iteration.
    EmptyScanFirst = "empty_scan_first", Input, Aligner, Both, sparse = false;
    /// Second `empty()` scan (the bottleneck cameras).
    EmptyScanSecond = "empty_scan_second", Input, Aligner, Both, sparse = false;
    /// Aligner reads `time.monotonic()`.
    AlignerMonotonic = "aligner_monotonic", Input, Aligner, Both, sparse = false;
    /// `qsize()` vector of a sync-timeout event.
    TimeoutQueueDepths = "timeout_queue_depths", Input, Aligner, Both, sparse = false;
    /// `get_latest_snapshot()`.
    LatestSnapshot = "latest_snapshot", Input, Aligner, Both, sparse = false;
    /// `qsize()` vector of a row (`queue_depths`).
    RowQueueDepths = "row_queue_depths", Input, Aligner, Both, sparse = false;
    /// One `acquisition_queue[c].get()`.
    AlignerGet = "aligner_get", Input, Aligner, Both, sparse = false;
    /// `utcnow()` and `now()` of a row.
    RowTimes = "row_times", Input, Aligner, Both, sparse = false;
    /// `json_queue.put`.
    JsonPut = "json_put", Check, Aligner, Both, sparse = false;
    /// DV25 liveness readings.
    StopLiveness = "stop_liveness", Input, Aligner, RustOnly, sparse = false;
    /// The aligner left its loop.
    AlignerExit = "aligner_exit", Check, Aligner, RustOnly, sparse = false;
    /// Thread ident to camera serial.
    ThreadMap = "thread_map", Marker, Grab, Both, sparse = false;
    /// Grab thread reads `stop_frame_set`.
    GrabStopFrameSet = "grab_stop_frame_set", Input, Grab, Both, sparse = false;
    /// Grab thread reads `stop_frame`.
    GrabStopFrame = "grab_stop_frame", Input, Grab, Both, sparse = false;
    /// Grab thread finds its camera abort active.
    GrabCamAbort = "grab_cam_abort", Input, Grab, RustOnly, sparse = true;
    /// A timed grab wait expired (DV3).
    GrabTimeout = "grab_timeout", Input, Grab, RustOnly, sparse = true;
    /// A frame was not admitted (B-33a).
    Admission = "admission", Input, Grab, RustOnly, sparse = true;
    /// `time.monotonic()` of a throttled print.
    ThrottleMonotonic = "throttle_monotonic", Input, Grab, Both, sparse = false;
    /// Global append position of a frame-skip event.
    SkipEvent = "skip_event", Input, Grab, Both, sparse = false;
    /// Image-queue put.
    LanePut = "lane_put", Check, Grab, Both, sparse = false;
    /// Acquisition-queue put.
    MetaPut = "meta_put", Check, Grab, Both, sparse = false;
    /// Global order of a diagnostic envelope.
    DiagnosticFired = "diagnostic_fired", Input, Control, Both, sparse = false;
    /// `json_queue.get()`.
    JsonGet = "json_get", Input, Writer, Both, sparse = false;
    /// Live `config_metadata` as serialized into a file.
    LiveConfig = "live_config", Input, Writer, Both, sparse = false;
    /// Live list lengths read for the record.
    RecordCounts = "record_counts", Input, Writer, Both, sparse = false;
    /// `SystemMonitor.get_snapshots()` at teardown.
    MonitorSnapshots = "monitor_snapshots", Input, Control, Both, sparse = false;
}

// ---------------------------------------------------------------------------
// The Sched trait
// ---------------------------------------------------------------------------

macro_rules! sched_trait {
    ($(
        $(#[$doc:meta])*
        fn $name:ident ( &self $(, $arg:ident : $ty:ty )* $(,)? ) $( -> $ret:ty )? ;
    )*) => {
        /// The scheduling seam. One method per [`ObservationKind`]; see the
        /// module docs for the contract and `docs/TRACE.md` for the Python
        /// line behind every method.
        ///
        /// Vector-valued observations are written into caller-provided slices
        /// of length `cam_serials.len()`, so the aligner allocates nothing per
        /// iteration.
        pub trait Sched: Send + Sync {
            $( $(#[$doc])* fn $name(&self $(, $arg: $ty)*) $(-> $ret)?; )*
        }

        /// The names of the [`Sched`] methods, generated from the trait
        /// definition itself. Equal, as a set and in order, to the names of
        /// [`ObservationKind::ALL`] and to the schema's observation kinds.
        pub const SCHED_METHODS: &[&str] = &[$(stringify!($name),)*];
    };
}

sched_trait! {
    // ----- control -----

    /// `stop_frame_set.clear(); stop_recording.clear()` at trial start (O's
    /// K31 fix) and at teardown (`fra:2170-2171`). Marker.
    fn stop_clear(&self, site: StopClearSite);

    /// `stop_recording.set()` (`stop_acquisition`, `fra:2277`). Marker: when
    /// the stop becomes visible is captured by the aligner's observations.
    fn stop_request(&self);

    // ----- aligner (process_synchronized_metadata, fra:1990-2150) -----

    /// `self.stop_recording.is_set()` at the top of every aligner iteration
    /// (`fra:1999`).
    fn aligner_stop_recording(&self) -> bool;

    /// `self.stop_frame_set.is_set()` (`fra:2000`), read only when
    /// `stop_recording` was set.
    fn aligner_stop_frame_set(&self) -> bool;

    /// `set_stop_frame(cleanup_frames)` (`fra:2002`): store
    /// `stop_frame = frame_counter + cleanup_frames`, then set the latch, in
    /// that order. Check: replay verifies both numbers.
    fn set_stop_frame(&self, frame_counter: u64, stop_frame: u64);

    /// `self.stop_frame` as read by the aligner while cleaning up (`fra:2004`,
    /// `2006`), once per iteration.
    fn aligner_stop_frame(&self) -> u64;

    /// The first scan, `[q.empty() for c in cam_serials]` (`fra:2011`). It
    /// decides whether this iteration waits.
    fn empty_scan_first(&self, empty: &mut [bool]);

    /// The second scan (`fra:2015`), made only when the first found an empty
    /// queue. It can differ from the first and it is the one that becomes
    /// `sync_bottleneck_cameras` and a timeout event's `empty_cameras`.
    fn empty_scan_second(&self, empty: &mut [bool]);

    /// `time.monotonic()` in the wait accounting, as Python's float
    /// ([`monotonic_py_float`]).
    fn aligner_monotonic(&self, site: MonoSite) -> f64;

    /// The `qsize()` vector stored in a sync-timeout event (`fra:2029`).
    fn timeout_queue_depths(&self, depths: &mut [u64]);

    /// `self._system_monitor.get_latest_snapshot()` (`fra:2034`), called only
    /// when a monitor exists. `live` is the running monitor's answer; replay
    /// returns the trace's instead.
    fn latest_snapshot(&self, live: Option<SchedValue>) -> Option<SchedValue>;

    /// The `qsize()` vector that becomes the row's `queue_depths`
    /// (`fra:2046`), read after the scans and before the pops.
    fn row_queue_depths(&self, depths: &mut [u64]);

    /// `self.acquisition_queue[c].get()` (`fra:2051`). The aligner calls it
    /// once per camera in `cam_serials` order, only after a scan found every
    /// queue non-empty, so it does not block.
    fn aligner_get(&self, cam: CamIdx) -> MetaItem;

    /// `datetime.utcnow()` and `datetime.now()` of the row being formed
    /// (`fra:1411-1412`, called from `fra:2065`).
    fn row_times(&self) -> RowTimes;

    /// `self.json_queue.put(row)` (`fra:2145`) and the end marker
    /// (`fra:2229`). Blocks for at most `timeout`; on expiry the item comes
    /// back and nothing was sent. Check: replay verifies the row ordinal.
    fn json_put(&self, item: JsonItem, timeout: Duration) -> Result<(), JsonItem>;

    /// Stop liveness (DV25, Rust only): the current monotonic time in
    /// nanoseconds and, per camera, the time of its last completed grab
    /// (`None` before the first). The aligner calls it on every any-empty
    /// iteration once `stop_frame_set` is set.
    fn stop_liveness(&self, last_grab_ns: &mut [Option<u64>]) -> u64;

    /// The aligner is leaving its loop: live, its metadata receivers are
    /// dropped, so later [`Sched::meta_put`] calls return
    /// [`MetaPutOutcome::Closed`]. `aborted` lists the cameras whose abort
    /// latch the aligner set (DV25). No aligner observation may follow.
    fn aligner_exit(&self, reason: AlignerExit, aborted: &[CamIdx]);

    // ----- grab thread (get_camera_image, fra:1755-1988) -----

    /// Called by a grab thread once, immediately before its first image wait:
    /// binds the calling thread to its camera (Python: thread ident to serial,
    /// captured at the first fake `get_image`). Marker.
    fn thread_map(&self, cam: CamIdx);

    /// `self.stop_frame_set.is_set()` at the top of every grab iteration
    /// (`fra:1756`). `frame_idx` is the thread's frame index at that point.
    fn grab_stop_frame_set(&self, cam: CamIdx, frame_idx: u64) -> bool;

    /// `self.stop_frame` (`fra:1757`), read only when the latch was set.
    fn grab_stop_frame(&self, cam: CamIdx) -> u64;

    /// The grab thread's read of its epoch-tagged camera abort (Rust only),
    /// after the stop check and after a timed-out metadata send. `live` is
    /// the latch's state. Sparse: recorded only when `true`.
    fn grab_cam_abort(&self, cam: CamIdx, live: bool) -> bool;

    /// One timed image wait (DV3). `wait` performs it and returns `true` if it
    /// expired without an image. Returns whether the wait expired. Sparse:
    /// recorded only when it did. Live, a completed wait also stamps the
    /// camera's last-grab time for [`Sched::stop_liveness`]. On replay a
    /// recorded expiry is returned **without** calling `wait`; otherwise
    /// `wait` is called until it completes.
    fn grab_timeout(&self, cam: CamIdx, wait: &mut dyn FnMut() -> bool) -> bool;

    /// The admission decision for the frame just grabbed (B-33a). `live` is
    /// the pool's decision. Sparse: recorded only when not
    /// [`Admission::Admitted`].
    fn admission(&self, cam: CamIdx, live: Admission) -> Admission;

    /// `time.monotonic()` inside `throttled_print` (`fra:1746`), as Python's
    /// float.
    fn throttle_monotonic(&self, cam: CamIdx) -> f64;

    /// The position of the next entry in the trial-global `frame_skip_events`
    /// list (`fra:1799`). Several grab threads append to that list, so the
    /// cross-camera order is an observation. The caller stores its entry at
    /// the returned slot.
    fn skip_event(&self, cam: CamIdx) -> u64;

    /// The image-queue put (`fra:1831` placeholder, `fra:1948` frame). In Rust
    /// the lane push, reported right after it succeeded. Check: its order
    /// relative to [`Sched::meta_put`] is trace item 6.
    fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag);

    /// The acquisition-queue put (`fra:1761`, `1855`, `1896`, `1909`, `1972`).
    /// Blocks for at most `timeout`. Check: replay verifies the item.
    fn meta_put(&self, cam: CamIdx, item: MetaItem, timeout: Duration) -> MetaPutOutcome;

    /// A diagnostic envelope passed the once-per-(serial, code) filter
    /// (`fra:1055-1058`). Returns its position in the trial-global envelope
    /// order.
    fn diagnostic_fired(&self, serial: &str, code: &str) -> u64;

    // ----- JSON writer (write_metadata_queue, fra:662-893) -----

    /// `json_queue.get()` (`fra:771`). Blocks for at most `timeout`; `None` on
    /// expiry.
    fn json_get(&self, timeout: Duration) -> Option<JsonItem>;

    /// The live `config_metadata` as it is serialized into file `file_index`
    /// (rollover `fra:793-798`, final `fra:868-873`). `live` is the engine's
    /// current state.
    fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig;

    /// The live list lengths read after file `file_index` was written
    /// (`fra:803-804`, `879-880`).
    fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts;

    // ----- teardown -----

    /// `self._system_monitor.get_snapshots()` after `stop()`
    /// (`fra:2190-2192`): contents and times of every snapshot of the trial.
    fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue>;
}

/// Reports [`AlignerExit::Panic`] if the aligner unwinds before it reported
/// its own exit, so the metadata receivers are dropped on every exit path
/// (QA §4.11).
///
/// ```
/// # use acquisition_core::sched::{AlignerExit, AlignerExitGuard, Sched};
/// fn aligner(sched: &dyn Sched) {
///     let guard = AlignerExitGuard::new(sched);
///     // ... the loop ...
///     guard.exit(AlignerExit::MaxFrames, &[]);
/// }
/// ```
pub struct AlignerExitGuard<'a> {
    sched: &'a dyn Sched,
    reported: bool,
}

impl<'a> AlignerExitGuard<'a> {
    /// Arm the guard at the start of the aligner.
    pub fn new(sched: &'a dyn Sched) -> Self {
        Self { sched, reported: false }
    }

    /// Report the aligner's exit.
    pub fn exit(mut self, reason: AlignerExit, aborted: &[CamIdx]) {
        self.reported = true;
        self.sched.aligner_exit(reason, aborted);
    }
}

impl Drop for AlignerExitGuard<'_> {
    fn drop(&mut self) {
        if !self.reported {
            self.sched.aligner_exit(AlignerExit::Panic, &[]);
        }
    }
}

// ---------------------------------------------------------------------------
// Channel newtypes
// ---------------------------------------------------------------------------

fn make_channel<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    // Python's `Queue(maxsize)` is unbounded for `maxsize <= 0`; a crossbeam
    // `bounded(0)` would be a rendezvous channel instead.
    if capacity == 0 {
        crossbeam_channel::unbounded()
    } else {
        crossbeam_channel::bounded(capacity)
    }
}

/// One camera's metadata channel (grab thread to aligner; Python's
/// `acquisition_queue[serial]`).
///
/// Deliberately opaque: it can be created and handed to
/// [`LiveSched::begin_trial`], and nothing else. Its length, emptiness and
/// contents are observable only through [`Sched`].
pub struct MetaChannel {
    tx: Sender<MetaItem>,
    rx: Receiver<MetaItem>,
    capacity: usize,
}

impl MetaChannel {
    /// A channel holding at most `capacity` items; `0` means unbounded, as
    /// Python's `Queue(0)`. See [`meta_capacity`].
    pub fn bounded(capacity: usize) -> Self {
        let (tx, rx) = make_channel(capacity);
        Self { tx, rx, capacity }
    }

    /// The capacity given at construction (`0` = unbounded). A constant, not
    /// an observation.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl fmt::Debug for MetaChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // No length: printing it would be an unrecorded observation.
        f.debug_struct("MetaChannel").field("capacity", &self.capacity).finish_non_exhaustive()
    }
}

/// The JSON channel (aligner to JSON writer; Python's `json_queue`). Opaque
/// like [`MetaChannel`].
pub struct JsonChannel {
    tx: Sender<JsonItem>,
    rx: Receiver<JsonItem>,
    capacity: usize,
}

impl JsonChannel {
    /// A channel holding at most `capacity` items; `0` means unbounded.
    pub fn bounded(capacity: usize) -> Self {
        let (tx, rx) = make_channel(capacity);
        Self { tx, rx, capacity }
    }

    /// The capacity given at construction (`0` = unbounded).
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl fmt::Debug for JsonChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonChannel").field("capacity", &self.capacity).finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Trace model
// ---------------------------------------------------------------------------

/// Who recorded a trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Producer {
    /// The Python oracle O under `TracingQueue`/`TracingEvent`/the recording
    /// clock (B3).
    #[serde(rename = "python-oracle")]
    PythonOracle,
    /// [`LiveSched`] with recording on (self-replay).
    #[serde(rename = "rust-live")]
    RustLive,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Deserializer for a field that may be `null` but must be present (a plain
/// `Option` field would also accept a missing key).
fn nullable<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(d)
}

mod serial_msg_serde {
    //! `serial_msg`: a string, or `[]` when Python had no message.
    use serde::{Deserialize, Deserializer, Serializer};
    use serde_json::Value;

    pub fn serialize<S: Serializer>(v: &Option<String>, s: S) -> Result<S::Ok, S::Error> {
        match v.as_deref() {
            Some("") | None => s.collect_seq(std::iter::empty::<()>()),
            Some(text) => s.serialize_str(text),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
        match Value::deserialize(d)? {
            Value::String(s) => Ok(Some(s)),
            Value::Array(a) if a.is_empty() => Ok(Some(String::new())),
            other => Err(serde::de::Error::custom(format!(
                "serial_msg must be a string or [], got {other}"
            ))),
        }
    }
}

mod buffer_mode_serde {
    use super::BufferMode;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &BufferMode, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(v.as_str())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<BufferMode, D::Error> {
        let text = String::deserialize(d)?;
        BufferMode::parse(&text)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown buffer_mode {text:?}")))
    }
}

/// One frame (or placeholder) item of a metadata channel, as a trace stores
/// it: Python's `frame_data` dict without the image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceFrame {
    /// `timestamp` (`0` for a placeholder).
    pub timestamp: i64,
    /// `frame_id`.
    pub frame_id: i64,
    /// `frame_id_abs`; meaningful iff the trace's `chunk_data` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_id_abs: Option<i64>,
    /// `frame_count`; meaningful iff the trace's `serial_enabled` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_count: Option<i64>,
    /// `serial_msg` (`""` for Python's `[]`); meaningful iff `serial_enabled`.
    #[serde(default, skip_serializing_if = "Option::is_none", with = "serial_msg_serde")]
    pub serial_msg: Option<String>,
    /// `"skipped": True`: a frame-skip placeholder.
    pub skipped: bool,
    /// The segment index: how many times this camera's `base_filename` has
    /// changed so far (0 for the first segment and when not recording).
    pub seg: u32,
    /// Python's `base_filename`, informational (the Rust engine works with
    /// `seg`). Absent in Rust traces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_filename: Option<String>,
}

impl TraceFrame {
    /// The trace form of a [`FrameMeta`].
    pub fn from_meta(meta: &FrameMeta, chunk_data: bool, serial_enabled: bool) -> Self {
        Self {
            timestamp: meta.timestamp,
            frame_id: meta.frame_id,
            frame_id_abs: chunk_data.then_some(meta.frame_id_abs),
            frame_count: serial_enabled.then_some(meta.serial_frame_count),
            serial_msg: serial_enabled.then(|| meta.serial_msg.as_str().to_owned()),
            skipped: meta.skipped,
            seg: meta.seg_tag.0,
            base_filename: None,
        }
    }

    /// The [`FrameMeta`] the Rust engine sees for this item. Fields the trial
    /// does not use get the placeholder defaults (`0`, `-1`, empty).
    pub fn to_meta(&self) -> Result<FrameMeta, String> {
        let serial_msg = match self.serial_msg.as_deref() {
            None | Some("") => SerialMsg::EMPTY,
            Some(text) => SerialMsg::new(text)
                .ok_or_else(|| format!("serial_msg {text:?} does not fit a SerialMsg"))?,
        };
        Ok(FrameMeta {
            timestamp: self.timestamp,
            frame_id: self.frame_id,
            frame_id_abs: self.frame_id_abs.unwrap_or(0),
            serial_frame_count: self.frame_count.unwrap_or(-1),
            serial_msg,
            seg_tag: SegTag(self.seg),
            skipped: self.skipped,
        })
    }

    /// `true` if `meta` is this item, comparing the fields the trial uses.
    pub fn matches(&self, meta: &FrameMeta, chunk_data: bool, serial_enabled: bool) -> bool {
        self.timestamp == meta.timestamp
            && self.frame_id == meta.frame_id
            && self.skipped == meta.skipped
            && self.seg == meta.seg_tag.0
            && (!chunk_data || self.frame_id_abs == Some(meta.frame_id_abs))
            && (!serial_enabled
                || (self.frame_count == Some(meta.serial_frame_count)
                    && self.serial_msg.as_deref().unwrap_or("") == meta.serial_msg.as_str()))
    }

    /// Equality on the fields the trial uses (`base_filename` is ignored).
    fn same_item(&self, other: &Self, chunk_data: bool, serial_enabled: bool) -> bool {
        self.timestamp == other.timestamp
            && self.frame_id == other.frame_id
            && self.skipped == other.skipped
            && self.seg == other.seg
            && (!chunk_data || self.frame_id_abs == other.frame_id_abs)
            && (!serial_enabled
                || (self.frame_count == other.frame_count
                    && self.serial_msg.as_deref().unwrap_or("")
                        == other.serial_msg.as_deref().unwrap_or("")))
    }
}

/// A JSON-channel item in a trace: rows are identified by their ordinal, the
/// number of rows the aligner put before this one. The channel is FIFO with
/// one producer, so the ordinal identifies the row completely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RowRef {
    pub row: u64,
}

const TIME_FORMAT: &str = "%Y-%m-%dT%H:%M:%S%.6f";

fn format_time(t: &NaiveDateTime) -> String {
    t.format(TIME_FORMAT).to_string()
}

fn parse_time(text: &str) -> Result<NaiveDateTime, String> {
    NaiveDateTime::parse_from_str(text, TIME_FORMAT)
        .map_err(|e| format!("bad datetime {text:?} (want YYYY-MM-DDTHH:MM:SS.ffffff): {e}"))
}

/// The payload of one trace event, tagged by `kind`. Field names are the JSON
/// field names of `fixtures/trace_schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Observation {
    StopClear {
        site: StopClearSite,
    },
    StopRequest {},
    AlignerStopRecording {
        value: bool,
    },
    AlignerStopFrameSet {
        value: bool,
    },
    SetStopFrame {
        frame_counter: u64,
        stop_frame: u64,
    },
    AlignerStopFrame {
        value: u64,
    },
    EmptyScanFirst {
        empty: Vec<bool>,
    },
    EmptyScanSecond {
        empty: Vec<bool>,
    },
    AlignerMonotonic {
        site: MonoSite,
        t_ns: u64,
    },
    TimeoutQueueDepths {
        depths: Vec<u64>,
    },
    LatestSnapshot {
        #[serde(deserialize_with = "nullable")]
        snapshot: Option<SchedValue>,
    },
    RowQueueDepths {
        depths: Vec<u64>,
    },
    AlignerGet {
        serial: String,
        #[serde(deserialize_with = "nullable")]
        item: Option<TraceFrame>,
    },
    RowTimes {
        utc: String,
        local: String,
    },
    JsonPut {
        #[serde(deserialize_with = "nullable")]
        item: Option<RowRef>,
    },
    StopLiveness {
        now_ns: u64,
        last_grab_ns: Vec<Option<u64>>,
    },
    AlignerExit {
        reason: AlignerExit,
        aborted: Vec<String>,
    },
    ThreadMap {
        serial: String,
    },
    GrabStopFrameSet {
        serial: String,
        value: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frame_idx: Option<u64>,
    },
    GrabStopFrame {
        serial: String,
        value: u64,
    },
    GrabCamAbort {
        serial: String,
    },
    GrabTimeout {
        serial: String,
    },
    Admission {
        serial: String,
        outcome: Admission,
    },
    ThrottleMonotonic {
        serial: String,
        t_ns: u64,
    },
    SkipEvent {
        serial: String,
        slot: u64,
    },
    LanePut {
        serial: String,
        placeholder: bool,
        seg: u32,
    },
    MetaPut {
        serial: String,
        #[serde(deserialize_with = "nullable")]
        item: Option<TraceFrame>,
        /// The aligner had exited: the item was not delivered.
        #[serde(default, skip_serializing_if = "is_false")]
        closed: bool,
    },
    DiagnosticFired {
        serial: String,
        code: String,
        slot: u64,
    },
    JsonGet {
        #[serde(deserialize_with = "nullable")]
        item: Option<RowRef>,
    },
    LiveConfig {
        file_index: u32,
        present: Vec<LateKey>,
        frame_skip_events: u64,
        ptp_jump_events: u64,
        /// Keyed by serial.
        camera_error_counters: BTreeMap<String, ErrorCounters>,
    },
    RecordCounts {
        file_index: u32,
        frame_skip_events: u64,
        ptp_jump_events: u64,
    },
    MonitorSnapshots {
        snapshots: Vec<SchedValue>,
    },
}

impl Observation {
    /// The kind of this observation.
    pub fn kind(&self) -> ObservationKind {
        use ObservationKind as K;
        match self {
            Self::StopClear { .. } => K::StopClear,
            Self::StopRequest {} => K::StopRequest,
            Self::AlignerStopRecording { .. } => K::AlignerStopRecording,
            Self::AlignerStopFrameSet { .. } => K::AlignerStopFrameSet,
            Self::SetStopFrame { .. } => K::SetStopFrame,
            Self::AlignerStopFrame { .. } => K::AlignerStopFrame,
            Self::EmptyScanFirst { .. } => K::EmptyScanFirst,
            Self::EmptyScanSecond { .. } => K::EmptyScanSecond,
            Self::AlignerMonotonic { .. } => K::AlignerMonotonic,
            Self::TimeoutQueueDepths { .. } => K::TimeoutQueueDepths,
            Self::LatestSnapshot { .. } => K::LatestSnapshot,
            Self::RowQueueDepths { .. } => K::RowQueueDepths,
            Self::AlignerGet { .. } => K::AlignerGet,
            Self::RowTimes { .. } => K::RowTimes,
            Self::JsonPut { .. } => K::JsonPut,
            Self::StopLiveness { .. } => K::StopLiveness,
            Self::AlignerExit { .. } => K::AlignerExit,
            Self::ThreadMap { .. } => K::ThreadMap,
            Self::GrabStopFrameSet { .. } => K::GrabStopFrameSet,
            Self::GrabStopFrame { .. } => K::GrabStopFrame,
            Self::GrabCamAbort { .. } => K::GrabCamAbort,
            Self::GrabTimeout { .. } => K::GrabTimeout,
            Self::Admission { .. } => K::Admission,
            Self::ThrottleMonotonic { .. } => K::ThrottleMonotonic,
            Self::SkipEvent { .. } => K::SkipEvent,
            Self::LanePut { .. } => K::LanePut,
            Self::MetaPut { .. } => K::MetaPut,
            Self::DiagnosticFired { .. } => K::DiagnosticFired,
            Self::JsonGet { .. } => K::JsonGet,
            Self::LiveConfig { .. } => K::LiveConfig,
            Self::RecordCounts { .. } => K::RecordCounts,
            Self::MonitorSnapshots { .. } => K::MonitorSnapshots,
        }
    }

    /// The camera serial of a per-camera observation.
    pub fn serial(&self) -> Option<&str> {
        match self {
            Self::AlignerGet { serial, .. }
            | Self::ThreadMap { serial }
            | Self::GrabStopFrameSet { serial, .. }
            | Self::GrabStopFrame { serial, .. }
            | Self::GrabCamAbort { serial }
            | Self::GrabTimeout { serial }
            | Self::Admission { serial, .. }
            | Self::ThrottleMonotonic { serial, .. }
            | Self::SkipEvent { serial, .. }
            | Self::LanePut { serial, .. }
            | Self::MetaPut { serial, .. }
            | Self::DiagnosticFired { serial, .. } => Some(serial),
            _ => None,
        }
    }
}

/// One event of a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceEvent {
    /// Position in the recorder's total order, strictly increasing. It is
    /// consistent with each thread's own program order; the order **between**
    /// threads is only as precise as the recorder's lock and is not used by
    /// replay.
    pub seq: u64,
    /// The recording thread: Python's `threading.get_ident()`, or a small
    /// per-trace number in Rust traces.
    pub thread: u64,
    /// The source line in the oracle's `flir_recording_api.py` that made the
    /// observation (Python traces; informational).
    pub line: Option<u32>,
    /// The observation.
    pub obs: Observation,
}

impl Serialize for TraceEvent {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let payload = serde_json::to_value(&self.obs).map_err(serde::ser::Error::custom)?;
        let Value::Object(payload) = payload else {
            return Err(serde::ser::Error::custom("observation did not serialize to an object"));
        };
        let mut m = Map::new();
        m.insert("seq".into(), Value::from(self.seq));
        m.insert("thread".into(), Value::from(self.thread));
        if let Some(line) = self.line {
            m.insert("line".into(), Value::from(line));
        }
        m.extend(payload);
        Value::Object(m).serialize(s)
    }
}

impl<'de> Deserialize<'de> for TraceEvent {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let Value::Object(mut m) = Value::deserialize(d)? else {
            return Err(D::Error::custom("a trace event must be an object"));
        };
        let seq = m
            .shift_remove("seq")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| D::Error::custom("event without an integer \"seq\""))?;
        let ctx = |e: String| D::Error::custom(format!("event seq {seq}: {e}"));
        let thread = m
            .shift_remove("thread")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| ctx("missing integer \"thread\"".into()))?;
        let line = match m.shift_remove("line") {
            None => None,
            Some(v) => Some(
                v.as_u64()
                    .and_then(|l| u32::try_from(l).ok())
                    .ok_or_else(|| ctx("\"line\" must be a non-negative integer".into()))?,
            ),
        };
        let obs: Observation =
            serde_json::from_value(Value::Object(m)).map_err(|e| ctx(e.to_string()))?;
        Ok(Self { seq, thread, line, obs })
    }
}

/// A recorded interleaving: the header and the event list. The file format is
/// `fixtures/trace_schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trace {
    /// Always [`TRACE_SCHEMA_NAME`].
    pub schema: String,
    /// Always [`TRACE_SCHEMA_VERSION`].
    pub version: u32,
    pub producer: Producer,
    /// The scenario name, if the trace comes from a scenario run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<String>,
    /// `self.cam_serials`: the aligner's column order. Per-camera vectors in
    /// events use this order.
    pub cam_serials: Vec<String>,
    /// `video_base_file is not None`: lanes and the JSON writer exist.
    pub recording: bool,
    /// `self.chunk_data` is truthy: items carry `frame_id_abs`.
    pub chunk_data: bool,
    /// `self.serial_enabled`: items carry `frame_count` and `serial_msg`.
    pub serial_enabled: bool,
    /// Always `parity` for oracle traces.
    #[serde(with = "buffer_mode_serde")]
    pub buffer_mode: BufferMode,
    /// Free-form provenance (oracle base commit, patch hashes, ...).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, String>,
    pub events: Vec<TraceEvent>,
}

/// A trace that cannot be loaded or is internally inconsistent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceError(pub String);

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid trace: {}", self.0)
    }
}

impl std::error::Error for TraceError {}

impl Trace {
    /// Parse and validate a trace file.
    pub fn from_json_str(text: &str) -> Result<Self, TraceError> {
        let trace: Self = serde_json::from_str(text).map_err(|e| TraceError(e.to_string()))?;
        trace.validate()?;
        Ok(trace)
    }

    /// The trace file text: the header keys, then one event per line.
    pub fn to_json_string(&self) -> String {
        let to = |v: &dyn erased::Json| v.json();
        let mut out = String::from("{\n");
        out.push_str(&format!("\"schema\": {},\n", to(&self.schema)));
        out.push_str(&format!("\"version\": {},\n", self.version));
        out.push_str(&format!("\"producer\": {},\n", to(&self.producer)));
        if let Some(scenario) = &self.scenario {
            out.push_str(&format!("\"scenario\": {},\n", to(scenario)));
        }
        out.push_str(&format!("\"cam_serials\": {},\n", to(&self.cam_serials)));
        out.push_str(&format!("\"recording\": {},\n", self.recording));
        out.push_str(&format!("\"chunk_data\": {},\n", self.chunk_data));
        out.push_str(&format!("\"serial_enabled\": {},\n", self.serial_enabled));
        out.push_str(&format!("\"buffer_mode\": {},\n", to(&self.buffer_mode.as_str())));
        if !self.meta.is_empty() {
            out.push_str(&format!("\"meta\": {},\n", to(&self.meta)));
        }
        out.push_str("\"events\": [");
        for (i, event) in self.events.iter().enumerate() {
            out.push_str(if i == 0 { "\n" } else { ",\n" });
            out.push_str(&to(event));
        }
        out.push_str("\n]\n}\n");
        out
    }

    fn cam_index(&self, serial: &str) -> Option<usize> {
        self.cam_serials.iter().position(|s| s == serial)
    }

    /// Check the invariants every trace must satisfy beyond the JSON schema;
    /// `docs/TRACE.md` "Invariants" lists them.
    pub fn validate(&self) -> Result<(), TraceError> {
        let err = |msg: String| Err(TraceError(msg));
        if self.schema != TRACE_SCHEMA_NAME {
            return err(format!("schema is {:?}, want {TRACE_SCHEMA_NAME:?}", self.schema));
        }
        if self.version != TRACE_SCHEMA_VERSION {
            return err(format!(
                "version {} is not the supported version {TRACE_SCHEMA_VERSION}",
                self.version
            ));
        }
        let n = self.cam_serials.len();
        if n == 0 {
            return err("cam_serials is empty".into());
        }
        if n > usize::from(u16::MAX) {
            return err("too many cameras".into());
        }
        for (i, s) in self.cam_serials.iter().enumerate() {
            if self.cam_serials[..i].contains(s) {
                return err(format!("cam_serials repeats {s:?}"));
            }
        }
        if self.producer == Producer::PythonOracle && self.buffer_mode != BufferMode::Parity {
            return err("a python-oracle trace must have buffer_mode parity".into());
        }

        let (chunk, serial_on) = (self.chunk_data, self.serial_enabled);
        let mut prev_seq: Option<u64> = None;
        // Per camera: delivered meta_put items, popped items.
        let mut put: Vec<Vec<&Option<TraceFrame>>> = vec![Vec::new(); n];
        let mut got: Vec<Vec<&Option<TraceFrame>>> = vec![Vec::new(); n];
        let (mut rows_put, mut rows_got, mut skip_slots, mut diag_slots) = (0u64, 0u64, 0u64, 0u64);
        let mut diag_keys: Vec<(&str, &str)> = Vec::new();
        let mut snapshots_seen = false;

        for event in &self.events {
            let at = |msg: String| Err(TraceError(format!("event seq {}: {msg}", event.seq)));
            if prev_seq.is_some_and(|p| event.seq <= p) {
                return at("seq is not strictly increasing".into());
            }
            prev_seq = Some(event.seq);
            let kind = event.obs.kind();
            if self.producer == Producer::PythonOracle && kind.producers() == Producers::RustOnly {
                return at(format!("{} cannot appear in a python-oracle trace", kind.name()));
            }
            let cam = match event.obs.serial() {
                Some(serial) if kind != ObservationKind::DiagnosticFired => {
                    match self.cam_index(serial) {
                        Some(i) => Some(i),
                        None => return at(format!("serial {serial:?} is not in cam_serials")),
                    }
                }
                _ => None,
            };
            let want_len = |what: &str, len: usize| {
                if len == n {
                    Ok(())
                } else {
                    Err(TraceError(format!(
                        "event seq {}: {what} has {len} entries for {n} cameras",
                        event.seq
                    )))
                }
            };
            match &event.obs {
                Observation::EmptyScanFirst { empty } | Observation::EmptyScanSecond { empty } => {
                    want_len("empty", empty.len())?
                }
                Observation::TimeoutQueueDepths { depths }
                | Observation::RowQueueDepths { depths } => want_len("depths", depths.len())?,
                Observation::StopLiveness { last_grab_ns, .. } => {
                    want_len("last_grab_ns", last_grab_ns.len())?
                }
                Observation::AlignerExit { aborted, .. } => {
                    for s in aborted {
                        if self.cam_index(s).is_none() {
                            return at(format!("aborted serial {s:?} is not in cam_serials"));
                        }
                    }
                }
                Observation::RowTimes { utc, local } => {
                    for t in [utc, local] {
                        if let Err(e) = parse_time(t) {
                            return at(e);
                        }
                    }
                }
                Observation::AlignerGet { item, .. } => {
                    if let Some(Err(e)) = item.as_ref().map(TraceFrame::to_meta) {
                        return at(e);
                    }
                    got[cam.expect("aligner_get has a serial")].push(item);
                }
                Observation::MetaPut { item, closed, .. } => {
                    if let Some(Err(e)) = item.as_ref().map(TraceFrame::to_meta) {
                        return at(e);
                    }
                    if !closed {
                        put[cam.expect("meta_put has a serial")].push(item);
                    }
                }
                Observation::Admission { outcome, .. } => {
                    if *outcome == Admission::Admitted {
                        return at("admission is sparse: \"admitted\" is never recorded".into());
                    }
                }
                Observation::JsonPut { item: Some(r) } => {
                    if r.row != rows_put {
                        return at(format!("json_put row {} out of order, want {rows_put}", r.row));
                    }
                    rows_put += 1;
                }
                Observation::JsonGet { item: Some(r) } => {
                    if r.row != rows_got {
                        return at(format!("json_get row {} out of order, want {rows_got}", r.row));
                    }
                    rows_got += 1;
                }
                Observation::SkipEvent { slot, .. } => {
                    if *slot != skip_slots {
                        return at(format!("skip_event slot {slot}, want {skip_slots}"));
                    }
                    skip_slots += 1;
                }
                Observation::DiagnosticFired { serial, code, slot } => {
                    if *slot != diag_slots {
                        return at(format!("diagnostic_fired slot {slot}, want {diag_slots}"));
                    }
                    diag_slots += 1;
                    if diag_keys.contains(&(serial.as_str(), code.as_str())) {
                        return at(format!("diagnostic ({serial}, {code}) fired twice"));
                    }
                    diag_keys.push((serial, code));
                }
                Observation::LiveConfig { camera_error_counters, .. } => {
                    for s in &self.cam_serials {
                        if !camera_error_counters.contains_key(s) {
                            return at(format!("camera_error_counters lacks serial {s:?}"));
                        }
                    }
                    want_len("camera_error_counters", camera_error_counters.len())?;
                }
                Observation::MonitorSnapshots { .. } => {
                    if snapshots_seen {
                        return at("more than one monitor_snapshots event".into());
                    }
                    snapshots_seen = true;
                }
                _ => {}
            }
        }

        if rows_got > rows_put && rows_put > 0 {
            return err(format!("json_get saw {rows_got} rows but only {rows_put} were put"));
        }
        for cam in 0..n {
            let serial = &self.cam_serials[cam];
            // Segment indices: start at 0, grow by at most one per item, and
            // agree with base_filename changes where the names are recorded.
            let mut prev: Option<&TraceFrame> = None;
            for frame in put[cam].iter().filter_map(|i| i.as_ref()) {
                let prev_seg = prev.map_or(0, |p| p.seg);
                let first_not_zero = prev.is_none() && frame.seg != 0;
                if frame.seg < prev_seg || frame.seg > prev_seg + 1 || first_not_zero {
                    return err(format!(
                        "camera {serial}: seg jumps from {prev_seg} to {} at frame_id {}",
                        frame.seg, frame.frame_id
                    ));
                }
                if let (Some(p), Some(name)) = (prev, &frame.base_filename) {
                    if let Some(prev_name) = &p.base_filename {
                        if (name != prev_name) != (frame.seg != p.seg) {
                            return err(format!(
                                "camera {serial}: seg and base_filename disagree at frame_id {}",
                                frame.frame_id
                            ));
                        }
                    }
                }
                prev = Some(frame);
            }
            // The channel is FIFO: what the aligner popped is a prefix of what
            // the grab thread put. Checked when the trace has the grab side.
            if put[cam].is_empty() {
                continue;
            }
            if got[cam].len() > put[cam].len() {
                return err(format!(
                    "camera {serial}: aligner_get returned {} items but only {} were put",
                    got[cam].len(),
                    put[cam].len()
                ));
            }
            for (i, (g, p)) in got[cam].iter().zip(&put[cam]).enumerate() {
                let same = match (g, p) {
                    (None, None) => true,
                    (Some(g), Some(p)) => g.same_item(p, chunk, serial_on),
                    _ => false,
                };
                if !same {
                    return err(format!(
                        "camera {serial}: item {i} returned by aligner_get differs from \
                         item {i} of meta_put"
                    ));
                }
            }
        }
        Ok(())
    }
}

mod erased {
    //! A tiny helper so `Trace::to_json_string` can format mixed values.
    pub trait Json {
        fn json(&self) -> String;
    }
    impl<T: serde::Serialize> Json for T {
        fn json(&self) -> String {
            serde_json::to_string(self).expect("trace values serialize")
        }
    }
}

// ---------------------------------------------------------------------------
// LiveSched
// ---------------------------------------------------------------------------

/// Everything [`LiveSched::begin_trial`] needs.
#[derive(Debug)]
pub struct TrialSetup {
    /// `cam_serials`, the aligner's column order.
    pub cam_serials: Vec<String>,
    /// One metadata channel per camera, in `cam_serials` order.
    pub meta: Vec<MetaChannel>,
    /// The JSON channel.
    pub json: JsonChannel,
    /// Whether video and JSON are written (`video_base_file is not None`).
    pub recording: bool,
    /// `chunk_data` is enabled.
    pub chunk_data: bool,
    /// `serial_enabled`.
    pub serial_enabled: bool,
    /// The trial's buffer mode.
    pub buffer_mode: BufferMode,
    /// `Some` to record a [`Trace`] of the trial (self-replay); `None` in
    /// production, where recording costs nothing.
    pub record: Option<RecordOptions>,
}

/// Options of a recorded trial.
#[derive(Debug, Clone, Default)]
pub struct RecordOptions {
    /// Stored as the trace's `scenario`.
    pub scenario: Option<String>,
    /// Stored as the trace's `meta`.
    pub meta: BTreeMap<String, String>,
}

struct RecState {
    events: Vec<TraceEvent>,
    threads: HashMap<ThreadId, u64>,
}

struct Recorder {
    options: RecordOptions,
    state: Mutex<RecState>,
}

struct Trial {
    serials: Vec<String>,
    meta_tx: Vec<Sender<MetaItem>>,
    /// The aligner's receivers; `None` once the aligner has exited.
    meta_rx: Mutex<Option<Vec<Receiver<MetaItem>>>>,
    json_tx: Sender<JsonItem>,
    json_rx: Receiver<JsonItem>,
    /// Monotonic nanoseconds of each camera's last completed grab; 0 = never.
    last_grab_ns: Vec<AtomicU64>,
    skip_slots: AtomicU64,
    diag_slots: AtomicU64,
    rows_put: AtomicU64,
    rows_got: AtomicU64,
    recording: bool,
    chunk_data: bool,
    serial_enabled: bool,
    buffer_mode: BufferMode,
    recorder: Option<Recorder>,
}

impl Trial {
    fn serial(&self, cam: CamIdx) -> String {
        self.serials[cam.index()].clone()
    }

    /// Record an observation. The closure runs only when a recorder exists,
    /// so a production trial builds no event and takes no lock.
    fn record(&self, obs: impl FnOnce(&Self) -> Observation) {
        if let Some(rec) = &self.recorder {
            let obs = obs(self);
            let mut state = rec.state.lock();
            let next_thread = state.threads.len() as u64 + 1;
            let thread = *state.threads.entry(std::thread::current().id()).or_insert(next_thread);
            let seq = state.events.len() as u64;
            state.events.push(TraceEvent { seq, thread, line: None, obs });
        }
    }

    fn trace_item(&self, item: &MetaItem) -> Option<TraceFrame> {
        match item {
            MetaItem::Frame(meta) => {
                Some(TraceFrame::from_meta(meta, self.chunk_data, self.serial_enabled))
            }
            MetaItem::End => None,
        }
    }

    fn with_receivers<R>(&self, what: &str, f: impl FnOnce(&[Receiver<MetaItem>]) -> R) -> R {
        let guard = self.meta_rx.lock();
        let rx = guard
            .as_deref()
            .unwrap_or_else(|| panic!("Sched::{what} called after Sched::aligner_exit"));
        f(rx)
    }

    fn scan_empty(&self, what: &str, out: &mut [bool]) {
        self.with_receivers(what, |rx| {
            assert_eq!(out.len(), rx.len(), "Sched::{what}: slice length != camera count");
            for (o, r) in out.iter_mut().zip(rx) {
                *o = r.is_empty();
            }
        });
    }

    fn scan_len(&self, what: &str, out: &mut [u64]) {
        self.with_receivers(what, |rx| {
            assert_eq!(out.len(), rx.len(), "Sched::{what}: slice length != camera count");
            for (o, r) in out.iter_mut().zip(rx) {
                *o = r.len() as u64;
            }
        });
    }
}

/// The live [`Sched`]: real channels, real stop latches, a real [`Clock`].
///
/// One instance lives as long as the engine. The stop latches persist across
/// trials, as Python's `threading.Event`s do; the channels and the optional
/// trace recorder belong to one trial ([`LiveSched::begin_trial`] to
/// [`LiveSched::end_trial`]).
pub struct LiveSched {
    clock: Arc<dyn Clock>,
    stop_recording: AtomicBool,
    stop_frame_set: AtomicBool,
    stop_frame: AtomicU64,
    /// Envelope order outside a trial (configure-time diagnostics).
    idle_diag_slots: AtomicU64,
    trial: ArcSwapOption<Trial>,
}

impl LiveSched {
    /// `stop_recording.is_set()` without recording an observation: for the
    /// engine's own bookkeeping, never for the aligner (capture-system#148).
    pub fn stop_pending(&self) -> bool {
        self.stop_recording.load(Ordering::SeqCst)
    }

    /// A scheduler with no trial and clear stop latches.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            clock,
            stop_recording: AtomicBool::new(false),
            stop_frame_set: AtomicBool::new(false),
            stop_frame: AtomicU64::new(0),
            idle_diag_slots: AtomicU64::new(0),
            trial: ArcSwapOption::const_empty(),
        }
    }

    /// Install the channels of a new trial. Call it before the trial's
    /// threads start (and before [`Sched::stop_clear`] if the clear should be
    /// part of the recorded trace).
    ///
    /// # Panics
    /// If `meta` does not have one channel per serial.
    pub fn begin_trial(&self, setup: TrialSetup) {
        assert_eq!(
            setup.cam_serials.len(),
            setup.meta.len(),
            "one metadata channel per camera is required"
        );
        let (meta_tx, meta_rx): (Vec<_>, Vec<_>) =
            setup.meta.into_iter().map(|c| (c.tx, c.rx)).unzip();
        let n = setup.cam_serials.len();
        let trial = Trial {
            serials: setup.cam_serials,
            meta_tx,
            meta_rx: Mutex::new(Some(meta_rx)),
            json_tx: setup.json.tx,
            json_rx: setup.json.rx,
            last_grab_ns: (0..n).map(|_| AtomicU64::new(0)).collect(),
            skip_slots: AtomicU64::new(0),
            diag_slots: AtomicU64::new(0),
            rows_put: AtomicU64::new(0),
            rows_got: AtomicU64::new(0),
            recording: setup.recording,
            chunk_data: setup.chunk_data,
            serial_enabled: setup.serial_enabled,
            buffer_mode: setup.buffer_mode,
            recorder: setup.record.map(|options| Recorder {
                options,
                state: Mutex::new(RecState { events: Vec::new(), threads: HashMap::new() }),
            }),
        };
        self.trial.store(Some(Arc::new(trial)));
    }

    /// Remove the trial's channels. Returns the recorded trace if the trial
    /// was recorded. Call it after every thread of the trial has been joined.
    pub fn end_trial(&self) -> Option<Trace> {
        let trial = self.trial.swap(None)?;
        let rec = trial.recorder.as_ref()?;
        let events = std::mem::take(&mut rec.state.lock().events);
        Some(Trace {
            schema: TRACE_SCHEMA_NAME.to_owned(),
            version: TRACE_SCHEMA_VERSION,
            producer: Producer::RustLive,
            scenario: rec.options.scenario.clone(),
            cam_serials: trial.serials.clone(),
            recording: trial.recording,
            chunk_data: trial.chunk_data,
            serial_enabled: trial.serial_enabled,
            buffer_mode: trial.buffer_mode,
            meta: rec.options.meta.clone(),
            events,
        })
    }

    /// `true` between [`LiveSched::begin_trial`] and [`LiveSched::end_trial`].
    pub fn has_trial(&self) -> bool {
        self.trial.load().is_some()
    }

    fn current(&self, what: &str) -> Arc<Trial> {
        self.trial
            .load_full()
            .unwrap_or_else(|| panic!("Sched::{what} called outside a trial (no begin_trial)"))
    }

    fn record_if_trial(&self, obs: impl FnOnce(&Trial) -> Observation) {
        if let Some(trial) = self.trial.load().as_deref() {
            trial.record(obs);
        }
    }

    fn now_ns(&self) -> u64 {
        u64::try_from(self.clock.monotonic().as_nanos()).unwrap_or(u64::MAX)
    }
}

impl fmt::Debug for LiveSched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveSched").field("has_trial", &self.has_trial()).finish_non_exhaustive()
    }
}

impl Sched for LiveSched {
    fn stop_clear(&self, site: StopClearSite) {
        // Python's order: stop_frame_set, then stop_recording.
        self.stop_frame_set.store(false, Ordering::SeqCst);
        self.stop_recording.store(false, Ordering::SeqCst);
        self.record_if_trial(|_| Observation::StopClear { site });
    }

    fn stop_request(&self) {
        self.stop_recording.store(true, Ordering::SeqCst);
        self.record_if_trial(|_| Observation::StopRequest {});
    }

    fn aligner_stop_recording(&self) -> bool {
        let value = self.stop_recording.load(Ordering::SeqCst);
        self.record_if_trial(|_| Observation::AlignerStopRecording { value });
        value
    }

    fn aligner_stop_frame_set(&self) -> bool {
        let value = self.stop_frame_set.load(Ordering::SeqCst);
        self.record_if_trial(|_| Observation::AlignerStopFrameSet { value });
        value
    }

    fn set_stop_frame(&self, frame_counter: u64, stop_frame: u64) {
        // The value first, then the latch (`fra:1505-1506`): a grab thread
        // that sees the latch always reads this trial's stop frame.
        self.stop_frame.store(stop_frame, Ordering::SeqCst);
        self.stop_frame_set.store(true, Ordering::SeqCst);
        self.record_if_trial(|_| Observation::SetStopFrame { frame_counter, stop_frame });
    }

    fn aligner_stop_frame(&self) -> u64 {
        let value = self.stop_frame.load(Ordering::SeqCst);
        self.record_if_trial(|_| Observation::AlignerStopFrame { value });
        value
    }

    fn empty_scan_first(&self, empty: &mut [bool]) {
        let trial = self.current("empty_scan_first");
        trial.scan_empty("empty_scan_first", empty);
        trial.record(|_| Observation::EmptyScanFirst { empty: empty.to_vec() });
    }

    fn empty_scan_second(&self, empty: &mut [bool]) {
        let trial = self.current("empty_scan_second");
        trial.scan_empty("empty_scan_second", empty);
        trial.record(|_| Observation::EmptyScanSecond { empty: empty.to_vec() });
    }

    fn aligner_monotonic(&self, site: MonoSite) -> f64 {
        let t_ns = self.now_ns();
        self.record_if_trial(|_| Observation::AlignerMonotonic { site, t_ns });
        monotonic_py_float(t_ns)
    }

    fn timeout_queue_depths(&self, depths: &mut [u64]) {
        let trial = self.current("timeout_queue_depths");
        trial.scan_len("timeout_queue_depths", depths);
        trial.record(|_| Observation::TimeoutQueueDepths { depths: depths.to_vec() });
    }

    fn latest_snapshot(&self, live: Option<SchedValue>) -> Option<SchedValue> {
        self.record_if_trial(|_| Observation::LatestSnapshot { snapshot: live.clone() });
        live
    }

    fn row_queue_depths(&self, depths: &mut [u64]) {
        let trial = self.current("row_queue_depths");
        trial.scan_len("row_queue_depths", depths);
        trial.record(|_| Observation::RowQueueDepths { depths: depths.to_vec() });
    }

    fn aligner_get(&self, cam: CamIdx) -> MetaItem {
        let trial = self.current("aligner_get");
        let item = trial.with_receivers("aligner_get", |rx| {
            // The senders live in the same trial, so the channel cannot
            // disconnect while the receivers exist.
            rx[cam.index()].recv().expect("metadata senders outlive the receivers")
        });
        trial.record(|t| Observation::AlignerGet {
            serial: t.serial(cam),
            item: t.trace_item(&item),
        });
        item
    }

    fn row_times(&self) -> RowTimes {
        let times = RowTimes { utc: self.clock.utc_now(), local: self.clock.local_now() };
        self.record_if_trial(|_| Observation::RowTimes {
            utc: format_time(&times.utc),
            local: format_time(&times.local),
        });
        times
    }

    fn json_put(&self, item: JsonItem, timeout: Duration) -> Result<(), JsonItem> {
        let trial = self.current("json_put");
        let is_row = matches!(item, JsonItem::Row(_));
        match trial.json_tx.send_timeout(item, timeout) {
            Ok(()) => {
                let item =
                    is_row.then(|| RowRef { row: trial.rows_put.fetch_add(1, Ordering::SeqCst) });
                trial.record(|_| Observation::JsonPut { item });
                Ok(())
            }
            Err(SendTimeoutError::Timeout(item) | SendTimeoutError::Disconnected(item)) => {
                Err(item)
            }
        }
    }

    fn stop_liveness(&self, last_grab_ns: &mut [Option<u64>]) -> u64 {
        let trial = self.current("stop_liveness");
        assert_eq!(last_grab_ns.len(), trial.last_grab_ns.len(), "slice length != camera count");
        // Stamps first: a stamp taken after `now` would look like the future.
        for (out, stamp) in last_grab_ns.iter_mut().zip(&trial.last_grab_ns) {
            let ns = stamp.load(Ordering::Acquire);
            *out = (ns != 0).then_some(ns);
        }
        let now_ns = self.now_ns();
        trial.record(|_| Observation::StopLiveness { now_ns, last_grab_ns: last_grab_ns.to_vec() });
        now_ns
    }

    fn aligner_exit(&self, reason: AlignerExit, aborted: &[CamIdx]) {
        let Some(trial) = self.trial.load_full() else { return };
        // Dropping the receivers is what tells the grab threads (`Closed`).
        drop(trial.meta_rx.lock().take());
        trial.record(|t| Observation::AlignerExit {
            reason,
            aborted: aborted.iter().map(|c| t.serial(*c)).collect(),
        });
    }

    fn thread_map(&self, cam: CamIdx) {
        self.record_if_trial(|t| Observation::ThreadMap { serial: t.serial(cam) });
    }

    fn grab_stop_frame_set(&self, cam: CamIdx, frame_idx: u64) -> bool {
        let value = self.stop_frame_set.load(Ordering::SeqCst);
        self.record_if_trial(|t| Observation::GrabStopFrameSet {
            serial: t.serial(cam),
            value,
            frame_idx: Some(frame_idx),
        });
        value
    }

    fn grab_stop_frame(&self, cam: CamIdx) -> u64 {
        let value = self.stop_frame.load(Ordering::SeqCst);
        self.record_if_trial(|t| Observation::GrabStopFrame { serial: t.serial(cam), value });
        value
    }

    fn grab_cam_abort(&self, cam: CamIdx, live: bool) -> bool {
        if live {
            self.record_if_trial(|t| Observation::GrabCamAbort { serial: t.serial(cam) });
        }
        live
    }

    fn grab_timeout(&self, cam: CamIdx, wait: &mut dyn FnMut() -> bool) -> bool {
        let timed_out = wait();
        if let Some(trial) = self.trial.load().as_deref() {
            if timed_out {
                trial.record(|t| Observation::GrabTimeout { serial: t.serial(cam) });
            } else {
                // 0 means "never", so a reading of exactly 0 is stored as 1.
                trial.last_grab_ns[cam.index()].store(self.now_ns().max(1), Ordering::Release);
            }
        }
        timed_out
    }

    fn admission(&self, cam: CamIdx, live: Admission) -> Admission {
        if live != Admission::Admitted {
            self.record_if_trial(|t| Observation::Admission {
                serial: t.serial(cam),
                outcome: live,
            });
        }
        live
    }

    fn throttle_monotonic(&self, cam: CamIdx) -> f64 {
        let t_ns = self.now_ns();
        self.record_if_trial(|t| Observation::ThrottleMonotonic { serial: t.serial(cam), t_ns });
        monotonic_py_float(t_ns)
    }

    fn skip_event(&self, cam: CamIdx) -> u64 {
        let trial = self.current("skip_event");
        match &trial.recorder {
            None => trial.skip_slots.fetch_add(1, Ordering::SeqCst),
            Some(rec) => {
                // Allocate the slot under the recorder lock so slots appear in
                // the trace in slot order.
                let mut state = rec.state.lock();
                let slot = trial.skip_slots.fetch_add(1, Ordering::SeqCst);
                let next_thread = state.threads.len() as u64 + 1;
                let thread =
                    *state.threads.entry(std::thread::current().id()).or_insert(next_thread);
                let seq = state.events.len() as u64;
                let obs = Observation::SkipEvent { serial: trial.serial(cam), slot };
                state.events.push(TraceEvent { seq, thread, line: None, obs });
                slot
            }
        }
    }

    fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag) {
        self.record_if_trial(|t| Observation::LanePut {
            serial: t.serial(cam),
            placeholder,
            seg: seg.0,
        });
    }

    fn meta_put(&self, cam: CamIdx, item: MetaItem, timeout: Duration) -> MetaPutOutcome {
        let trial = self.current("meta_put");
        match trial.meta_tx[cam.index()].send_timeout(item, timeout) {
            Ok(()) => {
                trial.record(|t| Observation::MetaPut {
                    serial: t.serial(cam),
                    item: t.trace_item(&item),
                    closed: false,
                });
                MetaPutOutcome::Sent
            }
            Err(SendTimeoutError::Timeout(_)) => MetaPutOutcome::TimedOut,
            Err(SendTimeoutError::Disconnected(_)) => {
                trial.record(|t| Observation::MetaPut {
                    serial: t.serial(cam),
                    item: t.trace_item(&item),
                    closed: true,
                });
                MetaPutOutcome::Closed
            }
        }
    }

    fn diagnostic_fired(&self, serial: &str, code: &str) -> u64 {
        let Some(trial) = self.trial.load_full() else {
            return self.idle_diag_slots.fetch_add(1, Ordering::SeqCst);
        };
        match &trial.recorder {
            None => trial.diag_slots.fetch_add(1, Ordering::SeqCst),
            Some(rec) => {
                let mut state = rec.state.lock();
                let slot = trial.diag_slots.fetch_add(1, Ordering::SeqCst);
                let next_thread = state.threads.len() as u64 + 1;
                let thread =
                    *state.threads.entry(std::thread::current().id()).or_insert(next_thread);
                let seq = state.events.len() as u64;
                let obs = Observation::DiagnosticFired {
                    serial: serial.to_owned(),
                    code: code.to_owned(),
                    slot,
                };
                state.events.push(TraceEvent { seq, thread, line: None, obs });
                slot
            }
        }
    }

    fn json_get(&self, timeout: Duration) -> Option<JsonItem> {
        let trial = self.current("json_get");
        let item = match trial.json_rx.recv_timeout(timeout) {
            Ok(item) => item,
            Err(RecvTimeoutError::Timeout) => return None,
            // Unreachable while the trial holds the sender; end of rows.
            Err(RecvTimeoutError::Disconnected) => JsonItem::End,
        };
        let row = matches!(item, JsonItem::Row(_))
            .then(|| RowRef { row: trial.rows_got.fetch_add(1, Ordering::SeqCst) });
        trial.record(|_| Observation::JsonGet { item: row });
        Some(item)
    }

    fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig {
        self.record_if_trial(|t| {
            assert_eq!(
                live.camera_error_counters.len(),
                t.serials.len(),
                "Sched::live_config: one ErrorCounters per camera is required"
            );
            Observation::LiveConfig {
                file_index,
                present: live.present.clone(),
                frame_skip_events: live.frame_skip_events,
                ptp_jump_events: live.ptp_jump_events,
                camera_error_counters: t
                    .serials
                    .iter()
                    .cloned()
                    .zip(live.camera_error_counters.iter().copied())
                    .collect(),
            }
        });
        live
    }

    fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts {
        self.record_if_trial(|_| Observation::RecordCounts {
            file_index,
            frame_skip_events: live.frame_skip_events,
            ptp_jump_events: live.ptp_jump_events,
        });
        live
    }

    fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue> {
        self.record_if_trial(|_| Observation::MonitorSnapshots { snapshots: live.clone() });
        live
    }
}

// ---------------------------------------------------------------------------
// ReplaySched
// ---------------------------------------------------------------------------

/// The engine asked a [`ReplaySched`] for something the trace does not hold at
/// that point: the Rust state machine took a different path than the recorded
/// run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceDivergence {
    /// The replay stream (`aligner`, `grab[<serial>]`, `writer`, `control`).
    pub stream: String,
    /// What the engine did.
    pub engine: String,
    /// What the trace has next in that stream.
    pub trace: String,
}

impl fmt::Display for TraceDivergence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "trace divergence in stream {}: engine {}, but the trace {}",
            self.stream, self.engine, self.trace
        )
    }
}

impl std::error::Error for TraceDivergence {}

struct Stream {
    name: String,
    events: Vec<TraceEvent>,
    pos: usize,
}

impl Stream {
    fn new(name: String) -> Mutex<Self> {
        Mutex::new(Self { name, events: Vec::new(), pos: 0 })
    }

    fn describe_next(&self) -> String {
        match self.events.get(self.pos) {
            Some(e) => format!(
                "has seq {}: {}",
                e.seq,
                serde_json::to_string(&e.obs).unwrap_or_else(|_| e.obs.kind().name().to_owned())
            ),
            None => "has no more events in this stream".to_owned(),
        }
    }
}

/// A [`Sched`] that answers from a recorded [`Trace`].
///
/// Events are split into one stream per state machine: the aligner, each
/// camera's grab thread, the JSON writer. Each stream is consumed strictly in
/// order, so the state machines can be replayed one at a time on one thread or
/// together on several; the order between streams is not used.
///
/// A mismatch **panics** with the [`TraceDivergence`] message (and keeps it for
/// [`ReplaySched::finish`]): an observation method has no way to return an
/// error, and a diverged state machine must not continue on invented values.
pub struct ReplaySched {
    producer: Producer,
    serials: Vec<String>,
    chunk_data: bool,
    serial_enabled: bool,
    aligner: Mutex<Stream>,
    grab: Vec<Mutex<Stream>>,
    writer: Mutex<Stream>,
    diagnostics: HashMap<(String, String), u64>,
    monitor_snapshots: Option<Vec<SchedValue>>,
    rows_tx: Sender<Box<SyncedRow>>,
    rows_rx: Receiver<Box<SyncedRow>>,
    rows_put: AtomicU64,
    divergence: Mutex<Option<TraceDivergence>>,
}

impl ReplaySched {
    /// Build the replay streams of a trace (validating it first).
    pub fn new(trace: &Trace) -> Result<Self, TraceError> {
        trace.validate()?;
        let aligner = Stream::new("aligner".into());
        let writer = Stream::new("writer".into());
        let grab: Vec<_> =
            trace.cam_serials.iter().map(|s| Stream::new(format!("grab[{s}]"))).collect();
        let mut diagnostics = HashMap::new();
        let mut monitor_snapshots = None;
        for event in &trace.events {
            let kind = event.obs.kind();
            match &event.obs {
                Observation::DiagnosticFired { serial, code, slot } => {
                    diagnostics.insert((serial.clone(), code.clone()), *slot);
                }
                Observation::MonitorSnapshots { snapshots } => {
                    monitor_snapshots = Some(snapshots.clone());
                }
                // The end marker is put by teardown, not by the aligner.
                Observation::JsonPut { item: None } => {}
                _ if kind.class() == ObservationClass::Marker => {}
                _ => match kind.role() {
                    Role::Aligner => aligner.lock().events.push(event.clone()),
                    Role::Writer => writer.lock().events.push(event.clone()),
                    Role::Grab => {
                        let serial = event.obs.serial().expect("grab events carry a serial");
                        let cam = trace.cam_index(serial).expect("validated serial");
                        grab[cam].lock().events.push(event.clone());
                    }
                    Role::Control => {}
                },
            }
        }
        let (rows_tx, rows_rx) = crossbeam_channel::unbounded();
        Ok(Self {
            producer: trace.producer,
            serials: trace.cam_serials.clone(),
            chunk_data: trace.chunk_data,
            serial_enabled: trace.serial_enabled,
            aligner,
            grab,
            writer,
            diagnostics,
            monitor_snapshots,
            rows_tx,
            rows_rx,
            rows_put: AtomicU64::new(0),
            divergence: Mutex::new(None),
        })
    }

    /// Parse a trace file and build its replay streams.
    pub fn from_json_str(text: &str) -> Result<Self, TraceError> {
        Self::new(&Trace::from_json_str(text)?)
    }

    /// The trace's `cam_serials`.
    pub fn cam_serials(&self) -> &[String] {
        &self.serials
    }

    /// How many events of a role's stream are still unconsumed (summed over
    /// the cameras for [`Role::Grab`]; always 0 for [`Role::Control`]).
    pub fn remaining(&self, role: Role) -> usize {
        let left = |s: &Mutex<Stream>| {
            let s = s.lock();
            s.events.len() - s.pos
        };
        match role {
            Role::Aligner => left(&self.aligner),
            Role::Writer => left(&self.writer),
            Role::Grab => self.grab.iter().map(left).sum(),
            Role::Control => 0,
        }
    }

    /// End a replay: `Err` with the first divergence, or if a stream of one of
    /// the given roles still holds events (the Rust state machine stopped
    /// before the recorded run did). Pass only the roles that were replayed.
    pub fn finish(&self, roles: &[Role]) -> Result<(), TraceDivergence> {
        if let Some(d) = self.divergence.lock().clone() {
            return Err(d);
        }
        let check = |s: &Mutex<Stream>| {
            let s = s.lock();
            if s.pos < s.events.len() {
                Err(TraceDivergence {
                    stream: s.name.clone(),
                    engine: format!("finished after {} of {} events", s.pos, s.events.len()),
                    trace: s.describe_next(),
                })
            } else {
                Ok(())
            }
        };
        for role in roles {
            match role {
                Role::Aligner => check(&self.aligner)?,
                Role::Writer => check(&self.writer)?,
                Role::Grab => self.grab.iter().try_for_each(check)?,
                Role::Control => {}
            }
        }
        Ok(())
    }

    fn diverge(&self, stream: &str, engine: String, trace: String) -> ! {
        let d = TraceDivergence { stream: stream.to_owned(), engine, trace };
        let message = d.to_string();
        self.divergence.lock().get_or_insert(d);
        panic!("{message}");
    }

    fn grab_stream(&self, cam: CamIdx) -> &Mutex<Stream> {
        self.grab
            .get(cam.index())
            .unwrap_or_else(|| panic!("camera index {} is not in the trace", cam.0))
    }

    /// Consume the next event of `stream`, which must be of `kind`.
    fn next(
        &self,
        stream: &Mutex<Stream>,
        kind: ObservationKind,
        engine: &dyn Fn() -> String,
    ) -> Observation {
        let mut s = stream.lock();
        match s.events.get(s.pos) {
            Some(e) if e.obs.kind() == kind => {
                let obs = e.obs.clone();
                s.pos += 1;
                obs
            }
            _ => {
                let (name, next) = (s.name.clone(), s.describe_next());
                drop(s);
                self.diverge(&name, engine(), next)
            }
        }
    }

    /// Consume the next event of `stream` if it is of the sparse `kind`.
    fn next_if(&self, stream: &Mutex<Stream>, kind: ObservationKind) -> Option<Observation> {
        let mut s = stream.lock();
        match s.events.get(s.pos) {
            Some(e) if e.obs.kind() == kind => {
                let obs = e.obs.clone();
                s.pos += 1;
                Some(obs)
            }
            _ => None,
        }
    }

    /// A check observation: the next event must equal what the engine did.
    fn check(
        &self,
        stream: &Mutex<Stream>,
        same: &dyn Fn(&Observation) -> bool,
        engine: &dyn Fn() -> String,
    ) {
        let mut s = stream.lock();
        match s.events.get(s.pos) {
            Some(e) if same(&e.obs) => s.pos += 1,
            _ => {
                let (name, next) = (s.name.clone(), s.describe_next());
                drop(s);
                self.diverge(&name, engine(), next)
            }
        }
    }

    fn fill<T: Copy>(&self, what: &str, out: &mut [T], values: &[T]) {
        if out.len() != values.len() {
            self.diverge(
                "aligner",
                format!("called {what} for {} cameras", out.len()),
                format!("has {} cameras", values.len()),
            );
        }
        out.copy_from_slice(values);
    }

    fn item_from(&self, stream: &str, item: &Option<TraceFrame>) -> MetaItem {
        match item {
            None => MetaItem::End,
            Some(frame) => match frame.to_meta() {
                Ok(meta) => MetaItem::Frame(meta),
                // Unreachable: `Trace::validate` converted every item.
                Err(e) => self.diverge(stream, "read an item".into(), e),
            },
        }
    }
}

impl fmt::Debug for ReplaySched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplaySched")
            .field("producer", &self.producer)
            .field("cam_serials", &self.serials)
            .finish_non_exhaustive()
    }
}

impl Sched for ReplaySched {
    fn stop_clear(&self, _site: StopClearSite) {}

    fn stop_request(&self) {}

    fn aligner_stop_recording(&self) -> bool {
        use ObservationKind as K;
        match self.next(&self.aligner, K::AlignerStopRecording, &|| "read stop_recording".into()) {
            Observation::AlignerStopRecording { value } => value,
            _ => unreachable!(),
        }
    }

    fn aligner_stop_frame_set(&self) -> bool {
        use ObservationKind as K;
        match self.next(&self.aligner, K::AlignerStopFrameSet, &|| "read stop_frame_set".into()) {
            Observation::AlignerStopFrameSet { value } => value,
            _ => unreachable!(),
        }
    }

    fn set_stop_frame(&self, frame_counter: u64, stop_frame: u64) {
        let mine = Observation::SetStopFrame { frame_counter, stop_frame };
        self.check(&self.aligner, &|o| *o == mine, &|| {
            format!("set stop_frame {stop_frame} at frame_counter {frame_counter}")
        });
    }

    fn aligner_stop_frame(&self) -> u64 {
        use ObservationKind as K;
        match self.next(&self.aligner, K::AlignerStopFrame, &|| "read stop_frame".into()) {
            Observation::AlignerStopFrame { value } => value,
            _ => unreachable!(),
        }
    }

    fn empty_scan_first(&self, empty: &mut [bool]) {
        use ObservationKind as K;
        let engine = || "made the first empty() scan".into();
        match self.next(&self.aligner, K::EmptyScanFirst, &engine) {
            Observation::EmptyScanFirst { empty: values } => {
                self.fill("empty_scan_first", empty, &values)
            }
            _ => unreachable!(),
        }
    }

    fn empty_scan_second(&self, empty: &mut [bool]) {
        use ObservationKind as K;
        let engine = || "made the second empty() scan".into();
        match self.next(&self.aligner, K::EmptyScanSecond, &engine) {
            Observation::EmptyScanSecond { empty: values } => {
                self.fill("empty_scan_second", empty, &values)
            }
            _ => unreachable!(),
        }
    }

    fn aligner_monotonic(&self, site: MonoSite) -> f64 {
        use ObservationKind as K;
        let engine = || format!("read monotonic() at {site:?}");
        match self.next(&self.aligner, K::AlignerMonotonic, &engine) {
            Observation::AlignerMonotonic { site: recorded, t_ns } => {
                if recorded != site {
                    self.diverge("aligner", engine(), format!("read it at {recorded:?}"));
                }
                monotonic_py_float(t_ns)
            }
            _ => unreachable!(),
        }
    }

    fn timeout_queue_depths(&self, depths: &mut [u64]) {
        use ObservationKind as K;
        match self.next(&self.aligner, K::TimeoutQueueDepths, &|| {
            "read qsize() for a timeout event".into()
        }) {
            Observation::TimeoutQueueDepths { depths: values } => {
                self.fill("timeout_queue_depths", depths, &values)
            }
            _ => unreachable!(),
        }
    }

    fn latest_snapshot(&self, _live: Option<SchedValue>) -> Option<SchedValue> {
        use ObservationKind as K;
        let engine = || "asked for the latest snapshot".into();
        match self.next(&self.aligner, K::LatestSnapshot, &engine) {
            Observation::LatestSnapshot { snapshot } => snapshot,
            _ => unreachable!(),
        }
    }

    fn row_queue_depths(&self, depths: &mut [u64]) {
        use ObservationKind as K;
        match self.next(&self.aligner, K::RowQueueDepths, &|| "read qsize() for a row".into()) {
            Observation::RowQueueDepths { depths: values } => {
                self.fill("row_queue_depths", depths, &values)
            }
            _ => unreachable!(),
        }
    }

    fn aligner_get(&self, cam: CamIdx) -> MetaItem {
        use ObservationKind as K;
        let want = self.serials.get(cam.index()).cloned().unwrap_or_default();
        let engine = || format!("popped an item of camera {want}");
        match self.next(&self.aligner, K::AlignerGet, &engine) {
            Observation::AlignerGet { serial, item } => {
                if serial != want {
                    self.diverge("aligner", engine(), format!("popped camera {serial}"));
                }
                self.item_from("aligner", &item)
            }
            _ => unreachable!(),
        }
    }

    fn row_times(&self) -> RowTimes {
        use ObservationKind as K;
        match self.next(&self.aligner, K::RowTimes, &|| "read the wall clocks of a row".into()) {
            Observation::RowTimes { utc, local } => {
                // `Trace::validate` parsed both strings.
                let parse = |t: &str| {
                    parse_time(t)
                        .unwrap_or_else(|e| self.diverge("aligner", "read row times".into(), e))
                };
                RowTimes { utc: parse(&utc), local: parse(&local) }
            }
            _ => unreachable!(),
        }
    }

    fn json_put(&self, item: JsonItem, _timeout: Duration) -> Result<(), JsonItem> {
        match item {
            // Put by teardown; the writer's own stream says when it sees it.
            JsonItem::End => Ok(()),
            JsonItem::Row(row) => {
                let n = self.rows_put.fetch_add(1, Ordering::SeqCst);
                let mine = Observation::JsonPut { item: Some(RowRef { row: n }) };
                self.check(&self.aligner, &|o| *o == mine, &|| {
                    format!("put row {n} on the JSON channel")
                });
                // The receiver lives in `self`, so the send cannot fail.
                let _ = self.rows_tx.send(row);
                Ok(())
            }
        }
    }

    fn stop_liveness(&self, last_grab_ns: &mut [Option<u64>]) -> u64 {
        use ObservationKind as K;
        if self.producer == Producer::PythonOracle {
            // Python has no stop liveness. Report every camera as having just
            // grabbed, so the rule never fires and the aligner behaves as
            // Python's does.
            last_grab_ns.fill(Some(0));
            return 0;
        }
        let engine = || "read the stop-liveness stamps".into();
        match self.next(&self.aligner, K::StopLiveness, &engine) {
            Observation::StopLiveness { now_ns, last_grab_ns: values } => {
                self.fill("stop_liveness", last_grab_ns, &values);
                now_ns
            }
            _ => unreachable!(),
        }
    }

    fn aligner_exit(&self, reason: AlignerExit, aborted: &[CamIdx]) {
        let aborted: Vec<String> = aborted
            .iter()
            .map(|c| self.serials.get(c.index()).cloned().unwrap_or_default())
            .collect();
        let mine = Observation::AlignerExit { reason, aborted };
        let python_end =
            self.producer == Producer::PythonOracle && self.remaining(Role::Aligner) == 0;
        if python_end && reason != AlignerExit::Panic {
            // Python does not record its aligner's exit.
            return;
        }
        if reason == AlignerExit::Panic && std::thread::panicking() {
            // Unwinding (most likely from a divergence): do not panic again.
            return;
        }
        self.check(&self.aligner, &|o| *o == mine, &|| format!("exited the aligner: {mine:?}"));
    }

    fn thread_map(&self, cam: CamIdx) {
        // Marker; only the camera index is checked.
        let _ = self.grab_stream(cam);
    }

    fn grab_stop_frame_set(&self, cam: CamIdx, frame_idx: u64) -> bool {
        use ObservationKind as K;
        let stream = self.grab_stream(cam);
        let engine = || format!("read stop_frame_set at frame_idx {frame_idx}");
        match self.next(stream, K::GrabStopFrameSet, &engine) {
            Observation::GrabStopFrameSet { value, frame_idx: recorded, .. } => {
                if recorded.is_some_and(|r| r != frame_idx) {
                    let name = stream.lock().name.clone();
                    self.diverge(&name, engine(), format!("read it at frame_idx {recorded:?}"));
                }
                value
            }
            _ => unreachable!(),
        }
    }

    fn grab_stop_frame(&self, cam: CamIdx) -> u64 {
        use ObservationKind as K;
        match self.next(self.grab_stream(cam), K::GrabStopFrame, &|| "read stop_frame".into()) {
            Observation::GrabStopFrame { value, .. } => value,
            _ => unreachable!(),
        }
    }

    fn grab_cam_abort(&self, cam: CamIdx, _live: bool) -> bool {
        self.next_if(self.grab_stream(cam), ObservationKind::GrabCamAbort).is_some()
    }

    fn grab_timeout(&self, cam: CamIdx, wait: &mut dyn FnMut() -> bool) -> bool {
        if self.next_if(self.grab_stream(cam), ObservationKind::GrabTimeout).is_some() {
            return true;
        }
        // The recorded wait completed. A real expiry during replay is retried:
        // it is the replay's own timing, not part of the recorded run.
        while wait() {}
        false
    }

    fn admission(&self, cam: CamIdx, _live: Admission) -> Admission {
        match self.next_if(self.grab_stream(cam), ObservationKind::Admission) {
            Some(Observation::Admission { outcome, .. }) => outcome,
            _ => Admission::Admitted,
        }
    }

    fn throttle_monotonic(&self, cam: CamIdx) -> f64 {
        use ObservationKind as K;
        match self.next(self.grab_stream(cam), K::ThrottleMonotonic, &|| {
            "read monotonic() for a throttled print".into()
        }) {
            Observation::ThrottleMonotonic { t_ns, .. } => monotonic_py_float(t_ns),
            _ => unreachable!(),
        }
    }

    fn skip_event(&self, cam: CamIdx) -> u64 {
        use ObservationKind as K;
        let engine = || "appended a frame-skip event".into();
        match self.next(self.grab_stream(cam), K::SkipEvent, &engine) {
            Observation::SkipEvent { slot, .. } => slot,
            _ => unreachable!(),
        }
    }

    fn lane_put(&self, cam: CamIdx, placeholder: bool, seg: SegTag) {
        self.check(
            self.grab_stream(cam),
            &|o| {
                matches!(o, Observation::LanePut { placeholder: p, seg: s, .. }
                    if *p == placeholder && *s == seg.0)
            },
            &|| format!("pushed to the lane (placeholder={placeholder}, seg={})", seg.0),
        );
    }

    fn meta_put(&self, cam: CamIdx, item: MetaItem, _timeout: Duration) -> MetaPutOutcome {
        let stream = self.grab_stream(cam);
        let (chunk, serial_on) = (self.chunk_data, self.serial_enabled);
        let same = |o: &Observation| match (o, &item) {
            (Observation::MetaPut { item: None, .. }, MetaItem::End) => true,
            (Observation::MetaPut { item: Some(frame), .. }, MetaItem::Frame(meta)) => {
                frame.matches(meta, chunk, serial_on)
            }
            _ => false,
        };
        // Peek whether the recorded put found the channel closed.
        let closed = {
            let s = stream.lock();
            matches!(
                s.events.get(s.pos).map(|e| &e.obs),
                Some(Observation::MetaPut { closed: true, .. })
            )
        };
        self.check(stream, &same, &|| format!("put {item:?} on the metadata channel"));
        if closed {
            MetaPutOutcome::Closed
        } else {
            MetaPutOutcome::Sent
        }
    }

    fn diagnostic_fired(&self, serial: &str, code: &str) -> u64 {
        match self.diagnostics.get(&(serial.to_owned(), code.to_owned())) {
            Some(slot) => *slot,
            None => self.diverge(
                "control",
                format!("fired diagnostic ({serial}, {code})"),
                "has no such diagnostic_fired event".into(),
            ),
        }
    }

    fn json_get(&self, timeout: Duration) -> Option<JsonItem> {
        let mut s = self.writer.lock();
        let item = match s.events.get(s.pos).map(|e| &e.obs) {
            Some(Observation::JsonGet { item }) => *item,
            _ => {
                let (name, next) = (s.name.clone(), s.describe_next());
                drop(s);
                self.diverge(&name, "took an item from the JSON channel".into(), next)
            }
        };
        match item {
            None => {
                s.pos += 1;
                Some(JsonItem::End)
            }
            Some(RowRef { row }) => {
                // Rows come from the replayed aligner (`json_put`); wait for it
                // if it runs on another thread.
                drop(s);
                let data = self.rows_rx.recv_timeout(timeout).ok()?;
                let mut s = self.writer.lock();
                s.pos += 1;
                let put = self.rows_put.load(Ordering::SeqCst);
                debug_assert!(row < put, "row {row} received before it was put ({put})");
                Some(JsonItem::Row(data))
            }
        }
    }

    fn live_config(&self, file_index: u32, _live: LiveConfig) -> LiveConfig {
        use ObservationKind as K;
        let engine = || format!("serialized the live config of file {file_index}");
        match self.next(&self.writer, K::LiveConfig, &engine) {
            Observation::LiveConfig {
                file_index: recorded,
                present,
                frame_skip_events,
                ptp_jump_events,
                camera_error_counters,
            } => {
                if recorded != file_index {
                    self.diverge("writer", engine(), format!("wrote file {recorded}"));
                }
                LiveConfig {
                    present,
                    frame_skip_events,
                    ptp_jump_events,
                    // `Trace::validate` checked that every serial is present.
                    camera_error_counters: self
                        .serials
                        .iter()
                        .map(|s| camera_error_counters.get(s).copied().unwrap_or_default())
                        .collect(),
                }
            }
            _ => unreachable!(),
        }
    }

    fn record_counts(&self, file_index: u32, _live: RecordCounts) -> RecordCounts {
        use ObservationKind as K;
        let engine = || format!("read the record counts of file {file_index}");
        match self.next(&self.writer, K::RecordCounts, &engine) {
            Observation::RecordCounts {
                file_index: recorded,
                frame_skip_events,
                ptp_jump_events,
            } => {
                if recorded != file_index {
                    self.diverge("writer", engine(), format!("wrote file {recorded}"));
                }
                RecordCounts { frame_skip_events, ptp_jump_events }
            }
            _ => unreachable!(),
        }
    }

    fn monitor_snapshots(&self, live: Vec<SchedValue>) -> Vec<SchedValue> {
        self.monitor_snapshots.clone().unwrap_or(live)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{ManualClock, SystemClock};
    use chrono::NaiveDate;
    use std::collections::BTreeSet;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    const SCHEMA_TEXT: &str = include_str!("../../../fixtures/trace_schema.json");
    const TRACE_MD: &str = include_str!("../../../docs/TRACE.md");

    fn schema() -> Value {
        serde_json::from_str(SCHEMA_TEXT).expect("trace_schema.json is JSON")
    }

    // ----- a validator for the JSON Schema subset the schema file uses -----

    /// Keywords that carry no constraint.
    const ANNOTATIONS: &[&str] = &["$schema", "$id", "$defs", "title", "description", "$comment"];

    fn resolve<'a>(root: &'a Value, reference: &str) -> &'a Value {
        let pointer = reference.strip_prefix('#').expect("only local $ref are used");
        root.pointer(pointer).unwrap_or_else(|| panic!("dangling $ref {reference}"))
    }

    fn type_matches(name: &str, v: &Value) -> bool {
        match name {
            "null" => v.is_null(),
            "boolean" => v.is_boolean(),
            "integer" => v.is_i64() || v.is_u64(),
            "string" => v.is_string(),
            "array" => v.is_array(),
            "object" => v.is_object(),
            other => panic!("schema uses unsupported type {other:?}"),
        }
    }

    /// Validate `v` against `schema`. Panics on a keyword outside the
    /// documented subset, so the schema file cannot silently outgrow it.
    fn check_schema(root: &Value, schema: &Value, v: &Value, path: &str) -> Result<(), String> {
        let schema = schema.as_object().unwrap_or_else(|| panic!("{path}: schema is not an object"));
        for (keyword, arg) in schema {
            match keyword.as_str() {
                k if ANNOTATIONS.contains(&k) || k.starts_with("x-") => {}
                "$ref" => check_schema(root, resolve(root, arg.as_str().unwrap()), v, path)?,
                "type" => {
                    if !type_matches(arg.as_str().expect("type is a string"), v) {
                        return Err(format!("{path}: expected {arg}, got {v}"));
                    }
                }
                "const" => {
                    if v != arg {
                        return Err(format!("{path}: expected const {arg}, got {v}"));
                    }
                }
                "enum" => {
                    if !arg.as_array().unwrap().contains(v) {
                        return Err(format!("{path}: {v} is not one of {arg}"));
                    }
                }
                "minimum" => {
                    if let Some(i) = v.as_i64() {
                        if i < arg.as_i64().unwrap() {
                            return Err(format!("{path}: {v} is below the minimum {arg}"));
                        }
                    }
                }
                "maxItems" => {
                    if let Some(a) = v.as_array() {
                        if a.len() as u64 > arg.as_u64().unwrap() {
                            return Err(format!("{path}: more than {arg} items"));
                        }
                    }
                }
                "items" => {
                    if let Some(a) = v.as_array() {
                        for (i, item) in a.iter().enumerate() {
                            check_schema(root, arg, item, &format!("{path}[{i}]"))?;
                        }
                    }
                }
                "required" => {
                    if let Some(o) = v.as_object() {
                        for name in arg.as_array().unwrap() {
                            if !o.contains_key(name.as_str().unwrap()) {
                                return Err(format!("{path}: missing required {name}"));
                            }
                        }
                    }
                }
                "properties" => {
                    if let Some(o) = v.as_object() {
                        for (name, sub) in arg.as_object().unwrap() {
                            if let Some(child) = o.get(name) {
                                check_schema(root, sub, child, &format!("{path}.{name}"))?;
                            }
                        }
                    }
                }
                "additionalProperties" => {
                    if let Some(o) = v.as_object() {
                        let known = schema.get("properties").and_then(Value::as_object);
                        for (name, child) in o {
                            if known.is_some_and(|k| k.contains_key(name)) {
                                continue;
                            }
                            match arg {
                                Value::Bool(false) => {
                                    return Err(format!("{path}: unexpected property {name:?}"))
                                }
                                Value::Bool(true) => {}
                                sub => check_schema(root, sub, child, &format!("{path}.{name}"))?,
                            }
                        }
                    }
                }
                "anyOf" => {
                    let alternatives = arg.as_array().unwrap();
                    if !alternatives.iter().any(|s| check_schema(root, s, v, path).is_ok()) {
                        return Err(format!("{path}: {v} matches no anyOf alternative"));
                    }
                }
                "oneOf" => {
                    let alternatives = arg.as_array().unwrap();
                    let results: Vec<_> =
                        alternatives.iter().map(|s| check_schema(root, s, v, path)).collect();
                    let matched = results.iter().filter(|r| r.is_ok()).count();
                    if matched != 1 {
                        // Report the alternative whose `kind` matches, if any.
                        let by_kind = alternatives.iter().zip(&results).find(|(s, _)| {
                            let s = s.get("$ref").map_or(*s, |r| resolve(root, r.as_str().unwrap()));
                            s.pointer("/properties/kind/const") == v.get("kind")
                        });
                        return Err(match by_kind {
                            Some((_, Err(e))) => e.clone(),
                            _ => format!("{path}: matches {matched} oneOf alternatives: {v}"),
                        });
                    }
                }
                other => panic!("schema uses keyword {other:?}, outside the documented subset"),
            }
        }
        Ok(())
    }

    fn check_trace_json(text: &str) -> Result<(), String> {
        let root = schema();
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        check_schema(&root, &root, &v, "$")
    }

    // ----- the freeze: methods == kinds == schema, one version -----

    #[test]
    fn sched_methods_observation_kinds_and_schema_kinds_are_the_same_set() {
        let methods: Vec<&str> = SCHED_METHODS.to_vec();
        let kinds: Vec<&str> = ObservationKind::ALL.iter().map(|k| k.name()).collect();
        assert_eq!(methods, kinds, "Sched methods and ObservationKind::ALL differ (or their order)");
        let unique: BTreeSet<&str> = kinds.iter().copied().collect();
        assert_eq!(unique.len(), kinds.len(), "duplicate kind names");

        let root = schema();
        let table = root["x-observation-kinds"].as_object().expect("x-observation-kinds");
        let in_table: BTreeSet<&str> = table.keys().map(String::as_str).collect();
        assert_eq!(in_table, unique, "x-observation-kinds differs from the Sched methods");

        let in_events: BTreeSet<&str> = root["$defs"]["event"]["oneOf"]
            .as_array()
            .expect("event.oneOf")
            .iter()
            .map(|alt| {
                resolve(&root, alt["$ref"].as_str().unwrap())["properties"]["kind"]["const"]
                    .as_str()
                    .expect("every event alternative pins its kind")
            })
            .collect();
        assert_eq!(in_events, unique, "event schemas differ from the Sched methods");

        for kind in ObservationKind::ALL {
            let entry = &table[kind.name()];
            let name = kind.name();
            assert_eq!(entry["method"], format!("Sched::{name}"), "{name}");
            assert_eq!(entry["class"], kind.class().as_str(), "{name}: class");
            assert_eq!(entry["role"], kind.role().as_str(), "{name}: role");
            assert_eq!(entry["sparse"], kind.sparse(), "{name}: sparse");
            let producers: Vec<&str> =
                entry["producers"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
            let want: &[&str] = match kind.producers() {
                Producers::Both => &["python-oracle", "rust-live"],
                Producers::RustOnly => &["rust-live"],
            };
            assert_eq!(producers, want, "{name}: producers");
            // Every kind the oracle can produce cites the oracle lines behind it.
            let sites = entry["sites"].as_array().unwrap();
            assert_eq!(sites.is_empty(), kind.producers() == Producers::RustOnly, "{name}: sites");
            assert_eq!(ObservationKind::from_name(name), Some(*kind));
        }
    }

    #[test]
    fn one_version_number_in_trait_schema_and_doc() {
        let root = schema();
        assert_eq!(root["x-sched-version"], TRACE_SCHEMA_VERSION);
        assert_eq!(root["properties"]["version"]["const"], TRACE_SCHEMA_VERSION);
        assert_eq!(root["properties"]["schema"]["const"], TRACE_SCHEMA_NAME);
        let line = format!("**Version: {TRACE_SCHEMA_VERSION}**");
        assert!(TRACE_MD.contains(&line), "docs/TRACE.md does not state {line}");
    }

    #[test]
    fn trace_md_has_a_row_for_every_kind_and_cites_every_schema_site() {
        let root = schema();
        for kind in ObservationKind::ALL {
            let name = kind.name();
            assert!(TRACE_MD.contains(&format!("| `{name}` |")), "TRACE.md has no table row for {name}");
            for site in root["x-observation-kinds"][name]["sites"].as_array().unwrap() {
                let cite = match site["file"].as_str().unwrap() {
                    "fra" => format!("O:{}", site["o"]),
                    file => format!("{file}:{}", site["line"]),
                };
                assert!(TRACE_MD.contains(&cite), "TRACE.md does not cite {cite} ({name})");
                if site["file"] == "fra" && !site["what"].as_str().unwrap().contains("no 4e91529 line") {
                    let cite = format!("fra:{}", site["fra"]);
                    assert!(TRACE_MD.contains(&cite), "TRACE.md does not cite {cite} ({name})");
                }
            }
        }
        // The oracle file the line numbers refer to is pinned in both places.
        let sha = root["x-oracle"]["o_sha256"].as_str().unwrap();
        assert!(TRACE_MD.contains(sha), "TRACE.md does not pin the oracle file hash");
    }

    // ----- examples of every kind -----

    fn frame(frame_id: i64, seg: u32) -> TraceFrame {
        TraceFrame {
            timestamp: 1_000 + frame_id,
            frame_id,
            frame_id_abs: Some(frame_id + 100),
            frame_count: Some(-1),
            serial_msg: Some(String::new()),
            skipped: false,
            seg,
            base_filename: None,
        }
    }

    fn snapshot() -> SchedValue {
        SchedValue::Dict(vec![
            ("wall_clock".into(), SchedValue::Float(12_345.678_901)),
            (
                "nic".into(),
                SchedValue::Dict(vec![
                    ("interface".into(), SchedValue::Str("eth-test".into())),
                    ("rx_dropped".into(), SchedValue::Int(0)),
                ]),
            ),
            ("cpu".into(), SchedValue::List(vec![SchedValue::Float(f64::NAN), SchedValue::Null])),
            ("ok".into(), SchedValue::Bool(true)),
        ])
    }

    /// A snapshot without NaN, so that outputs holding it compare equal.
    fn finite_snapshot() -> SchedValue {
        SchedValue::Dict(vec![
            ("wall_clock".into(), SchedValue::Float(20307.556)),
            ("cpu".into(), SchedValue::Dict(vec![("total".into(), SchedValue::Float(12.5))])),
        ])
    }

    /// One event of every kind, forming a consistent two-camera trace.
    fn example_observations() -> Vec<Observation> {
        use Observation as O;
        let (a, b) = ("111".to_owned(), "222".to_owned());
        let counters = ErrorCounters { total_acquired: 3, frame_id_gaps: 1, ..Default::default() };
        vec![
            O::StopClear { site: StopClearSite::Start },
            O::GrabStopFrameSet { serial: a.clone(), value: false, frame_idx: Some(0) },
            O::ThreadMap { serial: a.clone() },
            O::GrabTimeout { serial: a.clone() },
            O::Admission { serial: a.clone(), outcome: Admission::Refused },
            O::ThrottleMonotonic { serial: a.clone(), t_ns: 5 },
            O::SkipEvent { serial: a.clone(), slot: 0 },
            O::LanePut { serial: a.clone(), placeholder: false, seg: 0 },
            O::MetaPut { serial: a.clone(), item: Some(frame(7, 0)), closed: false },
            O::DiagnosticFired { serial: a.clone(), code: "camera_grab_error".into(), slot: 0 },
            O::MetaPut { serial: b.clone(), item: Some(frame(7, 0)), closed: false },
            O::StopRequest {},
            O::AlignerStopRecording { value: true },
            O::AlignerStopFrameSet { value: false },
            O::SetStopFrame { frame_counter: 0, stop_frame: 10 },
            O::AlignerStopFrame { value: 10 },
            O::EmptyScanFirst { empty: vec![false, true] },
            O::EmptyScanSecond { empty: vec![false, false] },
            O::AlignerMonotonic { site: MonoSite::WaitStart, t_ns: 1_500_000_000 },
            O::TimeoutQueueDepths { depths: vec![1, 0] },
            O::LatestSnapshot { snapshot: Some(snapshot()) },
            O::StopLiveness { now_ns: 9, last_grab_ns: vec![Some(8), None] },
            O::RowQueueDepths { depths: vec![1, 1] },
            O::AlignerGet { serial: a.clone(), item: Some(frame(7, 0)) },
            O::AlignerGet { serial: b.clone(), item: Some(frame(7, 0)) },
            O::RowTimes {
                utc: "2026-12-09T18:00:00.000001".into(),
                local: "2026-12-09T12:00:00.000001".into(),
            },
            O::JsonPut { item: Some(RowRef { row: 0 }) },
            O::GrabStopFrameSet { serial: a.clone(), value: true, frame_idx: None },
            O::GrabStopFrame { serial: a.clone(), value: 10 },
            O::GrabCamAbort { serial: b.clone() },
            O::MetaPut { serial: a.clone(), item: None, closed: true },
            O::AlignerExit { reason: AlignerExit::StopLiveness, aborted: vec![b.clone()] },
            O::MonitorSnapshots { snapshots: vec![snapshot()] },
            O::StopClear { site: StopClearSite::Teardown },
            O::JsonPut { item: None },
            O::JsonGet { item: Some(RowRef { row: 0 }) },
            O::JsonGet { item: None },
            O::LiveConfig {
                file_index: 0,
                present: vec![LateKey::CameraStreamStats, LateKey::SyncTimeoutEvents],
                frame_skip_events: 1,
                ptp_jump_events: 0,
                camera_error_counters: [(a, counters), (b, ErrorCounters::default())].into(),
            },
            O::RecordCounts { file_index: 0, frame_skip_events: 1, ptp_jump_events: 0 },
        ]
    }

    fn example_trace() -> Trace {
        Trace {
            schema: TRACE_SCHEMA_NAME.into(),
            version: TRACE_SCHEMA_VERSION,
            producer: Producer::RustLive,
            scenario: Some("example".into()),
            cam_serials: vec!["111".into(), "222".into()],
            recording: true,
            chunk_data: true,
            serial_enabled: true,
            buffer_mode: BufferMode::Production,
            meta: [("note".to_owned(), "unit test".to_owned())].into(),
            events: example_observations()
                .into_iter()
                .enumerate()
                .map(|(i, obs)| TraceEvent { seq: i as u64, thread: 1 + (i as u64 % 3), line: None, obs })
                .collect(),
        }
    }

    #[test]
    fn an_example_of_every_kind_round_trips_and_validates_against_the_schema() {
        let trace = example_trace();
        let covered: BTreeSet<_> = trace.events.iter().map(|e| e.obs.kind()).collect();
        let all: BTreeSet<_> = ObservationKind::ALL.iter().copied().collect();
        assert_eq!(covered, all, "the example must contain every observation kind");

        trace.validate().expect("example trace is consistent");
        let text = trace.to_json_string();
        check_trace_json(&text).expect("example trace validates against trace_schema.json");
        let back = Trace::from_json_str(&text).expect("example trace parses");
        // NaN != NaN, so compare the serialized forms.
        assert_eq!(back.to_json_string(), text);
        assert_eq!(back.events.len(), trace.events.len());
        // One event per line keeps trace diffs readable.
        assert_eq!(text.lines().count(), trace.events.len() + 14);
    }

    #[test]
    fn schema_and_loader_reject_the_same_malformed_events() {
        let good = example_trace().to_json_string();
        check_trace_json(&good).unwrap();
        let mutate = |f: &dyn Fn(&mut Value)| {
            let mut v: Value = serde_json::from_str(&good).unwrap();
            f(&mut v);
            serde_json::to_string(&v).unwrap()
        };
        let event_of = |v: &mut Value, kind: &str| -> usize {
            v["events"].as_array().unwrap().iter().position(|e| e["kind"] == kind).unwrap()
        };
        let cases: Vec<(&str, String)> = vec![
            ("unknown kind", mutate(&|v| v["events"][0]["kind"] = "made_up".into())),
            ("unknown field", mutate(&|v| v["events"][0]["extra"] = 1.into())),
            ("unknown top-level key", mutate(&|v| v["extra"] = 1.into())),
            ("wrong version", mutate(&|v| v["version"] = 2.into())),
            ("wrong schema name", mutate(&|v| v["schema"] = "other".into())),
            ("unknown producer", mutate(&|v| v["producer"] = "c++".into())),
            ("missing seq", mutate(&|v| {
                v["events"][0].as_object_mut().unwrap().shift_remove("seq");
            })),
            ("missing payload field", mutate(&|v| {
                let i = event_of(v, "empty_scan_first");
                v["events"][i].as_object_mut().unwrap().shift_remove("empty");
            })),
            ("missing nullable field", mutate(&|v| {
                let i = event_of(v, "aligner_get");
                v["events"][i].as_object_mut().unwrap().shift_remove("item");
            })),
            ("wrong payload type", mutate(&|v| {
                let i = event_of(v, "aligner_stop_recording");
                v["events"][i]["value"] = 1.into();
            })),
            ("bad enum value", mutate(&|v| {
                let i = event_of(v, "aligner_monotonic");
                v["events"][i]["site"] = "elsewhere".into();
            })),
            ("recorded default admission", mutate(&|v| {
                let i = event_of(v, "admission");
                v["events"][i]["outcome"] = "admitted".into();
            })),
            ("plain float in a snapshot", mutate(&|v| {
                let i = event_of(v, "latest_snapshot");
                v["events"][i]["snapshot"]["wall_clock"] = serde_json::json!(1.5);
            })),
            ("non-empty serial_msg list", mutate(&|v| {
                let i = event_of(v, "aligner_get");
                v["events"][i]["item"]["serial_msg"] = serde_json::json!(["x"]);
            })),
            ("negative depth", mutate(&|v| {
                let i = event_of(v, "row_queue_depths");
                v["events"][i]["depths"][0] = (-1).into();
            })),
        ];
        for (name, text) in cases {
            assert!(check_trace_json(&text).is_err(), "schema accepted: {name}");
            assert!(Trace::from_json_str(&text).is_err(), "loader accepted: {name}");
        }
    }

    #[test]
    fn validate_enforces_the_invariants_beyond_the_schema() {
        let base = example_trace();
        let expect_err = |name: &str, f: &dyn Fn(&mut Trace), needle: &str| {
            let mut t = base.clone();
            f(&mut t);
            let e = t.validate().expect_err(name).to_string();
            assert!(e.contains(needle), "{name}: {e}");
            // Still schema-valid: these are exactly the rules the schema cannot express.
            check_trace_json(&t.to_json_string()).unwrap_or_else(|e| panic!("{name}: {e}"));
        };
        let find = |t: &Trace, kind: ObservationKind| {
            t.events.iter().position(|e| e.obs.kind() == kind).unwrap()
        };
        expect_err("seq order", &|t| t.events[3].seq = 1, "strictly increasing");
        expect_err("duplicate serial", &|t| t.cam_serials[1] = "111".into(), "repeats");
        expect_err(
            "rust-only kind in a python trace",
            &|t| {
                t.producer = Producer::PythonOracle;
                t.buffer_mode = BufferMode::Parity;
            },
            "cannot appear in a python-oracle trace",
        );
        expect_err(
            "python trace in production mode",
            &|t| t.producer = Producer::PythonOracle,
            "buffer_mode parity",
        );
        expect_err(
            "unknown serial",
            &|t| {
                let i = find(t, ObservationKind::ThreadMap);
                t.events[i].obs = Observation::ThreadMap { serial: "999".into() };
            },
            "not in cam_serials",
        );
        expect_err(
            "vector length",
            &|t| {
                let i = find(t, ObservationKind::EmptyScanFirst);
                t.events[i].obs = Observation::EmptyScanFirst { empty: vec![true] };
            },
            "1 entries for 2 cameras",
        );
        expect_err(
            "popped item differs from put item",
            &|t| {
                let i = find(t, ObservationKind::AlignerGet);
                t.events[i].obs =
                    Observation::AlignerGet { serial: "111".into(), item: Some(frame(8, 0)) };
            },
            "differs from item 0 of meta_put",
        );
        expect_err(
            "row ordinal",
            &|t| {
                let i = find(t, ObservationKind::JsonPut);
                t.events[i].obs = Observation::JsonPut { item: Some(RowRef { row: 3 }) };
            },
            "out of order",
        );
        expect_err(
            "skip slot",
            &|t| {
                let i = find(t, ObservationKind::SkipEvent);
                t.events[i].obs = Observation::SkipEvent { serial: "111".into(), slot: 4 };
            },
            "skip_event slot 4, want 0",
        );
        expect_err(
            "segment jump",
            &|t| {
                let i = find(t, ObservationKind::MetaPut);
                t.events[i].obs =
                    Observation::MetaPut { serial: "111".into(), item: Some(frame(7, 2)), closed: false };
                let j = find(t, ObservationKind::AlignerGet);
                t.events[j].obs =
                    Observation::AlignerGet { serial: "111".into(), item: Some(frame(7, 2)) };
            },
            "seg jumps",
        );
        expect_err(
            "bad datetime",
            &|t| {
                let i = find(t, ObservationKind::RowTimes);
                t.events[i].obs =
                    Observation::RowTimes { utc: "2026-12-09 18:00:00".into(), local: "x".into() };
            },
            "bad datetime",
        );
        expect_err(
            "counters for a missing camera",
            &|t| {
                let i = find(t, ObservationKind::LiveConfig);
                if let Observation::LiveConfig { camera_error_counters, .. } = &mut t.events[i].obs {
                    camera_error_counters.remove("222");
                }
            },
            "lacks serial",
        );
    }

    // ----- values -----

    #[test]
    fn sched_value_floats_are_bit_exact_through_json() {
        for f in [0.1 + 0.2, -0.0, 1e300, f64::MIN_POSITIVE, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let v = SchedValue::List(vec![SchedValue::Float(f)]);
            let text = serde_json::to_string(&v).unwrap();
            let back: SchedValue = serde_json::from_str(&text).unwrap();
            let SchedValue::List(items) = back else { panic!() };
            let SchedValue::Float(g) = items[0] else { panic!() };
            assert_eq!(g.to_bits(), f.to_bits(), "{text}");
        }
        // The encoding Python writes: struct.pack('>d', 3.25).hex(), with a repr.
        let text = r#"{"wall_clock": {"$f64": "400a000000000000", "repr": "3.25"}}"#;
        let v: SchedValue = serde_json::from_str(text).unwrap();
        assert_eq!(v.get("wall_clock"), Some(&SchedValue::Float(3.25)));
        // Dict order is preserved.
        let v: SchedValue = serde_json::from_str(r#"{"z": 1, "a": 2}"#).unwrap();
        assert_eq!(serde_json::to_string(&v).unwrap(), r#"{"z":1,"a":2}"#);
        for bad in [
            r#"1.5"#,
            r#"{"$f64": "xyz"}"#,
            r#"{"$f64": "400a000000000000", "other": 1}"#,
            "18446744073709551615",
        ] {
            assert!(serde_json::from_str::<SchedValue>(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn monotonic_matches_cpython_float_conversion() {
        // time.monotonic() for these CLOCK_MONOTONIC readings (CPython
        // _PyTime_AsSecondsDouble), checked against `ns / 1e9` in Python.
        assert_eq!(monotonic_py_float(0), 0.0);
        assert_eq!(monotonic_py_float(5_000_000_000), 5.0);
        assert_eq!(monotonic_py_float(1_234_567_890_123).to_bits(), 1_234.567_890_123_f64.to_bits());
        assert_eq!(monotonic_py_float(100_000_001).to_bits(), (100_000_001_f64 / 1e9).to_bits());
        // elapsed and round(elapsed, 2) inputs are then ordinary f64 arithmetic.
        let elapsed = monotonic_py_float(7_300_000_000) - monotonic_py_float(2_100_000_000);
        assert_eq!(elapsed.to_bits(), (7.3_f64 - 2.1_f64).to_bits());
    }

    #[test]
    fn channel_capacity_follows_the_buffer_mode() {
        assert_eq!(meta_capacity(BufferMode::Parity, 1000, 29.08, 3600.0), 1000);
        assert_eq!(meta_capacity(BufferMode::Parity, 0, 29.08, 3600.0), 0);
        assert_eq!(meta_capacity(BufferMode::Production, 1000, 29.08, 3600.0), 104_688);
        assert_eq!(meta_capacity(BufferMode::Production, 1000, 29.08, 10.0), 1001);
        assert_eq!(meta_capacity(BufferMode::Production, 1000, f64::NAN, 10.0), 1001);
        assert_eq!(MetaChannel::bounded(7).capacity(), 7);
        assert_eq!(format!("{:?}", JsonChannel::bounded(3)), "JsonChannel { capacity: 3, .. }");
    }

    // ----- LiveSched -----

    fn at(micro: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 12, 9).unwrap().and_hms_micro_opt(12, 0, 0, micro).unwrap()
    }

    fn manual_clock() -> Arc<ManualClock> {
        Arc::new(ManualClock::new(Duration::from_millis(1500), at(0), at(0)))
    }

    fn setup(serials: &[&str], capacity: usize, record: bool) -> TrialSetup {
        TrialSetup {
            cam_serials: serials.iter().map(|s| s.to_string()).collect(),
            meta: serials.iter().map(|_| MetaChannel::bounded(capacity)).collect(),
            json: JsonChannel::bounded(capacity),
            recording: true,
            chunk_data: false,
            serial_enabled: false,
            buffer_mode: BufferMode::Parity,
            record: record.then(RecordOptions::default),
        }
    }

    fn meta(frame_id: i64, seg: u32) -> MetaItem {
        MetaItem::Frame(FrameMeta {
            timestamp: 1_000_000 * frame_id,
            frame_id,
            frame_id_abs: 0,
            serial_frame_count: -1,
            serial_msg: SerialMsg::EMPTY,
            seg_tag: SegTag(seg),
            skipped: false,
        })
    }

    const SHORT: Duration = Duration::from_millis(5);

    #[test]
    fn stop_pending_reads_the_latch_without_an_observation() {
        // capture-system#148 Bug #4: the engine carries a stop that arrived
        // before the trial was published; reading it must not add to the
        // recorded interleaving the aligner's observations form.
        let sched = LiveSched::new(manual_clock());
        assert!(!sched.stop_pending());
        sched.stop_request();
        assert!(sched.stop_pending());
        sched.stop_clear(StopClearSite::Start);
        assert!(!sched.stop_pending());
        sched.begin_trial(setup(&["A"], 2, false));
        sched.stop_request();
        assert!(sched.stop_pending());
        assert!(sched.stop_pending());
        let trace = sched.end_trial().map(|t| format!("{t:?}")).unwrap_or_default();
        assert!(!trace.contains("AlignerStopRecording"), "{trace}");
    }

    #[test]
    fn live_channels_are_observed_through_sched() {
        let sched = LiveSched::new(manual_clock());
        sched.begin_trial(setup(&["A", "B"], 2, false));
        let (a, b) = (CamIdx(0), CamIdx(1));
        let (mut empty, mut depths) = ([false; 2], [0u64; 2]);

        sched.empty_scan_first(&mut empty);
        assert_eq!(empty, [true, true]);
        assert_eq!(sched.meta_put(a, meta(1, 0), SHORT), MetaPutOutcome::Sent);
        assert_eq!(sched.meta_put(a, meta(2, 0), SHORT), MetaPutOutcome::Sent);
        // Python's Queue(2) would block here; the timed send reports it.
        assert_eq!(sched.meta_put(a, meta(3, 0), SHORT), MetaPutOutcome::TimedOut);
        sched.empty_scan_second(&mut empty);
        assert_eq!(empty, [false, true]);
        sched.timeout_queue_depths(&mut depths);
        assert_eq!(depths, [2, 0]);

        assert_eq!(sched.meta_put(b, MetaItem::End, SHORT), MetaPutOutcome::Sent);
        sched.row_queue_depths(&mut depths);
        assert_eq!(depths, [2, 1], "an end marker counts, as Python's None does");
        assert_eq!(sched.aligner_get(a), meta(1, 0));
        assert_eq!(sched.aligner_get(b), MetaItem::End);

        // The aligner leaves: the grab threads learn it from their next put.
        sched.aligner_exit(AlignerExit::EndItem, &[]);
        assert_eq!(sched.meta_put(a, meta(3, 0), SHORT), MetaPutOutcome::Closed);
        assert_eq!(sched.meta_put(b, meta(1, 0), SHORT), MetaPutOutcome::Closed);
        assert!(sched.end_trial().is_none(), "nothing was recorded");
        assert!(!sched.has_trial());
    }

    #[test]
    fn capacity_zero_is_unbounded_like_python_queue_zero() {
        let sched = LiveSched::new(manual_clock());
        sched.begin_trial(setup(&["A"], 0, false));
        for i in 1..=500 {
            assert_eq!(sched.meta_put(CamIdx(0), meta(i, 0), Duration::ZERO), MetaPutOutcome::Sent);
        }
        let mut depths = [0u64];
        sched.row_queue_depths(&mut depths);
        assert_eq!(depths, [500]);
    }

    #[test]
    #[should_panic(expected = "Sched::empty_scan_first called after Sched::aligner_exit")]
    fn aligner_observations_after_exit_are_a_contract_violation() {
        let sched = LiveSched::new(manual_clock());
        sched.begin_trial(setup(&["A"], 2, false));
        sched.aligner_exit(AlignerExit::MaxFrames, &[]);
        sched.empty_scan_first(&mut [false]);
    }

    #[test]
    fn aligner_exit_guard_reports_a_panic_and_closes_the_channels() {
        let sched = LiveSched::new(manual_clock());
        sched.begin_trial(setup(&["A"], 2, true));
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _guard = AlignerExitGuard::new(&sched);
            panic!("aligner bug");
        }));
        assert!(result.is_err());
        assert_eq!(sched.meta_put(CamIdx(0), meta(1, 0), SHORT), MetaPutOutcome::Closed);
        let trace = sched.end_trial().unwrap();
        assert_eq!(
            trace.events[0].obs,
            Observation::AlignerExit { reason: AlignerExit::Panic, aborted: vec![] }
        );
        // A reported exit disarms the guard.
        sched.begin_trial(setup(&["A"], 2, true));
        AlignerExitGuard::new(&sched).exit(AlignerExit::MaxFrames, &[]);
        assert_eq!(sched.end_trial().unwrap().events.len(), 1);
    }

    #[test]
    fn stop_latches_follow_python_and_persist_across_trials() {
        let sched = LiveSched::new(manual_clock());
        // A stop pressed while idle is latched (K31) ...
        sched.stop_request();
        sched.begin_trial(setup(&["A"], 2, false));
        assert!(sched.aligner_stop_recording());
        // ... until the start of the next trial clears it (the fix in O).
        sched.stop_clear(StopClearSite::Start);
        assert!(!sched.aligner_stop_recording());
        assert!(!sched.grab_stop_frame_set(CamIdx(0), 0));

        sched.stop_request();
        assert!(sched.aligner_stop_recording());
        assert!(!sched.aligner_stop_frame_set());
        sched.set_stop_frame(4, 14);
        assert!(sched.aligner_stop_frame_set());
        assert_eq!(sched.aligner_stop_frame(), 14);
        assert!(sched.grab_stop_frame_set(CamIdx(0), 3));
        assert_eq!(sched.grab_stop_frame(CamIdx(0)), 14);

        sched.stop_clear(StopClearSite::Teardown);
        sched.end_trial();
        assert!(!sched.aligner_stop_recording());
        // Python never resets stop_frame itself; it is only read under the latch.
        assert_eq!(sched.aligner_stop_frame(), 14);
    }

    #[test]
    fn clocks_json_channel_liveness_and_slots() {
        let clock = manual_clock();
        let sched = LiveSched::new(clock.clone());
        sched.begin_trial(setup(&["A", "B"], 2, false));

        assert_eq!(sched.aligner_monotonic(MonoSite::WaitStart), 1.5);
        clock.advance(Duration::from_millis(250));
        assert_eq!(sched.throttle_monotonic(CamIdx(1)), 1.75);
        assert_eq!(sched.row_times(), RowTimes { utc: at(250_000), local: at(250_000) });

        // Liveness: a completed wait stamps the camera, an expired one does not.
        let mut last = [None; 2];
        assert_eq!(sched.stop_liveness(&mut last), 1_750_000_000);
        assert_eq!(last, [None, None]);
        assert!(!sched.grab_timeout(CamIdx(0), &mut || false));
        assert!(sched.grab_timeout(CamIdx(1), &mut || true));
        clock.advance(Duration::from_secs(1));
        assert_eq!(sched.stop_liveness(&mut last), 2_750_000_000);
        assert_eq!(last, [Some(1_750_000_000), None]);

        // Slots number the trial-global lists.
        assert_eq!(sched.skip_event(CamIdx(1)), 0);
        assert_eq!(sched.skip_event(CamIdx(0)), 1);
        assert_eq!(sched.diagnostic_fired("A", "camera_disconnected"), 0);
        assert_eq!(sched.diagnostic_fired("B", "stream_aborted"), 1);

        // JSON channel: FIFO, timed in both directions.
        assert_eq!(sched.json_get(Duration::ZERO), None);
        let row = |frame_id: i64| JsonItem::Row(Box::new(synced_row(&[frame_id, frame_id], SegTag(0))));
        sched.json_put(row(1), SHORT).unwrap();
        sched.json_put(JsonItem::End, SHORT).unwrap();
        assert_eq!(sched.json_put(row(2), SHORT), Err(row(2)), "full: the item comes back");
        assert_eq!(sched.json_get(SHORT), Some(row(1)));
        assert_eq!(sched.json_get(SHORT), Some(JsonItem::End));

        // Pass-through observations return the live value.
        assert_eq!(sched.admission(CamIdx(0), Admission::Refused), Admission::Refused);
        assert!(sched.grab_cam_abort(CamIdx(0), true));
        assert_eq!(sched.latest_snapshot(None), None);
        assert_eq!(sched.monitor_snapshots(vec![snapshot()]).len(), 1);
    }

    #[test]
    fn sched_is_object_safe_and_shareable() {
        fn assert_send_sync<T: Send + Sync + ?Sized>() {}
        assert_send_sync::<dyn Sched>();
        assert_send_sync::<LiveSched>();
        assert_send_sync::<ReplaySched>();
        let live: Arc<dyn Sched> = Arc::new(LiveSched::new(Arc::new(SystemClock)));
        live.stop_request();
        assert!(live.aligner_stop_recording());
    }

    // ----- a miniature engine over Sched, for record/replay -----

    fn synced_row(frame_ids: &[i64], seg: SegTag) -> SyncedRow {
        let n = frame_ids.len();
        SyncedRow {
            real_time: at(0),
            local_time: at(0),
            timestamps: frame_ids.iter().map(|f| f * 1_000_000).collect(),
            frame_ids: frame_ids.to_vec(),
            frame_ids_abs: None,
            chunk_serial_data: None,
            serial_msgs: None,
            skipped: vec![false; n],
            sync_wait_cycles: 0,
            sync_bottleneck_cameras: Vec::new(),
            queue_depths: vec![0; n],
            frame_id_cross_delta: vec![0; n],
            seg_tag: seg,
        }
    }

    #[derive(Debug, Clone, PartialEq, Default)]
    struct GrabOut {
        acquired: u64,
        sent_end: bool,
        meta_closed: bool,
        skip_slots: Vec<u64>,
        diag_slots: Vec<u64>,
        timeouts: u64,
        refused: u64,
        throttle: Vec<u64>,
    }

    /// What a scripted camera tells the grab loop: `true` = the timed wait
    /// expired.
    type Camera<'a> = &'a mut dyn FnMut() -> bool;

    /// The control flow of `get_camera_image` (B-25 .. B-35) reduced to its
    /// observations. `refuse` is the live pool's decision for a camera frame
    /// id (production mode).
    fn mini_grab(
        sched: &dyn Sched,
        cam: CamIdx,
        max_frames: u64,
        segment_len: u64,
        camera: Camera<'_>,
        refuse: &dyn Fn(i64) -> bool,
    ) -> GrabOut {
        let mut out = GrabOut::default();
        let (mut frame_idx, mut prev_fid, mut fid, mut mapped) = (0u64, 0i64, 0i64, false);
        while frame_idx < max_frames {
            if sched.grab_stop_frame_set(cam, frame_idx) && frame_idx >= sched.grab_stop_frame(cam) {
                if !out.meta_closed {
                    match sched.meta_put(cam, MetaItem::End, Duration::from_secs(5)) {
                        MetaPutOutcome::Sent => out.sent_end = true,
                        MetaPutOutcome::Closed => out.meta_closed = true,
                        MetaPutOutcome::TimedOut => panic!("metadata channel stayed full"),
                    }
                }
                break;
            }
            if sched.grab_cam_abort(cam, false) {
                break;
            }
            if !mapped {
                sched.thread_map(cam);
                mapped = true;
            }
            if sched.grab_timeout(cam, camera) {
                out.timeouts += 1;
                continue;
            }
            fid += 1;
            if sched.admission(cam, if refuse(fid) { Admission::Refused } else { Admission::Admitted })
                == Admission::Refused
            {
                out.refused += 1;
                out.throttle.push(sched.throttle_monotonic(cam).to_bits());
                continue;
            }
            if fid != prev_fid + 1 && prev_fid != 0 {
                out.skip_slots.push(sched.skip_event(cam));
                out.diag_slots.push(sched.diagnostic_fired(&format!("cam{}", cam.0), "frame_gap"));
            }
            prev_fid = fid;
            let seg = SegTag((frame_idx / segment_len) as u32);
            sched.lane_put(cam, false, seg);
            if !out.meta_closed {
                let mut item = meta(fid, seg.0);
                if let MetaItem::Frame(m) = &mut item {
                    m.frame_id_abs = fid + 1000;
                }
                loop {
                    match sched.meta_put(cam, item, Duration::from_millis(100)) {
                        MetaPutOutcome::Sent => break,
                        MetaPutOutcome::Closed => {
                            out.meta_closed = true;
                            break;
                        }
                        MetaPutOutcome::TimedOut => {
                            if sched.grab_cam_abort(cam, false) {
                                return out;
                            }
                        }
                    }
                }
            }
            frame_idx += 1;
            out.acquired += 1;
        }
        out
    }

    #[derive(Debug, Clone, PartialEq)]
    struct MiniRow {
        frame_ids: Vec<i64>,
        frame_ids_abs: Vec<i64>,
        wait_cycles: u64,
        bottleneck: Vec<u16>,
        depths: Vec<u64>,
        times: RowTimes,
        seg: SegTag,
    }

    #[derive(Debug, Clone, PartialEq)]
    struct MiniTimeout {
        frame_idx: u64,
        elapsed_bits: u64,
        empty: Vec<u16>,
        depths: Vec<u64>,
        snapshot: Option<SchedValue>,
    }

    #[derive(Debug, Clone, PartialEq)]
    struct AlignerOut {
        rows: Vec<MiniRow>,
        timeouts: Vec<MiniTimeout>,
        stop_frame: Option<u64>,
        exit: AlignerExit,
    }

    #[derive(Default)]
    struct Hooks {
        waits: AtomicU64,
        rows: AtomicU64,
    }

    /// The control flow of `process_synchronized_metadata` (B-37 .. B-48)
    /// reduced to its observations.
    fn mini_aligner(
        sched: &dyn Sched,
        clock: &dyn Clock,
        n: usize,
        max_frames: u64,
        sync_timeout_s: f64,
        hooks: &Hooks,
    ) -> AlignerOut {
        let guard = AlignerExitGuard::new(sched);
        let mut out = AlignerOut {
            rows: vec![],
            timeouts: vec![],
            stop_frame: None,
            exit: AlignerExit::MaxFrames,
        };
        let (mut frame_idx, mut frame_counter, mut wait_cycles) = (0u64, 0u64, 0u64);
        let mut last_empty: Vec<u16> = Vec::new();
        let mut wait_start: Option<f64> = None;
        let (mut first, mut second) = (vec![false; n], vec![false; n]);
        let mut depths = vec![0u64; n];
        let mut last_grab = vec![None; n];
        let mut aborted = Vec::new();
        while frame_idx < max_frames {
            let mut stopping = false;
            if sched.aligner_stop_recording() {
                stopping = true;
                if !sched.aligner_stop_frame_set() {
                    sched.set_stop_frame(frame_counter, frame_counter + 10);
                    out.stop_frame = Some(frame_counter + 10);
                } else if frame_idx == sched.aligner_stop_frame() {
                    out.exit = AlignerExit::StopFrame;
                    break;
                }
            }
            sched.empty_scan_first(&mut first);
            if first.iter().any(|e| *e) {
                sched.empty_scan_second(&mut second);
                last_empty = (0..n as u16).filter(|c| second[*c as usize]).collect();
                wait_cycles += 1;
                match wait_start {
                    None => wait_start = Some(sched.aligner_monotonic(MonoSite::WaitStart)),
                    Some(start) => {
                        let elapsed = sched.aligner_monotonic(MonoSite::WaitElapsed) - start;
                        if elapsed > sync_timeout_s {
                            sched.timeout_queue_depths(&mut depths);
                            let snapshot = sched.latest_snapshot(Some(SchedValue::Dict(vec![(
                                "wall_clock".into(),
                                SchedValue::Float(elapsed),
                            )])));
                            out.timeouts.push(MiniTimeout {
                                frame_idx,
                                elapsed_bits: elapsed.to_bits(),
                                empty: last_empty.clone(),
                                depths: depths.clone(),
                                snapshot,
                            });
                            wait_start = Some(sched.aligner_monotonic(MonoSite::WaitReset));
                        }
                    }
                }
                if stopping {
                    // DV25 with a threshold no test camera reaches, except one
                    // that never grabbed at all.
                    let now = sched.stop_liveness(&mut last_grab);
                    let silent = |c: &u16| match last_grab[*c as usize] {
                        None => now > 0,
                        Some(t) => now.saturating_sub(t) >= 3_600_000_000_000,
                    };
                    if !last_empty.is_empty() && last_empty.iter().all(silent) {
                        aborted = last_empty.iter().map(|c| CamIdx(*c)).collect();
                        out.exit = AlignerExit::StopLiveness;
                        break;
                    }
                }
                hooks.waits.fetch_add(1, Ordering::SeqCst);
                clock.sleep(Duration::from_millis(1));
                continue;
            }
            wait_start = None;
            sched.row_queue_depths(&mut depths);
            let items: Vec<MetaItem> = (0..n as u16).map(|c| sched.aligner_get(CamIdx(c))).collect();
            let mut frames = Vec::new();
            for item in &items {
                if let MetaItem::Frame(m) = item {
                    frames.push(*m);
                }
            }
            if frames.len() != n {
                out.exit = AlignerExit::EndItem;
                break;
            }
            frame_counter += 1;
            let times = sched.row_times();
            let seg = frames[n - 1].seg_tag;
            let frame_ids: Vec<i64> = frames.iter().map(|m| m.frame_id).collect();
            out.rows.push(MiniRow {
                frame_ids: frame_ids.clone(),
                frame_ids_abs: frames.iter().map(|m| m.frame_id_abs).collect(),
                wait_cycles,
                bottleneck: std::mem::take(&mut last_empty),
                depths: depths.clone(),
                times,
                seg,
            });
            wait_cycles = 0;
            let mut item = JsonItem::Row(Box::new(synced_row(&frame_ids, seg)));
            while let Err(back) = sched.json_put(item, Duration::from_millis(100)) {
                item = back;
            }
            hooks.rows.fetch_add(1, Ordering::SeqCst);
            frame_idx += 1;
        }
        guard.exit(out.exit, &aborted);
        out
    }

    #[derive(Debug, Clone, PartialEq)]
    struct FileOut {
        index: u32,
        rows: Vec<Vec<i64>>,
        live: LiveConfig,
        counts: RecordCounts,
    }

    /// The control flow of `write_metadata_queue` reduced to its observations.
    fn mini_writer(sched: &dyn Sched, live: &dyn Fn() -> (LiveConfig, RecordCounts)) -> Vec<FileOut> {
        let mut files = Vec::new();
        let mut rows: Vec<Vec<i64>> = Vec::new();
        let mut current = SegTag(0);
        let write = |rows: &mut Vec<Vec<i64>>, files: &mut Vec<FileOut>| {
            let index = files.len() as u32;
            let (cfg, counts) = live();
            let cfg = sched.live_config(index, cfg);
            let counts = sched.record_counts(index, counts);
            files.push(FileOut { index, rows: std::mem::take(rows), live: cfg, counts });
        };
        loop {
            match sched.json_get(Duration::from_millis(100)) {
                None => continue,
                Some(JsonItem::End) => break,
                Some(JsonItem::Row(row)) => {
                    if row.seg_tag != current {
                        write(&mut rows, &mut files);
                        current = row.seg_tag;
                    }
                    rows.push(row.frame_ids.clone());
                }
            }
        }
        write(&mut rows, &mut files);
        files
    }

    #[derive(Debug, Clone, PartialEq)]
    struct RunOut {
        grabs: Vec<GrabOut>,
        aligner: AlignerOut,
        files: Vec<FileOut>,
        snapshots: Vec<SchedValue>,
    }

    const N: usize = 3;
    const MAX_FRAMES: u64 = 100_000;
    const SEGMENT_LEN: u64 = 16;
    const SERIALS: [&str; N] = ["20001", "20002", "20003"];

    /// A free-running, multithreaded run on real channels and the real clock,
    /// recorded through `LiveSched`.
    fn live_run(mode: BufferMode) -> (RunOut, Trace) {
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);
        let sched = Arc::new(LiveSched::new(clock.clone()));
        let mut trial = setup(&SERIALS, meta_capacity(mode, MAX_FRAMES as usize, 30.0, 3600.0), true);
        trial.chunk_data = true;
        trial.buffer_mode = mode;
        trial.record = Some(RecordOptions { scenario: Some("mini-engine".into()), meta: BTreeMap::new() });
        sched.begin_trial(trial);
        sched.stop_clear(StopClearSite::Start);

        let hooks = Arc::new(Hooks::default());
        let acquired: Arc<Vec<AtomicU64>> = Arc::new((0..N).map(|_| AtomicU64::new(0)).collect());
        let skips = Arc::new(AtomicU64::new(0));
        // The operator's stop, below: while `hold` is set no camera delivers,
        // and `parked` counts the grab threads that have seen it.
        let hold = Arc::new(AtomicBool::new(false));
        let parked = Arc::new(AtomicU64::new(0));

        let grabs: Vec<_> = (0..N as u16)
            .map(|c| {
                let (sched, hooks, acquired, skips) =
                    (sched.clone(), hooks.clone(), acquired.clone(), skips.clone());
                let (hold, parked) = (hold.clone(), parked.clone());
                std::thread::spawn(move || {
                    let mut calls = 0u64;
                    // Camera 1 delivers nothing until the aligner has waited a
                    // few cycles; that first wait "times out".
                    //
                    // The scenario asserts that camera 1 alone is row 0's
                    // bottleneck, i.e. that the aligner's last second scan
                    // before row 0 finds only queue 1 empty (`fra:2014`). That
                    // is true only if cameras 0 and 2 have a frame queued by
                    // then, which the OS does not promise: a grab thread that
                    // is scheduled late is, correctly, reported as a bottleneck
                    // too. So camera 1 also holds back until
                    //   1. cameras 0 and 2 each returned a second frame (their
                    //      first is then in its queue, and stays there: no row
                    //      is popped before camera 1 delivers), and
                    //   2. the aligner completed two more wait cycles. The
                    //      first of them may have scanned before (1); the
                    //      second scanned entirely after it.
                    let mut camera = || {
                        calls += 1;
                        if c == 1 && calls == 1 {
                            let others_queued = || {
                                (0..N).filter(|o| *o != 1).all(|o| acquired[o].load(Ordering::SeqCst) >= 2)
                            };
                            while !others_queued() {
                                std::thread::sleep(Duration::from_micros(200));
                            }
                            let until = (hooks.waits.load(Ordering::SeqCst) + 2).max(4);
                            while hooks.waits.load(Ordering::SeqCst) < until {
                                std::thread::sleep(Duration::from_micros(200));
                            }
                            return true;
                        }
                        if hold.load(Ordering::SeqCst) {
                            // Called between two puts, so once every camera
                            // is parked the metadata queues only shrink.
                            parked.fetch_add(1, Ordering::SeqCst);
                            while hold.load(Ordering::SeqCst) {
                                std::thread::sleep(Duration::from_micros(200));
                            }
                        }
                        std::thread::sleep(Duration::from_micros(150 + 60 * u64::from(c)));
                        acquired[c as usize].fetch_add(1, Ordering::SeqCst);
                        false
                    };
                    // Production: camera 0's pool refuses its frames 5 and 6.
                    let refuse = |fid: i64| {
                        mode == BufferMode::Production && c == 0 && (5..=6).contains(&fid)
                    };
                    let out = mini_grab(&*sched, CamIdx(c), MAX_FRAMES, SEGMENT_LEN, &mut camera, &refuse);
                    skips.fetch_add(out.skip_slots.len() as u64, Ordering::SeqCst);
                    out
                })
            })
            .collect();
        let aligner = {
            let (sched, clock, hooks) = (sched.clone(), clock.clone(), hooks.clone());
            std::thread::spawn(move || mini_aligner(&*sched, &*clock, N, MAX_FRAMES, 0.0, &hooks))
        };
        let writer = {
            let (sched, acquired, skips) = (sched.clone(), acquired.clone(), skips.clone());
            std::thread::spawn(move || {
                mini_writer(&*sched, &|| {
                    let counters = acquired
                        .iter()
                        .map(|a| ErrorCounters {
                            total_acquired: a.load(Ordering::SeqCst),
                            ..Default::default()
                        })
                        .collect();
                    let n = skips.load(Ordering::SeqCst);
                    (
                        LiveConfig {
                            present: vec![],
                            frame_skip_events: n,
                            ptp_jump_events: 0,
                            camera_error_counters: counters,
                        },
                        RecordCounts { frame_skip_events: n, ptp_jump_events: 0 },
                    )
                })
            })
        };

        // The operator presses stop after a few segments, while the aligner
        // is waiting for frames.
        //
        // The scenario asserts that the stop was seen in a wait cycle (the
        // `stop_liveness` observation, DV25). Left to the OS that is only
        // likely: if the grab threads are ahead of the aligner, it forms its
        // ten clean-up rows from the backlog without ever waiting. So the
        // cameras pause around the stop:
        //   1. every grab thread parks, after which the queues only shrink;
        //   2. two more wait cycles complete. The second ran entirely after
        //      (1) and found a queue empty, so the aligner is starved until
        //      the cameras resume;
        //   3. the stop is requested and two more wait cycles complete. The
        //      second began after the request: it saw the stop and waited;
        //   4. the cameras resume and deliver the clean-up frames.
        let wait_cycles = |more: u64| {
            let until = hooks.waits.load(Ordering::SeqCst) + more;
            while hooks.waits.load(Ordering::SeqCst) < until {
                std::thread::sleep(Duration::from_micros(200));
            }
        };
        while hooks.rows.load(Ordering::SeqCst) < 3 * SEGMENT_LEN + 5 {
            std::thread::sleep(Duration::from_micros(200));
        }
        hold.store(true, Ordering::SeqCst);
        while parked.load(Ordering::SeqCst) < N as u64 {
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_cycles(2);
        sched.stop_request();
        wait_cycles(2);
        hold.store(false, Ordering::SeqCst);
        let grabs: Vec<GrabOut> = grabs.into_iter().map(|h| h.join().unwrap()).collect();
        let aligner = aligner.join().unwrap();
        sched.stop_clear(StopClearSite::Teardown);
        let snapshots = sched.monitor_snapshots(vec![finite_snapshot()]);
        sched.json_put(JsonItem::End, Duration::from_secs(5)).unwrap();
        let files = writer.join().unwrap();
        let trace = sched.end_trial().expect("the trial was recorded");
        (RunOut { grabs, aligner, files, snapshots }, trace)
    }

    /// The same state machines, single-threaded, fed by a trace. `max_frames`
    /// lets a test make the engine take a different path.
    fn replay_run(trace: &Trace, max_frames: u64) -> (RunOut, ReplaySched) {
        let sched = ReplaySched::new(trace).expect("trace loads");
        let clock = manual_clock();
        let n = sched.cam_serials().len();
        sched.stop_clear(StopClearSite::Start);
        let grabs = (0..n as u16)
            .map(|c| mini_grab(&sched, CamIdx(c), max_frames, SEGMENT_LEN, &mut || false, &|_| false))
            .collect();
        let aligner = mini_aligner(&sched, &*clock, n, max_frames, 0.0, &Hooks::default());
        sched.stop_request();
        sched.stop_clear(StopClearSite::Teardown);
        let snapshots = sched.monitor_snapshots(vec![]);
        sched.json_put(JsonItem::End, Duration::ZERO).unwrap();
        let files = mini_writer(&sched, &|| (LiveConfig::default(), RecordCounts::default()));
        (RunOut { grabs, aligner, files, snapshots }, sched)
    }

    fn kinds_of(trace: &Trace) -> BTreeSet<ObservationKind> {
        trace.events.iter().map(|e| e.obs.kind()).collect()
    }

    #[test]
    fn self_replay_reproduces_a_live_multithreaded_run() {
        for mode in [BufferMode::Parity, BufferMode::Production] {
            let (live, trace) = live_run(mode);

            // The live run did what the scenario intends.
            assert_eq!(live.aligner.exit, AlignerExit::StopFrame, "{mode:?}");
            let rows = live.aligner.rows.len() as u64;
            assert_eq!(Some(rows), live.aligner.stop_frame, "the stop row is stop_frame");
            assert!(rows >= 3 * SEGMENT_LEN + 5 + 10, "{rows}");
            assert_eq!(live.files.len() as u64, rows.div_ceil(SEGMENT_LEN), "one file per segment");
            assert_eq!(live.files.iter().map(|f| f.rows.len() as u64).sum::<u64>(), rows);
            assert!(!live.aligner.timeouts.is_empty(), "the slow camera caused timeout events");
            assert!(live.aligner.rows[0].wait_cycles >= 4);
            assert_eq!(live.aligner.rows[0].bottleneck, vec![1], "camera 1 was the bottleneck");
            assert_eq!(live.grabs[1].timeouts, 1);
            for g in &live.grabs {
                // K5: a grab thread stops at its own stop check, which can be
                // past the stop row.
                assert!(g.acquired >= rows, "{} < {rows}", g.acquired);
                assert!(g.sent_end || g.meta_closed);
            }
            let refused = if mode == BufferMode::Production { 2 } else { 0 };
            assert_eq!(live.grabs[0].refused, refused);
            assert_eq!(live.grabs[0].skip_slots.len(), usize::from(refused > 0));

            // The recorded trace is a valid trace file.
            trace.validate().expect("recorded trace is consistent");
            let text = trace.to_json_string();
            check_trace_json(&text).expect("recorded trace validates against trace_schema.json");
            let reloaded = Trace::from_json_str(&text).expect("recorded trace reloads");
            assert!(reloaded == trace, "{mode:?}: trace changed in a JSON round trip");
            let mut expected: BTreeSet<_> = ObservationKind::ALL.iter().copied().collect();
            expected.remove(&ObservationKind::GrabCamAbort);
            if mode == BufferMode::Parity {
                for k in [ObservationKind::Admission, ObservationKind::ThrottleMonotonic,
                          ObservationKind::SkipEvent, ObservationKind::DiagnosticFired] {
                    expected.remove(&k);
                }
            }
            assert_eq!(kinds_of(&trace), expected, "{mode:?}: kinds recorded by the live run");

            // Replaying it single-threaded reproduces every output.
            let (replayed, sched) = replay_run(&reloaded, MAX_FRAMES);
            assert_eq!(replayed.grabs, live.grabs, "{mode:?}: grab loops differ under replay");
            assert!(replayed.aligner == live.aligner, "{mode:?}: aligner output differs under replay");
            assert_eq!(replayed.files, live.files, "{mode:?}: JSON writer output differs under replay");
            assert_eq!(replayed.snapshots, live.snapshots, "{mode:?}");
            sched.finish(&[Role::Aligner, Role::Grab, Role::Writer]).expect("every event was consumed");
        }
    }

    #[test]
    fn replay_detects_an_engine_that_takes_a_different_path() {
        let (live, trace) = live_run(BufferMode::Parity);
        let rows = live.aligner.rows.len() as u64;

        // An engine with a smaller max_frames leaves its loop early.
        let result = catch_unwind(AssertUnwindSafe(|| replay_run(&trace, rows - 20)));
        let message = *result.expect_err("divergence must panic").downcast::<String>().unwrap();
        assert!(
            message.starts_with("trace divergence in stream aligner: engine exited the aligner")
                && message.contains("MaxFrames")
                && message.contains("but the trace has seq"),
            "{message}"
        );

        // An engine that stops consuming leaves events behind.
        let sched = ReplaySched::new(&trace).unwrap();
        assert!(sched.remaining(Role::Aligner) > 0);
        assert!(!sched.aligner_stop_recording());
        let left = sched.finish(&[Role::Aligner]).unwrap_err();
        assert_eq!(left.stream, "aligner");
        assert!(left.engine.starts_with("finished after 1 of"), "{left}");
        sched.finish(&[Role::Control]).expect("unreplayed roles are not checked");

        // Asking for the wrong observation names both sides.
        let result = catch_unwind(AssertUnwindSafe(|| sched.aligner_stop_frame()));
        let message = *result.unwrap_err().downcast::<String>().unwrap();
        assert!(
            message.contains("engine read stop_frame, but the trace has seq")
                && message.contains("empty_scan_first"),
            "{message}"
        );
        assert!(sched.finish(&[]).is_err(), "the first divergence is kept");

        // Check observations compare payloads.
        let sched = ReplaySched::new(&trace).unwrap();
        assert!(!sched.grab_stop_frame_set(CamIdx(0), 0));
        sched.thread_map(CamIdx(0));
        assert!(!sched.grab_timeout(CamIdx(0), &mut || false));
        let result = catch_unwind(AssertUnwindSafe(|| sched.lane_put(CamIdx(0), true, SegTag(0))));
        let message = *result.unwrap_err().downcast::<String>().unwrap();
        assert!(message.contains("pushed to the lane (placeholder=true"), "{message}");
    }

    #[test]
    fn sparse_kinds_default_when_absent_and_fire_when_recorded() {
        let mut trace = example_trace();
        trace.events.retain(|e| e.obs.serial() == Some("222") || e.obs.kind().role() != Role::Grab);
        // Camera 222's stream: meta_put(frame 7), grab_cam_abort.
        let sched = ReplaySched::new(&trace).unwrap();
        let cam = CamIdx(1);
        assert!(!sched.grab_cam_abort(cam, true), "absent: default, whatever the live value");
        assert_eq!(sched.admission(cam, Admission::Refused), Admission::Admitted);
        let mut waits = 0;
        assert!(!sched.grab_timeout(cam, &mut || {
            waits += 1;
            waits < 3 // a real expiry during replay is retried
        }));
        assert_eq!(waits, 3);
        assert_eq!(sched.meta_put(cam, meta_abs(7, 0), SHORT), MetaPutOutcome::Sent);
        assert!(sched.grab_cam_abort(cam, false), "recorded: fires");
        sched.finish(&[Role::Grab]).unwrap();

        // A recorded timeout is returned without running the wait.
        let mut trace = example_trace();
        trace.events.retain(|e| e.obs.kind() == ObservationKind::GrabTimeout);
        let sched = ReplaySched::new(&trace).unwrap();
        assert!(sched.grab_timeout(CamIdx(0), &mut || panic!("must not wait")));
    }

    fn meta_abs(frame_id: i64, seg: u32) -> MetaItem {
        MetaItem::Frame(frame(frame_id, seg).to_meta().unwrap())
    }

    // ----- a trace as the Python oracle writes it -----

    /// Two cameras, one row. The two `empty()` scans of the first iteration
    /// differ: camera B's frame arrives between them (`fra:2011` vs
    /// `fra:2015`), so the row has one wait cycle and **no** bottleneck camera.
    const PYTHON_TRACE: &str = r#"{
      "schema": "mct-acq-trace", "version": 1, "producer": "python-oracle",
      "scenario": "two-scan-race",
      "cam_serials": ["24000001", "24000002"],
      "recording": true, "chunk_data": true, "serial_enabled": true, "buffer_mode": "parity",
      "meta": {"base_commit": "4e91529"},
      "events": [
        {"seq": 0, "thread": 139700000000001, "line": 1493, "kind": "stop_clear", "site": "start"},
        {"seq": 1, "thread": 139700000000002, "line": 1731, "kind": "grab_stop_frame_set", "serial": "24000001", "value": false, "frame_idx": 0},
        {"seq": 2, "thread": 139700000000002, "line": 1750, "kind": "thread_map", "serial": "24000001"},
        {"seq": 3, "thread": 139700000000003, "line": 1731, "kind": "grab_stop_frame_set", "serial": "24000002", "value": false},
        {"seq": 4, "thread": 139700000000003, "line": 1750, "kind": "thread_map", "serial": "24000002"},
        {"seq": 5, "thread": 139700000000002, "line": 1923, "kind": "lane_put", "serial": "24000001", "placeholder": false, "seg": 0},
        {"seq": 6, "thread": 139700000000002, "line": 1947, "kind": "meta_put", "serial": "24000001",
         "item": {"timestamp": 1000000000, "frame_id": 1, "frame_id_abs": 5001, "frame_count": 42, "serial_msg": "ab\u0001cd",
                  "skipped": false, "seg": 0, "base_filename": "/data/t/x_20261209_120000"}},
        {"seq": 7, "thread": 139700000000004, "line": 1974, "kind": "aligner_stop_recording", "value": false},
        {"seq": 8, "thread": 139700000000004, "line": 1986, "kind": "empty_scan_first", "empty": [false, true]},
        {"seq": 9, "thread": 139700000000003, "line": 1923, "kind": "lane_put", "serial": "24000002", "placeholder": false, "seg": 0},
        {"seq": 10, "thread": 139700000000003, "line": 1947, "kind": "meta_put", "serial": "24000002",
         "item": {"timestamp": 1000000700, "frame_id": 1, "frame_id_abs": 7001, "frame_count": -1, "serial_msg": [],
                  "skipped": false, "seg": 0, "base_filename": "/data/t/x_20261209_120000"}},
        {"seq": 11, "thread": 139700000000004, "line": 1990, "kind": "empty_scan_second", "empty": [false, false]},
        {"seq": 12, "thread": 139700000000004, "line": 1995, "kind": "aligner_monotonic", "site": "wait_start", "t_ns": 81234567890123},
        {"seq": 13, "thread": 139700000000004, "line": 1974, "kind": "aligner_stop_recording", "value": false},
        {"seq": 14, "thread": 139700000000004, "line": 1986, "kind": "empty_scan_first", "empty": [false, false]},
        {"seq": 15, "thread": 139700000000004, "line": 2021, "kind": "row_queue_depths", "depths": [1, 1]},
        {"seq": 16, "thread": 139700000000004, "line": 2026, "kind": "aligner_get", "serial": "24000001",
         "item": {"timestamp": 1000000000, "frame_id": 1, "frame_id_abs": 5001, "frame_count": 42, "serial_msg": "ab\u0001cd",
                  "skipped": false, "seg": 0, "base_filename": "/data/t/x_20261209_120000"}},
        {"seq": 17, "thread": 139700000000004, "line": 2026, "kind": "aligner_get", "serial": "24000002",
         "item": {"timestamp": 1000000700, "frame_id": 1, "frame_id_abs": 7001, "frame_count": -1, "serial_msg": [],
                  "skipped": false, "seg": 0, "base_filename": "/data/t/x_20261209_120000"}},
        {"seq": 18, "thread": 139700000000004, "line": 1380, "kind": "row_times", "utc": "2026-12-09T18:00:00.123456", "local": "2026-12-09T12:00:00.123460"},
        {"seq": 19, "thread": 139700000000004, "line": 2120, "kind": "json_put", "item": {"row": 0}},
        {"seq": 20, "thread": 139700000000005, "line": 740, "kind": "json_get", "item": {"row": 0}},
        {"seq": 21, "thread": 139700000000001, "line": 2145, "kind": "stop_clear", "site": "teardown"},
        {"seq": 22, "thread": 139700000000001, "line": 2167, "kind": "monitor_snapshots",
         "snapshots": [{"wall_clock": {"$f64": "40d3d4e395810625", "repr": "20307.556"}, "nic": {"rx_dropped": 0}}]},
        {"seq": 23, "thread": 139700000000001, "line": 2204, "kind": "json_put", "item": null},
        {"seq": 24, "thread": 139700000000005, "line": 740, "kind": "json_get", "item": null},
        {"seq": 25, "thread": 139700000000005, "line": 841, "kind": "live_config", "file_index": 0,
         "present": ["camera_stream_stats", "system_snapshots", "ptp_offset_end", "camera_temperature_end"],
         "frame_skip_events": 0, "ptp_jump_events": 0,
         "camera_error_counters": {
           "24000001": {"incomplete_frames": 0, "exceptions": 0, "image_none": 0, "bad_frames": 0, "total_acquired": 1, "frame_id_gaps": 0},
           "24000002": {"incomplete_frames": 0, "exceptions": 0, "image_none": 0, "bad_frames": 0, "total_acquired": 1, "frame_id_gaps": 0}}},
        {"seq": 26, "thread": 139700000000005, "line": 849, "kind": "record_counts", "file_index": 0, "frame_skip_events": 0, "ptp_jump_events": 0}
      ]
    }"#;

    #[test]
    fn a_python_oracle_trace_replays_through_the_rust_state_machines() {
        check_trace_json(PYTHON_TRACE).expect("the Python-style trace validates against the schema");
        let trace = Trace::from_json_str(PYTHON_TRACE).expect("the Python-style trace loads");
        assert_eq!(trace.events[2].line, Some(1750));
        assert_eq!(trace.events[2].thread, 139_700_000_000_002);

        let sched = ReplaySched::new(&trace).unwrap();
        let clock = manual_clock();
        // max_frames = 1: both grab threads and the aligner end naturally.
        let grabs: Vec<GrabOut> = (0..2)
            .map(|c| {
                let mut fid = 0;
                // Replays the scripted camera: frame 1 with the recorded chunk data.
                let cam = CamIdx(c);
                let mut out = GrabOut::default();
                assert!(!sched.grab_stop_frame_set(cam, 0));
                sched.thread_map(cam);
                assert!(!sched.grab_timeout(cam, &mut || { fid += 1; false }));
                assert_eq!(sched.admission(cam, Admission::Admitted), Admission::Admitted);
                sched.lane_put(cam, false, SegTag(0));
                let (abs, count, msg) = if c == 0 { (5001, 42, "ab\u{1}cd") } else { (7001, -1, "") };
                let item = MetaItem::Frame(FrameMeta {
                    timestamp: 1_000_000_000 + 700 * i64::from(c),
                    frame_id: fid,
                    frame_id_abs: abs,
                    serial_frame_count: count,
                    serial_msg: SerialMsg::new(msg).unwrap(),
                    seg_tag: SegTag(0),
                    skipped: false,
                });
                assert_eq!(sched.meta_put(cam, item, SHORT), MetaPutOutcome::Sent);
                out.acquired = 1;
                out
            })
            .collect();
        assert_eq!(grabs.len(), 2);

        let aligner = mini_aligner(&sched, &*clock, 2, 1, 5.0, &Hooks::default());
        assert_eq!(aligner.exit, AlignerExit::MaxFrames);
        assert_eq!(aligner.rows.len(), 1);
        let row = &aligner.rows[0];
        assert_eq!(row.wait_cycles, 1, "the first scan found camera B empty");
        assert_eq!(row.bottleneck, Vec::<u16>::new(), "the second scan found nothing empty");
        assert_eq!(row.depths, vec![1, 1]);
        assert_eq!(row.frame_ids_abs, vec![5001, 7001]);
        assert_eq!(format_time(&row.times.utc), "2026-12-09T18:00:00.123456");
        assert_eq!(format_time(&row.times.local), "2026-12-09T12:00:00.123460");

        let snapshots = sched.monitor_snapshots(vec![]);
        assert_eq!(snapshots[0].get("wall_clock"), Some(&SchedValue::Float(20307.556)));
        sched.json_put(JsonItem::End, Duration::ZERO).unwrap();
        let files = mini_writer(&sched, &|| (LiveConfig::default(), RecordCounts::default()));
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].rows, vec![vec![1, 1]]);
        assert_eq!(files[0].live.present.len(), 4);
        assert_eq!(files[0].live.camera_error_counters[1].total_acquired, 1);
        sched.finish(&[Role::Aligner, Role::Grab, Role::Writer]).expect("fully consumed");

        // In a Python trace the stop-liveness rule can never fire.
        let mut last = [None; 2];
        assert_eq!(sched.stop_liveness(&mut last), 0);
        assert_eq!(last, [Some(0), Some(0)]);
    }

    // ----- the channels cannot be observed around Sched -----

    const COMPILE_FAIL_CHANNELS: &str = r#"//! The metadata and JSON channels expose no observation API.
use acquisition_core::sched::{JsonChannel, MetaChannel};

fn main() {
    let meta = MetaChannel::bounded(4);
    let _ = meta.len();
    let _ = meta.is_empty();
    let _ = meta.try_recv();
    let _ = meta.recv();
    let _ = &meta.rx;
    let _ = &meta.tx;

    let json = JsonChannel::bounded(4);
    let _ = json.len();
    let _ = json.is_empty();
    let _ = json.try_recv();
    let _ = &json.rx;
}
"#;

    const COMPILE_FAIL_FORGE: &str = r#"//! A channel cannot be built or rebuilt from its parts.
use acquisition_core::sched::MetaChannel;

fn forge(inner: MetaChannel) -> MetaChannel {
    MetaChannel { capacity: 1, ..inner }
}

fn main() {}
"#;

    const COMPILE_FAIL_INTERNALS: &str = r#"//! LiveSched does not hand out its channels or latches.
use acquisition_core::sched::LiveSched;

fn peek(sched: &LiveSched) {
    let _ = &sched.trial;
    let _ = &sched.stop_frame_set;
}

fn main() {}
"#;

    const COMPILE_PASS: &str = r#"//! The supported way: hand the channels to LiveSched and observe through Sched.
use acquisition_core::sched::{CamIdx, JsonChannel, LiveSched, MetaChannel, Sched, TrialSetup};
use acquisition_core::{BufferMode, MetaItem, SystemClock};
use std::sync::Arc;
use std::time::Duration;

fn main() {
    let sched = LiveSched::new(Arc::new(SystemClock));
    sched.begin_trial(TrialSetup {
        cam_serials: vec!["A".into()],
        meta: vec![MetaChannel::bounded(4)],
        json: JsonChannel::bounded(4),
        recording: false,
        chunk_data: false,
        serial_enabled: false,
        buffer_mode: BufferMode::Parity,
        record: None,
    });
    sched.meta_put(CamIdx(0), MetaItem::End, Duration::ZERO);
    let mut depths = [0u64];
    sched.row_queue_depths(&mut depths);
    assert_eq!(depths, [1]);
}
"#;

    /// Proves at compile time that the channels cannot be observed, forged or
    /// reached around [`Sched`] from outside this module (plan §8 "Sched
    /// completeness").
    ///
    /// The cases are written to a temporary directory because this work
    /// package owns only this file. To refresh the expected compiler output
    /// after a toolchain upgrade, run the test with
    /// `MCT_SCHED_TRYBUILD_KEEP=1 TRYBUILD=overwrite` and copy the `.stderr`
    /// files from the directory it prints into the constants below, with the
    /// directory replaced by `$DIR`.
    #[test]
    fn channels_cannot_be_observed_except_through_sched() {
        let dir = tempfile::Builder::new().prefix("mct-sched-trybuild-").tempdir().unwrap();
        let overwrite = std::env::var_os("TRYBUILD").is_some_and(|v| v == "overwrite");
        // trybuild does not shorten paths outside the crate, so the expected
        // output names the case directory as `$DIR`.
        let here = dir.path().display().to_string();
        let cases = [
            ("channel_observation.rs", COMPILE_FAIL_CHANNELS, Some(STDERR_CHANNELS)),
            ("channel_internals.rs", COMPILE_FAIL_INTERNALS, Some(STDERR_INTERNALS)),
            ("channel_forge.rs", COMPILE_FAIL_FORGE, Some(STDERR_FORGE)),
            ("channel_through_sched.rs", COMPILE_PASS, None),
        ];
        for (name, source, stderr) in cases {
            std::fs::write(dir.path().join(name), source).unwrap();
            if let (Some(stderr), false) = (stderr, overwrite) {
                let stderr = stderr.replace("$DIR", &here);
                std::fs::write(dir.path().join(name).with_extension("stderr"), stderr).unwrap();
            }
        }
        let keep = std::env::var_os("MCT_SCHED_TRYBUILD_KEEP").is_some();
        let path = if keep {
            let path = dir.keep();
            eprintln!("trybuild cases kept in {}", path.display());
            path
        } else {
            dir.path().to_owned()
        };
        // The cases run when `t` is dropped; it panics if one fails.
        let t = trybuild::TestCases::new();
        t.compile_fail(path.join("channel_observation.rs"));
        t.compile_fail(path.join("channel_internals.rs"));
        t.compile_fail(path.join("channel_forge.rs"));
        t.pass(path.join("channel_through_sched.rs"));
        drop(t);
    }

    const STDERR_CHANNELS: &str = r#"error[E0599]: no method named `len` found for struct `MetaChannel` in the current scope
 --> $DIR/channel_observation.rs:6:18
  |
6 |     let _ = meta.len();
  |                  ^^^ method not found in `MetaChannel`

error[E0599]: no method named `is_empty` found for struct `MetaChannel` in the current scope
 --> $DIR/channel_observation.rs:7:18
  |
7 |     let _ = meta.is_empty();
  |                  ^^^^^^^^ method not found in `MetaChannel`

error[E0599]: no method named `try_recv` found for struct `MetaChannel` in the current scope
 --> $DIR/channel_observation.rs:8:18
  |
8 |     let _ = meta.try_recv();
  |                  ^^^^^^^^ method not found in `MetaChannel`

error[E0599]: no method named `recv` found for struct `MetaChannel` in the current scope
 --> $DIR/channel_observation.rs:9:18
  |
9 |     let _ = meta.recv();
  |                  ^^^^ method not found in `MetaChannel`

error[E0616]: field `rx` of struct `MetaChannel` is private
  --> $DIR/channel_observation.rs:10:19
   |
10 |     let _ = &meta.rx;
   |                   ^^ private field

error[E0616]: field `tx` of struct `MetaChannel` is private
  --> $DIR/channel_observation.rs:11:19
   |
11 |     let _ = &meta.tx;
   |                   ^^ private field

error[E0599]: no method named `len` found for struct `JsonChannel` in the current scope
  --> $DIR/channel_observation.rs:14:18
   |
14 |     let _ = json.len();
   |                  ^^^ method not found in `JsonChannel`

error[E0599]: no method named `is_empty` found for struct `JsonChannel` in the current scope
  --> $DIR/channel_observation.rs:15:18
   |
15 |     let _ = json.is_empty();
   |                  ^^^^^^^^ method not found in `JsonChannel`

error[E0599]: no method named `try_recv` found for struct `JsonChannel` in the current scope
  --> $DIR/channel_observation.rs:16:18
   |
16 |     let _ = json.try_recv();
   |                  ^^^^^^^^ method not found in `JsonChannel`

error[E0616]: field `rx` of struct `JsonChannel` is private
  --> $DIR/channel_observation.rs:17:19
   |
17 |     let _ = &json.rx;
   |                   ^^ private field
"#;

    const STDERR_INTERNALS: &str = r#"error[E0616]: field `trial` of struct `LiveSched` is private
 --> $DIR/channel_internals.rs:5:20
  |
5 |     let _ = &sched.trial;
  |                    ^^^^^ private field

error[E0616]: field `stop_frame_set` of struct `LiveSched` is private
 --> $DIR/channel_internals.rs:6:20
  |
6 |     let _ = &sched.stop_frame_set;
  |                    ^^^^^^^^^^^^^^ private field
"#;

    const STDERR_FORGE: &str = r#"error[E0451]: fields `tx`, `rx` and `capacity` of struct `MetaChannel` are private
 --> $DIR/channel_forge.rs:5:19
  |
5 |     MetaChannel { capacity: 1, ..inner }
  |                   ^^^^^^^^^^^    ^^^^^ fields `tx` and `rx` are private
  |                   |
  |                   private field
"#;
}
