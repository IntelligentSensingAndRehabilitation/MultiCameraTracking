//! Sidecar JSON writer: the port of `write_metadata_queue` (`fra:662-893`,
//! plan §6.2 and Appendix A). Work package WP13.
//!
//! The JSON writer is the last stage of the metadata path:
//!
//! ```text
//!  aligner ──JsonItem(SyncedRow)──► json-writer ──► {base}.json  (one per video segment)
//!                                        └────────► records      (one per file, a Vec: DV23)
//! ```
//!
//! [`Writer`] is a state machine. It collects the rows of the current
//! segment, and when a row arrives whose `base_filename` differs from the
//! current one (a rollover) or the end marker arrives, it writes
//! `{base}.json` and produces one record. The bytes are the bytes Python's
//! `json.dump(json_data, f)` followed by `f.write("\n")` produces
//! (equivalence level **E0**); the B2 goldens in
//! `rust_acquisition/fixtures/sidecar/` and the production corpus pin them.
//!
//! # What goes into a file (Appendix A.1, in emission order)
//!
//! 1. Row data: `real_times`, `timestamps`, `frame_id`, `sync_wait_cycles`,
//!    `queue_depths`, `frame_id_cross_delta`, `sync_bottleneck_cameras`, then
//!    `frame_id_abs` (chunk data), `chunk_serial_data` and `serial_msg`
//!    (serial enabled).
//! 2. Values fixed at trial start ([`SidecarConfig`]): `serials`,
//!    `camera_config_hash`, `camera_info`, `meta_info`, `system_info`,
//!    `exposure_times`, `frame_rates_requested`, `frame_rates_binning` (K2),
//!    `diagnostics_version`.
//! 3. The **live** trial state ([`LiveState`], quirk K8): `camera_error_summary`,
//!    the teardown keys that exist at that moment ([`LateKey`]),
//!    `ptp_offset_start`, `camera_temperature_start`, `frame_skip_events` and
//!    `ptp_jump_events`.
//!
//! Compaction (Appendix A.3) then drops `frame_id_cross_delta` when the list
//! is non-empty and all zero, and `sync_bottleneck_cameras` / `sync_wait_cycles`
//! when they hold nothing but empty lists / zeros (also when they are empty).
//! `queue_depths` is never dropped and `first_bad_frame` is never written.
//!
//! # Live-reference semantics (K8) and replay
//!
//! Python serializes the shared `config_metadata` dict as it is when the
//! writer reaches a file, so a rollover file holds cumulative counters and
//! event lists, and, if the writer runs late, teardown keys too. The writer
//! makes these reads through two observations of the scheduling seam
//! ([`WriterSched::live_config`], [`WriterSched::record_counts`]): live, they
//! return what the writer just read; under trace replay they return the
//! progress points the oracle recorded, and the writer cuts its own copy of
//! the state at those points. Either way the file is produced by the same
//! serializer.
//!
//! # Deviations from Python (all liveness, none changes normal-operation bytes)
//!
//! * **DV1 / K37, zero rows.** Python raises `UnboundLocalError` and
//!   `json_queue.join()` hangs. Here: no file, no record, no error.
//! * **DV19 / D16 (provisional), sidecar I/O failure.** Python's writer thread
//!   dies and teardown hangs. Here the writer stops at the first error, keeps
//!   draining (and discarding) rows so that the aligner never blocks, and
//!   reports the error with Python's exception type and text
//!   ([`SidecarError::to_engine_error`]). Records completed before the error
//!   are kept.
//! * **DV23 / K41.** Records accumulate in a `Vec`, not a bounded queue.
//! * **Hard abort.** When the process-level [`HardAbort`] is set the writer
//!   writes what it has as the final file and stops (plan §4.6). A camera
//!   abort never affects it.
//! * A first row that already names another segment than
//!   [`SidecarConfig::json_file`] cannot be produced by the grab loop. Python
//!   would write a row-less file and then die on `local_times[0]`; this writer
//!   writes no file for the empty segment and continues.
//!
//! # Not serialized through `serde`
//!
//! Output bytes come from `pycompat::pyjson` (Python's separators, ASCII
//! escaping, float `repr`, `NaN`/`Infinity`); the row matrices are streamed
//! with the same primitives instead of building a value tree.

use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::{Datelike, NaiveDateTime, Timelike};
use pycompat::pyjson::{self, DumpError, Profile, PyValue};

use crate::console::{line, pyfmt, Console};
use crate::engine_handle::{EngineError, TrialRecord};
use crate::sched::{CamIdx, ErrorCounters, JsonItem, LateKey, LiveConfig, RecordCounts, Sched};
use crate::timespread::{self, Timespread, TimespreadError};
use crate::types::{HardAbort, SegTag, SerialMsg, SyncedRow};

/// `diagnostics_version` of every file this writer produces.
pub const DIAGNOSTICS_VERSION: i64 = 2;

/// K2: every row reports this `exposure_times` value per camera, whatever the
/// cameras were configured with.
pub const K2_EXPOSURE_TIME: i64 = 15000;

/// K2: every row reports this `frame_rates_requested` / `frame_rates_binning`
/// value per camera.
pub const K2_FRAME_RATE: i64 = 30;

/// How long [`Writer::run`] waits for an item before it looks at the hard
/// abort latch again.
pub const JSON_POLL: Duration = Duration::from_millis(100);

/// The teardown keys in the order `_add_diagnostic_metadata` emits them
/// (`fra:721-741`), which is also the order of [`LiveConfig::present`].
pub const LATE_KEYS: [LateKey; 6] = [
    LateKey::CameraStreamStats,
    LateKey::SystemSnapshots,
    LateKey::PtpOffsetEnd,
    LateKey::CameraTemperatureEnd,
    LateKey::TimespreadAlerts,
    LateKey::SyncTimeoutEvents,
];

/// The JSON key of a teardown key.
pub const fn late_key_name(key: LateKey) -> &'static str {
    match key {
        LateKey::CameraStreamStats => "camera_stream_stats",
        LateKey::SystemSnapshots => "system_snapshots",
        LateKey::PtpOffsetEnd => "ptp_offset_end",
        LateKey::CameraTemperatureEnd => "camera_temperature_end",
        LateKey::TimespreadAlerts => "timespread_alerts",
        LateKey::SyncTimeoutEvents => "sync_timeout_events",
    }
}

// ---------------------------------------------------------------------------
// Inputs fixed at trial start
// ---------------------------------------------------------------------------

/// Everything the writer needs that is fixed before the first row: Python's
/// `json_file` argument and the parts of `config_metadata` that do not change
/// during a trial.
#[derive(Debug, Clone, PartialEq)]
pub struct SidecarConfig {
    /// Python's `json_file` argument: the base file name of the first segment
    /// (`video_base_file`), without extension. Files are `{base}.json`, and a
    /// record's `filename` is the base.
    pub json_file: String,
    /// Directory against which relative base names are resolved. `None` is
    /// Python's behaviour: relative to the process's working directory.
    pub base_dir: Option<PathBuf>,
    /// `cam_serials`: the column order of every per-camera list and the key
    /// order of every per-camera dict.
    pub cam_serials: Vec<String>,
    /// `chunk_data` is truthy: files carry `frame_id_abs`.
    pub chunk_data: bool,
    /// `serial_enabled`: files carry `chunk_serial_data` and `serial_msg`.
    pub serial_enabled: bool,
    /// `camera_config_hash`; `None` (JSON `null`) without a config.
    pub camera_config_hash: Option<String>,
    /// `camera_info`: the YAML `camera-info` mapping after exclusion (int
    /// keys are written as strings), or the list of serials without a config.
    pub camera_info: PyValue,
    /// `meta_info`: the YAML `meta-info` value, or `"No Config"`.
    pub meta_info: PyValue,
    /// `system_info` (B-5).
    pub system_info: PyValue,
    /// `exposure_times` of a row (K2: [`K2_EXPOSURE_TIME`] per camera).
    pub exposure_times: Vec<i64>,
    /// `frame_rates_requested` of a row (K2: [`K2_FRAME_RATE`] per camera).
    pub frame_rates_requested: Vec<i64>,
    /// `frame_rates_binning` of a row (K2: [`K2_FRAME_RATE`] per camera).
    pub frame_rates_binning: Vec<i64>,
    /// `ptp_offset_start` (`{serial: offset}` for the readable cameras), set
    /// at diagnostics level ≥ 1 before the writer starts; `None` at level 0.
    pub ptp_offset_start: Option<PyValue>,
    /// `camera_temperature_start` (`{serial: float}`), as `ptp_offset_start`.
    pub camera_temperature_start: Option<PyValue>,
}

impl SidecarConfig {
    /// The configuration of a trial without a camera config file
    /// (`_prepare_config_metadata`, no-config branch): `camera_config_hash`
    /// is `null`, `camera_info` the list of serials, `meta_info`
    /// `"No Config"`, no chunk or serial data, the K2 row constants, and an
    /// empty `system_info` for the caller to fill.
    pub fn no_config(json_file: impl Into<String>, cam_serials: Vec<String>) -> Self {
        let n = cam_serials.len();
        Self {
            json_file: json_file.into(),
            base_dir: None,
            camera_info: PyValue::list(cam_serials.iter().map(String::as_str)),
            cam_serials,
            chunk_data: false,
            serial_enabled: false,
            camera_config_hash: None,
            meta_info: PyValue::str("No Config"),
            system_info: PyValue::Dict(Vec::new()),
            exposure_times: vec![K2_EXPOSURE_TIME; n],
            frame_rates_requested: vec![K2_FRAME_RATE; n],
            frame_rates_binning: vec![K2_FRAME_RATE; n],
            ptp_offset_start: None,
            camera_temperature_start: None,
        }
    }
}

/// Maps a segment tag to Python's `base_filename` for that segment (the names
/// `update_filename` generated, K9/K10/K11).
///
/// The grab threads assign tags and create the names before they publish a
/// frame of a segment, so the name of every tag a row carries is known when
/// the writer sees the row. The writer rolls over when the **name** changes,
/// as Python does; two tags with the same name are one file.
pub trait SegmentNames: Send + Sync {
    /// The base file name (no extension) of segment `seg`, or `None` if no
    /// such segment was announced.
    fn base_filename(&self, seg: SegTag) -> Option<String>;
}

impl<F> SegmentNames for F
where
    F: Fn(SegTag) -> Option<String> + Send + Sync,
{
    fn base_filename(&self, seg: SegTag) -> Option<String> {
        self(seg)
    }
}

// ---------------------------------------------------------------------------
// Live trial state (K8)
// ---------------------------------------------------------------------------

/// One entry of `frame_skip_events` (`fra:1799-1808`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameSkipEvent {
    /// The camera's cumulative frame index when the gap was seen (K7).
    pub frame_idx: i64,
    /// `camera_serial`, as the camera's column.
    pub cam: CamIdx,
    /// `expected_frame_id`.
    pub expected_frame_id: i64,
    /// `actual_frame_id`.
    pub actual_frame_id: i64,
    /// `gap_size` (negative for a frame id that went backwards).
    pub gap_size: i64,
    /// `recovered`: recovery is on and the gap is positive.
    pub recovered: bool,
}

/// `direction` of a PTP timestamp jump.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JumpDirection {
    Forward,
    Backward,
}

impl JumpDirection {
    /// The JSON spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Backward => "backward",
        }
    }
}

/// One entry of `ptp_jump_events` (`fra:2100-2120`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PtpJumpEvent {
    /// `camera_serial`, as the camera's column.
    pub cam: CamIdx,
    /// Segment-relative row index (K7).
    pub frame_idx: i64,
    /// `jump_ms`: `round(jump, 3)`.
    pub jump_ms: f64,
    /// `direction`.
    pub direction: JumpDirection,
}

/// The writer's read-only view of the state other threads change while it
/// runs: Python's shared `config_metadata` (K8).
///
/// The two event lists are append-only logs. The writer keeps its own copy
/// and asks only for the entries it has not seen, so a file write costs the
/// appenders nothing proportional to the length of the log, and the appenders
/// never wait for the writer (QA §4.3).
pub trait LiveState: Send + Sync {
    /// `camera_error_counters`: the current counters, one per camera in
    /// `cam_serials` order. `out` has one slot per camera.
    fn error_counters(&self, out: &mut [ErrorCounters]);

    /// Append to `out` the entries of `frame_skip_events` from index `start`
    /// to the current published end. Entries below `start` never change.
    fn frame_skip_events_since(&self, start: usize, out: &mut Vec<FrameSkipEvent>);

    /// Append to `out` the entries of `ptp_jump_events` from index `start`.
    fn ptp_jump_events_since(&self, start: usize, out: &mut Vec<PtpJumpEvent>);

    /// The value of a teardown key, or `None` while teardown has not attached
    /// it (`key in config_metadata`). Shapes are in Appendix A.1, rows 21-28.
    fn late_value(&self, key: LateKey) -> Option<PyValue>;
}

/// The three interleaving-dependent observations the JSON writer makes. Every
/// [`Sched`] provides them; the trait exists so that the writer states its
/// whole dependency on the scheduling seam, and so that a test can script
/// just these.
pub trait WriterSched {
    /// [`Sched::json_get`].
    fn json_get(&self, timeout: Duration) -> Option<JsonItem>;
    /// [`Sched::live_config`].
    fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig;
    /// [`Sched::record_counts`].
    fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts;
}

impl<S: Sched + ?Sized> WriterSched for S {
    fn json_get(&self, timeout: Duration) -> Option<JsonItem> {
        Sched::json_get(self, timeout)
    }

    fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig {
        Sched::live_config(self, file_index, live)
    }

    fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts {
        Sched::record_counts(self, file_index, live)
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Where a sidecar I/O error happened. Python's message names the path only
/// for a failed `open()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IoStage {
    /// `open(json_file, "w")`.
    Open,
    /// `json.dump` / `f.write` / closing the file.
    Write,
}

/// Why the writer stopped writing sidecars.
#[derive(Debug, Clone, PartialEq)]
pub enum SidecarError {
    /// The file could not be created or written (DV19).
    Io {
        stage: IoStage,
        /// The path as Python would have passed it to `open()`:
        /// `{base_filename}.json`, not resolved against
        /// [`SidecarConfig::base_dir`].
        path: String,
        /// The OS error number, when there is one.
        errno: Option<i32>,
        /// `strerror(errno)`, or the error's own text without an errno.
        description: String,
    },
    /// A configuration value (`camera_info`, `meta_info`, a diagnostics
    /// value) cannot be written as JSON; Python's `json.dump` raises too.
    Serialize(DumpError),
    /// `calculate_timespread_drift` rejected the file's timestamps (a trial
    /// without cameras).
    Timespread(TimespreadError),
    /// A row names a segment whose file name was never announced.
    UnknownSegment(SegTag),
    /// A row does not have the shape the trial's configuration requires.
    RowShape {
        /// Ordinal of the row within the trial, from 0.
        row: u64,
        /// What is wrong with it.
        problem: &'static str,
    },
    /// A live event refers to a camera column that does not exist.
    UnknownCamera(CamIdx),
    /// A replayed observation asks for more than the live state holds: the
    /// trace and this run have diverged.
    ReplayAhead {
        /// Index of the file being written.
        file_index: u32,
        /// What is missing.
        what: String,
    },
}

impl SidecarError {
    fn io(stage: IoStage, path: &str, err: &io::Error) -> Self {
        let errno = err.raw_os_error();
        let description = match errno {
            Some(code) => strerror(code),
            None => err.to_string(),
        };
        Self::Io {
            stage,
            path: path.to_owned(),
            errno,
            description,
        }
    }

    /// `type(e).__name__` of the exception Python raises for this failure.
    /// I/O errors map by errno as CPython does (PEP 3151); a condition Python
    /// has no counterpart for is a `RuntimeError`.
    pub fn python_exception_type(&self) -> &'static str {
        match self {
            Self::Io { errno, .. } => match *errno {
                Some(libc::ENOENT) => "FileNotFoundError",
                Some(libc::EACCES | libc::EPERM) => "PermissionError",
                Some(libc::ENOTDIR) => "NotADirectoryError",
                Some(libc::EISDIR) => "IsADirectoryError",
                Some(libc::EEXIST) => "FileExistsError",
                _ => "OSError",
            },
            Self::Serialize(err) => err.python_exception().unwrap_or("RuntimeError"),
            _ => "RuntimeError",
        }
    }

    /// `str(e)` of that exception. For an I/O error this is CPython's
    /// `[Errno {n}] {strerror}: '{path}'` (the path only for a failed open).
    pub fn python_message(&self) -> String {
        match self {
            Self::Io {
                stage,
                path,
                errno: Some(code),
                description,
            } => match stage {
                IoStage::Open => {
                    format!("[Errno {code}] {description}: {}", pyfmt::py_str_repr(path))
                }
                IoStage::Write => format!("[Errno {code}] {description}"),
            },
            Self::Io { description, .. } => description.clone(),
            other => other.to_string(),
        }
    }

    /// The error as the engine reports it in `trial_failed` (D16).
    pub fn to_engine_error(&self) -> EngineError {
        EngineError::new(self.python_exception_type(), self.python_message())
    }
}

impl fmt::Display for SidecarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                stage,
                path,
                description,
                ..
            } => {
                let action = match stage {
                    IoStage::Open => "create",
                    IoStage::Write => "write",
                };
                write!(f, "cannot {action} sidecar {path}: {description}")
            }
            Self::Serialize(err) => write!(f, "sidecar value is not JSON serializable: {err}"),
            Self::Timespread(err) => write!(f, "sidecar timestamps: {err}"),
            Self::UnknownSegment(seg) => {
                write!(f, "no file name is known for video segment {}", seg.0)
            }
            Self::RowShape { row, problem } => write!(f, "synchronized row {row}: {problem}"),
            Self::UnknownCamera(cam) => {
                write!(
                    f,
                    "a live event names camera column {}, which does not exist",
                    cam.0
                )
            }
            Self::ReplayAhead { file_index, what } => {
                write!(
                    f,
                    "sidecar file {file_index}: the replayed trace expects {what}"
                )
            }
        }
    }
}

impl std::error::Error for SidecarError {}

impl From<DumpError> for SidecarError {
    fn from(err: DumpError) -> Self {
        Self::Serialize(err)
    }
}

/// `os.strerror(code)`: the C library's text, which Rust's `io::Error`
/// prints followed by ` (os error N)`.
fn strerror(code: i32) -> String {
    let text = io::Error::from_raw_os_error(code).to_string();
    match text.strip_suffix(&format!(" (os error {code})")) {
        Some(plain) => plain.to_owned(),
        None => text,
    }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// One sidecar file that was written, with its record.
#[derive(Debug, Clone, PartialEq)]
pub struct WrittenFile {
    /// The record Python puts on `records_queue` (Appendix A.5).
    pub record: TrialRecord,
    /// `timestamp_spread` with Python's type kept: [`Timespread::Invalid`] is
    /// the integer `-1`, which [`TrialRecord::timestamp_spread`] holds as
    /// `-1.0`.
    pub timespread: Timespread,
    /// Where the file is.
    pub path: PathBuf,
    /// Number of rows in the file.
    pub rows: usize,
}

/// What the writer did in one trial.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WriterOutcome {
    /// The files written, in order. Python's `records` list is
    /// [`WriterOutcome::records`].
    pub files: Vec<WrittenFile>,
    /// The error that stopped the writer, if any (DV19). The files written
    /// before it are still in `files`.
    pub error: Option<SidecarError>,
    /// Rows received.
    pub rows: u64,
    /// Rows received that are in no file: rows of the segment being collected
    /// when the error happened, and every row after it.
    pub rows_discarded: u64,
    /// The hard abort cut the trial short; the last file holds what had
    /// arrived by then.
    pub truncated: bool,
}

impl WriterOutcome {
    /// The trial's `records`, one per written file, in file order.
    pub fn records(&self) -> Vec<TrialRecord> {
        self.files.iter().map(|file| file.record.clone()).collect()
    }
}

// ---------------------------------------------------------------------------
// The rows of one file
// ---------------------------------------------------------------------------

/// The rows collected for the file being built, stored column-wise in flat
/// vectors that are reused from file to file.
#[derive(Debug, Default)]
struct Segment {
    rows: usize,
    real_times: Vec<NaiveDateTime>,
    first_local: Option<NaiveDateTime>,
    last_local: Option<NaiveDateTime>,
    timestamps: Vec<i64>,
    frame_ids: Vec<i64>,
    frame_ids_abs: Vec<i64>,
    chunk_serial: Vec<i64>,
    serial_msgs: Vec<SerialMsg>,
    /// Rows that carried the four diagnostics values. Equal to `rows` for
    /// everything the aligner produces.
    diag_rows: usize,
    wait_cycles: Vec<u64>,
    queue_depths: Vec<u64>,
    cross_delta: Vec<i64>,
    bottleneck: Vec<u16>,
    /// End offset into `bottleneck` of each diagnostics row.
    bottleneck_ends: Vec<usize>,
    any_wait: bool,
    any_cross_delta: bool,
    any_bottleneck: bool,
}

impl Segment {
    fn clear(&mut self) {
        self.rows = 0;
        self.real_times.clear();
        self.first_local = None;
        self.last_local = None;
        self.timestamps.clear();
        self.frame_ids.clear();
        self.frame_ids_abs.clear();
        self.chunk_serial.clear();
        self.serial_msgs.clear();
        self.diag_rows = 0;
        self.wait_cycles.clear();
        self.queue_depths.clear();
        self.cross_delta.clear();
        self.bottleneck.clear();
        self.bottleneck_ends.clear();
        self.any_wait = false;
        self.any_cross_delta = false;
        self.any_bottleneck = false;
    }

    /// `_compact_json_data`: is `frame_id_cross_delta` written? Deleted iff
    /// the list is non-empty and every value is 0.
    fn keeps_cross_delta(&self) -> bool {
        self.diag_rows == 0 || self.any_cross_delta
    }

    /// Is `sync_bottleneck_cameras` written? Deleted iff every row is empty,
    /// which includes the empty list.
    fn keeps_bottleneck(&self) -> bool {
        self.any_bottleneck
    }

    /// Is `sync_wait_cycles` written? Deleted iff every value is 0, which
    /// includes the empty list.
    fn keeps_wait_cycles(&self) -> bool {
        self.any_wait
    }

    fn bottleneck_row(&self, row: usize) -> &[u16] {
        let start = if row == 0 {
            0
        } else {
            self.bottleneck_ends[row - 1]
        };
        &self.bottleneck[start..self.bottleneck_ends[row]]
    }
}

/// Row `row` of a flat `rows × width` matrix.
fn matrix_row<T>(flat: &[T], width: usize, row: usize) -> &[T] {
    &flat[row * width..(row + 1) * width]
}

// ---------------------------------------------------------------------------
// JSON text helpers
// ---------------------------------------------------------------------------

/// `, `-separated list: `[a, b, c]`.
fn write_seq<T>(
    out: &mut String,
    items: impl IntoIterator<Item = T>,
    mut item: impl FnMut(&mut String, T),
) {
    out.push('[');
    for (i, value) in items.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        item(out, value);
    }
    out.push(']');
}

fn write_int(out: &mut String, value: impl fmt::Display) {
    // Writing to a `String` cannot fail.
    let _ = write!(out, "{value}");
}

fn write_ints<T: fmt::Display + Copy>(out: &mut String, values: &[T]) {
    write_seq(out, values.iter().copied(), |o, v| write_int(o, v));
}

/// A JSON string with Python's default escaping (`ensure_ascii=True`).
fn write_string(out: &mut String, text: &str) {
    pyjson::write_str(out, text, true);
}

/// `real_times`: `utcnow().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]`, i.e. the
/// microseconds cut (not rounded) to milliseconds, and glibc's unpadded year.
fn real_time_text(out: &mut String, time: &NaiveDateTime) {
    let millis = (time.nanosecond() % 1_000_000_000) / 1_000_000;
    let _ = write!(
        out,
        "{}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        time.year(),
        time.month(),
        time.day(),
        time.hour(),
        time.minute(),
        time.second(),
        millis
    );
}

/// `(last - first).total_seconds()` of two Python datetimes (microsecond
/// resolution; CPython divides the integer microsecond count by 10**6).
fn duration_seconds(first: &NaiveDateTime, last: &NaiveDateTime) -> f64 {
    let micros = last.and_utc().timestamp_micros() - first.and_utc().timestamp_micros();
    micros as f64 / 1e6
}

/// The top-level JSON object under construction.
struct Document<'a> {
    out: &'a mut String,
    first: bool,
}

impl<'a> Document<'a> {
    fn begin(out: &'a mut String) -> Self {
        out.push('{');
        Self { out, first: true }
    }

    /// Start the next entry; `name` is a plain ASCII identifier.
    fn key(&mut self, name: &str) -> &mut String {
        if !self.first {
            self.out.push_str(", ");
        }
        self.first = false;
        self.out.push('"');
        self.out.push_str(name);
        self.out.push_str("\": ");
        self.out
    }

    fn value(&mut self, name: &str, value: &PyValue) -> Result<(), SidecarError> {
        let out = self.key(name);
        pyjson::dumps_into(out, value, &Profile::SIDECAR)?;
        Ok(())
    }

    fn end(self) {
        self.out.push('}');
    }
}

// ---------------------------------------------------------------------------
// The writer
// ---------------------------------------------------------------------------

/// The live state as one file sees it: what was read, cut at the points the
/// scheduling seam returned.
struct FileCut {
    counters: Vec<ErrorCounters>,
    skip_events: usize,
    jump_events: usize,
    late: Vec<(LateKey, PyValue)>,
}

/// The JSON writer of one trial. See the module documentation.
///
/// Use [`Writer::run`] on the `json-writer` thread, or drive it row by row
/// with [`Writer::push_row`] and [`Writer::finish`].
pub struct Writer {
    config: SidecarConfig,
    names: Arc<dyn SegmentNames>,
    live: Arc<dyn LiveState>,
    console: Arc<dyn Console>,
    /// `"<serial>": ` for each camera, escaped once.
    serial_keys: Vec<String>,
    /// Python's `current_filename`.
    current_filename: String,
    /// The tag of the latest row; its name is `current_filename`.
    current_tag: Option<SegTag>,
    segment: Segment,
    /// The writer's copy of the two live logs.
    skip_events: Vec<FrameSkipEvent>,
    jump_events: Vec<PtpJumpEvent>,
    buffer: String,
    file_index: u32,
    outcome: WriterOutcome,
}

impl fmt::Debug for Writer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Writer")
            .field("current_filename", &self.current_filename)
            .field("file_index", &self.file_index)
            .field("segment_rows", &self.segment.rows)
            .field("outcome", &self.outcome)
            .finish_non_exhaustive()
    }
}

impl Writer {
    /// A writer for one trial. Nothing is read or written until the first row.
    pub fn new(
        config: SidecarConfig,
        names: Arc<dyn SegmentNames>,
        live: Arc<dyn LiveState>,
        console: Arc<dyn Console>,
    ) -> Self {
        let serial_keys = config
            .cam_serials
            .iter()
            .map(|serial| {
                let mut key = String::new();
                write_string(&mut key, serial);
                key.push_str(": ");
                key
            })
            .collect();
        Self {
            current_filename: config.json_file.clone(),
            config,
            names,
            live,
            console,
            serial_keys,
            current_tag: None,
            segment: Segment::default(),
            skip_events: Vec::new(),
            jump_events: Vec::new(),
            buffer: String::new(),
            file_index: 0,
            outcome: WriterOutcome::default(),
        }
    }

    /// The error that stopped the writer, if any.
    pub fn error(&self) -> Option<&SidecarError> {
        self.outcome.error.as_ref()
    }

    /// The files written so far.
    pub fn files(&self) -> &[WrittenFile] {
        &self.outcome.files
    }

    /// The body of the `json-writer` thread: take items from the JSON channel
    /// until the end marker, then write the final file.
    ///
    /// The writer always drains to the end marker, also after an error (the
    /// rows are then discarded), so the aligner never blocks on a full
    /// channel. Only `hard_abort` ends it early: the rows received so far
    /// become the final file.
    pub fn run<S: WriterSched + ?Sized>(
        mut self,
        sched: &S,
        hard_abort: &HardAbort,
    ) -> WriterOutcome {
        loop {
            match sched.json_get(JSON_POLL) {
                Some(JsonItem::Row(row)) => self.push_row(sched, &row),
                Some(JsonItem::End) => return self.finish(sched),
                None if hard_abort.is_set() => {
                    tracing::warn!(
                        rows = self.outcome.rows,
                        "hard abort: the JSON writer finalizes what it has"
                    );
                    self.outcome.truncated = true;
                    return self.finish(sched);
                }
                None => {}
            }
        }
    }

    /// One synchronized row from the aligner (`fra:771-850`).
    ///
    /// If the row belongs to another file than the rows before it, the
    /// previous file is written first. After an error the row is discarded;
    /// see [`Writer::error`].
    pub fn push_row<S: WriterSched + ?Sized>(&mut self, sched: &S, row: &SyncedRow) {
        self.push(sched, row, true);
    }

    /// A row without the four diagnostics values (`sync_wait_cycles`,
    /// `queue_depths`, `frame_id_cross_delta`, `sync_bottleneck_cameras`):
    /// Python's `_append_diagnostics` skips a row that lacks the
    /// `sync_wait_cycles` key. The aligner never produces such a row; this
    /// entry exists for the Appendix A.3 empty-list goldens. The row's
    /// diagnostics fields are ignored.
    pub fn push_row_without_diagnostics<S: WriterSched + ?Sized>(
        &mut self,
        sched: &S,
        row: &SyncedRow,
    ) {
        self.push(sched, row, false);
    }

    /// The end marker (`fra:852-892`): write the final file and return what
    /// the trial produced. With no rows at all nothing is written (DV1).
    pub fn finish<S: WriterSched + ?Sized>(mut self, sched: &S) -> WriterOutcome {
        if self.outcome.error.is_none() {
            if self.segment.rows == 0 {
                // K37: Python dies here with `UnboundLocalError`.
                tracing::debug!("no synchronized rows: no sidecar and no record (DV1)");
            } else if let Err(err) = self.write_file(sched) {
                self.fail(err);
            }
        }
        self.outcome
    }

    fn push<S: WriterSched + ?Sized>(&mut self, sched: &S, row: &SyncedRow, diagnostics: bool) {
        let ordinal = self.outcome.rows;
        self.outcome.rows += 1;
        if self.outcome.error.is_some() {
            self.outcome.rows_discarded += 1;
            return;
        }
        if let Err(err) = self.accept(sched, row, ordinal, diagnostics) {
            // The row that hit the error is lost with its segment.
            self.outcome.rows_discarded += 1;
            self.fail(err);
        }
    }

    /// Stop writing: the rows of the unfinished segment are lost.
    fn fail(&mut self, err: SidecarError) {
        tracing::error!(
            error = %err,
            exception_type = err.python_exception_type(),
            files_written = self.outcome.files.len(),
            "the JSON writer stopped; no further sidecar is written in this trial (DV19)"
        );
        self.outcome.rows_discarded += self.segment.rows as u64;
        self.segment.clear();
        self.outcome.error = Some(err);
    }

    fn accept<S: WriterSched + ?Sized>(
        &mut self,
        sched: &S,
        row: &SyncedRow,
        ordinal: u64,
        diagnostics: bool,
    ) -> Result<(), SidecarError> {
        self.check_shape(row, ordinal, diagnostics)?;

        // `current_filename != frame["base_filename"]`: compared by name, as
        // Python does. The name is looked up only when the tag changes.
        if self.current_tag != Some(row.seg_tag) {
            let name = self
                .names
                .base_filename(row.seg_tag)
                .ok_or(SidecarError::UnknownSegment(row.seg_tag))?;
            if name != self.current_filename {
                if self.segment.rows == 0 {
                    tracing::warn!(
                        expected = %self.current_filename,
                        first_row = %name,
                        "the first row already belongs to another segment; \
                         no sidecar is written for the empty one"
                    );
                } else {
                    self.write_file(sched)?;
                }
                self.current_filename = name;
            }
            self.current_tag = Some(row.seg_tag);
        }

        self.append(row, diagnostics);
        Ok(())
    }

    fn check_shape(
        &self,
        row: &SyncedRow,
        ordinal: u64,
        diagnostics: bool,
    ) -> Result<(), SidecarError> {
        let n = self.config.cam_serials.len();
        let bad = |problem| {
            Err(SidecarError::RowShape {
                row: ordinal,
                problem,
            })
        };
        if row.timestamps.len() != n {
            return bad("`timestamps` does not have one value per camera");
        }
        if row.frame_ids.len() != n {
            return bad("`frame_id` does not have one value per camera");
        }
        if self.config.chunk_data && row.frame_ids_abs.as_ref().map(Vec::len) != Some(n) {
            return bad("chunk data is enabled but `frame_id_abs` is missing or incomplete");
        }
        if self.config.serial_enabled
            && (row.chunk_serial_data.as_ref().map(Vec::len) != Some(n)
                || row.serial_msgs.as_ref().map(Vec::len) != Some(n))
        {
            return bad("serial is enabled but the serial values are missing or incomplete");
        }
        if diagnostics {
            if row.queue_depths.len() != n {
                return bad("`queue_depths` does not have one value per camera");
            }
            if row.frame_id_cross_delta.len() != n {
                return bad("`frame_id_cross_delta` does not have one value per camera");
            }
            if row
                .sync_bottleneck_cameras
                .iter()
                .any(|&cam| usize::from(cam) >= n)
            {
                return bad("`sync_bottleneck_cameras` names a camera column that does not exist");
            }
        }
        Ok(())
    }

    fn append(&mut self, row: &SyncedRow, diagnostics: bool) {
        let seg = &mut self.segment;
        seg.rows += 1;
        seg.real_times.push(row.real_time);
        if seg.first_local.is_none() {
            seg.first_local = Some(row.local_time);
        }
        seg.last_local = Some(row.local_time);
        seg.timestamps.extend_from_slice(&row.timestamps);
        seg.frame_ids.extend_from_slice(&row.frame_ids);
        if self.config.chunk_data {
            if let Some(values) = &row.frame_ids_abs {
                seg.frame_ids_abs.extend_from_slice(values);
            }
        }
        if self.config.serial_enabled {
            if let (Some(counts), Some(msgs)) = (&row.chunk_serial_data, &row.serial_msgs) {
                seg.chunk_serial.extend_from_slice(counts);
                seg.serial_msgs.extend_from_slice(msgs);
            }
        }
        if diagnostics {
            seg.diag_rows += 1;
            seg.wait_cycles.push(row.sync_wait_cycles);
            seg.any_wait |= row.sync_wait_cycles != 0;
            seg.queue_depths.extend_from_slice(&row.queue_depths);
            seg.cross_delta.extend_from_slice(&row.frame_id_cross_delta);
            seg.any_cross_delta |= row.frame_id_cross_delta.iter().any(|&delta| delta != 0);
            seg.bottleneck
                .extend_from_slice(&row.sync_bottleneck_cameras);
            seg.bottleneck_ends.push(seg.bottleneck.len());
            seg.any_bottleneck |= !row.sync_bottleneck_cameras.is_empty();
        }
    }

    /// Fetch the entries of the two live logs that this writer has not seen.
    fn refresh_events(&mut self) {
        self.live
            .frame_skip_events_since(self.skip_events.len(), &mut self.skip_events);
        self.live
            .ptp_jump_events_since(self.jump_events.len(), &mut self.jump_events);
    }

    fn check_cams(&self, skips: usize, jumps: usize) -> Result<(), SidecarError> {
        let n = self.config.cam_serials.len();
        let skip_cams = self.skip_events[..skips].iter().map(|event| event.cam);
        let jump_cams = self.jump_events[..jumps].iter().map(|event| event.cam);
        match skip_cams.chain(jump_cams).find(|cam| cam.index() >= n) {
            Some(cam) => Err(SidecarError::UnknownCamera(cam)),
            None => Ok(()),
        }
    }

    /// Read the live state for the file being written and pass it through the
    /// scheduling seam (`_add_diagnostic_metadata`, K8).
    fn cut_live<S: WriterSched + ?Sized>(&mut self, sched: &S) -> Result<FileCut, SidecarError> {
        let file_index = self.file_index;
        let n = self.config.cam_serials.len();

        self.refresh_events();
        let mut counters = vec![ErrorCounters::default(); n];
        self.live.error_counters(&mut counters);
        let mut late: Vec<(LateKey, PyValue)> = LATE_KEYS
            .iter()
            .filter_map(|&key| self.live.late_value(key).map(|value| (key, value)))
            .collect();

        let seen = sched.live_config(
            file_index,
            LiveConfig {
                present: late.iter().map(|(key, _)| *key).collect(),
                frame_skip_events: self.skip_events.len() as u64,
                ptp_jump_events: self.jump_events.len() as u64,
                camera_error_counters: counters,
            },
        );

        // Live, `seen` is what was passed in. Under replay it is the recorded
        // progress point, and the state read above is cut back to it.
        let ahead = |what: String| SidecarError::ReplayAhead { file_index, what };
        let skip_events = usize::try_from(seen.frame_skip_events).unwrap_or(usize::MAX);
        if skip_events > self.skip_events.len() {
            return Err(ahead(format!(
                "{skip_events} frame-skip events, but only {} exist",
                self.skip_events.len()
            )));
        }
        let jump_events = usize::try_from(seen.ptp_jump_events).unwrap_or(usize::MAX);
        if jump_events > self.jump_events.len() {
            return Err(ahead(format!(
                "{jump_events} PTP-jump events, but only {} exist",
                self.jump_events.len()
            )));
        }
        if seen.camera_error_counters.len() != n {
            return Err(ahead(format!(
                "error counters for {} cameras, but the trial has {n}",
                seen.camera_error_counters.len()
            )));
        }
        if let Some(missing) = seen
            .present
            .iter()
            .find(|key| !late.iter().any(|(have, _)| have == *key))
        {
            return Err(ahead(format!(
                "`{}`, which teardown has not attached",
                late_key_name(*missing)
            )));
        }
        late.retain(|(key, _)| seen.present.contains(key));
        self.check_cams(skip_events, jump_events)?;

        Ok(FileCut {
            counters: seen.camera_error_counters,
            skip_events,
            jump_events,
            late,
        })
    }

    /// Write `{current_filename}.json` from the collected rows and the live
    /// state, print the console summary and add the record
    /// (`fra:781-816` for a rollover, `fra:854-892` for the final file).
    fn write_file<S: WriterSched + ?Sized>(&mut self, sched: &S) -> Result<(), SidecarError> {
        let file_index = self.file_index;
        let cut = self.cut_live(sched)?;

        let mut buffer = std::mem::take(&mut self.buffer);
        buffer.clear();
        let serialized = self.serialize(&mut buffer, &cut);
        let written = serialized.and_then(|()| {
            buffer.push('\n');
            self.write_bytes(buffer.as_bytes())
        });
        self.buffer = buffer;
        let path = written?;

        // `calculate_timespread_drift(json_data["timestamps"], camera_serials=serials)`.
        let n = self.config.cam_serials.len();
        let seg = &self.segment;
        let rows: Vec<&[i64]> = (0..seg.rows)
            .map(|row| matrix_row(&seg.timestamps, n, row))
            .collect();
        let report = timespread::analyze(&rows).map_err(SidecarError::Timespread)?;
        for line in report.console_lines(Some(&self.config.cam_serials), pyfmt::py_float) {
            self.console.line(&line);
        }

        // `_print_ptp_jump_summary` and `_print_trial_skips`: a second, later
        // read of the live lists; the record's `frame_skip_count` comes from it.
        self.refresh_events();
        let counts = sched.record_counts(
            file_index,
            RecordCounts {
                frame_skip_events: self.skip_events.len() as u64,
                ptp_jump_events: self.jump_events.len() as u64,
            },
        );
        let ahead = |what: String| SidecarError::ReplayAhead { file_index, what };
        let skips = usize::try_from(counts.frame_skip_events).unwrap_or(usize::MAX);
        let jumps = usize::try_from(counts.ptp_jump_events).unwrap_or(usize::MAX);
        if skips > self.skip_events.len() || jumps > self.jump_events.len() {
            return Err(ahead(format!(
                "{skips} frame-skip and {jumps} PTP-jump events at the record, but only {} and \
                 {} exist",
                self.skip_events.len(),
                self.jump_events.len()
            )));
        }
        self.check_cams(skips, jumps)?;
        self.print_summaries(skips, jumps);

        let seg = &self.segment;
        let (Some(first), Some(last)) = (seg.first_local, seg.last_local) else {
            // `write_file` is only called with at least one row.
            return Err(SidecarError::Timespread(TimespreadError::Empty));
        };
        let timespread = report.result();
        self.outcome.files.push(WrittenFile {
            record: TrialRecord {
                filename: self.current_filename.clone(),
                timestamp_spread: timespread.as_f64(),
                recording_timestamp: first,
                duration: duration_seconds(&first, &last),
                frame_skip_count: skips as i64,
            },
            timespread,
            path,
            rows: seg.rows,
        });
        self.file_index += 1;
        self.segment.clear();
        Ok(())
    }

    fn print_summaries(&self, skips: usize, jumps: usize) {
        let serials = &self.config.cam_serials;
        let jump_lines: Vec<line::PtpJump<'_>> = self.jump_events[..jumps]
            .iter()
            .map(|event| line::PtpJump {
                camera_serial: &serials[event.cam.index()],
                frame_idx: event.frame_idx,
                direction: event.direction.as_str(),
                jump_ms: event.jump_ms,
            })
            .collect();
        for line in line::ptp_jump_summary(&jump_lines) {
            self.console.line(&line);
        }
        let skip_lines: Vec<line::FrameSkip<'_>> = self.skip_events[..skips]
            .iter()
            .map(|event| line::FrameSkip {
                camera_serial: &serials[event.cam.index()],
                frame_idx: event.frame_idx,
                gap_size: event.gap_size,
                recovered: event.recovered,
            })
            .collect();
        for line in line::frame_skip_summary(&skip_lines) {
            self.console.line(&line);
        }
    }

    /// `open(json_file, "w")` and the writes. Returns the file's path.
    fn write_bytes(&self, bytes: &[u8]) -> Result<PathBuf, SidecarError> {
        let python_path = format!("{}.json", self.current_filename);
        let path = match &self.config.base_dir {
            Some(dir) => dir.join(&python_path),
            None => PathBuf::from(&python_path),
        };
        let mut file = File::create(&path)
            .map_err(|err| SidecarError::io(IoStage::Open, &python_path, &err))?;
        file.write_all(bytes)
            .map_err(|err| SidecarError::io(IoStage::Write, &python_path, &err))?;
        Ok(path)
    }

    /// The JSON document of the current segment, without the trailing newline.
    fn serialize(&self, out: &mut String, cut: &FileCut) -> Result<(), SidecarError> {
        let config = &self.config;
        let seg = &self.segment;
        let n = config.cam_serials.len();
        let keys = &self.serial_keys;
        let rows = 0..seg.rows;
        let diag_rows = 0..seg.diag_rows;
        let int_matrix = |out: &mut String, flat: &[i64]| {
            write_seq(out, rows.clone(), |o, row| {
                write_ints(o, matrix_row(flat, n, row))
            });
        };

        let mut doc = Document::begin(out);

        // Row data.
        write_seq(doc.key("real_times"), &seg.real_times, |o, time| {
            o.push('"');
            real_time_text(o, time);
            o.push('"');
        });
        int_matrix(doc.key("timestamps"), &seg.timestamps);
        int_matrix(doc.key("frame_id"), &seg.frame_ids);
        if seg.keeps_wait_cycles() {
            write_ints(doc.key("sync_wait_cycles"), &seg.wait_cycles);
        }
        write_seq(doc.key("queue_depths"), diag_rows.clone(), |o, row| {
            write_cam_dict(o, keys, matrix_row(&seg.queue_depths, n, row), |o, v| {
                write_int(o, v)
            });
        });
        if seg.keeps_cross_delta() {
            write_seq(
                doc.key("frame_id_cross_delta"),
                diag_rows.clone(),
                |o, row| {
                    write_cam_dict(o, keys, matrix_row(&seg.cross_delta, n, row), |o, v| {
                        write_int(o, v);
                    });
                },
            );
        }
        if seg.keeps_bottleneck() {
            write_seq(doc.key("sync_bottleneck_cameras"), diag_rows, |o, row| {
                write_seq(o, seg.bottleneck_row(row), |o, &cam| {
                    write_string(o, &config.cam_serials[usize::from(cam)]);
                });
            });
        }
        if config.chunk_data {
            int_matrix(doc.key("frame_id_abs"), &seg.frame_ids_abs);
        }
        if config.serial_enabled {
            int_matrix(doc.key("chunk_serial_data"), &seg.chunk_serial);
            write_seq(doc.key("serial_msg"), rows.clone(), |o, row| {
                write_seq(o, matrix_row(&seg.serial_msgs, n, row), |o, msg| {
                    if msg.is_empty() {
                        o.push_str("[]");
                    } else {
                        write_string(o, msg.as_str());
                    }
                });
            });
        }

        // Fixed at trial start.
        write_seq(doc.key("serials"), &config.cam_serials, |o, serial| {
            write_string(o, serial)
        });
        match &config.camera_config_hash {
            Some(hash) => write_string(doc.key("camera_config_hash"), hash),
            None => doc.key("camera_config_hash").push_str("null"),
        }
        doc.value("camera_info", &config.camera_info)?;
        doc.value("meta_info", &config.meta_info)?;
        doc.value("system_info", &config.system_info)?;
        write_ints(doc.key("exposure_times"), &config.exposure_times);
        write_ints(
            doc.key("frame_rates_requested"),
            &config.frame_rates_requested,
        );
        write_ints(doc.key("frame_rates_binning"), &config.frame_rates_binning);

        // `_add_diagnostic_metadata`.
        write_int(doc.key("diagnostics_version"), DIAGNOSTICS_VERSION);
        write_cam_dict(
            doc.key("camera_error_summary"),
            keys,
            &cut.counters,
            |o, c| {
                write_error_counters(o, c);
            },
        );
        let late = |key: LateKey| {
            cut.late
                .iter()
                .find(|(have, _)| *have == key)
                .map(|(_, v)| v)
        };
        let late_or_start = [
            (
                late_key_name(LateKey::CameraStreamStats),
                late(LateKey::CameraStreamStats),
            ),
            (
                late_key_name(LateKey::SystemSnapshots),
                late(LateKey::SystemSnapshots),
            ),
            ("ptp_offset_start", config.ptp_offset_start.as_ref()),
            (
                late_key_name(LateKey::PtpOffsetEnd),
                late(LateKey::PtpOffsetEnd),
            ),
            (
                "camera_temperature_start",
                config.camera_temperature_start.as_ref(),
            ),
            (
                late_key_name(LateKey::CameraTemperatureEnd),
                late(LateKey::CameraTemperatureEnd),
            ),
            (
                late_key_name(LateKey::TimespreadAlerts),
                late(LateKey::TimespreadAlerts),
            ),
            (
                late_key_name(LateKey::SyncTimeoutEvents),
                late(LateKey::SyncTimeoutEvents),
            ),
        ];
        for (name, value) in late_or_start {
            if let Some(value) = value {
                doc.value(name, value)?;
            }
        }
        write_seq(
            doc.key("frame_skip_events"),
            &self.skip_events[..cut.skip_events],
            |o, e| {
                o.push_str("{\"frame_idx\": ");
                write_int(o, e.frame_idx);
                o.push_str(", \"camera_serial\": ");
                write_string(o, &config.cam_serials[e.cam.index()]);
                o.push_str(", \"expected_frame_id\": ");
                write_int(o, e.expected_frame_id);
                o.push_str(", \"actual_frame_id\": ");
                write_int(o, e.actual_frame_id);
                o.push_str(", \"gap_size\": ");
                write_int(o, e.gap_size);
                o.push_str(", \"recovered\": ");
                o.push_str(if e.recovered { "true" } else { "false" });
                o.push('}');
            },
        );
        let mut float_error = None;
        write_seq(
            doc.key("ptp_jump_events"),
            &self.jump_events[..cut.jump_events],
            |o, e| {
                o.push_str("{\"camera_serial\": ");
                write_string(o, &config.cam_serials[e.cam.index()]);
                o.push_str(", \"frame_idx\": ");
                write_int(o, e.frame_idx);
                o.push_str(", \"jump_ms\": ");
                if let Err(err) = pyjson::write_float(o, e.jump_ms, Profile::SIDECAR.allow_nan) {
                    float_error.get_or_insert(err);
                }
                o.push_str(", \"direction\": ");
                write_string(o, e.direction.as_str());
                o.push('}');
            },
        );
        if let Some(err) = float_error {
            return Err(err.into());
        }

        doc.end();
        Ok(())
    }
}

/// `{"<serial>": value, ...}` in camera order.
fn write_cam_dict<T>(
    out: &mut String,
    serial_keys: &[String],
    values: &[T],
    mut value: impl FnMut(&mut String, &T),
) {
    out.push('{');
    for (i, (key, item)) in serial_keys.iter().zip(values).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(key);
        value(out, item);
    }
    out.push('}');
}

/// One camera's counters, in Python's key order (`fra:1689-1698`).
fn write_error_counters(out: &mut String, counters: &ErrorCounters) {
    let fields = [
        ("incomplete_frames", counters.incomplete_frames),
        ("exceptions", counters.exceptions),
        ("image_none", counters.image_none),
        ("bad_frames", counters.bad_frames),
        ("total_acquired", counters.total_acquired),
        ("frame_id_gaps", counters.frame_id_gaps),
    ];
    out.push('{');
    for (i, (name, value)) in fields.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "\"{name}\": {value}");
    }
    out.push('}');
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SystemClock;
    use crate::console::CaptureConsole;
    use crate::sched::{JsonChannel, LiveSched, MetaChannel, TrialSetup};
    use crate::types::BufferMode;
    use chrono::NaiveDate;
    use parking_lot::Mutex;
    use std::collections::VecDeque;

    // ----- test doubles -----

    #[derive(Default)]
    struct LiveInner {
        counters: Vec<ErrorCounters>,
        skips: Vec<FrameSkipEvent>,
        jumps: Vec<PtpJumpEvent>,
        late: Vec<(LateKey, PyValue)>,
    }

    #[derive(Default)]
    struct TestLive(Mutex<LiveInner>);

    impl TestLive {
        fn new(n: usize) -> Arc<Self> {
            let live = Self::default();
            live.0.lock().counters = vec![ErrorCounters::default(); n];
            Arc::new(live)
        }
    }

    impl LiveState for TestLive {
        fn error_counters(&self, out: &mut [ErrorCounters]) {
            out.copy_from_slice(&self.0.lock().counters);
        }
        fn frame_skip_events_since(&self, start: usize, out: &mut Vec<FrameSkipEvent>) {
            out.extend_from_slice(&self.0.lock().skips[start..]);
        }
        fn ptp_jump_events_since(&self, start: usize, out: &mut Vec<PtpJumpEvent>) {
            out.extend_from_slice(&self.0.lock().jumps[start..]);
        }
        fn late_value(&self, key: LateKey) -> Option<PyValue> {
            self.0
                .lock()
                .late
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.clone())
        }
    }

    /// A scripted seam: items come from a queue; the two live observations
    /// are passed through, or replaced by scripted answers.
    #[derive(Default)]
    struct TestSched {
        items: Mutex<VecDeque<Option<JsonItem>>>,
        live_configs: Mutex<Vec<(u32, LiveConfig)>>,
        record_counts: Mutex<Vec<(u32, RecordCounts)>>,
        replay_config: Mutex<Option<LiveConfig>>,
        replay_counts: Mutex<Option<RecordCounts>>,
    }

    impl WriterSched for TestSched {
        fn json_get(&self, _timeout: Duration) -> Option<JsonItem> {
            self.items.lock().pop_front().flatten()
        }
        fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig {
            self.live_configs.lock().push((file_index, live.clone()));
            self.replay_config.lock().take().unwrap_or(live)
        }
        fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts {
            self.record_counts.lock().push((file_index, live));
            self.replay_counts.lock().take().unwrap_or(live)
        }
    }

    const SERIALS: [&str; 2] = ["111", "222"];

    fn time(ms: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 7, 16)
            .unwrap()
            .and_hms_micro_opt(14, 30, 0, 0)
            .unwrap()
            + chrono::Duration::microseconds(i64::from(ms) * 1000 + 412)
    }

    fn row(i: u32, seg: u32) -> SyncedRow {
        let ts = 84_740_000_000_000 + i64::from(i) * 34_387_000;
        SyncedRow {
            real_time: time(i * 34),
            local_time: time(i * 34),
            timestamps: vec![ts, ts + 1500],
            frame_ids: vec![i64::from(i) + 1; 2],
            frame_ids_abs: None,
            chunk_serial_data: None,
            serial_msgs: None,
            skipped: vec![false; 2],
            sync_wait_cycles: 0,
            sync_bottleneck_cameras: Vec::new(),
            queue_depths: vec![1, 2],
            frame_id_cross_delta: vec![0, 0],
            seg_tag: SegTag(seg),
        }
    }

    struct Rig {
        dir: tempfile::TempDir,
        live: Arc<TestLive>,
        console: Arc<CaptureConsole>,
        sched: TestSched,
    }

    impl Rig {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
                live: TestLive::new(SERIALS.len()),
                console: Arc::new(CaptureConsole::new()),
                sched: TestSched::default(),
            }
        }

        fn config(&self) -> SidecarConfig {
            let mut config =
                SidecarConfig::no_config("trial_0", SERIALS.iter().map(|s| (*s).into()).collect());
            config.base_dir = Some(self.dir.path().to_owned());
            config
        }

        fn writer_with(&self, config: SidecarConfig) -> Writer {
            let names = |seg: SegTag| Some(format!("trial_{}", seg.0));
            Writer::new(
                config,
                Arc::new(names),
                self.live.clone(),
                self.console.clone(),
            )
        }

        fn writer(&self) -> Writer {
            self.writer_with(self.config())
        }

        fn read(&self, name: &str) -> String {
            std::fs::read_to_string(self.dir.path().join(name)).unwrap()
        }

        fn json_files(&self) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(self.dir.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    const HEAD: &str = "{\"real_times\": [\"2026-07-16 14:30:00.000\"], \
        \"timestamps\": [[84740000000000, 84740000001500]], \"frame_id\": [[1, 1]], ";
    const FIXED: &str = "\"serials\": [\"111\", \"222\"], \"camera_config_hash\": null, \
        \"camera_info\": [\"111\", \"222\"], \"meta_info\": \"No Config\", \"system_info\": {}, \
        \"exposure_times\": [15000, 15000], \"frame_rates_requested\": [30, 30], \
        \"frame_rates_binning\": [30, 30], \"diagnostics_version\": 2, ";
    const ZERO_COUNTERS: &str = "{\"incomplete_frames\": 0, \"exceptions\": 0, \
        \"image_none\": 0, \"bad_frames\": 0, \"total_acquired\": 0, \"frame_id_gaps\": 0}";

    fn summary() -> String {
        format!("\"camera_error_summary\": {{\"111\": {ZERO_COUNTERS}, \"222\": {ZERO_COUNTERS}}}")
    }

    // ----- document shape -----

    #[test]
    fn clean_single_row_file_is_compacted_and_has_one_record() {
        let rig = Rig::new();
        let mut writer = rig.writer();
        writer.push_row(&rig.sched, &row(0, 0));
        let outcome = writer.finish(&rig.sched);

        assert_eq!(outcome.error, None);
        assert_eq!(rig.json_files(), ["trial_0.json"]);
        let expected = format!(
            "{HEAD}\"queue_depths\": [{{\"111\": 1, \"222\": 2}}], {FIXED}{}, \
             \"frame_skip_events\": [], \"ptp_jump_events\": []}}\n",
            summary()
        );
        assert_eq!(rig.read("trial_0.json"), expected);

        assert_eq!(outcome.files.len(), 1);
        let file = &outcome.files[0];
        assert_eq!(file.rows, 1);
        assert_eq!(file.record.filename, "trial_0");
        assert_eq!(file.record.recording_timestamp, time(0));
        assert_eq!(file.record.duration.to_bits(), 0f64.to_bits());
        assert_eq!(file.record.frame_skip_count, 0);
        assert_eq!(
            file.timespread,
            Timespread::Ms(file.record.timestamp_spread)
        );
        assert_eq!(outcome.records(), vec![file.record.clone()]);
        assert_eq!(
            (outcome.rows, outcome.rows_discarded, outcome.truncated),
            (1, 0, false)
        );
    }

    #[test]
    fn compaction_keeps_each_list_that_has_content() {
        let rig = Rig::new();
        let mut writer = rig.writer();
        let mut r = row(0, 0);
        r.sync_wait_cycles = 3;
        r.sync_bottleneck_cameras = vec![1];
        r.frame_id_cross_delta = vec![0, 2];
        writer.push_row(&rig.sched, &r);
        writer.finish(&rig.sched);
        let expected = format!(
            "{HEAD}\"sync_wait_cycles\": [3], \"queue_depths\": [{{\"111\": 1, \"222\": 2}}], \
             \"frame_id_cross_delta\": [{{\"111\": 0, \"222\": 2}}], \
             \"sync_bottleneck_cameras\": [[\"222\"]], {FIXED}{}, \
             \"frame_skip_events\": [], \"ptp_jump_events\": []}}\n",
            summary()
        );
        assert_eq!(rig.read("trial_0.json"), expected);
    }

    #[test]
    fn empty_diagnostics_lists_keep_only_queue_depths_and_cross_delta() {
        // Appendix A.3: an empty `frame_id_cross_delta` is kept, the other two
        // are deleted, `queue_depths` is never deleted.
        let rig = Rig::new();
        let mut writer = rig.writer();
        writer.push_row_without_diagnostics(&rig.sched, &row(0, 0));
        writer.finish(&rig.sched);
        let expected = format!(
            "{HEAD}\"queue_depths\": [], \"frame_id_cross_delta\": [], {FIXED}{}, \
             \"frame_skip_events\": [], \"ptp_jump_events\": []}}\n",
            summary()
        );
        assert_eq!(rig.read("trial_0.json"), expected);
    }

    #[test]
    fn chunk_and_serial_keys_follow_the_row_lists() {
        let rig = Rig::new();
        let mut config = rig.config();
        config.chunk_data = true;
        config.serial_enabled = true;
        let mut writer = rig.writer_with(config);
        let mut r = row(0, 0);
        r.frame_ids_abs = Some(vec![7, 8]);
        r.chunk_serial_data = Some(vec![130, -1]);
        r.serial_msgs = Some(vec![
            SerialMsg::new("\u{2}\u{1}\u{0}\u{0}\u{0}").unwrap(),
            SerialMsg::EMPTY,
        ]);
        writer.push_row(&rig.sched, &r);
        writer.finish(&rig.sched);
        let text = rig.read("trial_0.json");
        assert!(
            text.contains(
                "\"queue_depths\": [{\"111\": 1, \"222\": 2}], \"frame_id_abs\": [[7, 8]], \
                 \"chunk_serial_data\": [[130, -1]], \
                 \"serial_msg\": [[\"\\u0002\\u0001\\u0000\\u0000\\u0000\", []]], \"serials\": "
            ),
            "{text}"
        );
    }

    #[test]
    fn config_values_and_start_keys_are_written_in_python_order() {
        let rig = Rig::new();
        let mut config = rig.config();
        config.camera_config_hash = Some("70fa5e403b".into());
        config.camera_info = PyValue::dict([(111i64, PyValue::dict([("lens", "6mm")]))]);
        config.meta_info = PyValue::dict([
            ("system", PyValue::str("Caf\u{e9}")),
            ("gain", PyValue::Float(f64::NAN)),
        ]);
        config.ptp_offset_start = Some(PyValue::dict([("111", 0i64), ("222", -8i64)]));
        config.camera_temperature_start = Some(PyValue::dict([("111", 49.5f64)]));
        {
            let mut live = rig.live.0.lock();
            live.late.push((
                LateKey::CameraTemperatureEnd,
                PyValue::dict([("111", 51.0f64)]),
            ));
            live.late.push((
                LateKey::CameraStreamStats,
                PyValue::dict([("111", PyValue::Dict(vec![]))]),
            ));
            live.late
                .push((LateKey::PtpOffsetEnd, PyValue::dict([("111", 4i64)])));
        }
        let mut writer = rig.writer_with(config);
        writer.push_row(&rig.sched, &row(0, 0));
        let outcome = writer.finish(&rig.sched);
        assert_eq!(outcome.error, None);
        let text = rig.read("trial_0.json");
        let tail = text.split_once("\"camera_config_hash\": ").unwrap().1;
        let expected = format!(
            "\"70fa5e403b\", \"camera_info\": {{\"111\": {{\"lens\": \"6mm\"}}}}, \
             \"meta_info\": {{\"system\": \"Caf\\u00e9\", \"gain\": NaN}}, \"system_info\": {{}}, \
             \"exposure_times\": [15000, 15000], \"frame_rates_requested\": [30, 30], \
             \"frame_rates_binning\": [30, 30], \"diagnostics_version\": 2, {}, \
             \"camera_stream_stats\": {{\"111\": {{}}}}, \"ptp_offset_start\": {{\"111\": 0, \"222\": -8}}, \
             \"ptp_offset_end\": {{\"111\": 4}}, \"camera_temperature_start\": {{\"111\": 49.5}}, \
             \"camera_temperature_end\": {{\"111\": 51.0}}, \"frame_skip_events\": [], \
             \"ptp_jump_events\": []}}\n",
            summary()
        );
        assert_eq!(tail, expected);
        // The seam saw the teardown keys in emission order.
        assert_eq!(
            rig.sched.live_configs.lock()[0].1.present,
            [
                LateKey::CameraStreamStats,
                LateKey::PtpOffsetEnd,
                LateKey::CameraTemperatureEnd
            ]
        );
    }

    #[test]
    fn real_times_are_cut_to_milliseconds_like_strftime() {
        let cases = [
            NaiveDate::from_ymd_opt(2026, 1, 2)
                .unwrap()
                .and_hms_micro_opt(3, 4, 5, 999_999)
                .unwrap(),
            NaiveDate::from_ymd_opt(999, 12, 31)
                .unwrap()
                .and_hms_micro_opt(23, 59, 59, 1_499)
                .unwrap(),
            NaiveDate::from_ymd_opt(2026, 7, 16)
                .unwrap()
                .and_hms_opt(0, 0, 0)
                .unwrap(),
        ];
        for time in cases {
            let mut mine = String::new();
            real_time_text(&mut mine, &time);
            let python =
                pycompat::isoformat::strftime(&time, "%Y-%m-%d %H:%M:%S.%f").expect("supported");
            assert_eq!(mine, python[..python.len() - 3]);
        }
    }

    #[test]
    fn duration_is_the_microsecond_difference_divided_like_python() {
        let first = time(0);
        // 1 day, 1 s and 1 microsecond later.
        let last = first + chrono::Duration::microseconds(86_401_000_001);
        assert_eq!(
            duration_seconds(&first, &last).to_bits(),
            86_401.000_001_f64.to_bits()
        );
        assert_eq!(
            duration_seconds(&last, &first).to_bits(),
            (-86_401.000_001_f64).to_bits()
        );
    }

    // ----- rollover and live state (K8) -----

    #[test]
    fn rollover_files_serialize_the_live_state_at_their_write() {
        let rig = Rig::new();
        let skip = |frame_idx, cam| FrameSkipEvent {
            frame_idx,
            cam: CamIdx(cam),
            expected_frame_id: 5,
            actual_frame_id: 7,
            gap_size: 2,
            recovered: true,
        };
        let mut writer = rig.writer();
        writer.push_row(&rig.sched, &row(0, 0));
        writer.push_row(&rig.sched, &row(1, 0));
        {
            let mut live = rig.live.0.lock();
            live.counters[1].total_acquired = 9;
            live.skips.push(skip(4, 1));
            live.jumps.push(PtpJumpEvent {
                cam: CamIdx(0),
                frame_idx: 1,
                jump_ms: -12.345,
                direction: JumpDirection::Backward,
            });
        }
        // The rollover row: file 0 is written now, with one skip event.
        writer.push_row(&rig.sched, &row(2, 1));
        assert_eq!(writer.files().len(), 1);
        {
            let mut live = rig.live.0.lock();
            live.skips.push(skip(6, 0));
            live.late
                .push((LateKey::CameraStreamStats, PyValue::dict([("111", 1i64)])));
        }
        let outcome = writer.finish(&rig.sched);
        assert_eq!(outcome.error, None);
        assert_eq!(rig.json_files(), ["trial_0.json", "trial_1.json"]);

        let first = rig.read("trial_0.json");
        assert!(first.contains("\"total_acquired\": 9"));
        assert!(!first.contains("camera_stream_stats"));
        assert!(first.ends_with(
            "\"frame_skip_events\": [{\"frame_idx\": 4, \"camera_serial\": \"222\", \
             \"expected_frame_id\": 5, \"actual_frame_id\": 7, \"gap_size\": 2, \
             \"recovered\": true}], \"ptp_jump_events\": [{\"camera_serial\": \"111\", \
             \"frame_idx\": 1, \"jump_ms\": -12.345, \"direction\": \"backward\"}]}\n"
        ));
        let second = rig.read("trial_1.json");
        assert!(second.contains("\"camera_stream_stats\": {\"111\": 1}"));
        assert!(second.contains("\"frame_idx\": 6, \"camera_serial\": \"111\""));
        assert!(
            second.contains("\"frame_id\": [[3, 3]]"),
            "the rollover row starts file 1"
        );

        let counts: Vec<i64> = outcome
            .files
            .iter()
            .map(|f| f.record.frame_skip_count)
            .collect();
        assert_eq!(counts, [1, 2]);
        assert_eq!(outcome.files[0].rows, 2);
        assert_eq!(
            outcome.files[0].record.duration.to_bits(),
            0.034f64.to_bits()
        );
        assert_eq!(outcome.files[1].record.recording_timestamp, time(68));

        let console = rig.console.lines();
        assert!(console.contains(&"  PTP timestamp jumps detected (1):".to_owned()));
        assert!(console.contains(&"    Camera 111: frame 1, backward -12.3ms".to_owned()));
        assert!(console.contains(&"  Frame skips detected (2):".to_owned()));
        assert!(console.contains(&"    Camera 111: frame 6, gap=2 (recovered)".to_owned()));
    }

    #[test]
    fn record_count_is_a_second_read_after_the_dump() {
        struct GrowAfterDump<'a>(&'a TestLive);
        impl WriterSched for GrowAfterDump<'_> {
            fn json_get(&self, _: Duration) -> Option<JsonItem> {
                None
            }
            fn live_config(&self, _: u32, live: LiveConfig) -> LiveConfig {
                // Another thread appends between `json.dump` and the print.
                self.0 .0.lock().skips.push(FrameSkipEvent {
                    frame_idx: 1,
                    cam: CamIdx(0),
                    expected_frame_id: 2,
                    actual_frame_id: 1,
                    gap_size: -1,
                    recovered: false,
                });
                live
            }
            fn record_counts(&self, _: u32, live: RecordCounts) -> RecordCounts {
                live
            }
        }
        let rig = Rig::new();
        let sched = GrowAfterDump(&rig.live);
        let mut writer = rig.writer();
        writer.push_row(&sched, &row(0, 0));
        let outcome = writer.finish(&sched);
        assert!(rig
            .read("trial_0.json")
            .contains("\"frame_skip_events\": []"));
        assert_eq!(outcome.files[0].record.frame_skip_count, 1);
        assert!(rig
            .console
            .lines()
            .contains(&"    Camera 111: frame 1, gap=-1 (NOT recovered)".to_owned()));
    }

    #[test]
    fn replayed_progress_points_cut_the_live_state() {
        // The writer is replayed after teardown: the live state holds
        // everything, the trace says what the file contained.
        let rig = Rig::new();
        {
            let mut live = rig.live.0.lock();
            live.counters[0].total_acquired = 50;
            for i in 0..3 {
                live.skips.push(FrameSkipEvent {
                    frame_idx: i,
                    cam: CamIdx(0),
                    expected_frame_id: 1,
                    actual_frame_id: 2,
                    gap_size: 1,
                    recovered: true,
                });
            }
            live.late
                .push((LateKey::CameraStreamStats, PyValue::dict([("111", 1i64)])));
            live.late
                .push((LateKey::PtpOffsetEnd, PyValue::dict([("111", 2i64)])));
        }
        let mut recorded = vec![ErrorCounters::default(); 2];
        recorded[0].total_acquired = 17;
        *rig.sched.replay_config.lock() = Some(LiveConfig {
            present: vec![LateKey::PtpOffsetEnd],
            frame_skip_events: 1,
            ptp_jump_events: 0,
            camera_error_counters: recorded,
        });
        *rig.sched.replay_counts.lock() = Some(RecordCounts {
            frame_skip_events: 2,
            ptp_jump_events: 0,
        });

        let mut writer = rig.writer();
        writer.push_row(&rig.sched, &row(0, 0));
        let outcome = writer.finish(&rig.sched);
        assert_eq!(outcome.error, None);
        let text = rig.read("trial_0.json");
        assert!(text.contains("\"total_acquired\": 17"));
        assert!(!text.contains("camera_stream_stats"));
        assert!(text.contains("\"ptp_offset_end\": {\"111\": 2}"));
        assert_eq!(text.matches("\"gap_size\"").count(), 1);
        assert_eq!(outcome.files[0].record.frame_skip_count, 2);
        assert!(rig
            .console
            .lines()
            .contains(&"  Frame skips detected (2):".to_owned()));
    }

    #[test]
    fn a_trace_ahead_of_the_live_state_is_a_divergence_error() {
        let rig = Rig::new();
        *rig.sched.replay_config.lock() = Some(LiveConfig {
            present: vec![LateKey::SystemSnapshots],
            frame_skip_events: 0,
            ptp_jump_events: 0,
            camera_error_counters: vec![ErrorCounters::default(); 2],
        });
        let mut writer = rig.writer();
        writer.push_row(&rig.sched, &row(0, 0));
        let outcome = writer.finish(&rig.sched);
        assert!(
            matches!(&outcome.error, Some(SidecarError::ReplayAhead { file_index: 0, what }) if what.contains("system_snapshots")),
            "{:?}",
            outcome.error
        );
        assert!(rig.json_files().is_empty());
    }

    #[test]
    fn rollover_is_decided_by_name_not_by_tag() {
        let rig = Rig::new();
        // Tags 0 and 1 share a name; tag 2 is a new file.
        let names = |seg: SegTag| {
            Some(if seg.0 < 2 {
                "a".to_owned()
            } else {
                "b".to_owned()
            })
        };
        let mut config = rig.config();
        config.json_file = "a".into();
        let mut writer = Writer::new(
            config,
            Arc::new(names),
            rig.live.clone(),
            rig.console.clone(),
        );
        for (i, seg) in [0, 1, 1, 2].into_iter().enumerate() {
            writer.push_row(&rig.sched, &row(i as u32, seg));
        }
        let outcome = writer.finish(&rig.sched);
        let rows: Vec<(String, usize)> = outcome
            .files
            .iter()
            .map(|f| (f.record.filename.clone(), f.rows))
            .collect();
        assert_eq!(rows, [("a".to_owned(), 3), ("b".to_owned(), 1)]);
    }

    // ----- DV1 and the other liveness rules -----

    #[test]
    fn zero_rows_write_nothing_and_do_not_fail() {
        // K37: Python raises UnboundLocalError and teardown hangs (DV1).
        let rig = Rig::new();
        let outcome = rig.writer().finish(&rig.sched);
        assert_eq!(outcome, WriterOutcome::default());
        assert!(rig.json_files().is_empty());
        assert!(
            rig.sched.live_configs.lock().is_empty(),
            "the live state is not even read"
        );
        assert!(rig.console.lines().is_empty());
    }

    #[test]
    fn first_row_of_another_segment_writes_no_empty_file() {
        let rig = Rig::new();
        let mut writer = rig.writer();
        writer.push_row(&rig.sched, &row(0, 3));
        let outcome = writer.finish(&rig.sched);
        assert_eq!(outcome.error, None);
        assert_eq!(rig.json_files(), ["trial_3.json"]);
        assert_eq!(outcome.files.len(), 1);
    }

    #[test]
    fn unknown_segment_and_bad_rows_stop_the_writer() {
        let rig = Rig::new();
        let names = |seg: SegTag| (seg.0 == 0).then(|| "trial_0".to_owned());
        let mut writer = Writer::new(
            rig.config(),
            Arc::new(names),
            rig.live.clone(),
            rig.console.clone(),
        );
        writer.push_row(&rig.sched, &row(0, 0));
        writer.push_row(&rig.sched, &row(1, 9));
        assert_eq!(
            writer.error(),
            Some(&SidecarError::UnknownSegment(SegTag(9)))
        );
        writer.push_row(&rig.sched, &row(2, 0));
        let outcome = writer.finish(&rig.sched);
        assert_eq!((outcome.rows, outcome.rows_discarded), (3, 3));
        assert!(rig.json_files().is_empty());
        assert_eq!(
            outcome.error.unwrap().python_exception_type(),
            "RuntimeError"
        );

        let mut writer = rig.writer();
        let mut short = row(0, 0);
        short.timestamps.pop();
        writer.push_row(&rig.sched, &short);
        assert!(matches!(
            writer.error(),
            Some(SidecarError::RowShape { row: 0, .. })
        ));

        let mut config = rig.config();
        config.chunk_data = true;
        let mut writer = rig.writer_with(config);
        writer.push_row(&rig.sched, &row(0, 0));
        assert!(matches!(
            writer.error(),
            Some(SidecarError::RowShape { row: 0, .. })
        ));
    }

    #[test]
    fn an_event_for_a_missing_camera_is_an_error_not_a_panic() {
        let rig = Rig::new();
        rig.live.0.lock().jumps.push(PtpJumpEvent {
            cam: CamIdx(2),
            frame_idx: 0,
            jump_ms: 1.0,
            direction: JumpDirection::Forward,
        });
        let mut writer = rig.writer();
        writer.push_row(&rig.sched, &row(0, 0));
        let outcome = writer.finish(&rig.sched);
        assert_eq!(outcome.error, Some(SidecarError::UnknownCamera(CamIdx(2))));
    }

    // ----- DV19 / D16: I/O failure -----

    #[test]
    fn missing_directory_is_file_not_found_with_pythons_text() {
        let rig = Rig::new();
        let mut config = rig.config();
        config.json_file = "gone/trial_0".into();
        let names = |seg: SegTag| Some(format!("gone/trial_{}", seg.0));
        let mut writer = Writer::new(
            config,
            Arc::new(names),
            rig.live.clone(),
            rig.console.clone(),
        );
        writer.push_row(&rig.sched, &row(0, 0));
        writer.push_row(&rig.sched, &row(1, 0));
        let outcome = writer.finish(&rig.sched);

        let err = outcome.error.clone().expect("the open fails");
        assert_eq!(err.python_exception_type(), "FileNotFoundError");
        assert_eq!(
            err.python_message(),
            "[Errno 2] No such file or directory: 'gone/trial_0.json'"
        );
        let engine = err.to_engine_error();
        assert!(engine.is_type("FileNotFoundError"));
        assert_eq!(engine.to_string(), err.python_message());
        assert!(outcome.files.is_empty());
        assert_eq!((outcome.rows, outcome.rows_discarded), (2, 2));
        assert!(
            rig.console.lines().is_empty(),
            "nothing is printed for a file that failed"
        );
    }

    #[test]
    fn records_before_the_error_are_kept_and_later_rows_are_drained() {
        let rig = Rig::new();
        // Segment 1 lives in a directory that does not exist.
        let names = |seg: SegTag| {
            Some(if seg.0 == 1 {
                "gone/trial_1".to_owned()
            } else {
                format!("trial_{}", seg.0)
            })
        };
        let writer = Writer::new(
            rig.config(),
            Arc::new(names),
            rig.live.clone(),
            rig.console.clone(),
        );
        {
            let mut items = rig.sched.items.lock();
            for (i, seg) in [0, 0, 1, 1, 2, 2].into_iter().enumerate() {
                items.push_back(Some(JsonItem::Row(Box::new(row(i as u32, seg)))));
            }
            items.push_back(None); // a poll timeout
            items.push_back(Some(JsonItem::End));
        }
        let outcome = writer.run(&rig.sched, &HardAbort::new());

        assert_eq!(
            rig.json_files(),
            ["trial_0.json"],
            "no sidecar after the first error"
        );
        assert_eq!(outcome.files.len(), 1);
        assert_eq!(outcome.records()[0].filename, "trial_0");
        assert!(matches!(
            outcome.error,
            Some(SidecarError::Io {
                stage: IoStage::Open,
                errno: Some(libc::ENOENT),
                ..
            })
        ));
        // Rows 2 and 3 were collected for the failed file; row 4 hit the
        // error; row 5 was drained.
        assert_eq!((outcome.rows, outcome.rows_discarded), (6, 4));
        assert!(
            rig.sched.items.lock().is_empty(),
            "the channel was drained to the end marker"
        );
    }

    #[test]
    fn not_a_directory_and_no_space_map_to_pythons_exceptions() {
        let rig = Rig::new();
        std::fs::write(rig.dir.path().join("plain"), b"x").unwrap();
        let mut config = rig.config();
        config.json_file = "plain/trial".into();
        let names = |_: SegTag| Some("plain/trial".to_owned());
        let mut writer = Writer::new(
            config,
            Arc::new(names),
            rig.live.clone(),
            rig.console.clone(),
        );
        writer.push_row(&rig.sched, &row(0, 0));
        let err = writer.finish(&rig.sched).error.expect("ENOTDIR");
        assert_eq!(err.python_exception_type(), "NotADirectoryError");
        assert_eq!(
            err.python_message(),
            "[Errno 20] Not a directory: 'plain/trial.json'"
        );

        // ENOSPC arrives from the write, so Python's message has no path.
        if std::path::Path::new("/dev/full").exists() {
            std::os::unix::fs::symlink("/dev/full", rig.dir.path().join("full.json")).unwrap();
            let mut config = rig.config();
            config.json_file = "full".into();
            let names = |_: SegTag| Some("full".to_owned());
            let mut writer = Writer::new(
                config,
                Arc::new(names),
                rig.live.clone(),
                rig.console.clone(),
            );
            writer.push_row(&rig.sched, &row(0, 0));
            let err = writer.finish(&rig.sched).error.expect("ENOSPC");
            assert!(
                matches!(
                    err,
                    SidecarError::Io {
                        stage: IoStage::Write,
                        ..
                    }
                ),
                "{err:?}"
            );
            assert_eq!(err.python_exception_type(), "OSError");
            assert_eq!(err.python_message(), "[Errno 28] No space left on device");
        }
    }

    #[test]
    fn errno_mapping_follows_pep_3151() {
        let exception = |code| {
            SidecarError::io(IoStage::Open, "x.json", &io::Error::from_raw_os_error(code))
                .python_exception_type()
        };
        assert_eq!(exception(libc::ENOENT), "FileNotFoundError");
        assert_eq!(exception(libc::EACCES), "PermissionError");
        assert_eq!(exception(libc::EPERM), "PermissionError");
        assert_eq!(exception(libc::ENOTDIR), "NotADirectoryError");
        assert_eq!(exception(libc::EISDIR), "IsADirectoryError");
        assert_eq!(exception(libc::ENOSPC), "OSError");
        assert_eq!(exception(libc::EROFS), "OSError");
        let denied = SidecarError::io(
            IoStage::Open,
            "data/it's/t.json",
            &io::Error::from_raw_os_error(libc::EACCES),
        );
        assert_eq!(
            denied.python_message(),
            "[Errno 13] Permission denied: \"data/it's/t.json\""
        );
        let other = SidecarError::io(IoStage::Write, "x.json", &io::Error::other("short write"));
        assert_eq!(other.python_message(), "short write");
    }

    #[test]
    fn unserializable_config_value_is_reported_like_json_dump() {
        let rig = Rig::new();
        let mut config = rig.config();
        // A dict key that is a list: `json.dump` raises TypeError.
        config.meta_info = PyValue::Dict(vec![(PyValue::List(vec![]), PyValue::None)]);
        let mut writer = rig.writer_with(config);
        writer.push_row(&rig.sched, &row(0, 0));
        let outcome = writer.finish(&rig.sched);
        let err = outcome.error.expect("not serializable");
        assert!(matches!(err, SidecarError::Serialize(_)));
        assert_eq!(err.python_exception_type(), "TypeError");
        assert!(
            rig.json_files().is_empty(),
            "no partial file is left behind"
        );
    }

    // ----- the thread body -----

    #[test]
    fn hard_abort_finalizes_what_has_arrived() {
        let rig = Rig::new();
        rig.sched
            .items
            .lock()
            .push_back(Some(JsonItem::Row(Box::new(row(0, 0)))));
        let abort = HardAbort::new();
        abort.set();
        // After the row the queue is empty: every poll times out.
        let outcome = rig.writer().run(&rig.sched, &abort);
        assert!(outcome.truncated);
        assert_eq!(outcome.error, None);
        assert_eq!(outcome.files.len(), 1);
        assert_eq!(rig.json_files(), ["trial_0.json"]);
    }

    #[test]
    fn runs_on_its_own_thread_behind_the_live_sched() {
        // The real seam: a JSON channel inside `LiveSched`, the aligner side
        // putting rows while the writer thread consumes them.
        let rig = Rig::new();
        let sched = Arc::new(LiveSched::new(Arc::new(SystemClock)));
        sched.begin_trial(TrialSetup {
            cam_serials: SERIALS.iter().map(|s| (*s).to_owned()).collect(),
            meta: vec![MetaChannel::bounded(4), MetaChannel::bounded(4)],
            // Smaller than the row count: the producer has to wait for the writer.
            json: JsonChannel::bounded(2),
            recording: true,
            chunk_data: false,
            serial_enabled: false,
            buffer_mode: BufferMode::Parity,
            record: Some(Default::default()),
        });
        let writer = rig.writer();
        let abort = Arc::new(HardAbort::new());
        let handle = {
            let (sched, abort) = (sched.clone(), abort.clone());
            std::thread::spawn(move || writer.run(&*sched, &abort))
        };
        let put = |mut item: JsonItem| loop {
            match Sched::json_put(&*sched, item, Duration::from_millis(50)) {
                Ok(()) => break,
                Err(back) => item = back,
            }
        };
        for i in 0..25 {
            put(JsonItem::Row(Box::new(row(i, i / 10))));
        }
        put(JsonItem::End);
        let outcome = handle.join().expect("the writer thread does not panic");

        assert_eq!(outcome.error, None);
        assert_eq!(
            rig.json_files(),
            ["trial_0.json", "trial_1.json", "trial_2.json"]
        );
        let rows: Vec<usize> = outcome.files.iter().map(|f| f.rows).collect();
        assert_eq!(rows, [10, 10, 5]);
        assert_eq!(outcome.rows, 25);

        // The recorded trace holds the writer's observations in order.
        let trace = sched.end_trial().expect("the trial was recorded");
        let text = trace.to_json_string();
        assert_eq!(text.matches("\"live_config\"").count(), 3);
        assert_eq!(text.matches("\"record_counts\"").count(), 3);
        assert_eq!(text.matches("\"json_get\"").count(), 26);
    }
}
