//! Console output of the engine: the stdout lines operators read and grep, and
//! the throttled error print of the grab loop.
//!
//! Console text is **not** part of the output contract (plan §2 "Console
//! stdout"); the lines are reproduced because operators and scripts read them,
//! and each has a golden produced by evaluating the oracle's own `print` /
//! `tqdm.write` call (`tests/wp14/goldens/console_lines.jsonl`). The golden
//! generator fails if the oracle gains a print that has no formatter here.
//! Structured logs go to stderr through `tracing`, never through this module.
//!
//! * [`Console`] is where a line goes: [`StdoutConsole`] in the process,
//!   [`CaptureConsole`] in tests, [`NullConsole`] to discard.
//! * [`mod@line`] has one function per Python print site. The functions only
//!   format; the caller decides when to print.
//! * [`ThrottledPrinter`] is the per-grab-thread `throttled_print` closure
//!   (`fra:1745-1751`, plan B-36).
//! * [`pyfmt`] holds the few pieces of Python formatting the lines need
//!   (`repr` of strings and lists, `True`/`None`, `%.Nf`).
//!
//! The one print without a formatter is `print(self.camera_config)` in
//! `configure_cameras`: it is the `repr` of the whole parsed YAML value, which
//! the configure package owns.

use std::fmt;
use std::io::Write;

use parking_lot::Mutex;

/// A sink for console lines: Python's `print(text)` / `tqdm.write(text)`.
///
/// `text` has no line terminator; the sink adds `"\n"`. Implementations must
/// not block for long and must not panic: they are called from grab threads.
pub trait Console: Send + Sync {
    /// Write one line.
    fn line(&self, text: &str);
}

/// The process's stdout. Each line is written and flushed under the stdout
/// lock, so lines from different threads do not interleave. Write errors (a
/// closed pipe) are ignored: console output is best-effort.
#[derive(Debug, Clone, Copy, Default)]
pub struct StdoutConsole;

impl Console for StdoutConsole {
    fn line(&self, text: &str) {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{text}");
        let _ = out.flush();
    }
}

/// A console that discards everything.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullConsole;

impl Console for NullConsole {
    fn line(&self, _text: &str) {}
}

/// A console that records every line in order, for tests.
#[derive(Debug, Default)]
pub struct CaptureConsole {
    lines: Mutex<Vec<String>>,
}

impl CaptureConsole {
    /// An empty recorder.
    pub fn new() -> Self {
        Self::default()
    }

    /// The lines written so far, in order, without terminators.
    pub fn lines(&self) -> Vec<String> {
        self.lines.lock().clone()
    }

    /// Remove and return the lines written so far.
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.lines.lock())
    }

    /// The captured output as Python would have written it to stdout (every
    /// line followed by `"\n"`).
    pub fn stdout(&self) -> String {
        self.lines.lock().iter().flat_map(|line| [line.as_str(), "\n"]).collect()
    }
}

impl Console for CaptureConsole {
    fn line(&self, text: &str) {
        self.lines.lock().push(text.to_owned());
    }
}

// ---------------------------------------------------------------------------
// Throttled print
// ---------------------------------------------------------------------------

/// `error_print_interval`: a grab thread prints at most one line per error
/// type in this many seconds.
pub const ERROR_PRINT_INTERVAL_S: f64 = 5.0;

/// The keys of the grab loop's error counters that have a throttled print
/// (`camera_error_counters[serial]`, `fra:1740-1751`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorType {
    /// `incomplete_frames`: `IsIncomplete()` was true.
    IncompleteFrames,
    /// `exceptions`: `get_image()` or a frame read raised.
    Exceptions,
    /// `image_none`: the image reference was `None` (unreachable in practice).
    ImageNone,
    /// `bad_frames`: converting or publishing the frame raised.
    BadFrames,
}

impl ErrorType {
    /// All types, in the order the grab loop can meet them.
    pub const ALL: [Self; 4] =
        [Self::IncompleteFrames, Self::Exceptions, Self::ImageNone, Self::BadFrames];

    /// The counter key, which is also the throttle key.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IncompleteFrames => "incomplete_frames",
            Self::Exceptions => "exceptions",
            Self::ImageNone => "image_none",
            Self::BadFrames => "bad_frames",
        }
    }
}

/// The `throttled_print` closure of one grab thread:
///
/// ```python
/// last_error_print: dict[str, float] = {}
/// error_print_interval = 5.0
///
/// def throttled_print(error_type: str, msg: str) -> None:
///     now = time.monotonic()
///     if now - last_error_print.get(error_type, 0.0) >= error_print_interval:
///         count = error_counters.get(error_type, 0)
///         suffix = f" (x{count} total)" if count > 1 else ""
///         tqdm.write(f"{msg}{suffix}")
///         last_error_print[error_type] = now
/// ```
///
/// One instance per camera and per trial (Python creates the dict when the grab
/// function starts). The clock is passed in as Python's float, read by the
/// caller (`Sched::throttle_monotonic`), so the decision is bit-identical under
/// trace replay and testable with a virtual clock.
///
/// Replicated quirk: an error type that has not printed yet is compared with
/// `0.0`, not with "never". `time.monotonic()` counts from boot on Linux, so
/// nothing is printed while the host has been up for less than five seconds,
/// and with a virtual clock that starts at zero the first five seconds are
/// silent.
#[derive(Debug, Clone, Default)]
pub struct ThrottledPrinter {
    /// `last_error_print`, in first-print order.
    last: Vec<(String, f64)>,
}

impl ThrottledPrinter {
    /// A printer that has printed nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// The line `throttled_print(error_type, msg)` writes at time `now`, or
    /// `None` when the type printed less than [`ERROR_PRINT_INTERVAL_S`] ago.
    /// When a line is returned the type's reference time becomes `now`.
    ///
    /// `count` is `error_counters.get(error_type, 0)` (the caller increments
    /// the counter before the call, as Python does). It is read, and `msg` is
    /// formatted, only when the line is printed.
    pub fn poll(
        &mut self,
        error_type: &str,
        now: f64,
        count: impl FnOnce() -> u64,
        msg: impl fmt::Display,
    ) -> Option<String> {
        let slot = self.last.iter().position(|(key, _)| key == error_type);
        let last = slot.map_or(0.0, |i| self.last[i].1);
        if now - last < ERROR_PRINT_INTERVAL_S || (now - last).is_nan() {
            return None;
        }
        let count = count();
        let text = if count > 1 { format!("{msg} (x{count} total)") } else { msg.to_string() };
        match slot {
            Some(i) => self.last[i].1 = now,
            None => self.last.push((error_type.to_owned(), now)),
        }
        Some(text)
    }

    /// [`poll`](Self::poll), writing the line to `console`. Returns whether a
    /// line was written.
    pub fn print(
        &mut self,
        console: &dyn Console,
        error_type: ErrorType,
        now: f64,
        count: u64,
        msg: impl fmt::Display,
    ) -> bool {
        match self.poll(error_type.as_str(), now, || count, msg) {
            Some(text) => {
                console.line(&text);
                true
            }
            None => false,
        }
    }

    /// `last_error_print.get(error_type)`: when the type last printed.
    pub fn last_print(&self, error_type: &str) -> Option<f64> {
        self.last.iter().find(|(key, _)| key == error_type).map(|&(_, at)| at)
    }
}

// ---------------------------------------------------------------------------
// Python formatting helpers
// ---------------------------------------------------------------------------

/// The pieces of Python string formatting that console lines need.
pub mod pyfmt {
    use std::fmt::{self, Write as _};

    /// `str(True)` / `str(False)`.
    pub const fn py_bool(value: bool) -> &'static str {
        if value {
            "True"
        } else {
            "False"
        }
    }

    /// `str(x)` for an `int | None`.
    pub fn py_opt_int(value: Option<i64>) -> String {
        value.map_or_else(|| "None".to_owned(), |v| v.to_string())
    }

    /// `str(x)` / `repr(x)` for a float (they are the same).
    pub fn py_float(value: f64) -> String {
        pycompat::pyfloat::float_repr(value)
    }

    /// `f"{x:.{precision}f}"`, or `f"{x:+.{precision}f}"` with `plus`.
    ///
    /// Rust's fixed-precision formatting is correctly rounded like CPython's;
    /// only the spelling of the non-finite values differs.
    pub fn py_fixed(value: f64, precision: usize, plus: bool) -> String {
        if value.is_nan() {
            // Python ignores the sign bit of a NaN here.
            return if plus { "+nan" } else { "nan" }.to_owned();
        }
        if value.is_infinite() {
            return match (value > 0.0, plus) {
                (true, true) => "+inf",
                (true, false) => "inf",
                (false, _) => "-inf",
            }
            .to_owned();
        }
        if plus {
            format!("{value:+.precision$}")
        } else {
            format!("{value:.precision$}")
        }
    }

    /// `repr(s)` for a `str`.
    ///
    /// Exact for every string of code points up to `U+00FF`. Above that,
    /// CPython escapes the characters its Unicode database calls
    /// non-printable; this function has no such table and writes every
    /// character above `U+00FF` as it is, which is right for all printable
    /// text.
    pub fn py_str_repr(text: &str) -> String {
        let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
        let mut out = String::with_capacity(text.len() + 2);
        out.push(quote);
        for c in text.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '\t' => out.push_str("\\t"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                c if c == quote => {
                    out.push('\\');
                    out.push(c);
                }
                // C0 and C1 controls, DEL, NO-BREAK SPACE (Zs), SOFT HYPHEN (Cf).
                '\0'..='\x1f' | '\x7f'..='\u{a0}' | '\u{ad}' => {
                    let _ = write!(out, "\\x{:02x}", u32::from(c));
                }
                c => out.push(c),
            }
        }
        out.push(quote);
        out
    }

    /// An element of a Python list of camera identifiers: YAML `camera-info`
    /// keys are ints, serials read from cameras are strings.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum PyItem<'a> {
        /// An `int`.
        Int(i64),
        /// A `str`.
        Str(&'a str),
    }

    impl fmt::Display for PyItem<'_> {
        /// `repr(item)`.
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Int(value) => write!(f, "{value}"),
                Self::Str(text) => f.write_str(&py_str_repr(text)),
            }
        }
    }

    /// `repr(list)` given the `repr` of each element: `[a, b, c]`.
    pub fn py_list_repr<I>(items: I) -> String
    where
        I: IntoIterator,
        I::Item: fmt::Display,
    {
        let mut out = String::from("[");
        for (i, item) in items.into_iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{item}");
        }
        out.push(']');
        out
    }

    /// `repr` of a list of strings: `['FrameID', 'SerialData']`.
    pub fn py_str_list_repr<S: AsRef<str>>(items: &[S]) -> String {
        py_list_repr(items.iter().map(|s| py_str_repr(s.as_ref())))
    }
}

// ---------------------------------------------------------------------------
// The lines
// ---------------------------------------------------------------------------

/// One function per `print` / `tqdm.write` site of the Python engine, in
/// source order. Each returns the line without its terminator.
///
/// Arguments named `error` are `str(e)` of the exception Python formats.
/// Floats are formatted as Python's `repr`.
pub mod line {
    use super::pyfmt::{
        py_bool, py_fixed, py_float, py_list_repr, py_opt_int, py_str_repr, PyItem,
    };

    /// `requested_cameras` / `selected_cams`: a list of camera identifiers
    /// (with a config) or a camera count (without).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CameraSelection<'a> {
        /// A list; printed as its `repr`.
        Ids(&'a [PyItem<'a>]),
        /// A count.
        Count(i64),
    }

    impl std::fmt::Display for CameraSelection<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Ids(ids) => f.write_str(&py_list_repr(ids.iter())),
                Self::Count(count) => write!(f, "{count}"),
            }
        }
    }

    // ----- select_interface (fra:38-100) -----

    /// `print("Update cameras:", interface.UpdateCameras())`.
    pub fn update_cameras(changed: bool) -> String {
        format!("Update cameras: {}", py_bool(changed))
    }

    /// Config serials that are not on the interface (the text's "from are" is
    /// the oracle's).
    pub fn missing_camera_ids(invalid_ids: &[PyItem<'_>]) -> String {
        format!(
            "The following camera ID(s) from are missing: {} but continuing",
            py_list_repr(invalid_ids.iter())
        )
    }

    /// No config: the first `num_cams` cameras are used.
    pub fn no_config_selecting(num_cams: i64) -> String {
        format!("No config file passed. Selecting the first {num_cams} cameras in the list.")
    }

    // ----- init_camera (fra:357-486) -----

    /// `Initializing {serial}`.
    pub fn initializing(serial: &str) -> String {
        format!("Initializing {serial}")
    }

    /// `Flipping image for camera {serial}`.
    pub fn flipping_image(serial: &str) -> String {
        format!("Flipping image for camera {serial}")
    }

    /// An unknown `gpio-settings.line{line}` value (`line` is 0, 2 or 3).
    pub fn invalid_line_setting(line: u8, value: &str) -> String {
        format!("{value} is not valid for line{line}. Setting to 'Off'")
    }

    // ----- video writer (fra:488-606) -----

    /// `tqdm.write(f"Writing FPS: {acquisition_fps}")` when a segment opens.
    pub fn writing_fps(acquisition_fps: f64) -> String {
        format!("Writing FPS: {}", py_float(acquisition_fps))
    }

    /// The writer's last line. `fps` is `1 / mean(diff(timestamps)) * 1e9`,
    /// which is `nan` for fewer than two frames.
    pub fn finished_writing(serial: &str, fps: f64) -> String {
        format!("{serial}: Finished writing images. Final fps: {}", py_float(fps))
    }

    // ----- calculate_timespread_drift (fra:609-660) -----
    // `crate::timespread` produces these lines from its own report; the
    // formatters are here so that every print site has one golden-tested home.

    /// The spread is below 1e-6 s.
    pub fn timestamps_aligned() -> String {
        "Timestamps well aligned and clean".to_owned()
    }

    /// `Timestamps showed a maximum spread of {max_spread_ms} ms`.
    pub fn timestamps_max_spread(max_spread_ms: f64) -> String {
        format!("Timestamps showed a maximum spread of {} ms", py_float(max_spread_ms))
    }

    /// The outlier-camera line (`{filtered_ms:.3f}`).
    pub fn ptp_jump_outlier(serial: &str, filtered_ms: f64) -> String {
        format!(
            "  \u{21b3} Camera {serial} PTP jump detected. Excl. outlier: max spread {} ms",
            py_fixed(filtered_ms, 3, false)
        )
    }

    /// `Timestamp standard deviation {std_max - std_min} ms`.
    pub fn timestamp_std(std_max: f64, std_min: f64) -> String {
        format!("Timestamp standard deviation {} ms", py_float(std_max - std_min))
    }

    // ----- write_metadata_queue summaries (fra:699-719) -----

    /// One entry of `ptp_jump_events` as the summary prints it.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PtpJump<'a> {
        /// `camera_serial`.
        pub camera_serial: &'a str,
        /// `frame_idx`.
        pub frame_idx: i64,
        /// `direction`: `forward` or `backward`.
        pub direction: &'a str,
        /// `jump_ms` (printed as `{:+.1f}`).
        pub jump_ms: f64,
    }

    /// `_print_ptp_jump_summary`: nothing for an empty list, otherwise a
    /// header and one line per event.
    pub fn ptp_jump_summary(jumps: &[PtpJump<'_>]) -> Vec<String> {
        if jumps.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![format!("  PTP timestamp jumps detected ({}):", jumps.len())];
        lines.extend(jumps.iter().map(|jump| {
            format!(
                "    Camera {}: frame {}, {} {}ms",
                jump.camera_serial,
                jump.frame_idx,
                jump.direction,
                py_fixed(jump.jump_ms, 1, true)
            )
        }));
        lines
    }

    /// One entry of `frame_skip_events` as the summary prints it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct FrameSkip<'a> {
        /// `camera_serial`.
        pub camera_serial: &'a str,
        /// `frame_idx`.
        pub frame_idx: i64,
        /// `gap_size` (negative for a backwards frame id).
        pub gap_size: i64,
        /// `recovered`.
        pub recovered: bool,
    }

    /// `_print_trial_skips`: nothing for an empty list, otherwise a header and
    /// one line per event.
    pub fn frame_skip_summary(skips: &[FrameSkip<'_>]) -> Vec<String> {
        if skips.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![format!("  Frame skips detected ({}):", skips.len())];
        lines.extend(skips.iter().map(|skip| {
            format!(
                "    Camera {}: frame {}, gap={} ({})",
                skip.camera_serial,
                skip.frame_idx,
                skip.gap_size,
                if skip.recovered { "recovered" } else { "NOT recovered" }
            )
        }));
        lines
    }

    // ----- FlirRecorder core (fra:950-1104) -----

    /// `bump_config_hash`: `reason` is printed with `!r` (`None` or a quoted
    /// string); `new_hash` is `"?"` without a config.
    pub fn config_hash_bumped(reason: Option<&str>, new_hash: &str) -> String {
        let reason = reason.map_or_else(|| "None".to_owned(), py_str_repr);
        format!("[config_hash] bumped salt (reason={reason}); new hash={new_hash}")
    }

    /// `print("setting status: ", status)`: two spaces, as `print` joins its
    /// arguments with one more.
    pub fn setting_status(status: &str) -> String {
        format!("setting status:  {status}")
    }

    /// The diagnostics callback failed (B-3).
    pub fn diagnostics_callback_raised(serial: &str, code: &str, error: &str) -> String {
        format!("[diagnostics_callback] {serial}/{code} raised: {error}")
    }

    /// Registering the interface event handler failed.
    pub fn event_handler_register_failed(interface_id: &str, error: &str) -> String {
        format!("[event_handler] failed to register on {interface_id}: {error}")
    }

    /// Unregistering the interface event handler failed.
    pub fn event_handler_unregister_failed(error: &str) -> String {
        format!("[event_handler] failed to unregister: {error}")
    }

    /// `check_queue_sizes`: `print(name, q.qsize())`.
    pub fn queue_size(name: &str, size: usize) -> String {
        format!("{name} {size}")
    }

    // ----- configure (fra:1106-1284) -----

    /// PTP was not enabled on every camera.
    pub fn cameras_not_synchronized() -> String {
        "Cameras not synchronized. Enabling IEEE1588 (takes 10 seconds)".to_owned()
    }

    /// `Requested cameras: {requested_cameras}`.
    pub fn requested_cameras(requested: CameraSelection<'_>) -> String {
        format!("Requested cameras: {requested}")
    }

    /// The interface that was chosen.
    pub fn using_interface(index: usize, selected: CameraSelection<'_>, in_use: bool) -> String {
        format!("Using interface {index} with {selected} cameras. In use: {}", py_bool(in_use))
    }

    /// `chunk_data` is printed as a list `repr`.
    pub fn chunk_data_variables<S: AsRef<str>>(chunk_data: &[S]) -> String {
        format!(
            "Extracting the following variables from chunk data: {}",
            super::pyfmt::py_str_list_repr(chunk_data)
        )
    }

    // ----- start_acquisition (fra:1504-1690) -----

    /// `set_stop_frame`: `print("stop_frame", self.stop_frame)`.
    pub fn stop_frame(stop_frame: Option<i64>) -> String {
        format!("stop_frame {}", py_opt_int(stop_frame))
    }

    /// The hash a trial records under. `hash` is `None` without a config
    /// (printed as `None`; the metadata key always exists, so Python's `"?"`
    /// default is unreachable).
    pub fn trial_config_hash(hash: Option<&str>, salt_set: bool) -> String {
        format!(
            "[config_hash] trial recording under camera_config_hash={} (salt={})",
            hash.unwrap_or("None"),
            if salt_set { "set" } else { "empty" }
        )
    }

    /// The header of the per-camera rate lines.
    pub fn rates_header() -> String {
        "Acquisition, Resulting, Exposure, DeviceLinkThroughputLimit:".to_owned()
    }

    /// One camera's rates. The line ends with a space, as in the oracle.
    pub fn camera_rates(
        serial: &str,
        acquisition_frame_rate: f64,
        resulting_frame_rate: f64,
        exposure_time: f64,
        throughput_limit: i64,
    ) -> String {
        format!(
            "{serial}: {}, {}, {}, {throughput_limit} ",
            py_float(acquisition_frame_rate),
            py_float(resulting_frame_rate),
            py_float(exposure_time)
        )
    }

    /// `Frame Size: {Width} {Height}`.
    pub fn frame_size(width: i64, height: i64) -> String {
        format!("Frame Size: {width} {height}")
    }

    /// `{GevSCPSPacketSize}, {GevSCPD}`.
    pub fn packet_size(packet_size: i64, packet_delay: i64) -> String {
        format!("{packet_size}, {packet_delay}")
    }

    /// `print(c.SerialReceiveQueueCurrentCharacterCount)` (twice) and
    /// `print(c.SerialReceiveQueueMaxCharacterCount)` with `SerialOn`.
    pub fn serial_queue_count(count: i64) -> String {
        count.to_string()
    }

    // ----- grab loop (fra:1735-1988) -----

    /// A grab thread reached the stop frame.
    pub fn stopping_recording(serial: &str, frame_idx: i64, stop_frame: i64) -> String {
        format!("Stopping {serial} recording: {frame_idx},{stop_frame}")
    }

    /// A grab thread rolled over to a new segment name.
    pub fn starting_segment(frame_idx: i64, serial: &str, filename: &str) -> String {
        format!("{frame_idx} {serial}: Starting new video segment: {filename}")
    }

    /// Throttled as [`ErrorType::IncompleteFrames`](super::ErrorType).
    /// `description` is `GetImageStatusDescription(status)`.
    pub fn image_incomplete(serial: &str, description: &str) -> String {
        format!("{serial}: Image incomplete \u{2014} {description}")
    }

    /// A frame-id gap above 10 with skip recovery (`tqdm.write`, unthrottled).
    pub fn skip_gap_warning(serial: &str, gap: i64, prev_frame_id: i64, frame_id: i64) -> String {
        format!(
            "WARNING: {serial} frame skip gap={gap} (frame_id {prev_frame_id}\u{2192}{frame_id}), \
             inserting {gap} placeholders"
        )
    }

    /// Throttled as [`ErrorType::Exceptions`](super::ErrorType).
    pub fn failed_to_get_image(serial: &str, error: &str) -> String {
        format!("{serial}: Failed to get image \u{2014} {error}")
    }

    /// Throttled as [`ErrorType::ImageNone`](super::ErrorType).
    pub fn image_none(serial: &str) -> String {
        format!("{serial}: Image is None")
    }

    /// Throttled as [`ErrorType::BadFrames`](super::ErrorType).
    pub fn bad_frame(serial: &str, error: &str) -> String {
        format!("{serial}: Bad frame \u{2014} {error}")
    }

    // ----- aligner and end of trial (fra:1990-2172) -----

    /// The aligner saw `stop_recording` and sets the stop frame.
    pub fn setting_stop_frame() -> String {
        "setting stop frame".to_owned()
    }

    /// `print("cleaning_up", frame_idx, self.stop_frame, max_frames)`.
    pub fn cleaning_up(frame_idx: i64, stop_frame: i64, max_frames: i64) -> String {
        format!("cleaning_up {frame_idx} {stop_frame} {max_frames}")
    }

    /// The aligner leaves its loop.
    pub fn exiting_metadata_loop() -> String {
        "exiting metadata loop".to_owned()
    }

    /// The trial is over.
    pub fn finished_recording() -> String {
        "Finished recording".to_owned()
    }

    // ----- maintenance (fra:2288-2587) -----

    /// `restore_camera_defaults`: the throughput limit before `UserSetLoad`
    /// (`None` when the node is not readable).
    pub fn restore_defaults_before(serial: &str, before: Option<i64>) -> String {
        format!(
            "[restore_defaults] camera {serial} DeviceLinkThroughputLimit before: {}",
            py_opt_int(before)
        )
    }

    /// `UserSetLoad` ran.
    pub fn restore_defaults_executed(serial: &str) -> String {
        format!("[restore_defaults] camera {serial} UserSetLoad executed")
    }

    /// The throughput limit after `UserSetLoad`; the delta is `None` unless
    /// both readings exist.
    pub fn restore_defaults_after(serial: &str, before: Option<i64>, after: Option<i64>) -> String {
        let delta = before.zip(after).map(|(b, a)| a - b);
        format!(
            "[restore_defaults] camera {serial} DeviceLinkThroughputLimit after: {} (delta: {})",
            py_opt_int(after),
            py_opt_int(delta)
        )
    }

    /// `reset_cameras` starts.
    pub fn reopening_and_resetting() -> String {
        "Reopening and resetting".to_owned()
    }

    /// `Resetting {n_cams} cameras.`
    pub fn resetting_cameras(n_cams: usize) -> String {
        format!("Resetting {n_cams} cameras.")
    }

    /// One camera is being reset.
    pub fn opening_and_resetting(serial: &str) -> String {
        format!("Opening and resetting camera {serial}")
    }

    /// One camera failed to reset.
    pub fn reset_failed(serial: &str, error: &str) -> String {
        format!("  ! Failed to reset {serial}: {error}")
    }

    /// The summary after at least one failed reset.
    pub fn reset_failures_warning(failed: usize, n_cams: usize) -> String {
        format!(
            "WARNING: {failed} of {n_cams} cameras failed to reset. \
             Power-cycle those cameras manually if they remain unresponsive."
        )
    }

    /// `print("Closing camera", serial)`.
    pub fn closing_camera(serial: &str) -> String {
        format!("Closing camera {serial}")
    }

    /// `DeInit` failed during close.
    pub fn deinit_raised(serial: &str, error: &str) -> String {
        format!("DeInit on {serial} raised (continuing): {error}")
    }

    /// Closing the handle failed.
    pub fn close_raised(serial: &str, error: &str) -> String {
        format!("close on {serial} raised (continuing): {error}")
    }

    /// The system handle was released. The text keeps Python's wording, which
    /// operators know.
    pub fn pyspin_system_released() -> String {
        "PySpin system released".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::pyfmt::*;
    use super::*;
    use crate::clock::{Clock, ManualClock};
    use crate::sched::monotonic_py_float;
    use chrono::NaiveDate;
    use proptest::prelude::*;
    use std::time::Duration;

    fn clock_at(seconds: u64) -> ManualClock {
        let wall = NaiveDate::from_ymd_opt(2026, 12, 9).unwrap().and_hms_opt(12, 0, 0).unwrap();
        ManualClock::new(Duration::from_secs(seconds), wall, wall)
    }

    fn now(clock: &ManualClock) -> f64 {
        monotonic_py_float(u64::try_from(clock.monotonic().as_nanos()).unwrap())
    }

    #[test]
    fn throttle_prints_at_most_once_per_five_virtual_seconds_per_type() {
        let clock = clock_at(1_000);
        let console = CaptureConsole::new();
        let mut printer = ThrottledPrinter::new();
        let mut counts = [0_u64; 2];
        let mut printed_at = Vec::new();
        // An error every 100 ms for 12 s (Python sleeps 0.1 s after each).
        for _ in 0..120 {
            counts[0] += 1;
            if printer.print(&console, ErrorType::Exceptions, now(&clock), counts[0], "c: boom") {
                printed_at.push(clock.monotonic().as_millis() - 1_000_000);
            }
            clock.sleep(Duration::from_millis(100));
        }
        assert_eq!(printed_at, [0, 5_000, 10_000]);
        assert_eq!(console.lines(), ["c: boom", "c: boom (x51 total)", "c: boom (x101 total)"]);

        // Another type has its own timer and prints at once.
        counts[1] += 1;
        assert!(printer.print(&console, ErrorType::BadFrames, now(&clock), counts[1], "c: bad"));
        assert!(!printer.print(&console, ErrorType::BadFrames, now(&clock), 2, "c: bad"));
        assert_eq!(printer.last_print("bad_frames"), Some(1012.0));
        assert_eq!(printer.last_print("image_none"), None);
    }

    #[test]
    fn throttle_is_silent_for_the_first_five_seconds_of_the_clock() {
        let clock = clock_at(0);
        let console = CaptureConsole::new();
        let mut printer = ThrottledPrinter::new();
        let mut printed_at = Vec::new();
        for i in 0..80_u64 {
            if printer.print(&console, ErrorType::IncompleteFrames, now(&clock), i + 1, "m") {
                printed_at.push(clock.monotonic().as_millis());
            }
            clock.sleep(Duration::from_millis(100));
        }
        assert_eq!(printed_at, [5_000]);
        assert_eq!(console.lines(), ["m (x51 total)"]);
    }

    #[test]
    fn throttle_is_lazy_when_suppressed() {
        struct Loud;
        impl fmt::Display for Loud {
            fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
                panic!("the message must not be formatted when nothing is printed");
            }
        }
        let mut printer = ThrottledPrinter::new();
        assert_eq!(printer.poll("exceptions", 100.0, || 1, "x").as_deref(), Some("x"));
        assert_eq!(printer.poll("exceptions", 104.9, || panic!("count read"), Loud), None);
        assert_eq!(printer.poll("exceptions", f64::NAN, || panic!("count read"), Loud), None);
        // A suppressed call does not move the reference time.
        assert_eq!(printer.poll("exceptions", 105.0, || 2, "y").as_deref(), Some("y (x2 total)"));
    }

    #[test]
    fn error_type_keys_match_the_counter_names() {
        let keys: Vec<&str> = ErrorType::ALL.iter().map(|t| t.as_str()).collect();
        assert_eq!(keys, ["incomplete_frames", "exceptions", "image_none", "bad_frames"]);
    }

    #[test]
    fn capture_console_records_lines_and_stdout_text() {
        let console = CaptureConsole::new();
        let sink: &dyn Console = &console;
        sink.line(&line::setting_status("Idle"));
        sink.line("");
        assert_eq!(console.stdout(), "setting status:  Idle\n\n");
        assert_eq!(console.take(), ["setting status:  Idle", ""]);
        assert!(console.lines().is_empty());
        NullConsole.line("dropped");
    }

    #[test]
    fn str_repr_follows_cpython_quoting() {
        assert_eq!(py_str_repr("rig recalibrate"), "'rig recalibrate'");
        assert_eq!(py_str_repr("it's"), "\"it's\"");
        assert_eq!(py_str_repr("say \"hi\""), "'say \"hi\"'");
        assert_eq!(py_str_repr("both ' and \""), "'both \\' and \"'");
        assert_eq!(py_str_repr("a\\b\t\n\r\0\x1f\x7f"), "'a\\\\b\\t\\n\\r\\x00\\x1f\\x7f'");
        assert_eq!(py_str_repr("caf\u{e9}\u{a0}\u{ad}\u{80}"), "'caf\u{e9}\\xa0\\xad\\x80'");
        assert_eq!(py_str_repr(""), "''");
    }

    #[test]
    fn fixed_formatting_of_special_values() {
        assert_eq!(py_fixed(f64::NAN, 1, true), "+nan");
        assert_eq!(py_fixed(-f64::NAN, 3, false), "nan");
        assert_eq!(py_fixed(f64::INFINITY, 1, true), "+inf");
        assert_eq!(py_fixed(f64::NEG_INFINITY, 1, true), "-inf");
        assert_eq!(py_fixed(-0.04, 1, true), "-0.0");
        assert_eq!(py_fixed(0.0, 1, true), "+0.0");
        assert_eq!(py_fixed(0.25, 1, false), "0.2");
        assert_eq!(py_fixed(0.35, 1, false), "0.3");
        assert_eq!(py_fixed(2.5, 0, false), "2");
    }

    #[test]
    fn lists_and_selections() {
        let ids = [PyItem::Int(21_219_799), PyItem::Str("x'y")];
        assert_eq!(py_list_repr(ids.iter()), "[21219799, \"x'y\"]");
        assert_eq!(py_list_repr(std::iter::empty::<i64>()), "[]");
        assert_eq!(
            line::using_interface(1, line::CameraSelection::Count(2), true),
            "Using interface 1 with 2 cameras. In use: True"
        );
    }

    proptest! {
        /// Over any call sequence, two prints of one type are at least the
        /// interval apart, and a call that is at least the interval after the
        /// last print always prints.
        #[test]
        fn throttle_spacing(steps in proptest::collection::vec((0_usize..4, 0_u32..8_000), 1..200)) {
            let mut printer = ThrottledPrinter::new();
            let mut last = [0.0_f64; 4];
            let mut now = 0.0_f64;
            for (kind, advance_ms) in steps {
                now += f64::from(advance_ms) / 1000.0;
                let due = now - last[kind] >= ERROR_PRINT_INTERVAL_S;
                let printed = printer.poll(ErrorType::ALL[kind].as_str(), now, || 1, "m").is_some();
                prop_assert_eq!(printed, due);
                if printed {
                    last[kind] = now;
                }
            }
        }

        /// The repr of an ASCII string reads back to the string under Python's
        /// escape rules.
        #[test]
        fn ascii_repr_round_trips(text in "[\\x00-\\x7f]{0,40}") {
            let repr = py_str_repr(&text);
            let quote = repr.chars().next().unwrap();
            prop_assert!(quote == '\'' || quote == '"');
            prop_assert!(repr.ends_with(quote));
            let body = &repr[1..repr.len() - 1];
            let mut out = String::new();
            let mut chars = body.chars();
            while let Some(c) = chars.next() {
                if c != '\\' {
                    prop_assert!(c != quote && (' '..='~').contains(&c));
                    out.push(c);
                    continue;
                }
                match chars.next().unwrap() {
                    't' => out.push('\t'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    'x' => {
                        let hex: String = chars.by_ref().take(2).collect();
                        out.push(char::from(u8::from_str_radix(&hex, 16).unwrap()));
                    }
                    other => out.push(other),
                }
            }
            prop_assert_eq!(out, text);
        }
    }
}
