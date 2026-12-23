//! File naming (plan §6.1, E0): the trial base, the per-camera video and
//! sidecar names, and the rollover names of continuous acquisition.
//!
//! Ports, byte for byte:
//!
//! * the name split at the top of `start_acquisition` (`fra:1575-1581`):
//!   [`TrialNames::from_recording_path`];
//! * `FlirRecorder.update_filename` (`fra:1371-1397`): [`update_filename`],
//!   including Python's `round` (ties to even, quirk K11), CPython's lenient
//!   `strptime` and glibc's unpadded `%Y`;
//! * the trial base of `/new_trial` (`fa:1079-1081`): [`trial_base`];
//! * the session directory (`fa:848`): [`session_dir`].
//!
//! The only intended difference from Python is the video extension
//! ([`VIDEO_EXTENSION`]): `.mkv` instead of `.mp4`.
//!
//! # Quirks kept
//!
//! * **K11** The rollover step is `round(video_segment_len / fps)` seconds
//!   with ties to even: 15 frames at 30 fps is a 0 s step, so every segment of
//!   such a trial gets the same name.
//! * **K10** `fps` is the `AcquisitionFrameRate` of the last camera in sorted
//!   order; the caller passes it in.
//! * **K9** A placeholder on a segment boundary calls `update_filename` twice;
//!   this module is a pure function of the current name, so calling it twice
//!   skips a slot exactly as Python does.
//! * The date and time are re-parsed from the *current* name on every call, so
//!   the step accumulates on whole seconds, and a name that glibc's `%Y`
//!   formatted without padding (years below 1000) fails to parse on the next
//!   rollover.

use std::fmt;

use chrono::{Datelike, NaiveDate, NaiveDateTime, TimeDelta};
use pycompat::isoformat::{strftime, strptime, TimeFormatError};
use pycompat::pyround::{round_to_int, RoundError};

/// The `strptime`/`strftime` format of the timestamp in a trial name.
pub const NAME_TIME_FORMAT: &str = "%Y%m%d_%H%M%S";

/// The `strftime` format of a session directory (`fa:848`).
pub const SESSION_DATE_FORMAT: &str = "%Y%m%d";

/// The extension of a per-camera video file, without the dot. Python writes
/// `mp4`; this is the one intended naming difference (plan §6.1).
pub const VIDEO_EXTENSION: &str = "mkv";

/// The extension of the sidecar, without the dot.
pub const SIDECAR_EXTENSION: &str = "json";

/// `datetime.timedelta`'s limit on `days` (`MAX_DELTA_DAYS`).
const MAX_DELTA_DAYS: i64 = 999_999_999;

const SECONDS_PER_DAY: i64 = 86_400;

/// Why a name could not be produced. Python raises at the same step with the
/// exception class [`NamingError::python_exception`] names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NamingError {
    /// `ValueError` from `datetime.strptime`: the last two `_`-separated
    /// fields of the base name are not a `%Y%m%d_%H%M%S` timestamp.
    BadTimestamp(String),
    /// `ZeroDivisionError`: the frame rate is zero.
    ZeroFrameRate,
    /// `ValueError` (NaN) or `OverflowError` (infinity) from `round`.
    Round(RoundError),
    /// `OverflowError`: the step exceeds `timedelta`'s range, or the new date
    /// is outside years 1 to 9999.
    Overflow(String),
    /// The name contains something `pycompat` does not reproduce exactly
    /// (non-ASCII digits in the timestamp). Python may accept it; this port
    /// refuses rather than guessing a name.
    Unsupported(String),
}

impl NamingError {
    /// The class name of the Python exception. [`NamingError::Unsupported`]
    /// has no Python counterpart and reports `ValueError`, the class of the
    /// neighbouring `strptime` failures.
    #[must_use]
    pub fn python_exception(&self) -> &'static str {
        match self {
            NamingError::BadTimestamp(_) | NamingError::Unsupported(_) => "ValueError",
            NamingError::ZeroFrameRate => "ZeroDivisionError",
            NamingError::Round(error) => error.python_exception(),
            NamingError::Overflow(_) => "OverflowError",
        }
    }
}

impl fmt::Display for NamingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NamingError::BadTimestamp(message) | NamingError::Overflow(message) => {
                f.write_str(message)
            }
            NamingError::ZeroFrameRate => f.write_str("float division by zero"),
            NamingError::Round(error) => fmt::Display::fmt(error, f),
            NamingError::Unsupported(message) => {
                write!(f, "unsupported trial name timestamp: {message}")
            }
        }
    }
}

impl std::error::Error for NamingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NamingError::Round(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TimeFormatError> for NamingError {
    fn from(error: TimeFormatError) -> Self {
        match error {
            TimeFormatError::Invalid(message) => NamingError::BadTimestamp(message),
            TimeFormatError::Unsupported(message) => NamingError::Unsupported(message),
        }
    }
}

/// `os.path.join(a, b)` for two components on POSIX.
///
/// An absolute `b` replaces `a`; an empty `a` gives `b`; a separator is added
/// only when `a` does not already end with one.
#[must_use]
pub fn posix_join(a: &str, b: &str) -> String {
    if b.starts_with('/') {
        b.to_owned()
    } else if a.is_empty() || a.ends_with('/') {
        format!("{a}{b}")
    } else {
        format!("{a}/{b}")
    }
}

/// The name parts `start_acquisition` derives from `recording_path`
/// (`fra:1573-1581`). All splitting is on the characters `/` and `_`, exactly
/// as Python's `str.split` does it; no path normalization happens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrialNames {
    /// `self.video_base_file`: the trial base as passed in, e.g.
    /// `data/p123/20261209/trial_20261209_120000`.
    pub video_base_file: String,
    /// `self.video_base_name`: the text after the last `/`.
    pub video_base_name: String,
    /// `self.video_path`: the text before the last `/` (empty when there is
    /// none; a leading `/` alone also gives an empty path).
    pub video_path: String,
    /// `self.video_root`: the base name without its last two `_` fields
    /// (empty when the base name has fewer than three fields).
    pub video_root: String,
}

impl TrialNames {
    /// Split a trial base the way `start_acquisition` does.
    #[must_use]
    pub fn from_recording_path(recording_path: &str) -> Self {
        let (video_path, video_base_name) = match recording_path.rfind('/') {
            Some(slash) => (&recording_path[..slash], &recording_path[slash + 1..]),
            None => ("", recording_path),
        };
        // "_".join(name.split("_")[:-2]): drop the last two fields.
        let video_root = match video_base_name.rmatch_indices('_').nth(1) {
            Some((underscore, _)) => &video_base_name[..underscore],
            None => "",
        };
        Self {
            video_base_file: recording_path.to_owned(),
            video_base_name: video_base_name.to_owned(),
            video_path: video_path.to_owned(),
            video_root: video_root.to_owned(),
        }
    }

    /// `self.update_filename(current_filename)` for this trial; see
    /// [`update_filename`].
    ///
    /// # Errors
    ///
    /// As [`update_filename`].
    pub fn update_filename(
        &self,
        current_filename: &str,
        video_segment_len: i64,
        acquisition_frame_rate: f64,
    ) -> Result<String, NamingError> {
        update_filename(
            current_filename,
            &self.video_root,
            &self.video_path,
            video_segment_len,
            acquisition_frame_rate,
        )
    }
}

/// `FlirRecorder.update_filename` (`fra:1371-1397`): the name of the next
/// segment of a continuous trial.
///
/// The timestamp is read from the last two `_` fields of `current_filename`'s
/// base name, advanced by `round(video_segment_len / acquisition_frame_rate)`
/// seconds (ties to even, K11), and joined to `video_root` and `video_path`
/// (which come from the trial's first name, [`TrialNames`]).
///
/// `acquisition_frame_rate` is the camera's `AcquisitionFrameRate` float
/// (K10). `video_segment_len` is converted to a float as Python's `int /
/// float` does (correctly rounded), so the quotient has Python's bits.
///
/// # Errors
///
/// In Python's order of evaluation: [`NamingError::BadTimestamp`] when the
/// name does not end in a timestamp, [`NamingError::ZeroFrameRate`],
/// [`NamingError::Round`] for a NaN or infinite quotient, and
/// [`NamingError::Overflow`] when the step or the new date is out of range.
pub fn update_filename(
    current_filename: &str,
    video_root: &str,
    video_path: &str,
    video_segment_len: i64,
    acquisition_frame_rate: f64,
) -> Result<String, NamingError> {
    // base_name = current_filename.split("/")[-1]
    let base_name = current_filename.rsplit('/').next().unwrap_or(current_filename);
    // time_str = "_".join(base_name.split("_")[-2:])
    let time_str = match base_name.rmatch_indices('_').nth(1) {
        Some((underscore, _)) => &base_name[underscore + 1..],
        None => base_name,
    };
    let time = strptime(time_str, NAME_TIME_FORMAT)?;

    if acquisition_frame_rate == 0.0 {
        return Err(NamingError::ZeroFrameRate);
    }
    // `int / float`: the int is converted to the nearest double first.
    #[allow(clippy::cast_precision_loss)]
    let quotient = video_segment_len as f64 / acquisition_frame_rate;
    let step = round_to_int(quotient).map_err(NamingError::Round)?;

    let new_time = add_seconds(&time, step.to_i64())?;
    let new_time_str = strftime(&new_time, NAME_TIME_FORMAT)?;

    // "_".join([self.video_root, new_time_str])
    let new_filename = format!("{video_root}_{new_time_str}");
    Ok(posix_join(video_path, &new_filename))
}

/// `time + datetime.timedelta(seconds=seconds)` with Python's two range
/// checks. `None` is a step beyond `i64`, which is beyond `timedelta` too.
fn add_seconds(time: &NaiveDateTime, seconds: Option<i64>) -> Result<NaiveDateTime, NamingError> {
    let too_large = || {
        NamingError::Overflow(format!(
            "timedelta days out of range; must have magnitude <= {MAX_DELTA_DAYS}"
        ))
    };
    let seconds = seconds.ok_or_else(too_large)?;
    let days = seconds.div_euclid(SECONDS_PER_DAY);
    if days.abs() > MAX_DELTA_DAYS {
        return Err(NamingError::Overflow(format!(
            "days={days}; must have magnitude <= {MAX_DELTA_DAYS}"
        )));
    }
    let out_of_range = || NamingError::Overflow("date value out of range".to_owned());
    let delta = TimeDelta::try_seconds(seconds).ok_or_else(out_of_range)?;
    let new_time = time.checked_add_signed(delta).ok_or_else(out_of_range)?;
    // datetime.MINYEAR..=datetime.MAXYEAR
    if !(1..=9999).contains(&new_time.year()) {
        return Err(out_of_range());
    }
    Ok(new_time)
}

/// The trial base of `/new_trial` (`fa:1079-1081`):
/// `os.path.join(recording_dir, f"{recording_filename}_{now:%Y%m%d_%H%M%S}")`.
///
/// `now` is the server's local naive time at the HTTP request.
///
/// # Errors
///
/// [`NamingError::Unsupported`] cannot occur for [`NAME_TIME_FORMAT`]; the
/// result type only mirrors `strftime`.
pub fn trial_base(
    recording_dir: &str,
    recording_filename: &str,
    now: &NaiveDateTime,
) -> Result<String, NamingError> {
    let time_str = strftime(now, NAME_TIME_FORMAT)?;
    Ok(posix_join(recording_dir, &format!("{recording_filename}_{time_str}")))
}

/// The session directory (`fa:848`):
/// `os.path.join(RECORDING_BASE, subject_id, date.strftime("%Y%m%d"))`.
///
/// # Errors
///
/// As [`trial_base`].
pub fn session_dir(
    recording_base: &str,
    subject_id: &str,
    date: NaiveDate,
) -> Result<String, NamingError> {
    let midnight = date.and_hms_opt(0, 0, 0).unwrap_or_default();
    let date_str = strftime(&midnight, SESSION_DATE_FORMAT)?;
    Ok(posix_join(&posix_join(recording_base, subject_id), &date_str))
}

/// The video file of one camera for a segment base:
/// `{base_filename}.{serial}.mkv` (`fra:540`, with [`VIDEO_EXTENSION`]).
#[must_use]
pub fn video_file(base_filename: &str, serial: &str) -> String {
    format!("{base_filename}.{serial}.{VIDEO_EXTENSION}")
}

/// The sidecar of a segment base: `{base_filename}.json` (`fra:779`, `854`).
#[must_use]
pub fn sidecar_file(base_filename: &str) -> String {
    format!("{base_filename}.{SIDECAR_EXTENSION}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = "data/p123/20261209/trial_20261209_120000";

    #[test]
    fn splits_like_start_acquisition() {
        let names = TrialNames::from_recording_path(BASE);
        assert_eq!(names.video_base_file, BASE);
        assert_eq!(names.video_base_name, "trial_20261209_120000");
        assert_eq!(names.video_path, "data/p123/20261209");
        assert_eq!(names.video_root, "trial");

        let names = TrialNames::from_recording_path("my_long_name_20261209_120000");
        assert_eq!(names.video_path, "");
        assert_eq!(names.video_root, "my_long_name");

        // Fewer than three fields: the root is empty.
        assert_eq!(TrialNames::from_recording_path("a/20261209_120000").video_root, "");
        assert_eq!(TrialNames::from_recording_path("a/x").video_root, "");
        // "_20261209_120000".split("_")[:-2] == [""]
        assert_eq!(TrialNames::from_recording_path("a/_20261209_120000").video_root, "");
        // "/".join("/x".split("/")[:-1]) == ""
        assert_eq!(TrialNames::from_recording_path("/x_1_2").video_path, "");
        assert_eq!(TrialNames::from_recording_path("").video_base_name, "");
    }

    #[test]
    fn posix_join_matches_os_path_join() {
        assert_eq!(posix_join("a", "b"), "a/b");
        assert_eq!(posix_join("a/", "b"), "a/b");
        assert_eq!(posix_join("", "b"), "b");
        assert_eq!(posix_join("a", "/b"), "/b");
        assert_eq!(posix_join("a", ""), "a/");
        assert_eq!(posix_join("", ""), "");
    }

    #[test]
    fn rollover_step_is_round_half_even() {
        let names = TrialNames::from_recording_path(BASE);
        let next = |segment_len, fps| names.update_filename(BASE, segment_len, fps).unwrap();
        // 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4 (K11).
        assert_eq!(next(15, 30.0), BASE);
        assert_eq!(next(45, 30.0), "data/p123/20261209/trial_20261209_120002");
        assert_eq!(next(75, 30.0), "data/p123/20261209/trial_20261209_120002");
        assert_eq!(next(105, 30.0), "data/p123/20261209/trial_20261209_120004");
        // 1000 / 29.08 = 34.39 s.
        assert_eq!(next(1000, 29.08), "data/p123/20261209/trial_20261209_120034");
    }

    #[test]
    fn errors_follow_python_order_and_class() {
        let names = TrialNames::from_recording_path("data/x/trial");
        // strptime fails before the division is evaluated.
        let error = names.update_filename("data/x/trial", 1000, 0.0).unwrap_err();
        assert_eq!(error.python_exception(), "ValueError");
        // The text comes from `pycompat::isoformat::strptime`.
        assert!(error.to_string().contains("does not match format"), "{error}");

        let names = TrialNames::from_recording_path(BASE);
        let class = |fps| names.update_filename(BASE, 1000, fps).unwrap_err().python_exception();
        assert_eq!(class(0.0), "ZeroDivisionError");
        assert_eq!(class(-0.0), "ZeroDivisionError");
        assert_eq!(class(f64::NAN), "ValueError");
        assert_eq!(class(1e-300), "OverflowError");
        // 1000 / inf == 0.0: no step, no error.
        assert_eq!(names.update_filename(BASE, 1000, f64::INFINITY).unwrap(), BASE);
        assert_eq!(
            names.update_filename(BASE, 1000, 1e-12).unwrap_err().to_string(),
            "days=11574074074; must have magnitude <= 999999999"
        );
        assert_eq!(
            names.update_filename(BASE, 1000, 1e-9).unwrap_err().to_string(),
            "date value out of range"
        );
    }

    #[test]
    fn trial_and_file_names() {
        let now = NaiveDate::from_ymd_opt(2026, 12, 9)
            .unwrap()
            .and_hms_micro_opt(7, 5, 3, 999_999)
            .unwrap();
        let base = trial_base("data/p123/20261209", "trial", &now).unwrap();
        assert_eq!(base, "data/p123/20261209/trial_20261209_070503");
        assert_eq!(video_file(&base, "23336090"), format!("{base}.23336090.mkv"));
        assert_eq!(sidecar_file(&base), format!("{base}.json"));
        assert_eq!(
            session_dir("data", "p123", now.date()).unwrap(),
            "data/p123/20261209"
        );
        // The trial base round-trips through the rollover parser.
        let names = TrialNames::from_recording_path(&base);
        assert_eq!(names.video_root, "trial");
        assert_eq!(
            names.update_filename(&base, 1000, 30.0).unwrap(),
            "data/p123/20261209/trial_20261209_070536"
        );
    }
}
