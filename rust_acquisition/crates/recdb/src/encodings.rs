//! SQLAlchemy's storage formats for the column types `recording_db.py` uses
//! on SQLite (plan §6.3 "Write encodings").
//!
//! | Column type | Stored as | Written by | Read by |
//! |---|---|---|---|
//! | `Date` | TEXT `YYYY-MM-DD` | [`encode_date`] | [`decode_date`] (`date.fromisoformat`) |
//! | `DateTime` | TEXT `YYYY-MM-DD HH:MM:SS.ffffff` | [`encode_datetime`] | [`decode_datetime`] (`datetime.fromisoformat`) |
//! | `Boolean` | INTEGER `0` / `1` | [`encode_bool`] | [`decode_bool`] (`bool(value)`) |
//! | `JSON` | TEXT, `json.dumps(obj)` | [`encode_json`] | [`decode_json`] (`json.loads`) |
//! | `Integer` / `Float` | whatever is bound; column affinity applies | bound as `f64` | [`lax_float`] |
//!
//! The decoders reproduce what the Python side accepts, not only what it
//! writes, because the file is shared with the Python DataJoint bridge and
//! with databases written by older Python versions. SQLAlchemy 2.0 decodes
//! `Date`/`DateTime` text with CPython's `fromisoformat` (3.10 semantics,
//! C implementation); its quirks are kept (see [`decode_datetime`]).

use std::fmt;

use chrono::{NaiveDate, NaiveDateTime};
use pycompat::pyjson::{self, DumpError, LoadError, Profile, PyInt, PyValue};
use rusqlite::types::ValueRef;

/// A stored value that the Python side could not have decoded either, or one
/// that this crate deliberately does not decode (see the variants).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Python raises `ValueError` (`fromisoformat`) for this text.
    InvalidIsoFormat(String),
    /// A well-formed timestamp with a UTC offset. Python would return an
    /// aware `datetime`; neither implementation ever writes one, and the
    /// acquisition models are naive, so it is refused here.
    TimezoneAware(String),
    /// `json.loads` rejects the stored text (`json.JSONDecodeError`).
    InvalidJson(LoadError),
    /// The column holds a storage class that neither implementation writes
    /// for this column type (for example a BLOB in a `VARCHAR` column).
    UnexpectedStorageClass {
        /// What the column type expects (`"TEXT"`, `"TEXT or NULL"`, ...).
        expected: &'static str,
        /// SQLite's `typeof()` of the stored value.
        found: &'static str,
    },
    /// TEXT that is not valid UTF-8 (Python's `sqlite3` raises
    /// `OperationalError: Could not decode to UTF-8 column ...`).
    InvalidUtf8,
}

impl DecodeError {
    /// The class name of the exception Python raises for the same value.
    /// [`DecodeError::TimezoneAware`] has no Python counterpart (Python
    /// accepts the value) and reports `ValueError`.
    #[must_use]
    pub fn python_exception(&self) -> &'static str {
        match self {
            DecodeError::InvalidIsoFormat(_) | DecodeError::TimezoneAware(_) => "ValueError",
            DecodeError::InvalidJson(_) => "JSONDecodeError",
            DecodeError::UnexpectedStorageClass { .. } => "TypeError",
            DecodeError::InvalidUtf8 => "OperationalError",
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::InvalidIsoFormat(text) => write!(f, "Invalid isoformat string: {text:?}"),
            DecodeError::TimezoneAware(text) => {
                write!(f, "timezone-aware timestamp is not supported: {text:?}")
            }
            DecodeError::InvalidJson(error) => write!(f, "invalid JSON: {error}"),
            DecodeError::UnexpectedStorageClass { expected, found } => {
                write!(f, "expected a stored {expected} value, found {found}")
            }
            DecodeError::InvalidUtf8 => f.write_str("Could not decode to UTF-8"),
        }
    }
}

impl std::error::Error for DecodeError {}

// ---------------------------------------------------------------------------
// Date / DateTime
// ---------------------------------------------------------------------------

/// SQLAlchemy's SQLite `Date` bind format: `%(year)04d-%(month)02d-%(day)02d`.
#[must_use]
pub fn encode_date(date: NaiveDate) -> String {
    use chrono::Datelike;
    format!("{:04}-{:02}-{:02}", date.year(), date.month(), date.day())
}

/// SQLAlchemy's SQLite `DateTime` bind format:
/// `YYYY-MM-DD HH:MM:SS.ffffff`, the microsecond field always present.
/// Sub-microsecond digits are truncated (Python has none).
#[must_use]
pub fn encode_datetime(datetime: &NaiveDateTime) -> String {
    use chrono::{Datelike, Timelike};
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:06}",
        datetime.year(),
        datetime.month(),
        datetime.day(),
        datetime.hour(),
        datetime.minute(),
        datetime.second(),
        (datetime.nanosecond() / 1000).min(999_999),
    )
}

/// Parses exactly `count` ASCII digits at the start of `bytes`.
fn parse_digits(bytes: &[u8], count: usize) -> Option<(u32, &[u8])> {
    if bytes.len() < count {
        return None;
    }
    let mut value = 0_u32;
    for &byte in &bytes[..count] {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value * 10 + u32::from(byte - b'0');
    }
    Some((value, &bytes[count..]))
}

/// CPython's `parse_isoformat_date`: `YYYY-MM-DD` at the start of `bytes`.
fn parse_iso_date(bytes: &[u8]) -> Option<(u32, u32, u32)> {
    let (year, rest) = parse_digits(bytes, 4)?;
    let rest = rest.strip_prefix(b"-")?;
    let (month, rest) = parse_digits(rest, 2)?;
    let rest = rest.strip_prefix(b"-")?;
    let (day, _) = parse_digits(rest, 2)?;
    Some((year, month, day))
}

/// `datetime.date(year, month, day)` range checks.
fn make_date(year: u32, month: u32, day: u32) -> Option<NaiveDate> {
    if !(1..=9999).contains(&year) {
        return None;
    }
    NaiveDate::from_ymd_opt(i32::try_from(year).ok()?, month, day)
}

/// `date.fromisoformat(text)` (CPython 3.10): exactly `YYYY-MM-DD`.
///
/// # Errors
///
/// [`DecodeError::InvalidIsoFormat`] when Python raises `ValueError`.
pub fn decode_date(text: &str) -> Result<NaiveDate, DecodeError> {
    let invalid = || DecodeError::InvalidIsoFormat(text.to_owned());
    if text.len() != 10 {
        return Err(invalid());
    }
    let (year, month, day) = parse_iso_date(text.as_bytes()).ok_or_else(invalid)?;
    make_date(year, month, day).ok_or_else(invalid)
}

/// CPython 3.10's `parse_hh_mm_ss_ff` on `bytes`: `HH[:MM[:SS[.fff[fff]]]]`.
/// Returns `(hour, minute, second, microsecond)` and whether exactly one
/// character was left over after a field (the C function's return value 1).
///
/// The C quirks are kept: a fraction may follow the hour or the minute
/// (`"12.500"`), and after the seconds a `:` is accepted where the `.`
/// belongs (`"12:30:45:123"`).
fn parse_iso_time(bytes: &[u8]) -> Option<((u32, u32, u32, u32), bool)> {
    let mut fields = [0_u32; 3];
    let mut rest = bytes;
    for (index, field) in fields.iter_mut().enumerate() {
        let (value, after) = parse_digits(rest, 2)?;
        *field = value;
        match after.split_first() {
            // The string ends after a complete field.
            None => return Some(((fields[0], fields[1], fields[2], 0), false)),
            // One last character, whatever it is: C stops and reports "more".
            Some((_, [])) => return Some(((fields[0], fields[1], fields[2], 0), true)),
            Some((b':', tail)) => rest = tail,
            Some((b'.', tail)) => {
                rest = tail;
                break;
            }
            Some(_) => return None,
        }
        debug_assert!(index < 3);
    }
    if rest.len() != 3 && rest.len() != 6 {
        return None;
    }
    let (value, _) = parse_digits(rest, rest.len())?;
    let microsecond = if rest.len() == 3 { value * 1000 } else { value };
    Some(((fields[0], fields[1], fields[2], microsecond), false))
}

/// `datetime.fromisoformat(text)` (CPython 3.10) for naive values, which is
/// how SQLAlchemy decodes a SQLite `DateTime` column.
///
/// Accepted: `YYYY-MM-DD`, optionally followed by one separator character
/// (any character) and `HH[:MM[:SS[.fff[fff]]]]`. The stored form
/// `2026-03-07 14:05:10.250000` is the common case.
///
/// # Errors
///
/// * [`DecodeError::InvalidIsoFormat`] when Python raises `ValueError`;
/// * [`DecodeError::TimezoneAware`] when Python accepts the text and returns
///   an aware `datetime` (the time carries a valid UTC offset, `+HH:MM`).
pub fn decode_datetime(text: &str) -> Result<NaiveDateTime, DecodeError> {
    let invalid = || DecodeError::InvalidIsoFormat(text.to_owned());
    let bytes = text.as_bytes();
    let (year, month, day) = parse_iso_date(bytes).ok_or_else(invalid)?;
    let date = make_date(year, month, day);
    if bytes.len() == 10 {
        return date
            .and_then(|date| date.and_hms_opt(0, 0, 0))
            .ok_or_else(invalid);
    }
    // One separator character of any width. The first ten bytes are ASCII, so
    // byte 10 is a character boundary.
    let separator = text[10..].chars().next().ok_or_else(invalid)?;
    let time = &bytes[10 + separator.len_utf8()..];
    let build = |(hour, minute, second, microsecond): (u32, u32, u32, u32)| {
        if hour > 23 || minute > 59 || second > 59 {
            return None;
        }
        date.and_then(|date| date.and_hms_micro_opt(hour, minute, second, microsecond))
    };

    let Some(sign) = time.iter().position(|&byte| byte == b'+' || byte == b'-') else {
        return match parse_iso_time(time) {
            Some((fields, false)) => build(fields).ok_or_else(invalid),
            _ => Err(invalid()),
        };
    };
    // With an offset, C tolerates one stray character between the time and
    // the sign; the offset itself must have one of three lengths, parse
    // completely and lie strictly within 24 hours.
    let (fields, _) = parse_iso_time(&time[..sign]).ok_or_else(invalid)?;
    // `+HH:MM`, `+HH:MM:SS` or `+HH:MM:SS.ffffff`, sign included.
    let offset = &time[sign..];
    if !matches!(offset.len(), 6 | 9 | 16) {
        return Err(invalid());
    }
    let Some(((hours, minutes, seconds, _), false)) = parse_iso_time(&offset[1..]) else {
        return Err(invalid());
    };
    let offset_seconds = u64::from(hours) * 3600 + u64::from(minutes) * 60 + u64::from(seconds);
    if offset_seconds >= 86_400 || build(fields).is_none() {
        return Err(invalid());
    }
    Err(DecodeError::TimezoneAware(text.to_owned()))
}

// ---------------------------------------------------------------------------
// Boolean
// ---------------------------------------------------------------------------

/// SQLAlchemy's non-native `Boolean` bind value: `1` or `0`.
#[must_use]
pub fn encode_bool(value: bool) -> i64 {
    i64::from(value)
}

/// SQLAlchemy's `int_to_boolean` result processor: `None` for NULL, otherwise
/// Python's `bool(value)` of what `sqlite3` returns (a non-zero number, a
/// non-empty string or a non-empty BLOB is true).
#[must_use]
pub fn decode_bool(value: ValueRef<'_>) -> Option<bool> {
    match value {
        ValueRef::Null => None,
        ValueRef::Integer(integer) => Some(integer != 0),
        ValueRef::Real(real) => Some(real != 0.0),
        ValueRef::Text(bytes) | ValueRef::Blob(bytes) => Some(!bytes.is_empty()),
    }
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

/// SQLAlchemy's `JSON` bind value: `json.dumps(obj)` with Python's defaults
/// (`", "` / `": "` separators, `ensure_ascii`, `NaN` allowed).
///
/// # Errors
///
/// A [`DumpError`] where `json.dumps` raises (a list or dict used as a key).
pub fn encode_json(value: &PyValue) -> Result<String, DumpError> {
    pyjson::dumps(value, &Profile::SIDECAR)
}

/// SQLAlchemy's `JSON` result value: `json.loads(text)`.
///
/// # Errors
///
/// [`DecodeError::InvalidJson`] where `json.loads` raises.
pub fn decode_json(text: &str) -> Result<PyValue, DecodeError> {
    pyjson::loads(text).map_err(DecodeError::InvalidJson)
}

// ---------------------------------------------------------------------------
// Text and numbers
// ---------------------------------------------------------------------------

/// SQLite's `typeof()` name of a value.
#[must_use]
pub fn storage_class(value: ValueRef<'_>) -> &'static str {
    match value {
        ValueRef::Null => "null",
        ValueRef::Integer(_) => "integer",
        ValueRef::Real(_) => "real",
        ValueRef::Text(_) => "text",
        ValueRef::Blob(_) => "blob",
    }
}

/// A `VARCHAR` column value: `None` for NULL, the text otherwise.
///
/// # Errors
///
/// [`DecodeError::UnexpectedStorageClass`] for a number or a BLOB (TEXT
/// affinity turns bound numbers into text, so only a BLOB can occur in
/// practice), [`DecodeError::InvalidUtf8`] for undecodable text.
pub fn decode_text(value: ValueRef<'_>) -> Result<Option<String>, DecodeError> {
    match value {
        ValueRef::Null => Ok(None),
        ValueRef::Text(bytes) => std::str::from_utf8(bytes)
            .map(|text| Some(text.to_owned()))
            .map_err(|_| DecodeError::InvalidUtf8),
        other => Err(DecodeError::UnexpectedStorageClass {
            expected: "TEXT or NULL",
            found: storage_class(other),
        }),
    }
}

/// pydantic-core's lax `str` to `float` conversion (`str_as_float`):
/// Rust's `f64` grammar on the whitespace-trimmed text, and if that fails,
/// the untrimmed text with single interior underscores removed.
#[must_use]
pub fn lax_float_from_str(text: &str) -> Option<f64> {
    if let Ok(value) = text.trim().parse::<f64>() {
        return Some(value);
    }
    if text.is_empty() || text.starts_with('_') || text.ends_with('_') || text.contains("__") {
        return None;
    }
    text.replace('_', "").parse::<f64>().ok()
}

/// Python's `float(int)`: the nearest double, or `None` where Python raises
/// `OverflowError` (pydantic then reports `float_type`).
#[must_use]
pub fn int_to_float(value: &PyInt) -> Option<f64> {
    let mut digits = String::new();
    value.write_decimal(&mut digits);
    // Rust's decimal parser is correctly rounded (round-half-even), like
    // CPython's long-to-double conversion.
    digits.parse::<f64>().ok().filter(|float| float.is_finite())
}

/// pydantic's lax validation of an `Optional[float]` model field fed from a
/// SQLite `Integer` or `Float` column: NULL is `None`, numbers convert to
/// `float`, and numeric text is parsed ([`lax_float_from_str`]).
///
/// # Errors
///
/// [`DecodeError::UnexpectedStorageClass`] for a BLOB or non-numeric text.
pub fn lax_float(value: ValueRef<'_>) -> Result<Option<f64>, DecodeError> {
    let unexpected = |found| DecodeError::UnexpectedStorageClass {
        expected: "number or NULL",
        found,
    };
    match value {
        ValueRef::Null => Ok(None),
        // `float(int)`: an i64 converts with round-half-even, as `as` does.
        #[allow(clippy::cast_precision_loss)]
        ValueRef::Integer(integer) => Ok(Some(integer as f64)),
        ValueRef::Real(real) => Ok(Some(real)),
        ValueRef::Text(bytes) => std::str::from_utf8(bytes)
            .ok()
            .and_then(lax_float_from_str)
            .map(Some)
            .ok_or_else(|| unexpected("text")),
        ValueRef::Blob(_) => Err(unexpected("blob")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datetime_storage_format_always_has_microseconds() {
        let datetime = NaiveDate::from_ymd_opt(2026, 3, 7)
            .unwrap()
            .and_hms_micro_opt(14, 5, 10, 0)
            .unwrap();
        assert_eq!(encode_datetime(&datetime), "2026-03-07 14:05:10.000000");
        assert_eq!(decode_datetime("2026-03-07 14:05:10.000000"), Ok(datetime));
        assert_eq!(encode_date(datetime.date()), "2026-03-07");
        assert_eq!(decode_date("2026-03-07"), Ok(datetime.date()));
    }

    #[test]
    fn fromisoformat_quirks() {
        let at = |h, m, s, us| {
            NaiveDate::from_ymd_opt(2026, 1, 2)
                .unwrap()
                .and_hms_micro_opt(h, m, s, us)
                .unwrap()
        };
        assert_eq!(decode_datetime("2026-01-02"), Ok(at(0, 0, 0, 0)));
        assert_eq!(decode_datetime("2026-01-02x03"), Ok(at(3, 0, 0, 0)));
        assert_eq!(decode_datetime("2026-01-02é03:04"), Ok(at(3, 4, 0, 0)));
        assert_eq!(decode_datetime("2026-01-02T03:04:05.123"), Ok(at(3, 4, 5, 123_000)));
        assert_eq!(decode_datetime("2026-01-02T03:04:05:123"), Ok(at(3, 4, 5, 123_000)));
        assert!(decode_datetime("2026-01-02T").is_err());
        assert!(decode_datetime("2026-01-02T03:").is_err());
        assert!(decode_datetime("2026-01-02T03:04:05.1234").is_err());
        assert!(decode_datetime("2026-01-02T24:00:00").is_err());
        assert!(decode_datetime("0000-01-02").is_err());
        assert!(matches!(
            decode_datetime("2026-01-02T03:04:05+00:00"),
            Err(DecodeError::TimezoneAware(_))
        ));
        assert!(decode_date("2026-1-2").is_err());
        assert!(decode_date("2026-01-02 ").is_err());
    }

    #[test]
    fn lax_float_strings() {
        assert_eq!(lax_float_from_str(" 1.5 "), Some(1.5));
        assert_eq!(lax_float_from_str("1_0"), Some(10.0));
        assert_eq!(lax_float_from_str(" 1_0 "), None);
        assert_eq!(lax_float_from_str("1__0"), None);
        assert_eq!(lax_float_from_str("0x10"), None);
        assert_eq!(lax_float_from_str("1e400"), Some(f64::INFINITY));
        assert!(lax_float_from_str("-NaN").unwrap().is_nan());
    }
}
