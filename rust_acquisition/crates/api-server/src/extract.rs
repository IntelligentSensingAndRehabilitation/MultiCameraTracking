//! Lax request extraction: what FastAPI and Pydantic (lax mode) accept, and
//! the errors they report when they do not (plan §7.10 "Lax coercion
//! extractors", DV8).
//!
//! axum's own extractors are never used for user input, because their
//! rejections have axum's wording and status codes. Instead a handler takes
//! the two infallible extractors [`QueryParams`] and [`RawBody`] and runs them
//! through a [`Validator`], which collects every problem in FastAPI's order
//! (query parameters, then the body) and turns them into the 422 envelope:
//!
//! ```ignore
//! async fn new_trial(State(s): State<AppState>, body: RawBody) -> Result<Response, ApiError> {
//!     let mut v = Validator::new();
//!     let data: Option<NewTrialData> = v.body(&body);
//!     v.finish(route_info(Method::POST, "/api/v1/new_trial"))?;
//!     let data = data.expect("finish() returned Ok");
//!     ...
//! }
//! ```
//!
//! The scalar rules ([`lax_int`], [`lax_float`], [`lax_bool`], [`lax_str`],
//! [`lax_datetime`], [`lax_date`]) are table-tested against
//! `fixtures/coercion/scalars.json`, generated from Pydantic itself; the
//! datetime parser is a port of `speedate`, the parser pydantic-core uses.

use std::fmt;

use axum::async_trait;
use axum::body::Bytes;
use axum::extract::{FromRequest, FromRequestParts, Request};
use chrono::{NaiveDate, NaiveDateTime, NaiveTime};
use http::request::Parts;
use pycompat::pyjson::{self, PyInt, PyStr, PyValue};

use crate::app::RouteInfo;
use crate::errors::ApiError;
use crate::wire::{py_repr, py_repr_bytes, py_repr_str, PyDateTime};

// ---------------------------------------------------------------------------
// Scalar coercion
// ---------------------------------------------------------------------------

/// The input of a coercion: a parsed JSON body value, or the raw decoded
/// string of a query or path parameter.
#[derive(Debug, Clone, Copy)]
pub enum Input<'a> {
    /// A value from a JSON body.
    Json(&'a PyValue),
    /// A query-string or path value.
    Str(&'a str),
}

impl Input<'_> {
    /// Python `repr` of the input, as Pydantic reports it in `'input'`.
    pub fn repr(&self) -> String {
        match self {
            Input::Json(value) => py_repr(value),
            Input::Str(text) => py_repr_str(text),
        }
    }
}

/// A Pydantic validation failure for one value: error type, message and the
/// optional `ctx.error` text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoerceError {
    /// Pydantic's error type, e.g. `int_parsing`.
    pub kind: &'static str,
    /// Pydantic's message.
    pub msg: String,
    /// `ctx` entries (`error` for date/time parsing).
    pub ctx: Vec<(&'static str, String)>,
}

impl CoerceError {
    fn plain(kind: &'static str, msg: &str) -> Self {
        Self {
            kind,
            msg: msg.to_owned(),
            ctx: Vec::new(),
        }
    }

    fn with_error(kind: &'static str, prefix: &str, error: &str) -> Self {
        Self {
            kind,
            msg: format!("{prefix}, {error}"),
            ctx: vec![("error", error.to_owned())],
        }
    }
}

const INT_TYPE: &str = "Input should be a valid integer";
const INT_PARSING: &str = "Input should be a valid integer, unable to parse string as an integer";
const FLOAT_TYPE: &str = "Input should be a valid number";
const FLOAT_PARSING: &str = "Input should be a valid number, unable to parse string as a number";
const BOOL_TYPE: &str = "Input should be a valid boolean";
const BOOL_PARSING: &str = "Input should be a valid boolean, unable to interpret input";
const STRING_TYPE: &str = "Input should be a valid string";
const DATETIME_TYPE: &str = "Input should be a valid datetime";
const DATE_TYPE: &str = "Input should be a valid date";
const DATE_INEXACT: &str =
    "Datetimes provided to dates should have zero time - e.g. be exact dates";

/// Pydantic lax `int`. Arbitrary precision, as in Python.
pub fn lax_int(input: Input<'_>) -> Result<PyInt, CoerceError> {
    match input {
        Input::Str(text) => int_from_str(text),
        Input::Json(PyValue::Bool(b)) => Ok(PyInt::from(i64::from(*b))),
        Input::Json(PyValue::Int(int)) => Ok(int.clone()),
        Input::Json(PyValue::Float(x)) => {
            if !x.is_finite() {
                Err(CoerceError::plain(
                    "finite_number",
                    "Input should be a finite number",
                ))
            } else if x.fract() != 0.0 {
                Err(CoerceError::plain(
                    "int_from_float",
                    "Input should be a valid integer, got a number with a fractional part",
                ))
            } else if *x == 0.0 {
                Ok(PyInt::ZERO)
            } else {
                // `{:.0}` prints the exact integer value of the double.
                PyInt::parse_decimal(&format!("{x:.0}"))
                    .ok_or_else(|| CoerceError::plain("int_type", INT_TYPE))
            }
        }
        Input::Json(PyValue::Str(text)) => match text.as_str() {
            Some(text) => int_from_str(text),
            None => Err(CoerceError::plain("int_parsing", INT_PARSING)),
        },
        Input::Json(_) => Err(CoerceError::plain("int_type", INT_TYPE)),
    }
}

fn int_from_str(text: &str) -> Result<PyInt, CoerceError> {
    let err = || CoerceError::plain("int_parsing", INT_PARSING);
    let text = text.trim();
    // "1.0", "12.000": a decimal point followed only by (at least one) zero.
    let text = match text.split_once('.') {
        Some((int_part, zeros)) if !zeros.is_empty() && zeros.bytes().all(|b| b == b'0') => {
            int_part
        }
        Some(_) => return Err(err()),
        None => text,
    };
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'+') => (false, &text[1..]),
        Some(b'-') => (true, &text[1..]),
        _ => (false, text),
    };
    let digits = strip_digit_underscores(digits).ok_or_else(err)?;
    let trimmed = digits.trim_start_matches('0');
    let canonical = match (trimmed.is_empty(), negative) {
        (true, _) => "0".to_owned(),
        (false, true) => format!("-{trimmed}"),
        (false, false) => trimmed.to_owned(),
    };
    PyInt::parse_decimal(&canonical).ok_or_else(err)
}

/// ASCII digits with single underscores between digits (`1_000`), as Python's
/// `int()` and `float()` allow. Returns the digits without underscores, or
/// `None` if the text is empty or malformed.
fn strip_digit_underscores(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'0'..=b'9' => out.push(char::from(b)),
            b'_' if i > 0
                && i + 1 < bytes.len()
                && bytes[i - 1].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit() => {}
            _ => return None,
        }
    }
    Some(out)
}

/// Pydantic lax `float`.
pub fn lax_float(input: Input<'_>) -> Result<f64, CoerceError> {
    match input {
        Input::Str(text) => float_from_str(text),
        Input::Json(PyValue::Bool(b)) => Ok(if *b { 1.0 } else { 0.0 }),
        Input::Json(PyValue::Int(int)) => Ok(pyint_to_f64(int)),
        Input::Json(PyValue::Float(x)) => Ok(*x),
        Input::Json(PyValue::Str(text)) => match text.as_str() {
            Some(text) => float_from_str(text),
            None => Err(CoerceError::plain("float_parsing", FLOAT_PARSING)),
        },
        Input::Json(_) => Err(CoerceError::plain("float_type", FLOAT_TYPE)),
    }
}

/// `float(int)`: the nearest double (round-half-even), infinite on overflow.
pub fn pyint_to_f64(int: &PyInt) -> f64 {
    match int.to_i64() {
        // An i64 converts with correct rounding.
        #[allow(clippy::cast_precision_loss)]
        Some(small) => small as f64,
        // Rust's decimal parser is correctly rounded.
        None => int.to_string().parse::<f64>().unwrap_or(f64::NAN),
    }
}

fn float_from_str(text: &str) -> Result<f64, CoerceError> {
    let err = || CoerceError::plain("float_parsing", FLOAT_PARSING);
    let text = text.trim();
    let (negative, body) = match text.as_bytes().first() {
        Some(b'+') => (false, &text[1..]),
        Some(b'-') => (true, &text[1..]),
        _ => (false, text),
    };
    let lower = body.to_ascii_lowercase();
    let magnitude = match lower.as_str() {
        "inf" | "infinity" => f64::INFINITY,
        "nan" => f64::NAN,
        _ => {
            let (mantissa, exponent) = match lower.split_once('e') {
                Some((m, e)) => (m, Some(e)),
                None => (lower.as_str(), None),
            };
            let (int_part, frac_part) = match mantissa.split_once('.') {
                Some((i, f)) => (i, Some(f)),
                None => (mantissa, None),
            };
            let mut clean = String::with_capacity(lower.len());
            if !int_part.is_empty() {
                clean.push_str(&strip_digit_underscores(int_part).ok_or_else(err)?);
            }
            if let Some(frac) = frac_part {
                clean.push('.');
                if !frac.is_empty() {
                    clean.push_str(&strip_digit_underscores(frac).ok_or_else(err)?);
                }
            }
            if int_part.is_empty() && frac_part.is_none_or(str::is_empty) {
                return Err(err());
            }
            if let Some(exp) = exponent {
                clean.push('e');
                let digits = match exp.as_bytes().first() {
                    Some(b'+') => &exp[1..],
                    Some(b'-') => {
                        clean.push('-');
                        &exp[1..]
                    }
                    _ => exp,
                };
                clean.push_str(&strip_digit_underscores(digits).ok_or_else(err)?);
            }
            // "5." is valid for Python but not for Rust's parser.
            let clean = clean.replace(".e", ".0e");
            let clean = if clean.ends_with('.') {
                format!("{clean}0")
            } else {
                clean
            };
            clean.parse::<f64>().map_err(|_| err())?
        }
    };
    Ok(if negative { -magnitude } else { magnitude })
}

/// Pydantic lax `bool`.
pub fn lax_bool(input: Input<'_>) -> Result<bool, CoerceError> {
    let parsing = || CoerceError::plain("bool_parsing", BOOL_PARSING);
    let wrong_type = || CoerceError::plain("bool_type", BOOL_TYPE);
    let from_str = |text: &str| match text.to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "y" | "yes" | "on" => Ok(true),
        "0" | "false" | "f" | "n" | "no" | "off" => Ok(false),
        _ => Err(parsing()),
    };
    match input {
        Input::Str(text) => from_str(text),
        Input::Json(PyValue::Bool(b)) => Ok(*b),
        Input::Json(PyValue::Int(int)) => match int.to_i64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            Some(_) => Err(parsing()),
            None => Err(wrong_type()),
        },
        Input::Json(PyValue::Float(x)) => {
            if *x == 0.0 {
                Ok(false)
            } else if *x == 1.0 {
                Ok(true)
            } else if x.is_finite() && x.fract() == 0.0 && x.abs() < 9.223_372_036_854_776e18 {
                Err(parsing())
            } else {
                Err(wrong_type())
            }
        }
        Input::Json(PyValue::Str(text)) => match text.as_str() {
            Some(text) => from_str(text),
            None => Err(parsing()),
        },
        Input::Json(_) => Err(wrong_type()),
    }
}

/// Pydantic lax `str`: only strings (a query value always is one).
pub fn lax_str(input: Input<'_>) -> Result<PyStr, CoerceError> {
    match input {
        Input::Str(text) => Ok(PyStr::from(text)),
        Input::Json(PyValue::Str(text)) => Ok(text.clone()),
        Input::Json(_) => Err(CoerceError::plain("string_type", STRING_TYPE)),
    }
}

/// Pydantic lax `datetime`: RFC 3339 text, a date, or a unix timestamp
/// (seconds, or milliseconds above 2·10¹⁰) as a number or numeric string.
pub fn lax_datetime(input: Input<'_>) -> Result<PyDateTime, CoerceError> {
    const PARSING: &str = "Input should be a valid datetime";
    const FROM_DATE: &str = "Input should be a valid datetime or date";
    let year_zero = |dt: PyDateTime| {
        if chrono::Datelike::year(&dt.naive) == 0 {
            Err(CoerceError::with_error(
                "datetime_parsing",
                PARSING,
                "year 0 is out of range",
            ))
        } else {
            Ok(dt)
        }
    };
    let from_str = |text: &str| -> Result<PyDateTime, CoerceError> {
        match speedate::parse_datetime(text.as_bytes()) {
            Ok(dt) => year_zero(dt),
            Err(_) => match speedate::parse_date(text.as_bytes()) {
                Ok(date) => year_zero(PyDateTime::naive(date.and_time(NaiveTime::MIN))),
                Err(e) => Err(CoerceError::with_error(
                    "datetime_from_date_parsing",
                    FROM_DATE,
                    e.message(),
                )),
            },
        }
    };
    match input {
        Input::Str(text) => from_str(text),
        Input::Json(PyValue::Str(text)) => match text.as_str() {
            Some(text) => from_str(text),
            None => Err(CoerceError::with_error(
                "datetime_from_date_parsing",
                FROM_DATE,
                speedate::Error::TooShort.message(),
            )),
        },
        Input::Json(number @ (PyValue::Int(_) | PyValue::Float(_))) => {
            match datetime_from_number(number) {
                Ok(dt) => year_zero(dt),
                Err(e) => Err(CoerceError::with_error("datetime_parsing", PARSING, e)),
            }
        }
        Input::Json(_) => Err(CoerceError::plain("datetime_type", DATETIME_TYPE)),
    }
}

/// [`lax_datetime`] for text, for callers that hold a string.
pub fn lax_datetime_str(text: &str) -> Result<PyDateTime, CoerceError> {
    lax_datetime(Input::Str(text))
}

fn datetime_from_number(number: &PyValue) -> Result<PyDateTime, &'static str> {
    let from_float = |x: f64| -> Result<PyDateTime, &'static str> {
        if x.is_nan() {
            return Err("NaN values not permitted");
        }
        speedate::datetime_from_float(x).map_err(|e| e.message())
    };
    match number {
        PyValue::Int(int) => match int.to_i64() {
            Some(ts) => speedate::datetime_from_timestamp(ts, 0).map_err(|e| e.message()),
            None => from_float(pyint_to_f64(int)),
        },
        PyValue::Float(x) => from_float(*x),
        _ => unreachable!("caller matched a number"),
    }
}

/// Pydantic lax `date`: `YYYY-MM-DD`, or a datetime / timestamp whose time is
/// exactly midnight.
pub fn lax_date(input: Input<'_>) -> Result<NaiveDate, CoerceError> {
    const FROM_DATETIME: &str = "Input should be a valid date or datetime";
    let year_zero = |date: NaiveDate| {
        if chrono::Datelike::year(&date) == 0 {
            Err(CoerceError::with_error(
                "date_parsing",
                "Input should be a valid date in the format YYYY-MM-DD",
                "year 0 is out of range",
            ))
        } else {
            Ok(date)
        }
    };
    let exact = |dt: PyDateTime| {
        if dt.is_midnight() {
            year_zero(dt.naive.date())
        } else {
            Err(CoerceError::plain(
                "date_from_datetime_inexact",
                DATE_INEXACT,
            ))
        }
    };
    let from_str = |text: &str| -> Result<NaiveDate, CoerceError> {
        match speedate::parse_date(text.as_bytes()) {
            Ok(date) => year_zero(date),
            Err(_) => match speedate::parse_datetime(text.as_bytes()) {
                Ok(dt) => exact(dt),
                Err(e) => Err(CoerceError::with_error(
                    "date_from_datetime_parsing",
                    FROM_DATETIME,
                    e.message(),
                )),
            },
        }
    };
    match input {
        Input::Str(text) => from_str(text),
        Input::Json(PyValue::Str(text)) => match text.as_str() {
            Some(text) => from_str(text),
            None => Err(CoerceError::with_error(
                "date_from_datetime_parsing",
                FROM_DATETIME,
                speedate::Error::TooShort.message(),
            )),
        },
        Input::Json(number @ (PyValue::Int(_) | PyValue::Float(_))) => {
            match datetime_from_number(number) {
                Ok(dt) => exact(dt),
                Err(e) => Err(CoerceError::with_error(
                    "date_from_datetime_parsing",
                    FROM_DATETIME,
                    e,
                )),
            }
        }
        Input::Json(_) => Err(CoerceError::plain("date_type", DATE_TYPE)),
    }
}

/// A port of the parts of `speedate` (the date/time parser inside
/// pydantic-core) that `datetime` and `date` validation reach: RFC 3339 with
/// its lenient separators, numeric timestamps with the millisecond watershed,
/// and the error texts.
mod speedate {
    use super::{NaiveDate, NaiveDateTime, PyDateTime};

    /// Timestamps with a larger magnitude are milliseconds.
    const MS_WATERSHED: i64 = 20_000_000_000;
    /// 0000-01-01T00:00:00 and 9999-12-31T23:59:59 as unix seconds.
    const UNIX_0000: i64 = -62_167_219_200;
    const UNIX_9999: i64 = 253_402_300_799;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Error {
        TooShort,
        ExtraCharacters,
        InvalidCharDateTimeSep,
        InvalidCharDateSep,
        InvalidCharYear,
        InvalidCharMonth,
        InvalidCharDay,
        InvalidCharHour,
        InvalidCharMinute,
        InvalidCharSecond,
        InvalidCharTimeSep,
        InvalidCharTzSign,
        InvalidCharTzHour,
        InvalidCharTzMinute,
        OutOfRangeMonth,
        OutOfRangeDay,
        OutOfRangeHour,
        OutOfRangeMinute,
        OutOfRangeSecond,
        OutOfRangeTzMinute,
        OutOfRangeTz,
        SecondFractionMissing,
        DateTooSmall,
        DateTooLarge,
        DateNotExact,
    }

    impl Error {
        pub const fn message(self) -> &'static str {
            match self {
                Error::TooShort => "input is too short",
                Error::ExtraCharacters => "unexpected extra characters at the end of the input",
                Error::InvalidCharDateTimeSep => {
                    "invalid character separating date and time, expected `T`, `t`, `_` or space"
                }
                Error::InvalidCharDateSep => "invalid date separator, expected `-`",
                Error::InvalidCharYear => "invalid character in year",
                Error::InvalidCharMonth => "invalid character in month",
                Error::InvalidCharDay => "invalid character in day",
                Error::InvalidCharHour => "invalid character in hour",
                Error::InvalidCharMinute => "invalid character in minute",
                Error::InvalidCharSecond => "invalid character in second",
                Error::InvalidCharTimeSep => "invalid time separator, expected `:`",
                Error::InvalidCharTzSign => "invalid timezone sign",
                Error::InvalidCharTzHour => "invalid character in timezone hour",
                Error::InvalidCharTzMinute => "invalid character in timezone minute",
                Error::OutOfRangeMonth => "month value is outside expected range of 1-12",
                Error::OutOfRangeDay => "day value is outside expected range",
                Error::OutOfRangeHour => "hour value is outside expected range of 0-23",
                Error::OutOfRangeMinute => "minute value is outside expected range of 0-59",
                Error::OutOfRangeSecond => "second value is outside expected range of 0-59",
                Error::OutOfRangeTzMinute => {
                    "timezone minute value is outside expected range of 0-59"
                }
                Error::OutOfRangeTz => "timezone offset must be less than 24 hours",
                Error::SecondFractionMissing => "second fraction value is missing",
                Error::DateTooSmall => "dates before 0000 are not supported as unix timestamps",
                Error::DateTooLarge => "dates after 9999 are not supported as unix timestamps",
                Error::DateNotExact => "date is not an exact date, it has a time component",
            }
        }
    }

    fn two_digits(bytes: &[u8], at: usize, invalid: Error) -> Result<u32, Error> {
        match (bytes.get(at), bytes.get(at + 1)) {
            (Some(a @ b'0'..=b'9'), Some(b @ b'0'..=b'9')) => {
                Ok(u32::from(a - b'0') * 10 + u32::from(b - b'0'))
            }
            (Some(_), Some(_)) => Err(invalid),
            _ => Err(Error::TooShort),
        }
    }

    /// The first ten bytes as `YYYY-MM-DD`.
    fn date_prefix(bytes: &[u8]) -> Result<NaiveDate, Error> {
        if bytes.len() < 10 {
            return Err(Error::TooShort);
        }
        let mut year = 0i32;
        for &b in &bytes[..4] {
            if !b.is_ascii_digit() {
                return Err(Error::InvalidCharYear);
            }
            year = year * 10 + i32::from(b - b'0');
        }
        if bytes[4] != b'-' {
            return Err(Error::InvalidCharDateSep);
        }
        let month = two_digits(bytes, 5, Error::InvalidCharMonth)?;
        if bytes[7] != b'-' {
            return Err(Error::InvalidCharDateSep);
        }
        let day = two_digits(bytes, 8, Error::InvalidCharDay)?;
        if !(1..=12).contains(&month) {
            return Err(Error::OutOfRangeMonth);
        }
        NaiveDate::from_ymd_opt(year, month, day).ok_or(Error::OutOfRangeDay)
    }

    /// `Date::parse_bytes`: RFC 3339 date, else an integer timestamp that
    /// falls exactly on midnight.
    pub fn parse_date(bytes: &[u8]) -> Result<NaiveDate, Error> {
        let rfc3339 = date_prefix(bytes).and_then(|date| {
            if bytes.len() > 10 {
                Err(Error::ExtraCharacters)
            } else {
                Ok(date)
            }
        });
        match rfc3339 {
            Ok(date) => Ok(date),
            Err(e) => match parse_number(bytes) {
                Some(Number::Int(ts)) => {
                    let dt = datetime_from_timestamp(ts, 0)?;
                    if dt.is_midnight() {
                        Ok(dt.naive.date())
                    } else {
                        Err(Error::DateNotExact)
                    }
                }
                _ => Err(e),
            },
        }
    }

    /// `DateTime::parse_bytes`: RFC 3339, else a numeric timestamp.
    pub fn parse_datetime(bytes: &[u8]) -> Result<PyDateTime, Error> {
        match parse_rfc3339(bytes) {
            Ok(dt) => Ok(dt),
            Err(e) => match parse_number(bytes) {
                Some(Number::Int(ts)) => datetime_from_timestamp(ts, 0),
                Some(Number::Float(x)) => datetime_from_float(x),
                None => Err(e),
            },
        }
    }

    fn parse_rfc3339(bytes: &[u8]) -> Result<PyDateTime, Error> {
        let date = date_prefix(bytes)?;
        match bytes.get(10) {
            None => return Err(Error::TooShort),
            Some(b'T' | b't' | b' ' | b'_') => {}
            Some(_) => return Err(Error::InvalidCharDateTimeSep),
        }
        let t = &bytes[11..];
        if t.len() < 5 {
            return Err(Error::TooShort);
        }
        let hour = two_digits(t, 0, Error::InvalidCharHour)?;
        if t[2] != b':' {
            return Err(Error::InvalidCharTimeSep);
        }
        let minute = two_digits(t, 3, Error::InvalidCharMinute)?;
        if hour > 23 {
            return Err(Error::OutOfRangeHour);
        }
        if minute > 59 {
            return Err(Error::OutOfRangeMinute);
        }
        let mut pos = 5;
        let mut second = 0;
        let mut micro = 0u32;
        if t.get(pos) == Some(&b':') {
            if t.len() < pos + 3 {
                return Err(Error::TooShort);
            }
            second = two_digits(t, pos + 1, Error::InvalidCharSecond)?;
            if second > 59 {
                return Err(Error::OutOfRangeSecond);
            }
            pos += 3;
            if t.get(pos) == Some(&b'.') {
                pos += 1;
                let start = pos;
                while let Some(b @ b'0'..=b'9') = t.get(pos) {
                    // Digits beyond microseconds are truncated.
                    if pos - start < 6 {
                        micro = micro * 10 + u32::from(b - b'0');
                    }
                    pos += 1;
                }
                let digits = pos - start;
                if digits == 0 {
                    return Err(Error::SecondFractionMissing);
                }
                for _ in digits..6 {
                    micro *= 10;
                }
            }
        }
        let offset = match t.get(pos) {
            None => None,
            Some(b'Z' | b'z') => {
                pos += 1;
                Some(0)
            }
            Some(sign @ (b'+' | b'-')) => {
                let sign = if *sign == b'-' { -1 } else { 1 };
                let h = two_digits(t, pos + 1, Error::InvalidCharTzHour)?;
                pos += 3;
                if t.get(pos) == Some(&b':') {
                    pos += 1;
                }
                let m = two_digits(t, pos, Error::InvalidCharTzMinute)?;
                pos += 2;
                if m > 59 {
                    return Err(Error::OutOfRangeTzMinute);
                }
                let total = i32::try_from(h * 3600 + m * 60).map_err(|_| Error::OutOfRangeTz)?;
                if total >= 86_400 {
                    return Err(Error::OutOfRangeTz);
                }
                Some(sign * total)
            }
            Some(_) => return Err(Error::InvalidCharTzSign),
        };
        if pos != t.len() {
            return Err(Error::ExtraCharacters);
        }
        let naive = date
            .and_hms_micro_opt(hour, minute, second, micro)
            .ok_or(Error::OutOfRangeSecond)?;
        Ok(PyDateTime {
            naive,
            utc_offset_s: offset,
        })
    }

    enum Number {
        Int(i64),
        Float(f64),
    }

    /// `[+-]digits[.digits]`; no exponent, no underscores, no whitespace. An
    /// integer that overflows `i64` is not a number.
    fn parse_number(bytes: &[u8]) -> Option<Number> {
        let (negative, digits) = match bytes.first() {
            Some(b'-') => (true, &bytes[1..]),
            Some(b'+') => (false, &bytes[1..]),
            _ => (false, bytes),
        };
        let int_len = digits.iter().take_while(|b| b.is_ascii_digit()).count();
        let (int_part, rest) = digits.split_at(int_len);
        let frac_part = match rest {
            [] => None,
            [b'.', frac @ ..] if frac.iter().all(u8::is_ascii_digit) => Some(frac),
            _ => return None,
        };
        if int_part.is_empty() && frac_part.is_none_or(<[u8]>::is_empty) {
            return None;
        }
        let mut int_value: i64 = 0;
        for &b in int_part {
            int_value = int_value
                .checked_mul(10)?
                .checked_add(i64::from(b - b'0'))?;
        }
        match frac_part {
            None => Some(Number::Int(if negative { -int_value } else { int_value })),
            Some(frac) => {
                let text = format!(
                    "{}.{}",
                    std::str::from_utf8(int_part)
                        .ok()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("0"),
                    std::str::from_utf8(frac)
                        .ok()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("0"),
                );
                let x: f64 = text.parse().ok()?;
                Some(Number::Float(if negative { -x } else { x }))
            }
        }
    }

    /// Seconds (or milliseconds beyond the watershed) since the epoch, plus
    /// extra microseconds. The result is aware, UTC.
    pub fn datetime_from_timestamp(timestamp: i64, microsecond: u32) -> Result<PyDateTime, Error> {
        let abs = timestamp.checked_abs().ok_or(Error::DateTooSmall)?;
        let (mut second, mut total_micro) = if abs <= MS_WATERSHED {
            (timestamp, i64::from(microsecond))
        } else {
            (
                timestamp.div_euclid(1000),
                timestamp.rem_euclid(1000) * 1000 + i64::from(microsecond),
            )
        };
        if total_micro >= 1_000_000 {
            second = second
                .checked_add(total_micro / 1_000_000)
                .ok_or(Error::DateTooLarge)?;
            total_micro %= 1_000_000;
        }
        if second < UNIX_0000 {
            return Err(Error::DateTooSmall);
        }
        if second > UNIX_9999 {
            return Err(Error::DateTooLarge);
        }
        let days = second.div_euclid(86_400);
        let second_of_day =
            u32::try_from(second.rem_euclid(86_400)).map_err(|_| Error::DateTooLarge)?;
        let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).ok_or(Error::DateTooLarge)?;
        let date = epoch
            .checked_add_signed(chrono::Duration::days(days))
            .ok_or(if days < 0 {
                Error::DateTooSmall
            } else {
                Error::DateTooLarge
            })?;
        let micro = u32::try_from(total_micro).map_err(|_| Error::DateTooLarge)?;
        let time =
            chrono::NaiveTime::from_num_seconds_from_midnight_opt(second_of_day, micro * 1000)
                .ok_or(Error::DateTooLarge)?;
        Ok(PyDateTime {
            naive: NaiveDateTime::new(date, time),
            utc_offset_s: Some(0),
        })
    }

    /// A float timestamp: whole seconds plus the fraction rounded to the
    /// nearest microsecond. Infinite values saturate (and are out of range).
    pub fn datetime_from_float(x: f64) -> Result<PyDateTime, Error> {
        let floor = x.floor();
        // `as` saturates: +inf → i64::MAX (too large), -inf → i64::MIN (too small).
        #[allow(clippy::cast_possible_truncation)]
        let second = floor as i64;
        let micro_f = ((x - floor) * 1_000_000.0).round();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let micro = if micro_f.is_finite() && micro_f > 0.0 {
            micro_f as u32
        } else {
            0
        };
        datetime_from_timestamp(second, micro)
    }
}

// ---------------------------------------------------------------------------
// Query strings
// ---------------------------------------------------------------------------

/// The query parameters of a request, decoded as Starlette does
/// (`parse_qsl(keep_blank_values=True)`): `&` separates pairs, `+` is a space,
/// percent-escapes are UTF-8 with replacement, and a key without `=` has the
/// value `""`. Extracting it never fails.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryParams(Vec<(String, String)>);

impl QueryParams {
    /// Decode a raw query string (the part after `?`).
    pub fn parse(raw: Option<&str>) -> Self {
        let mut pairs = Vec::new();
        for item in raw.unwrap_or("").split('&') {
            if item.is_empty() {
                continue;
            }
            let (key, value) = item.split_once('=').unwrap_or((item, ""));
            pairs.push((percent_decode(key), percent_decode(value)));
        }
        Self(pairs)
    }

    /// The value FastAPI gives a scalar parameter: the **last** occurrence.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    /// Every pair, in request order.
    pub fn pairs(&self) -> &[(String, String)] {
        &self.0
    }
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let hex = |b: u8| {
        char::from(b)
            .to_digit(16)
            .and_then(|d| u8::try_from(d).ok())
    };
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' => match (
                bytes.get(i + 1).copied().and_then(hex),
                bytes.get(i + 2).copied().and_then(hex),
            ) {
                (Some(hi), Some(lo)) => {
                    out.push(hi * 16 + lo);
                    i += 2;
                }
                _ => out.push(b'%'),
            },
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[async_trait]
impl<S: Send + Sync> FromRequestParts<S> for QueryParams {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        Ok(Self::parse(parts.uri.query()))
    }
}

// ---------------------------------------------------------------------------
// Bodies
// ---------------------------------------------------------------------------

/// The request body, read in full with no size limit (`/upload_image` checks
/// its own 25 MB limit in the handler, as Python does), and the content type.
/// Extracting it never fails; a transport error yields an empty body.
#[derive(Debug, Clone, Default)]
pub struct RawBody {
    /// The `Content-Type` header, verbatim.
    pub content_type: Option<String>,
    /// The body bytes.
    pub bytes: Bytes,
}

impl RawBody {
    /// A JSON body, for tests and internal callers.
    pub fn json(text: impl Into<Bytes>) -> Self {
        Self {
            content_type: Some("application/json".to_owned()),
            bytes: text.into(),
        }
    }

    /// `true` if FastAPI would run `json.loads` on this body: main type
    /// `application` and subtype `json` or `*+json`.
    pub fn is_json(&self) -> bool {
        let Some(content_type) = self.content_type.as_deref() else {
            return false;
        };
        let essence = content_type
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match essence.split_once('/') {
            Some(("application", subtype)) => subtype == "json" || subtype.ends_with("+json"),
            _ => false,
        }
    }

    /// What FastAPI hands to body validation.
    pub fn parse(&self) -> ParsedBody {
        if self.bytes.is_empty() {
            return ParsedBody::Missing;
        }
        if !self.is_json() {
            return ParsedBody::Bytes(self.bytes.clone());
        }
        match pyjson::loads_bytes(&self.bytes) {
            Ok(value) => ParsedBody::Json(value),
            Err(error) if is_json_decode_error(error.message) => {
                // Python reports the position in characters of the decoded text.
                let bom = if self.bytes.starts_with(b"\xEF\xBB\xBF") {
                    3
                } else {
                    0
                };
                let upto = error.offset.clamp(bom, self.bytes.len());
                let pos = String::from_utf8_lossy(&self.bytes[bom..upto])
                    .chars()
                    .count();
                ParsedBody::InvalidJson {
                    pos,
                    msg: error.message,
                }
            }
            Err(_) => ParsedBody::Unparsable,
        }
    }
}

/// `json.JSONDecodeError` messages; any other failure of `json.loads`
/// (`UnicodeDecodeError`, `RecursionError`, the int digit limit) is not a
/// validation error for FastAPI but a 400.
fn is_json_decode_error(message: &str) -> bool {
    [
        "Expecting",
        "Extra data",
        "Invalid",
        "Unterminated",
        "Unexpected UTF-8 BOM",
    ]
    .iter()
    .any(|prefix| message.starts_with(prefix))
}

/// The outcome of FastAPI's body parsing, before model validation.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedBody {
    /// No body bytes: the `body` parameter is missing.
    Missing,
    /// A parsed JSON document.
    Json(PyValue),
    /// A body that is not declared JSON: validated as `bytes` (and refused by
    /// every model).
    Bytes(Bytes),
    /// `json.JSONDecodeError` at character `pos`.
    InvalidJson {
        /// Character position of the error.
        pos: usize,
        /// `JSONDecodeError.msg`.
        msg: &'static str,
    },
    /// Another exception while parsing: FastAPI answers
    /// `400 {"detail":"There was an error parsing the body"}`.
    Unparsable,
}

#[async_trait]
impl<S: Send + Sync> FromRequest<S> for RawBody {
    type Rejection = std::convert::Infallible;

    async fn from_request(req: Request, _state: &S) -> Result<Self, Self::Rejection> {
        let content_type = req
            .headers()
            .get(http::header::CONTENT_TYPE)
            .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned());
        let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        Ok(Self {
            content_type,
            bytes,
        })
    }
}

// ---------------------------------------------------------------------------
// Validation errors
// ---------------------------------------------------------------------------

/// One element of an error location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loc {
    /// A parameter source (`body`, `query`, `path`) or a field name.
    Key(String),
    /// A position (the character offset of a JSON syntax error).
    Index(usize),
}

impl From<&str> for Loc {
    fn from(key: &str) -> Self {
        Loc::Key(key.to_owned())
    }
}

/// One Pydantic error as FastAPI reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationItem {
    /// Error type, e.g. `missing`.
    pub kind: String,
    /// Location, e.g. `('body', 'max_frames')`.
    pub loc: Vec<Loc>,
    /// Message.
    pub msg: String,
    /// Python `repr` of the offending input.
    pub input_repr: String,
    /// `ctx` entries: key and Python `repr` of the value.
    pub ctx: Vec<(String, String)>,
}

impl ValidationItem {
    fn from_coerce(error: CoerceError, loc: Vec<Loc>, input_repr: String) -> Self {
        Self {
            kind: error.kind.to_owned(),
            loc,
            msg: error.msg,
            input_repr,
            ctx: error
                .ctx
                .into_iter()
                .map(|(k, v)| (k.to_owned(), py_repr_str(&v)))
                .collect(),
        }
    }

    /// A required parameter or field that is absent.
    pub fn missing(loc: Vec<Loc>, input_repr: String) -> Self {
        Self {
            kind: "missing".to_owned(),
            loc,
            msg: "Field required".to_owned(),
            input_repr,
            ctx: Vec::new(),
        }
    }
}

/// Python `repr` of the error dict, as it appears inside `str(exc)`:
/// `{'type': 'missing', 'loc': ('body',), 'msg': 'Field required', 'input': None}`.
impl fmt::Display for ValidationItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{'type': {}, 'loc': (", py_repr_str(&self.kind))?;
        for (i, part) in self.loc.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            match part {
                Loc::Key(key) => f.write_str(&py_repr_str(key))?,
                Loc::Index(index) => write!(f, "{index}")?,
            }
        }
        if self.loc.len() == 1 {
            f.write_str(",")?;
        }
        write!(
            f,
            "), 'msg': {}, 'input': {}",
            py_repr_str(&self.msg),
            self.input_repr
        )?;
        if !self.ctx.is_empty() {
            f.write_str(", 'ctx': {")?;
            for (i, (key, value_repr)) in self.ctx.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{}: {}", py_repr_str(key), value_repr)?;
            }
            f.write_str("}")?;
        }
        f.write_str("}")
    }
}

/// How model-level type errors are reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelMode {
    /// Through FastAPI: `model_attributes_type`.
    Http,
    /// `Model.model_validate(obj)` directly: `model_type` with
    /// `ctx.class_name` (the form in `fixtures/coercion/models.json`).
    Python,
}

/// A request-body model: its Pydantic class name and how to read its fields.
pub trait BodyModel: Sized {
    /// The Pydantic class name.
    const NAME: &'static str;

    /// Read every field through `fields` (all of them, so that every error is
    /// collected), then build the model if none failed.
    fn from_fields(fields: &mut FieldReader<'_>) -> Option<Self>;
}

/// Reads the fields of one JSON object for a [`BodyModel`], recording errors.
#[derive(Debug)]
pub struct FieldReader<'a> {
    object: &'a PyValue,
    prefix: Vec<Loc>,
    mode: ModelMode,
    items: &'a mut Vec<ValidationItem>,
}

impl<'a> FieldReader<'a> {
    fn loc(&self, name: &str) -> Vec<Loc> {
        let mut loc = self.prefix.clone();
        loc.push(Loc::from(name));
        loc
    }

    fn required<T>(
        &mut self,
        name: &str,
        coerce: impl FnOnce(Input<'_>) -> Result<T, CoerceError>,
    ) -> Option<T> {
        match self.object.get(name) {
            None => {
                self.items.push(ValidationItem::missing(
                    self.loc(name),
                    py_repr(self.object),
                ));
                None
            }
            Some(value) => self.coerce(name, value, coerce),
        }
    }

    fn coerce<T>(
        &mut self,
        name: &str,
        value: &PyValue,
        coerce: impl FnOnce(Input<'_>) -> Result<T, CoerceError>,
    ) -> Option<T> {
        match coerce(Input::Json(value)) {
            Ok(v) => Some(v),
            Err(error) => {
                self.items.push(ValidationItem::from_coerce(
                    error,
                    self.loc(name),
                    py_repr(value),
                ));
                None
            }
        }
    }

    /// An absent field takes `default`; `null` is an error unless the
    /// coercion accepts it.
    fn defaulted<T>(
        &mut self,
        name: &str,
        default: impl FnOnce() -> T,
        coerce: impl FnOnce(Input<'_>) -> Result<T, CoerceError>,
    ) -> Option<T> {
        match self.object.get(name) {
            None => Some(default()),
            Some(value) => self.coerce(name, value, coerce),
        }
    }

    /// `Optional[T] = None`: absent or `null` is `None`.
    fn optional<T>(
        &mut self,
        name: &str,
        coerce: impl FnOnce(Input<'_>) -> Result<T, CoerceError>,
    ) -> Option<Option<T>> {
        match self.object.get(name) {
            None | Some(PyValue::None) => Some(None),
            Some(value) => self.coerce(name, value, coerce).map(Some),
        }
    }

    /// `name: str` (required).
    pub fn req_str(&mut self, name: &str) -> Option<String> {
        self.required(name, lax_str).map(|s| s.to_string_lossy())
    }

    /// `name: Optional[str] = None`.
    pub fn opt_str(&mut self, name: &str) -> Option<Option<String>> {
        self.optional(name, lax_str)
            .map(|s| s.map(|s| s.to_string_lossy()))
    }

    /// `name: str = default`.
    pub fn str_or(&mut self, name: &str, default: &str) -> Option<String> {
        self.defaulted(name, || PyStr::from(default), lax_str)
            .map(|s| s.to_string_lossy())
    }

    /// `name: int` (required).
    pub fn req_int(&mut self, name: &str) -> Option<PyInt> {
        self.required(name, lax_int)
    }

    /// `name: int = default`.
    pub fn int_or(&mut self, name: &str, default: i64) -> Option<PyInt> {
        self.defaulted(name, || PyInt::from(default), lax_int)
    }

    /// `name: Optional[int] = None`.
    pub fn opt_int(&mut self, name: &str) -> Option<Option<PyInt>> {
        self.optional(name, lax_int)
    }

    /// `name: bool` (required).
    pub fn req_bool(&mut self, name: &str) -> Option<bool> {
        self.required(name, lax_bool)
    }

    /// `name: bool = default`.
    pub fn bool_or(&mut self, name: &str, default: bool) -> Option<bool> {
        self.defaulted(name, || default, lax_bool)
    }

    /// `name: float` (required).
    pub fn req_float(&mut self, name: &str) -> Option<f64> {
        self.required(name, lax_float)
    }

    /// `name: Optional[float] = None`.
    pub fn opt_float(&mut self, name: &str) -> Option<Option<f64>> {
        self.optional(name, lax_float)
    }

    /// `Optional[float]` under an alias, also accepted by its field name
    /// (`populate_by_name=True`); the alias wins and names the error.
    pub fn opt_float_aliased(&mut self, alias: &str, field_name: &str) -> Option<Option<f64>> {
        if self.object.get(alias).is_some() {
            self.optional(alias, lax_float)
        } else {
            match self.object.get(field_name) {
                None | Some(PyValue::None) => Some(None),
                Some(value) => self.coerce(alias, value, lax_float).map(Some),
            }
        }
    }

    /// `name: datetime` (required).
    pub fn req_datetime(&mut self, name: &str) -> Option<PyDateTime> {
        self.required(name, lax_datetime)
    }

    /// `name: date` (required).
    pub fn req_date(&mut self, name: &str) -> Option<NaiveDate> {
        self.required(name, lax_date)
    }

    /// A nested model with a default factory: absent means `T`'s defaults.
    pub fn nested_or_default<T: BodyModel>(&mut self, name: &str) -> Option<T> {
        static EMPTY: PyValue = PyValue::Dict(Vec::new());
        let loc = self.loc(name);
        let value = self.object.get(name).unwrap_or(&EMPTY);
        validate_model_at(value, loc, self.mode, self.items)
    }

    /// The object being read (for `extra="allow"` models).
    pub fn object(&self) -> &'a PyValue {
        self.object
    }
}

fn validate_model_at<T: BodyModel>(
    value: &PyValue,
    loc: Vec<Loc>,
    mode: ModelMode,
    items: &mut Vec<ValidationItem>,
) -> Option<T> {
    if value.as_dict().is_none() {
        items.push(match mode {
            ModelMode::Http => ValidationItem {
                kind: "model_attributes_type".to_owned(),
                loc,
                msg: "Input should be a valid dictionary or object to extract fields from"
                    .to_owned(),
                input_repr: py_repr(value),
                ctx: Vec::new(),
            },
            ModelMode::Python => ValidationItem {
                kind: "model_type".to_owned(),
                loc,
                msg: format!(
                    "Input should be a valid dictionary or instance of {}",
                    T::NAME
                ),
                input_repr: py_repr(value),
                ctx: vec![("class_name".to_owned(), py_repr_str(T::NAME))],
            },
        });
        return None;
    }
    let before = items.len();
    let mut reader = FieldReader {
        object: value,
        prefix: loc,
        mode,
        items,
    };
    let model = T::from_fields(&mut reader);
    if items.len() > before {
        None
    } else {
        model
    }
}

/// `Model.model_validate(value)`: the model, or Pydantic's errors with
/// locations relative to the model (the form of
/// `fixtures/coercion/models.json`).
pub fn validate_model<T: BodyModel>(value: &PyValue) -> Result<T, Vec<ValidationItem>> {
    let mut items = Vec::new();
    match validate_model_at::<T>(value, Vec::new(), ModelMode::Python, &mut items) {
        Some(model) if items.is_empty() => Ok(model),
        _ => Err(items),
    }
}

/// Collects the validation errors of one request in FastAPI's order and
/// produces the 422 envelope. See the module documentation.
#[derive(Debug, Default)]
pub struct Validator {
    items: Vec<ValidationItem>,
    unparsable_body: bool,
}

impl Validator {
    /// An empty collector.
    pub fn new() -> Self {
        Self::default()
    }

    fn param<T>(
        &mut self,
        source: &str,
        name: &str,
        raw: Option<&str>,
        coerce: impl FnOnce(Input<'_>) -> Result<T, CoerceError>,
    ) -> Option<Option<T>> {
        let Some(raw) = raw else { return Some(None) };
        match coerce(Input::Str(raw)) {
            Ok(v) => Some(Some(v)),
            Err(error) => {
                let loc = vec![Loc::from(source), Loc::from(name)];
                self.items
                    .push(ValidationItem::from_coerce(error, loc, py_repr_str(raw)));
                None
            }
        }
    }

    fn require<T>(&mut self, source: &str, name: &str, value: Option<Option<T>>) -> Option<T> {
        match value {
            Some(None) => {
                let loc = vec![Loc::from(source), Loc::from(name)];
                self.items
                    .push(ValidationItem::missing(loc, "None".to_owned()));
                None
            }
            Some(Some(v)) => Some(v),
            None => None,
        }
    }

    /// A required `str` query parameter.
    pub fn query_str(&mut self, query: &QueryParams, name: &str) -> Option<String> {
        let value = self.param("query", name, query.get(name), lax_str);
        self.require("query", name, value)
            .map(|s| s.to_string_lossy())
    }

    /// An optional `str` query parameter (`None` when absent). Never fails.
    pub fn query_opt_str(&mut self, query: &QueryParams, name: &str) -> Option<String> {
        query.get(name).map(str::to_owned)
    }

    /// A `str` query parameter with a default. Never fails.
    pub fn query_str_or(&mut self, query: &QueryParams, name: &str, default: &str) -> String {
        query.get(name).unwrap_or(default).to_owned()
    }

    /// An `int` query parameter with a default.
    pub fn query_int_or(&mut self, query: &QueryParams, name: &str, default: i64) -> Option<PyInt> {
        self.param("query", name, query.get(name), lax_int)
            .map(|v| v.unwrap_or_else(|| PyInt::from(default)))
    }

    /// A required `int` query parameter.
    pub fn query_int(&mut self, query: &QueryParams, name: &str) -> Option<PyInt> {
        let value = self.param("query", name, query.get(name), lax_int);
        self.require("query", name, value)
    }

    /// A required `bool` query parameter.
    pub fn query_bool(&mut self, query: &QueryParams, name: &str) -> Option<bool> {
        let value = self.param("query", name, query.get(name), lax_bool);
        self.require("query", name, value)
    }

    /// A required JSON body validated as model `T`.
    pub fn body<T: BodyModel>(&mut self, body: &RawBody) -> Option<T> {
        let loc = vec![Loc::from("body")];
        match body.parse() {
            ParsedBody::Missing => {
                self.items
                    .push(ValidationItem::missing(loc, "None".to_owned()));
                None
            }
            ParsedBody::InvalidJson { pos, msg } => {
                self.items.push(ValidationItem {
                    kind: "json_invalid".to_owned(),
                    loc: vec![Loc::from("body"), Loc::Index(pos)],
                    msg: "JSON decode error".to_owned(),
                    input_repr: "{}".to_owned(),
                    ctx: vec![("error".to_owned(), py_repr_str(msg))],
                });
                None
            }
            ParsedBody::Unparsable => {
                self.unparsable_body = true;
                None
            }
            ParsedBody::Bytes(bytes) => {
                self.items.push(ValidationItem {
                    kind: "model_attributes_type".to_owned(),
                    loc,
                    msg: "Input should be a valid dictionary or object to extract fields from"
                        .to_owned(),
                    input_repr: py_repr_bytes(&bytes),
                    ctx: Vec::new(),
                });
                None
            }
            ParsedBody::Json(value) => {
                validate_model_at(&value, loc, ModelMode::Http, &mut self.items)
            }
        }
    }

    /// Record a missing multipart part (`('body', name)`), e.g. the `file` of
    /// `/upload_image`.
    pub fn missing_form_field(&mut self, name: &str) {
        self.items.push(ValidationItem::missing(
            vec![Loc::from("body"), Loc::from(name)],
            "None".to_owned(),
        ));
    }

    /// Record an already-built error.
    pub fn push(&mut self, item: ValidationItem) {
        self.items.push(item);
    }

    /// `true` if no problem was recorded so far.
    pub fn is_ok(&self) -> bool {
        self.items.is_empty() && !self.unparsable_body
    }

    /// `Ok(())` if every parameter validated; otherwise the response FastAPI
    /// gives: the 400 for a body that could not be read as JSON at all, else
    /// the 422 envelope naming `route`.
    pub fn finish(self, route: &'static RouteInfo) -> Result<(), ApiError> {
        if self.unparsable_body {
            return Err(ApiError::http(
                http::StatusCode::BAD_REQUEST,
                "There was an error parsing the body",
            ));
        }
        if self.items.is_empty() {
            Ok(())
        } else {
            Err(ApiError::Validation {
                items: self.items,
                route,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_assets::test_support::fixture_json;
    use crate::wire::date_iso;
    use serde_json::Value;

    /// The fixture's `ok` cell for a successful coercion.
    #[derive(Debug, PartialEq)]
    enum Cell {
        Ok(Value),
        Err(String, String),
    }

    fn expected_cell(case: &Value) -> Cell {
        match case.get("ok") {
            Some(ok) => Cell::Ok(ok.clone()),
            None => Cell::Err(
                case["error"].as_str().unwrap().to_owned(),
                case["msg"].as_str().unwrap().to_owned(),
            ),
        }
    }

    fn err_cell(e: CoerceError) -> Cell {
        Cell::Err(e.kind.to_owned(), e.msg)
    }

    fn coerce_cell(type_name: &str, input: Input<'_>) -> Cell {
        let (base, optional) = match type_name
            .strip_prefix("Optional[")
            .and_then(|t| t.strip_suffix(']'))
        {
            Some(inner) => (inner, true),
            None => (type_name, false),
        };
        if optional && matches!(input, Input::Json(PyValue::None)) {
            return Cell::Ok(serde_json::json!({"type": "None"}));
        }
        match base {
            "int" => lax_int(input)
                .map(|v| Cell::Ok(serde_json::json!({"type": "int", "value": v.to_string()})))
                .unwrap_or_else(err_cell),
            "float" => lax_float(input)
                .map(|v| {
                    Cell::Ok(serde_json::json!({
                        "type": "float",
                        "repr": pycompat::pyfloat::float_repr(v),
                        // Python has one NaN bit pattern after parsing.
                        "bits": format!("{:016x}", if v.is_nan() { 0x7ff8_0000_0000_0000 } else { v.to_bits() }),
                    }))
                })
                .unwrap_or_else(err_cell),
            "bool" => lax_bool(input)
                .map(|v| Cell::Ok(serde_json::json!({"type": "bool", "value": v})))
                .unwrap_or_else(err_cell),
            "str" => lax_str(input)
                .map(|v| Cell::Ok(serde_json::json!({"type": "str", "value": v.to_string_lossy()})))
                .unwrap_or_else(err_cell),
            "datetime" => lax_datetime(input)
                .map(|v| {
                    Cell::Ok(serde_json::json!({"type": "datetime", "iso": v.isoformat(), "utc_offset_s": v.utc_offset_s}))
                })
                .unwrap_or_else(err_cell),
            "date" => lax_date(input)
                .map(|v| Cell::Ok(serde_json::json!({"type": "date", "iso": date_iso(v)})))
                .unwrap_or_else(err_cell),
            other => panic!("unknown type {other}"),
        }
    }

    /// L1: every cell of `fixtures/coercion/scalars.json` (10 types × body and
    /// query inputs, 1850 cells), generated from Pydantic.
    #[test]
    fn scalar_coercion_tables_match_pydantic() {
        let table = fixture_json("coercion/scalars.json");
        let types = table["types"].as_object().unwrap();
        assert_eq!(types.len(), 10);
        let mut cells = 0;
        let mut failures = Vec::new();
        for (type_name, sources) in types {
            for case in sources["body"].as_array().unwrap() {
                let text = case["input_json"].as_str().unwrap();
                let value =
                    pyjson::loads(text).unwrap_or_else(|e| panic!("fixture input {text}: {e}"));
                let got = coerce_cell(type_name, Input::Json(&value));
                if got != expected_cell(case) {
                    failures.push(format!(
                        "{type_name} body {text}: got {got:?}, want {:?}",
                        expected_cell(case)
                    ));
                }
                cells += 1;
            }
            for case in sources["query"].as_array().unwrap() {
                let text = case["input"].as_str().unwrap();
                let got = coerce_cell(type_name, Input::Str(text));
                if got != expected_cell(case) {
                    failures.push(format!(
                        "{type_name} query {text:?}: got {got:?}, want {:?}",
                        expected_cell(case)
                    ));
                }
                cells += 1;
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {cells} cells differ:\n{}",
            failures.len(),
            failures.join("\n")
        );
        assert_eq!(cells, 1850);
    }

    #[test]
    fn query_strings_decode_like_starlette() {
        let q = QueryParams::parse(Some(
            "subject_id=Zo%C3%AB%20%E2%80%94+x&fin=FIN-7&flag&a=1&a=2&bad=%zz%4",
        ));
        assert_eq!(q.get("subject_id"), Some("Zoë — x"));
        assert_eq!(q.get("fin"), Some("FIN-7"));
        assert_eq!(q.get("flag"), Some(""));
        assert_eq!(q.get("a"), Some("2"), "the last occurrence wins");
        assert_eq!(q.get("bad"), Some("%zz%4"));
        assert_eq!(q.get("missing"), None);
        assert!(QueryParams::parse(None).pairs().is_empty());
        assert_eq!(QueryParams::parse(Some("x=%ff")).get("x"), Some("\u{fffd}"));
    }

    #[test]
    fn body_parsing_follows_the_content_type() {
        let body = |ct: Option<&str>, bytes: &'static [u8]| RawBody {
            content_type: ct.map(str::to_owned),
            bytes: Bytes::from_static(bytes),
        };
        assert_eq!(
            body(Some("application/json"), b"").parse(),
            ParsedBody::Missing
        );
        assert_eq!(
            body(None, b"{}").parse(),
            ParsedBody::Bytes(Bytes::from_static(b"{}"))
        );
        assert_eq!(
            body(Some("text/plain"), b"{}").parse(),
            ParsedBody::Bytes(Bytes::from_static(b"{}"))
        );
        assert!(matches!(
            body(Some("application/json; charset=utf-8"), b"{}").parse(),
            ParsedBody::Json(_)
        ));
        assert!(matches!(
            body(Some("Application/Problem+JSON"), b"[1]").parse(),
            ParsedBody::Json(_)
        ));
        assert_eq!(
            body(Some("application/json"), b"{\"a\": ").parse(),
            ParsedBody::InvalidJson {
                pos: 6,
                msg: "Expecting value"
            }
        );
        // Position in characters, not bytes.
        assert_eq!(
            body(Some("application/json"), "{\"é\": 1,}".as_bytes()).parse(),
            ParsedBody::InvalidJson {
                pos: 8,
                msg: "Expecting property name enclosed in double quotes"
            }
        );
        assert_eq!(
            body(Some("application/json"), b"\"\xff\"").parse(),
            ParsedBody::Unparsable
        );
    }

    #[test]
    fn validation_item_repr() {
        let item = ValidationItem::missing(vec![Loc::from("body")], "None".into());
        assert_eq!(
            item.to_string(),
            "{'type': 'missing', 'loc': ('body',), 'msg': 'Field required', 'input': None}"
        );
        let item = ValidationItem {
            kind: "json_invalid".into(),
            loc: vec![Loc::from("body"), Loc::Index(6)],
            msg: "JSON decode error".into(),
            input_repr: "{}".into(),
            ctx: vec![("error".into(), py_repr_str("Expecting value"))],
        };
        assert_eq!(
            item.to_string(),
            "{'type': 'json_invalid', 'loc': ('body', 6), 'msg': 'JSON decode error', 'input': {}, 'ctx': {'error': 'Expecting value'}}"
        );
    }
}
