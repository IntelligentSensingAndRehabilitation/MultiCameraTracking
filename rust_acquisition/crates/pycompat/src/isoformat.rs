//! Python `datetime` text formats: `isoformat()`, `strftime` and `strptime`.
//!
//! The acquisition code writes and parses timestamps in a handful of fixed
//! shapes, and the bytes must match CPython's:
//!
//! * `datetime.utcnow().isoformat() + "Z"` in diagnostics envelopes. The
//!   fraction is **omitted** when `microsecond == 0` (K38), so the field is
//!   sometimes 20 and sometimes 27 characters long: [`isoformat_z`].
//! * `strftime("%Y%m%d_%H%M%S")` in recording names, and the inverse
//!   `strptime` when a rollover derives the next name: [`strftime`],
//!   [`strptime`]. CPython's `strptime` is lenient (`"2024-1-5"` parses with
//!   `%Y-%m-%d`), and glibc's `%Y` does not zero-pad years below 1000; both
//!   are reproduced because rollover names depend on them.
//!
//! Python's `datetime` has microsecond resolution; `chrono`'s nanoseconds are
//! truncated.
//!
//! Only the directives the acquisition code uses are implemented
//! (`%Y %m %d %H %M %S %f %%`). Anything else is reported as
//! [`TimeFormatError::Unsupported`] rather than approximated.

use std::fmt;

use chrono::{Datelike, NaiveDate, NaiveDateTime, Timelike};

/// Why a `strftime`/`strptime` call failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimeFormatError {
    /// Python raises `ValueError` (or `re.error` for a repeated directive):
    /// the text does not match the format, data remains after the match, the
    /// format is malformed, or the fields are not a valid date and time.
    Invalid(String),
    /// The format or the input uses something this module does not implement
    /// exactly (another directive, non-ASCII format text, non-ASCII digits).
    /// Python may well accept it.
    Unsupported(String),
}

impl fmt::Display for TimeFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TimeFormatError::Invalid(message) => f.write_str(message),
            TimeFormatError::Unsupported(message) => write!(f, "unsupported: {message}"),
        }
    }
}

impl std::error::Error for TimeFormatError {}

/// Python's `datetime.microsecond` for a `chrono` time.
fn microsecond(datetime: &NaiveDateTime) -> u32 {
    // chrono represents a leap second as nanosecond >= 1e9; Python has none.
    (datetime.nanosecond() / 1000).min(999_999)
}

/// `datetime.isoformat()` of a naive datetime: `2026-03-07T14:05:10.250000`,
/// or `2026-03-07T14:05:10` when the microsecond field is zero (K38).
#[must_use]
pub fn isoformat(datetime: &NaiveDateTime) -> String {
    isoformat_sep(datetime, 'T')
}

/// `datetime.isoformat(sep)`; with `' '` this is also `str(datetime)`.
#[must_use]
pub fn isoformat_sep(datetime: &NaiveDateTime, sep: char) -> String {
    let mut out = format!(
        "{:04}-{:02}-{:02}{}{:02}:{:02}:{:02}",
        datetime.year(),
        datetime.month(),
        datetime.day(),
        sep,
        datetime.hour(),
        datetime.minute(),
        datetime.second().min(59),
    );
    let micro = microsecond(datetime);
    if micro != 0 {
        out.push_str(&format!(".{micro:06}"));
    }
    out
}

/// `datetime.utcnow().isoformat() + "Z"`: the `ts` field of diagnostics
/// envelopes (K38). No fraction when the microsecond field is zero.
#[must_use]
pub fn isoformat_z(utc: &NaiveDateTime) -> String {
    let mut out = isoformat(utc);
    out.push('Z');
    out
}

/// `date.isoformat()`: `2026-03-07`.
#[must_use]
pub fn date_isoformat(date: NaiveDate) -> String {
    format!("{:04}-{:02}-{:02}", date.year(), date.month(), date.day())
}

/// `datetime.strftime(format)` for the directives `%Y %m %d %H %M %S %f %%`.
///
/// `%Y` is the year without padding, as glibc prints it (`999`, not `0999`);
/// `%f` is six digits.
///
/// # Errors
///
/// [`TimeFormatError::Unsupported`] for any other directive, a trailing `%`
/// or non-ASCII format text (whose handling depends on the C library and
/// locale).
pub fn strftime(datetime: &NaiveDateTime, format: &str) -> Result<String, TimeFormatError> {
    if !format.is_ascii() {
        return Err(TimeFormatError::Unsupported(
            "non-ASCII strftime format".to_owned(),
        ));
    }
    let mut out = String::with_capacity(format.len() + 8);
    let mut chars = format.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&datetime.year().to_string()),
            Some('m') => out.push_str(&format!("{:02}", datetime.month())),
            Some('d') => out.push_str(&format!("{:02}", datetime.day())),
            Some('H') => out.push_str(&format!("{:02}", datetime.hour())),
            Some('M') => out.push_str(&format!("{:02}", datetime.minute())),
            Some('S') => out.push_str(&format!("{:02}", datetime.second().min(59))),
            Some('f') => out.push_str(&format!("{:06}", microsecond(datetime))),
            Some('%') => out.push('%'),
            Some(other) => {
                return Err(TimeFormatError::Unsupported(format!(
                    "strftime directive %{other}"
                )));
            }
            None => {
                return Err(TimeFormatError::Unsupported(
                    "strftime format ends with '%'".to_owned(),
                ));
            }
        }
    }
    Ok(out)
}

/// One character class of CPython's `_strptime` regular expressions.
#[derive(Clone, Copy)]
enum Class {
    /// `[lo-hi]`, ASCII.
    Range(u8, u8),
    /// A space.
    Space,
}

const DIGIT: Class = Class::Range(b'0', b'9');

/// One piece of a compiled format.
enum Piece {
    /// A directive: its field and its alternatives, in regex priority order.
    Field(Field, &'static [&'static [Class]]),
    /// `%f`: one to six ASCII digits, greedy.
    Fraction,
    /// A literal character, matched case-insensitively (the regex is compiled
    /// with `re.IGNORECASE`).
    Literal(char),
    /// One or more whitespace characters (`\s+`), greedy.
    Whitespace,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Year,
    Month,
    Day,
    Hour,
    Minute,
    Second,
}

// The alternatives of `_strptime.TimeRE`, in the order the regex tries them.
const YEAR: &[&[Class]] = &[&[DIGIT, DIGIT, DIGIT, DIGIT]];
const MONTH: &[&[Class]] = &[
    &[Class::Range(b'1', b'1'), Class::Range(b'0', b'2')],
    &[Class::Range(b'0', b'0'), Class::Range(b'1', b'9')],
    &[Class::Range(b'1', b'9')],
];
const DAY: &[&[Class]] = &[
    &[Class::Range(b'3', b'3'), Class::Range(b'0', b'1')],
    &[Class::Range(b'1', b'2'), DIGIT],
    &[Class::Range(b'0', b'0'), Class::Range(b'1', b'9')],
    &[Class::Range(b'1', b'9')],
    &[Class::Space, Class::Range(b'1', b'9')],
];
const HOUR: &[&[Class]] = &[
    &[Class::Range(b'2', b'2'), Class::Range(b'0', b'3')],
    &[Class::Range(b'0', b'1'), DIGIT],
    &[DIGIT],
];
const MINUTE: &[&[Class]] = &[&[Class::Range(b'0', b'5'), DIGIT], &[DIGIT]];
const SECOND: &[&[Class]] = &[
    &[Class::Range(b'6', b'6'), Class::Range(b'0', b'1')],
    &[Class::Range(b'0', b'5'), DIGIT],
    &[DIGIT],
];

#[derive(Default, Clone, Copy)]
struct Fields {
    values: [Option<u32>; 6],
    fraction: Option<u32>,
}

/// Python's `str.isspace`-style `\s` for the characters that can occur here.
fn is_regex_space(ch: char) -> bool {
    // `\s` in a str pattern is Unicode whitespace: `str.isspace()`. That set
    // is char::is_whitespace plus the four information separators.
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn literal_matches(literal: char, ch: char) -> bool {
    if literal.eq_ignore_ascii_case(&ch) {
        return true;
    }
    // The two non-ASCII characters whose simple case folding is an ASCII
    // letter; `re.IGNORECASE` matches them.
    matches!(
        (literal.to_ascii_lowercase(), ch),
        ('k', '\u{212A}') | ('s', '\u{017F}')
    )
}

/// Matches `pieces[index..]` at `text[pos..]` with regex backtracking order.
/// Returns the end position of the first match found.
fn match_pieces(pieces: &[Piece], index: usize, text: &[char], pos: usize, fields: &mut Fields) -> Option<usize> {
    let Some(piece) = pieces.get(index) else {
        return Some(pos);
    };
    match piece {
        Piece::Literal(literal) => {
            let ch = *text.get(pos)?;
            if literal_matches(*literal, ch) {
                match_pieces(pieces, index + 1, text, pos + 1, fields)
            } else {
                None
            }
        }
        Piece::Whitespace => {
            let mut run = 0;
            while text.get(pos + run).is_some_and(|&ch| is_regex_space(ch)) {
                run += 1;
            }
            // Greedy: longest run first, at least one.
            (1..=run)
                .rev()
                .find_map(|len| match_pieces(pieces, index + 1, text, pos + len, fields))
        }
        Piece::Fraction => {
            let mut run = 0;
            while run < 6 && text.get(pos + run).is_some_and(char::is_ascii_digit) {
                run += 1;
            }
            for len in (1..=run).rev() {
                let mut value: u32 = 0;
                for ch in &text[pos..pos + len] {
                    value = value * 10 + ch.to_digit(10).expect("ASCII digit");
                }
                // "5" means 500000 microseconds.
                let saved = fields.fraction;
                fields.fraction = Some(value * 10u32.pow(6 - u32::try_from(len).expect("<= 6")));
                if let Some(end) = match_pieces(pieces, index + 1, text, pos + len, fields) {
                    return Some(end);
                }
                fields.fraction = saved;
            }
            None
        }
        Piece::Field(field, alternatives) => {
            'alternatives: for alternative in *alternatives {
                let mut value: u32 = 0;
                for (offset, class) in alternative.iter().enumerate() {
                    let Some(&ch) = text.get(pos + offset) else {
                        continue 'alternatives;
                    };
                    match class {
                        Class::Space => {
                            if ch != ' ' {
                                continue 'alternatives;
                            }
                        }
                        Class::Range(lo, hi) => {
                            if !(char::from(*lo)..=char::from(*hi)).contains(&ch) {
                                continue 'alternatives;
                            }
                            value = value * 10 + ch.to_digit(10).expect("ASCII digit");
                        }
                    }
                }
                let slot = *field as usize;
                let saved = fields.values[slot];
                fields.values[slot] = Some(value);
                if let Some(end) = match_pieces(pieces, index + 1, text, pos + alternative.len(), fields) {
                    return Some(end);
                }
                fields.values[slot] = saved;
            }
            None
        }
    }
}

/// `datetime.strptime(text, format)` for the directives
/// `%Y %m %d %H %M %S %f %%`, literal text and whitespace.
///
/// Follows CPython's `_strptime`: the format becomes a regular expression
/// whose numeric fields accept one or two digits (`%m` is
/// `1[0-2]|0[1-9]|[1-9]`), literals match case-insensitively, a run of
/// whitespace in the format matches any run of whitespace, and the whole
/// input must be consumed. Missing fields default to 1900-01-01 00:00:00.
///
/// # Errors
///
/// [`TimeFormatError::Invalid`] where Python raises; [`TimeFormatError::Unsupported`]
/// for other directives, non-ASCII format text, and input containing
/// non-ASCII numeric characters (CPython's `\d` accepts every Unicode decimal
/// digit; that table is not reproduced here).
pub fn strptime(text: &str, format: &str) -> Result<NaiveDateTime, TimeFormatError> {
    if !format.is_ascii() {
        return Err(TimeFormatError::Unsupported(
            "non-ASCII strptime format".to_owned(),
        ));
    }
    if text.chars().any(|ch| !ch.is_ascii() && ch.is_numeric()) {
        return Err(TimeFormatError::Unsupported(
            "non-ASCII digits in strptime input".to_owned(),
        ));
    }
    let pieces = compile_format(format)?;
    let chars: Vec<char> = text.chars().collect();
    let mut fields = Fields::default();
    let mismatch = || {
        TimeFormatError::Invalid(format!(
            "time data {text:?} does not match format {format:?}"
        ))
    };
    let end = match_pieces(&pieces, 0, &chars, 0, &mut fields).ok_or_else(mismatch)?;
    if end != chars.len() {
        let rest: String = chars[end..].iter().collect();
        return Err(TimeFormatError::Invalid(format!(
            "unconverted data remains: {rest}"
        )));
    }
    let get = |field: Field| fields.values[field as usize];
    let month = get(Field::Month).unwrap_or(1);
    let day = get(Field::Day).unwrap_or(1);
    // Without %Y the year is 1900, so "Feb 29" is rejected: `_strptime` parses
    // it in a leap year but then hands 1900 to `datetime`.
    let year = get(Field::Year).unwrap_or(1900);
    let invalid = |what: &str| TimeFormatError::Invalid(what.to_owned());
    if !(1..=9999).contains(&year) {
        return Err(invalid("year is out of range"));
    }
    let date = NaiveDate::from_ymd_opt(i32::try_from(year).expect("<= 9999"), month, day)
        .ok_or_else(|| invalid("day is out of range for month"))?;
    let second = get(Field::Second).unwrap_or(0);
    if second > 59 {
        // `%S` matches 60 and 61, which `datetime` then refuses.
        return Err(invalid("second must be in 0..59"));
    }
    date.and_hms_micro_opt(
        get(Field::Hour).unwrap_or(0),
        get(Field::Minute).unwrap_or(0),
        second,
        fields.fraction.unwrap_or(0),
    )
    .ok_or_else(|| invalid("time fields out of range"))
}

fn compile_format(format: &str) -> Result<Vec<Piece>, TimeFormatError> {
    let mut pieces = Vec::new();
    let mut seen: Vec<char> = Vec::new();
    let mut chars = format.chars().peekable();
    while let Some(ch) = chars.next() {
        if is_regex_space(ch) {
            while chars.peek().is_some_and(|&next| is_regex_space(next)) {
                chars.next();
            }
            pieces.push(Piece::Whitespace);
            continue;
        }
        if ch != '%' {
            pieces.push(Piece::Literal(ch));
            continue;
        }
        let Some(directive) = chars.next() else {
            return Err(TimeFormatError::Invalid("stray %% in format".to_owned()));
        };
        let piece = match directive {
            'Y' => Piece::Field(Field::Year, YEAR),
            'm' => Piece::Field(Field::Month, MONTH),
            'd' => Piece::Field(Field::Day, DAY),
            'H' => Piece::Field(Field::Hour, HOUR),
            'M' => Piece::Field(Field::Minute, MINUTE),
            'S' => Piece::Field(Field::Second, SECOND),
            'f' => Piece::Fraction,
            '%' => {
                pieces.push(Piece::Literal('%'));
                continue;
            }
            other => {
                return Err(TimeFormatError::Unsupported(format!(
                    "strptime directive %{other}"
                )));
            }
        };
        if seen.contains(&directive) {
            // The regex would define the same group twice: `re.error`.
            return Err(TimeFormatError::Invalid(format!(
                "redefinition of group name {directive:?}"
            )));
        }
        seen.push(directive);
        pieces.push(piece);
    }
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dt(y: i32, mo: u32, d: u32, h: u32, mi: u32, s: u32, us: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(y, mo, d)
            .unwrap()
            .and_hms_micro_opt(h, mi, s, us)
            .unwrap()
    }

    #[test]
    fn isoformat_omits_zero_fraction() {
        assert_eq!(isoformat(&dt(2026, 3, 7, 14, 5, 10, 250_000)), "2026-03-07T14:05:10.250000");
        assert_eq!(isoformat(&dt(2026, 3, 7, 14, 5, 10, 0)), "2026-03-07T14:05:10");
        assert_eq!(isoformat_z(&dt(2026, 3, 7, 14, 5, 10, 0)), "2026-03-07T14:05:10Z");
        assert_eq!(isoformat_z(&dt(2026, 3, 7, 14, 5, 10, 1)), "2026-03-07T14:05:10.000001Z");
        assert_eq!(isoformat_sep(&dt(987, 1, 2, 3, 4, 5, 6), ' '), "0987-01-02 03:04:05.000006");
        assert_eq!(date_isoformat(NaiveDate::from_ymd_opt(2026, 12, 9).unwrap()), "2026-12-09");
    }

    #[test]
    fn isoformat_truncates_nanoseconds() {
        let nanos = NaiveDate::from_ymd_opt(2026, 1, 1)
            .unwrap()
            .and_hms_nano_opt(0, 0, 0, 999)
            .unwrap();
        assert_eq!(isoformat(&nanos), "2026-01-01T00:00:00");
        let almost = NaiveDate::from_ymd_opt(2026, 1, 1)
            .unwrap()
            .and_hms_nano_opt(0, 0, 0, 1_999)
            .unwrap();
        assert_eq!(isoformat(&almost), "2026-01-01T00:00:00.000001");
    }

    #[test]
    fn strftime_directives() {
        let value = dt(2026, 3, 7, 4, 5, 9, 42);
        assert_eq!(strftime(&value, "%Y%m%d_%H%M%S").unwrap(), "20260307_040509");
        assert_eq!(strftime(&value, "%Y-%m-%d %H:%M:%S.%f").unwrap(), "2026-03-07 04:05:09.000042");
        assert_eq!(strftime(&value, "100%%").unwrap(), "100%");
        assert_eq!(strftime(&dt(999, 1, 1, 0, 0, 0, 0), "%Y%m%d").unwrap(), "9990101");
        assert!(matches!(strftime(&value, "%j"), Err(TimeFormatError::Unsupported(_))));
        assert!(matches!(strftime(&value, "abc%"), Err(TimeFormatError::Unsupported(_))));
    }

    #[test]
    fn strptime_strict_shapes() {
        assert_eq!(strptime("20260307_140510", "%Y%m%d_%H%M%S").unwrap(), dt(2026, 3, 7, 14, 5, 10, 0));
        assert_eq!(strptime("2026-03-07", "%Y-%m-%d").unwrap(), dt(2026, 3, 7, 0, 0, 0, 0));
        assert_eq!(
            strptime("2026-03-07 14:05:10.25", "%Y-%m-%d %H:%M:%S.%f").unwrap(),
            dt(2026, 3, 7, 14, 5, 10, 250_000)
        );
        assert_eq!(strptime("12", "%H").unwrap(), dt(1900, 1, 1, 12, 0, 0, 0));
        assert_eq!(strptime("0228", "%m%d").unwrap(), dt(1900, 2, 28, 0, 0, 0, 0));
        assert!(strptime("0229", "%m%d").is_err(), "1900 is not a leap year");
    }

    #[test]
    fn strptime_is_lenient_like_cpython() {
        // Single-digit fields.
        assert_eq!(strptime("2026-3-7", "%Y-%m-%d").unwrap(), dt(2026, 3, 7, 0, 0, 0, 0));
        // Backtracking: "2026111" is month 11, day 1, not month 1, day 11.
        assert_eq!(strptime("2026111", "%Y%m%d").unwrap(), dt(2026, 11, 1, 0, 0, 0, 0));
        // "20261_5": month "1" only, because "1_" is not a month.
        assert_eq!(strptime("20261_5", "%Y%m_%d").unwrap(), dt(2026, 1, 5, 0, 0, 0, 0));
        // Whitespace runs and case-insensitive literals.
        assert_eq!(strptime("2026 \t 03t07", "%Y %mT%d").unwrap(), dt(2026, 3, 7, 0, 0, 0, 0));
        // " 7" is a valid day.
        assert_eq!(strptime("202603 7", "%Y%m%d").unwrap(), dt(2026, 3, 7, 0, 0, 0, 0));
    }

    #[test]
    fn strptime_failures() {
        let invalid = |text: &str, format: &str| {
            assert!(
                matches!(strptime(text, format), Err(TimeFormatError::Invalid(_))),
                "{text:?} / {format:?}"
            );
        };
        invalid("20260307_1405100", "%Y%m%d_%H%M%S"); // unconverted data
        invalid("2026030", "%Y%m%d_%H%M%S");
        invalid("20260230", "%Y%m%d"); // Feb 30
        invalid("00000101", "%Y%m%d"); // year 0
        invalid("60", "%S"); // matches the regex, refused by datetime
        invalid("2026", "%Y%"); // stray %
        invalid("20262026", "%Y%Y"); // duplicate group
        invalid("x", "%Y");
        assert!(matches!(strptime("1", "%j"), Err(TimeFormatError::Unsupported(_))));
        assert!(matches!(
            strptime("２０２６", "%Y"),
            Err(TimeFormatError::Unsupported(_))
        ));
    }
}
