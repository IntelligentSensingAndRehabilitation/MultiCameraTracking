//! Python-compatible text formatting and parsing used by the health checks.
//!
//! The finding messages of `health.py` are f-strings, so floats appear as
//! `repr(float)` (`1.0s`), integers with `{x:,}` grouping, `None` as the text
//! `None`, and `OSError`s as `[Errno N] text: 'path'`. The parsers mirror
//! `int(text)` and `float(text)` closely enough for sysfs/procfs/env input.

use std::io;

/// The shortest round-trip decimal digits of a finite, non-zero float and the
/// position of its decimal point (`value = 0.DIGITS * 10^decpt`).
fn shortest_digits(value: f64) -> (String, i32) {
    // `{:e}` prints the shortest digits that round-trip, as `d[.ddd]e[-]N`.
    let text = format!("{:e}", value.abs());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text.as_str(), "0"));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let exponent: i32 = exponent.parse().unwrap_or(0);
    (digits, exponent + 1)
}

/// `repr(float)` (CPython's `float_repr_style == "short"`).
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".to_owned() } else { "-inf".to_owned() };
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    let (digits, decpt) = shortest_digits(value);
    let n = digits.len() as i32;
    let body = if decpt <= -4 || decpt > 16 {
        let exp = decpt - 1;
        let (first, rest) = digits.split_at(1);
        let mantissa = if rest.is_empty() { first.to_owned() } else { format!("{first}.{rest}") };
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{mantissa}e{exp_sign}{:02}", exp.abs())
    } else if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat((-decpt) as usize))
    } else if decpt >= n {
        format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        let (int_part, frac_part) = digits.split_at(decpt as usize);
        format!("{int_part}.{frac_part}")
    };
    format!("{sign}{body}")
}

/// A float as pydantic-core's JSON serializer writes it: the shortest
/// round-trip digits, plain notation for decimal exponents -5..=15 and
/// otherwise scientific with an explicit `+` on positive exponents (`2.0`,
/// `0.00001`, `1e-6`, `1e+16`, `1.5e+300`). Non-finite values become `null`.
pub fn float_json(value: f64) -> String {
    if !value.is_finite() {
        return "null".to_owned();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    let (digits, kk) = shortest_digits(value);
    let n = digits.len() as i32;
    let k = kk - n;
    let body = if k >= 0 && kk <= 16 {
        format!("{digits}{}.0", "0".repeat(k as usize))
    } else if kk > 0 && kk <= 16 {
        let (int_part, frac_part) = digits.split_at(kk as usize);
        format!("{int_part}.{frac_part}")
    } else if kk > -5 && kk <= 0 {
        format!("0.{}{digits}", "0".repeat((-kk) as usize))
    } else {
        let (first, rest) = digits.split_at(1);
        let exp = kk - 1;
        let exp_sign = if exp < 0 { "" } else { "+" };
        if rest.is_empty() {
            format!("{first}e{exp_sign}{exp}")
        } else {
            format!("{first}.{rest}e{exp_sign}{exp}")
        }
    };
    format!("{sign}{body}")
}

/// `f"{value:,}"` for an integer.
pub fn group_thousands(value: i64) -> String {
    let digits = value.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if value < 0 {
        out.push('-');
    }
    let lead = digits.len() % 3;
    for (i, ch) in digits.chars().enumerate() {
        if i != 0 && (i + 3 - lead).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// `str(x)` of an optional value inside an f-string: `None` when absent.
pub fn display_or_none<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "None".to_owned(), |v| v.to_string())
}

/// `str.isspace()` for one character: what `\s` matches in a `str` pattern
/// and what `str.strip()` removes.
pub fn is_space(ch: char) -> bool {
    ch.is_whitespace() || ('\x1c'..='\x1f').contains(&ch)
}

/// `text.strip()`.
pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// The first code point of every run of ten Unicode decimal digits (general
/// category `Nd`), Unicode 13.0 as in CPython 3.10. Each run is contiguous
/// and in value order.
const DECIMAL_ZEROS: [u32; 65] = [
    0x0030, 0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66,
    0x0CE6, 0x0D66, 0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946,
    0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0,
    0xA9F0, 0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0,
    0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50,
    0x11DA0, 0x16A60, 0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0,
    0x1E950, 0x1FBF0,
];

/// The value of a Unicode decimal digit: what `\d` matches in a `str`
/// pattern and what `int()` / `float()` accept (`'５'` and `'٥'` are 5;
/// `'²'` and `'①'` are not decimal digits).
pub fn decimal_digit(ch: char) -> Option<u32> {
    if ch.is_ascii() {
        return ch.to_digit(10);
    }
    let code = u32::from(ch);
    let run = DECIMAL_ZEROS.partition_point(|zero| *zero <= code).checked_sub(1)?;
    let value = code - DECIMAL_ZEROS[run];
    (value < 10).then_some(value)
}

/// Replace every Unicode decimal digit by its ASCII digit, as `int()` and
/// `float()` do before parsing.
fn ascii_digits(text: &str) -> std::borrow::Cow<'_, str> {
    if text.is_ascii() {
        return std::borrow::Cow::Borrowed(text);
    }
    text.chars()
        .map(|ch| decimal_digit(ch).and_then(|d| char::from_digit(d, 10)).unwrap_or(ch))
        .collect::<String>()
        .into()
}

/// Remove the single underscores Python allows between digits; `None` when an
/// underscore is misplaced.
fn strip_digit_underscores(text: &str) -> Option<String> {
    if !text.contains('_') {
        return Some(text.to_owned());
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &ch) in chars.iter().enumerate() {
        if ch == '_' {
            let before = i.checked_sub(1).and_then(|j| chars.get(j));
            let after = chars.get(i + 1);
            let ok = before.is_some_and(char::is_ascii_digit)
                && after.is_some_and(char::is_ascii_digit);
            if !ok {
                return None;
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

/// `int(text)` for decimal text: surrounding whitespace, an optional sign,
/// single underscores between digits and any Unicode decimal digit are
/// accepted. Values outside `i64` are
/// reported as unparseable (Python has no such limit; no health source
/// produces one).
pub fn parse_int(text: &str) -> Option<i64> {
    let text = ascii_digits(strip(text));
    let text = &*text;
    let (negative, body) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    let body = strip_digit_underscores(body)?;
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let signed = if negative { format!("-{body}") } else { body };
    signed.parse().ok()
}

/// `float(text)`: surrounding whitespace, a sign, `inf`/`infinity`/`nan` in
/// any case, exponents, underscores between digits and any Unicode decimal
/// digit are accepted.
pub fn parse_float(text: &str) -> Option<f64> {
    let text = ascii_digits(strip(text));
    let text = &*text;
    if text.is_empty() {
        return None;
    }
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let lower = body.to_ascii_lowercase();
    if matches!(lower.as_str(), "inf" | "infinity" | "nan") {
        return text.to_ascii_lowercase().parse().ok();
    }
    // Reject what Rust accepts and Python does not, and the reverse.
    let ok_chars = body.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-' | '_'));
    if !ok_chars || !body.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    let cleaned = strip_digit_underscores(text)?;
    cleaned.parse().ok()
}

/// `repr(str)` for the path shown in an `OSError` text.
pub fn str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `str(OSError)` for an I/O error: `[Errno 2] No such file or directory: 'ip'`
/// when the error carries an OS code, with the file name when one is known.
pub fn os_error_text(error: &io::Error, filename: Option<&str>) -> String {
    let Some(code) = error.raw_os_error() else {
        return error.to_string();
    };
    let text = error.to_string();
    let suffix = format!(" (os error {code})");
    let message = text.strip_suffix(&suffix).unwrap_or(&text);
    match filename {
        Some(name) => format!("[Errno {code}] {message}: {}", str_repr(name)),
        None => format!("[Errno {code}] {message}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        for (value, text) in [
            (1.0, "1.0"),
            (8.0, "8.0"),
            (0.5, "0.5"),
            (0.05, "0.05"),
            (2.5, "2.5"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (123456.789, "123456.789"),
            (-3.25, "-3.25"),
            (0.0, "0.0"),
            (1e100, "1e+100"),
            (f64::INFINITY, "inf"),
        ] {
            assert_eq!(float_repr(value), text);
        }
        assert_eq!(float_repr(f64::NAN), "nan");
        assert_eq!(float_repr(-0.0), "-0.0");
    }

    #[test]
    fn float_json_matches_pydantic_core() {
        for (value, text) in [
            (2.0, "2.0"),
            (15.0, "15.0"),
            (0.5, "0.5"),
            (1e15, "1000000000000000.0"),
            // Observed from pydantic-core 2.50 (`model_dump_json`).
            (1e16, "1e+16"),
            (-1e16, "-1e+16"),
            (1.2345e16, "1.2345e+16"),
            (9_007_199_254_740_992.0, "9007199254740992.0"),
            (1.797_693_134_862_315_7e308, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
            (0.000_015, "0.000015"),
            (0.00001, "0.00001"),
            (0.000001, "1e-6"),
            (1.5e-7, "1.5e-7"),
            (1.0 / 18000.0, "0.00005555555555555556"),
            (-10.25, "-10.25"),
        ] {
            assert_eq!(float_json(value), text);
        }
        assert_eq!(float_json(f64::NAN), "null");
        assert_eq!(float_json(f64::NEG_INFINITY), "null");
    }

    #[test]
    fn thousands_grouping() {
        assert_eq!(group_thousands(0), "0");
        assert_eq!(group_thousands(999), "999");
        assert_eq!(group_thousands(1000), "1,000");
        assert_eq!(group_thousands(212_992), "212,992");
        assert_eq!(group_thousands(10_000_000), "10,000,000");
        assert_eq!(group_thousands(-1_234_567), "-1,234,567");
        assert_eq!(group_thousands(i64::MIN), "-9,223,372,036,854,775,808");
    }

    #[test]
    fn int_parsing_follows_python() {
        assert_eq!(parse_int(" 9000\n"), Some(9000));
        assert_eq!(parse_int("+5"), Some(5));
        assert_eq!(parse_int("-5"), Some(-5));
        assert_eq!(parse_int("1_000"), Some(1000));
        assert_eq!(parse_int("1__000"), None);
        assert_eq!(parse_int("_1"), None);
        assert_eq!(parse_int(""), None);
        assert_eq!(parse_int("-"), None);
        assert_eq!(parse_int("12a"), None);
        assert_eq!(parse_int("1.0"), None);
        assert_eq!(parse_int("0x10"), None);
    }

    #[test]
    fn float_parsing_follows_python() {
        assert_eq!(parse_float("15.0"), Some(15.0));
        assert_eq!(parse_float(" 2 "), Some(2.0));
        assert_eq!(parse_float("1e3"), Some(1000.0));
        assert_eq!(parse_float(".5"), Some(0.5));
        assert_eq!(parse_float("1_0.5"), Some(10.5));
        assert_eq!(parse_float("-inf"), Some(f64::NEG_INFINITY));
        assert!(parse_float("NaN").is_some_and(f64::is_nan));
        assert_eq!(parse_float("not a number"), None);
        assert_eq!(parse_float(""), None);
        assert_eq!(parse_float("0x10"), None);
        assert_eq!(parse_float("_1"), None);
        assert_eq!(parse_float("e5"), None);
    }

    #[test]
    fn os_error_text_matches_python() {
        let e = io::Error::from_raw_os_error(2);
        assert_eq!(os_error_text(&e, Some("ip")), "[Errno 2] No such file or directory: 'ip'");
        let e = io::Error::from_raw_os_error(13);
        assert_eq!(os_error_text(&e, Some("/a/b")), "[Errno 13] Permission denied: '/a/b'");
        assert_eq!(os_error_text(&e, None), "[Errno 13] Permission denied");
        assert_eq!(os_error_text(&io::Error::other("boom"), Some("x")), "boom");
        assert_eq!(str_repr("it's"), "\"it's\"");
    }

    #[test]
    fn whitespace_follows_python() {
        assert!(is_space(' ') && is_space('\n') && is_space('\x1c') && is_space('\u{a0}'));
        assert!(!is_space('a') && !is_space('\x1b'));
        assert_eq!(strip("\x1f 1 \n"), "1");
    }
}
