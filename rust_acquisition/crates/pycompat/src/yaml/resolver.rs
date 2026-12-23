//! Implicit typing of plain scalars: PyYAML's `Resolver` regular expressions
//! and `SafeConstructor` conversions, with the fail-closed policy of plan
//! §7.4.
//!
//! PyYAML implements YAML 1.1, where many innocent-looking plain scalars are
//! not strings: `yes`/`no`/`on`/`off` are booleans, `010` is octal 8, `1:30`
//! is the base-60 integer 90, `1_000` is 1000, `2024-01-05` is a `date`.
//! A loader that gets one of these wrong silently changes the config hash.
//!
//! [`resolve_plain`] therefore classifies every plain scalar with exact ports
//! of PyYAML's patterns and then:
//!
//! * converts the unambiguous forms exactly as PyYAML does: `null`/`~`/empty,
//!   `true`/`false` (any of PyYAML's spellings), decimal integers, decimal
//!   floats, `.inf`/`.nan`;
//! * returns [`Resolved::Ambiguous`] for every other form PyYAML would *not*
//!   load as a string (`yes`/`no`/`on`/`off`, octal, hexadecimal, binary,
//!   sexagesimal, digit-group underscores, timestamps, `<<`, `=`), so the
//!   caller can refuse the document;
//! * returns [`Resolved::Str`] for everything PyYAML loads as a string,
//!   including forms other YAML versions type differently (`1e5`, `+.5`,
//!   `0o17`, `y`, `n`, `True ` inside a longer scalar).

use crate::pyjson::PyInt;

/// CPython's default `sys.get_int_max_str_digits()`.
const INT_MAX_STR_DIGITS: usize = 4300;

/// The result of implicit resolution of one plain scalar.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Resolved {
    Null,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    /// PyYAML loads the scalar as `str`.
    Str,
    /// PyYAML does not load the scalar as `str`, and this loader refuses to
    /// reproduce the conversion. The payload names the YAML 1.1 form.
    Ambiguous(&'static str),
    /// PyYAML raises while converting the scalar.
    Invalid(&'static str),
}

/// Resolves a plain scalar as `yaml.safe_load` would, or flags it.
pub(super) fn resolve_plain(value: &str) -> Resolved {
    // PyYAML dispatches on the first character; the patterns below are
    // mutually exclusive, so the order of the checks does not matter.
    match value {
        "" | "~" | "null" | "Null" | "NULL" => return Resolved::Null,
        "true" | "True" | "TRUE" => return Resolved::Bool(true),
        "false" | "False" | "FALSE" => return Resolved::Bool(false),
        "yes" | "Yes" | "YES" | "no" | "No" | "NO" | "on" | "On" | "ON" | "off" | "Off" | "OFF" => {
            return Resolved::Ambiguous("YAML 1.1 boolean (yes/no/on/off)");
        }
        "<<" => return Resolved::Ambiguous("YAML merge key (<<)"),
        "=" => return Resolved::Ambiguous("YAML value key (=)"),
        _ => {}
    }
    let bytes = value.as_bytes();
    if !matches!(bytes[0], b'-' | b'+' | b'.' | b'0'..=b'9') || !value.is_ascii() {
        return Resolved::Str;
    }
    if let Some(resolved) = resolve_float(bytes) {
        return resolved;
    }
    if let Some(resolved) = resolve_int(value) {
        return resolved;
    }
    if bytes[0].is_ascii_digit() && is_timestamp(bytes) {
        return Resolved::Ambiguous("YAML 1.1 timestamp");
    }
    Resolved::Str
}

fn strip_sign(bytes: &[u8]) -> (bool, &[u8]) {
    match bytes.first() {
        Some(b'-') => (true, &bytes[1..]),
        Some(b'+') => (false, &bytes[1..]),
        _ => (false, bytes),
    }
}

/// Length of the longest prefix whose bytes all satisfy `accept`.
fn span(bytes: &[u8], accept: impl Fn(u8) -> bool) -> usize {
    bytes.iter().take_while(|&&b| accept(b)).count()
}

fn is_digit_or_underscore(b: u8) -> bool {
    b.is_ascii_digit() || b == b'_'
}

/// Matches `(?::[0-5]?[0-9])+` at the start of `bytes`; returns its length
/// (0 if there is no group).
fn sexagesimal_groups(bytes: &[u8]) -> usize {
    let mut pos = 0;
    loop {
        if bytes.get(pos) != Some(&b':') {
            return pos;
        }
        let first = bytes.get(pos + 1).copied();
        let second = bytes.get(pos + 2).copied();
        // Greedy `[0-5]?[0-9]`; giving back the optional digit never helps a
        // later `:` or `.` to match, so no backtracking is needed.
        match (first, second) {
            (Some(b'0'..=b'5'), Some(b'0'..=b'9')) => pos += 3,
            (Some(b'0'..=b'9'), _) => pos += 2,
            _ => return pos,
        }
    }
}

/// PyYAML's int pattern:
///
/// ```text
/// [-+]?0b[0-1_]+ | [-+]?0[0-7_]+ | [-+]?(?:0|[1-9][0-9_]*)
/// | [-+]?0x[0-9a-fA-F_]+ | [-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+
/// ```
fn resolve_int(value: &str) -> Option<Resolved> {
    let (_, body) = strip_sign(value.as_bytes());
    let first = *body.first()?;
    let all = |bytes: &[u8], accept: fn(u8) -> bool| !bytes.is_empty() && bytes.iter().all(|&b| accept(b));
    if body == b"0" {
        return Some(Resolved::Int(PyInt::ZERO));
    }
    if first == b'0' {
        let rest = &body[1..];
        if rest[0] == b'b' && all(&rest[1..], |b| matches!(b, b'0' | b'1' | b'_')) {
            return Some(Resolved::Ambiguous("YAML 1.1 binary integer"));
        }
        if rest[0] == b'x' && all(&rest[1..], |b| b.is_ascii_hexdigit() || b == b'_') {
            return Some(Resolved::Ambiguous("YAML 1.1 hexadecimal integer"));
        }
        if all(rest, |b| matches!(b, b'0'..=b'7' | b'_')) {
            return Some(Resolved::Ambiguous("YAML 1.1 octal integer (leading zero)"));
        }
        return None;
    }
    if !matches!(first, b'1'..=b'9') {
        return None;
    }
    let digits = span(body, is_digit_or_underscore);
    let rest = &body[digits..];
    if rest.is_empty() {
        if body.contains(&b'_') {
            return Some(Resolved::Ambiguous("YAML 1.1 integer with '_' digit separators"));
        }
        // `[-+]?[1-9][0-9]*`: Python `int(value)`, which CPython 3.10.7+
        // refuses beyond 4300 digits (`sys.get_int_max_str_digits()`).
        if body.len() > INT_MAX_STR_DIGITS {
            return Some(Resolved::Invalid(
                "integer exceeds CPython's 4300-digit limit for string conversion",
            ));
        }
        return Some(Resolved::Int(
            PyInt::parse_decimal(value).expect("matched decimal integer syntax"),
        ));
    }
    let groups = sexagesimal_groups(rest);
    if groups > 0 && groups == rest.len() {
        return Some(Resolved::Ambiguous("YAML 1.1 sexagesimal integer"));
    }
    None
}

/// Matches `(?:[eE][-+][0-9]+)?` followed by the end of input. The sign is
/// mandatory in PyYAML's pattern (`1.5e3` is a string).
fn exponent_then_end(bytes: &[u8]) -> bool {
    match bytes {
        [] => true,
        [b'e' | b'E', b'-' | b'+', digits @ ..] => !digits.is_empty() && digits.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

/// PyYAML's float pattern:
///
/// ```text
/// [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?
/// | \.[0-9][0-9_]*(?:[eE][-+][0-9]+)?
/// | [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
/// | [-+]?\.(?:inf|Inf|INF)
/// | \.(?:nan|NaN|NAN)
/// ```
fn resolve_float(bytes: &[u8]) -> Option<Resolved> {
    let (negative, body) = strip_sign(bytes);
    let signed = body.len() != bytes.len();
    match body {
        b".inf" | b".Inf" | b".INF" => {
            return Some(Resolved::Float(if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }));
        }
        b".nan" | b".NaN" | b".NAN" if !signed => return Some(Resolved::Float(f64::NAN)),
        _ => {}
    }
    let first = *body.first()?;
    let (int_part, frac_and_exp) = if first == b'.' {
        // Second alternative: no sign, at least one digit after the point.
        if signed || !body.get(1).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        (&body[..0], &body[1..])
    } else if first.is_ascii_digit() {
        let digits = span(body, is_digit_or_underscore);
        let rest = &body[digits..];
        match rest.first() {
            Some(b'.') => (&body[..digits], &rest[1..]),
            Some(b':') => {
                // Third alternative: sexagesimal float.
                let groups = sexagesimal_groups(rest);
                let tail = &rest[groups..];
                if groups > 0 && tail.first() == Some(&b'.') && tail[1..].iter().all(|&b| is_digit_or_underscore(b)) {
                    return Some(Resolved::Ambiguous("YAML 1.1 sexagesimal float"));
                }
                return None;
            }
            _ => return None,
        }
    } else {
        return None;
    };
    let frac = span(frac_and_exp, is_digit_or_underscore);
    let (frac_part, exponent) = frac_and_exp.split_at(frac);
    if !exponent_then_end(exponent) {
        return None;
    }
    if int_part.contains(&b'_') || frac_part.contains(&b'_') {
        return Some(Resolved::Ambiguous("YAML 1.1 float with '_' digit separators"));
    }
    // Python: sign * float(text). Spell the literal out fully so the result
    // does not depend on how lenient the Rust parser is about "1." or ".5".
    let text = |part: &[u8]| std::str::from_utf8(part).expect("ASCII").to_owned();
    let mut literal = String::with_capacity(body.len() + 2);
    literal.push_str(if int_part.is_empty() { "0" } else { "" });
    literal.push_str(&text(int_part));
    literal.push('.');
    literal.push_str(&text(frac_part));
    if frac_part.is_empty() {
        literal.push('0');
    }
    literal.push_str(&text(exponent));
    let magnitude: f64 = literal.parse().expect("validated float syntax");
    Some(Resolved::Float(if negative { -magnitude } else { magnitude }))
}

/// PyYAML's timestamp pattern:
///
/// ```text
/// [0-9]{4}-[0-9]{2}-[0-9]{2}
/// | [0-9]{4}-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9]{2}:[0-9]{2}
///   (?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?
/// ```
fn is_timestamp(bytes: &[u8]) -> bool {
    let digit = |pos: usize| bytes.get(pos).is_some_and(u8::is_ascii_digit);
    let is = |pos: usize, byte: u8| bytes.get(pos) == Some(&byte);
    if !(digit(0) && digit(1) && digit(2) && digit(3) && is(4, b'-')) {
        return false;
    }
    // One or two digits; the character after them is never a digit in the
    // pattern, so taking two when available is exact.
    let one_or_two = |pos: usize| -> Option<usize> {
        if !digit(pos) {
            None
        } else if digit(pos + 1) {
            Some(pos + 2)
        } else {
            Some(pos + 1)
        }
    };
    let Some(pos) = one_or_two(5) else { return false };
    if !is(pos, b'-') {
        return false;
    }
    let month_len = pos - 5;
    let Some(pos) = one_or_two(pos + 1) else { return false };
    let day_len = pos - (5 + month_len + 1);
    if pos == bytes.len() {
        // The date-only alternative requires exactly two digits each.
        return month_len == 2 && day_len == 2;
    }
    // Separator: [Tt] or one or more blanks.
    let mut pos = pos;
    if is(pos, b'T') || is(pos, b't') {
        pos += 1;
    } else {
        let blanks = span(&bytes[pos..], |b| b == b' ' || b == b'\t');
        if blanks == 0 {
            return false;
        }
        pos += blanks;
    }
    let Some(mut pos) = one_or_two(pos) else { return false };
    for _ in 0..2 {
        if !(is(pos, b':') && digit(pos + 1) && digit(pos + 2)) {
            return false;
        }
        pos += 3;
    }
    if is(pos, b'.') {
        pos += 1 + span(&bytes[pos + 1..], |b| b.is_ascii_digit());
    }
    if pos == bytes.len() {
        return true;
    }
    pos += span(&bytes[pos..], |b| b == b' ' || b == b'\t');
    if is(pos, b'Z') {
        return pos + 1 == bytes.len();
    }
    if !(is(pos, b'-') || is(pos, b'+')) {
        return false;
    }
    let after_sign = pos + 1;
    // `[0-9][0-9]?(?::[0-9][0-9])?` then the end: try both hour widths.
    [1usize, 2].into_iter().any(|width| {
        (0..width).all(|i| digit(after_sign + i)) && {
            let end = after_sign + width;
            end == bytes.len()
                || (is(end, b':') && digit(end + 1) && digit(end + 2) && end + 3 == bytes.len())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(text: &str) -> Resolved {
        Resolved::Int(PyInt::parse_decimal(text).unwrap())
    }

    fn ambiguous(value: &str) -> bool {
        matches!(resolve_plain(value), Resolved::Ambiguous(_))
    }

    #[test]
    fn exact_forms() {
        for null in ["", "~", "null", "Null", "NULL"] {
            assert_eq!(resolve_plain(null), Resolved::Null);
        }
        assert_eq!(resolve_plain("true"), Resolved::Bool(true));
        assert_eq!(resolve_plain("FALSE"), Resolved::Bool(false));
        assert_eq!(resolve_plain("0"), int("0"));
        assert_eq!(resolve_plain("-0"), int("0"));
        assert_eq!(resolve_plain("+17"), int("17"));
        assert_eq!(resolve_plain("23336090"), int("23336090"));
        assert_eq!(
            resolve_plain("123456789012345678901234567890"),
            int("123456789012345678901234567890")
        );
        assert_eq!(resolve_plain(&"9".repeat(4300)), int(&"9".repeat(4300)));
        assert!(matches!(resolve_plain(&"9".repeat(4301)), Resolved::Invalid(_)));
        assert!(matches!(resolve_plain(&format!("-{}", "9".repeat(4301))), Resolved::Invalid(_)));
        assert_eq!(resolve_plain("1.5"), Resolved::Float(1.5));
        assert_eq!(resolve_plain("1."), Resolved::Float(1.0));
        assert_eq!(resolve_plain(".5"), Resolved::Float(0.5));
        assert_eq!(resolve_plain("-1.5e+3"), Resolved::Float(-1500.0));
        assert_eq!(resolve_plain("1.0e+16"), Resolved::Float(1e16));
        assert_eq!(resolve_plain("0.0"), Resolved::Float(0.0));
        assert_eq!(resolve_plain("00.5"), Resolved::Float(0.5));
        assert_eq!(resolve_plain(".inf"), Resolved::Float(f64::INFINITY));
        assert_eq!(resolve_plain("-.INF"), Resolved::Float(f64::NEG_INFINITY));
        assert!(matches!(resolve_plain(".nan"), Resolved::Float(f) if f.is_nan()));
        match resolve_plain("-0.0") {
            Resolved::Float(f) => assert!(f == 0.0 && f.is_sign_negative()),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn strings_that_look_like_other_types() {
        for text in [
            "1e5", "1.5e3", "1e+5", "+.5", "-.5", "-.nan", "+.nan", ".Nan", ".iNf", "0o17", "0x", "0b",
            "0b2", "0xg", "08", "09", "1:60", "1:2:", "-", "+", ".", "..", "1..2", "1.2.3", "y", "n",
            "Y", "N", "tRUE", "nULL", "Yes ", "none", "None", "1 2", "12a", "1_000a", "_1", "2024-1-5",
            "2024-01-05x", "2024-01-05T1:2:3", "2024-01-05 10:00", "192.168.1.51", "1.0.0", "F1.4/6mm",
            "+", "--1", "0-1", "1-0", "1,5", "<", "<<<", "==", "１２",
        ] {
            assert_eq!(resolve_plain(text), Resolved::Str, "{text:?}");
        }
    }

    #[test]
    fn ambiguous_forms_fail_closed() {
        for text in [
            "yes", "Yes", "YES", "no", "No", "NO", "on", "On", "ON", "off", "Off", "OFF", "010", "00",
            "-017", "0_", "0b101", "0b_", "+0b1", "0x1F", "0x_", "-0xff", "1_000", "1_", "-1_0", "1:30",
            "1:30:00", "-1:5", "190:20:30", "1_0:59", "1_000.5", "1._5", "1.5_", "1:30.5", "1:30.", "+1:2._",
            "2024-01-05", "2001-12-14t21:59:43.10-05:00", "2001-12-14 21:59:43.10 -5", "2001-12-15 2:59:43.10",
            "2024-1-5 1:02:03", "2024-01-05T10:00:00Z", "2024-01-05T10:00:00.", "2024-01-05  10:00:00 +05:30",
            "<<", "=",
        ] {
            assert!(ambiguous(text), "{text:?} -> {:?}", resolve_plain(text));
        }
    }
}
