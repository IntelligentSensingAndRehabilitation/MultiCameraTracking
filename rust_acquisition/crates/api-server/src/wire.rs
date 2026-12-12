//! Wire serialization: the three JSON profiles of the Python server, Python
//! `repr` (needed for the validation-error envelope, DV8) and the datetime
//! formats (plan §7.10 "Wire serialization", corrected by WP06's measurements
//! in `fixtures/wire/`).
//!
//! | Profile | Used by | Floats | NaN / Infinity |
//! |---|---|---|---|
//! | [`Profile::Ws`] | `/ws`, `/ws/diagnostics` (`send_json`) | Python `repr` | `NaN`, `Infinity` literals (K36) |
//! | [`Profile::RestJsonable`] | routes without a response model | Python `repr` | serialization fails: text 500 without CORS (K20) |
//! | [`Profile::RestPydantic`] | routes with a response model or return annotation | pydantic-core formatting | `null` |
//!
//! Which REST profile a route uses is recorded per route in
//! `fixtures/golden/routes.json` (`wire_profile`) and mirrored in
//! [`crate::app::ROUTES`].
//!
//! All three are compact (`","`, `":"`), UTF-8 and do not escape non-ASCII
//! text. A string holding a lone surrogate cannot be encoded as UTF-8 and
//! fails in every profile.
//!
//! No float is formatted through `ryu` or Rust's float formatter here: digits
//! come from [`pycompat::pyfloat`], which matches CPython on ties.

use std::fmt;

use chrono::{Datelike, NaiveDate, NaiveDateTime, Timelike};
use pycompat::pyfloat::float_repr;
use pycompat::pyjson::{self, PyStr, PyValue};

/// One of the Python server's JSON serialization profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Profile {
    /// `WebSocket.send_json`: `json.dumps(separators=(",", ":"), ensure_ascii=False)`.
    Ws,
    /// Starlette `JSONResponse.render` after `jsonable_encoder`:
    /// `allow_nan=False`.
    RestJsonable,
    /// pydantic-core's JSON serializer (response-model routes).
    RestPydantic,
}

impl Profile {
    /// The name used in `fixtures/golden/routes.json` and `fixtures/wire/`.
    pub const fn fixture_name(self) -> &'static str {
        match self {
            Profile::Ws => "ws",
            Profile::RestJsonable => "rest-jsonable",
            Profile::RestPydantic => "rest-pydantic",
        }
    }
}

/// A value the profile cannot serialize. On a REST route this is Python's
/// unhandled exception: the caller answers the K20 text 500.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    /// NaN or an infinity under `allow_nan=False` (`ValueError`).
    NanNotAllowed,
    /// A string with a lone surrogate (`UnicodeEncodeError`).
    LoneSurrogate,
    /// A dict key that is not a string, number, bool or `None`.
    InvalidKey(&'static str),
    /// Anything else the underlying writer refused.
    Other(String),
}

impl WireError {
    /// The Python exception class this corresponds to.
    pub const fn python_exception(&self) -> &'static str {
        match self {
            WireError::NanNotAllowed => "ValueError",
            WireError::LoneSurrogate => "UnicodeEncodeError",
            WireError::InvalidKey(_) => "TypeError",
            WireError::Other(_) => "ValueError",
        }
    }
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WireError::NanNotAllowed => {
                f.write_str("Out of range float values are not JSON compliant")
            }
            WireError::LoneSurrogate => f.write_str("surrogates not allowed"),
            WireError::InvalidKey(kind) => {
                write!(f, "keys must be str, int, float, bool or None, not {kind}")
            }
            WireError::Other(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for WireError {}

impl From<pyjson::DumpError> for WireError {
    fn from(error: pyjson::DumpError) -> Self {
        match error {
            pyjson::DumpError::NanNotAllowed => WireError::NanNotAllowed,
            pyjson::DumpError::LoneSurrogate => WireError::LoneSurrogate,
            pyjson::DumpError::InvalidKeyType(kind) => WireError::InvalidKey(kind),
            other => WireError::Other(other.to_string()),
        }
    }
}

/// Serialize `value` in `profile`. The result is the exact body (or text
/// frame) the Python server sends.
///
/// # Errors
///
/// See [`WireError`]. [`Profile::RestPydantic`] never fails on NaN.
pub fn dumps(value: &PyValue, profile: Profile) -> Result<String, WireError> {
    match profile {
        Profile::Ws => {
            let text = pyjson::dumps(value, &pyjson::Profile::COMPACT)?;
            Ok(text)
        }
        Profile::RestJsonable => {
            let text = pyjson::dumps(value, &pyjson::Profile::COMPACT_STRICT)?;
            Ok(text)
        }
        Profile::RestPydantic => {
            let mut out = String::new();
            write_pydantic(&mut out, value)?;
            Ok(out)
        }
    }
}

fn write_pydantic(out: &mut String, value: &PyValue) -> Result<(), WireError> {
    match value {
        PyValue::None => out.push_str("null"),
        PyValue::Bool(true) => out.push_str("true"),
        PyValue::Bool(false) => out.push_str("false"),
        PyValue::Int(int) => int.write_decimal(out),
        PyValue::Float(x) => match pydantic_float(*x) {
            Some(text) => out.push_str(&text),
            None => out.push_str("null"),
        },
        PyValue::Str(text) => write_json_str(out, text)?,
        PyValue::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_pydantic(out, item)?;
            }
            out.push(']');
        }
        PyValue::Dict(pairs) => {
            out.push('{');
            for (i, (key, item)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                match key {
                    PyValue::Str(text) => write_json_str(out, text)?,
                    // pydantic-core writes scalar keys as their JSON text in
                    // quotes; floats use its own float formatting.
                    PyValue::Int(int) => {
                        out.push('"');
                        int.write_decimal(out);
                        out.push('"');
                    }
                    PyValue::Float(x) => {
                        out.push('"');
                        match pydantic_float(*x) {
                            Some(text) => out.push_str(&text),
                            None => out.push_str(if x.is_nan() {
                                "NaN"
                            } else if *x > 0.0 {
                                "Infinity"
                            } else {
                                "-Infinity"
                            }),
                        }
                        out.push('"');
                    }
                    PyValue::Bool(b) => out.push_str(if *b { "\"true\"" } else { "\"false\"" }),
                    PyValue::None => out.push_str("\"None\""),
                    other => return Err(WireError::InvalidKey(other.type_name())),
                }
                out.push(':');
                write_pydantic(out, item)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_json_str(out: &mut String, text: &PyStr) -> Result<(), WireError> {
    match text.as_str() {
        Some(text) => {
            pyjson::write_str(out, text, false);
            Ok(())
        }
        None => Err(WireError::LoneSurrogate),
    }
}

/// pydantic-core's float text, or `None` for NaN and the infinities (which it
/// writes as `null`).
///
/// The digits are the shortest round-trip digits (the same as `repr`); only
/// the layout differs: positional notation for decimal exponents −5 … 15,
/// otherwise `d.ddde+XX` / `d.ddde-X` with a sign on positive exponents and no
/// zero padding (`0.00005555555555555556`, `1e-9`, `1e+16`).
pub fn pydantic_float(x: f64) -> Option<String> {
    if !x.is_finite() {
        return None;
    }
    let negative = x.is_sign_negative();
    let (digits, exp10) = shortest_digits(x.abs());
    let mut out = String::with_capacity(digits.len() + 8);
    if negative {
        out.push('-');
    }
    if digits == "0" {
        out.push_str("0.0");
        return Some(out);
    }
    if (-5..16).contains(&exp10) {
        if exp10 >= 0 {
            let int_len = usize::try_from(exp10).unwrap_or(0) + 1;
            if digits.len() <= int_len {
                out.push_str(&digits);
                out.extend(std::iter::repeat_n('0', int_len - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        } else {
            out.push_str("0.");
            let zeros = usize::try_from(-exp10 - 1).unwrap_or(0);
            out.extend(std::iter::repeat_n('0', zeros));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp10 > 0 {
            out.push('+');
        }
        out.push_str(&exp10.to_string());
    }
    Some(out)
}

/// The shortest round-trip significant digits of a finite, non-negative
/// double (no leading or trailing zeros; `"0"` for zero) and the decimal
/// exponent of the first digit.
fn shortest_digits(x: f64) -> (String, i32) {
    let repr = float_repr(x);
    let (mantissa, exponent) = match repr.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (repr.as_str(), 0),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all: String = format!("{int_part}{frac_part}");
    let leading = all.len() - all.trim_start_matches('0').len();
    let digits = all.trim_matches('0');
    if digits.is_empty() {
        return ("0".to_owned(), 0);
    }
    // Exponent of the first significant digit: position relative to the
    // decimal point, shifted by the explicit exponent.
    let int_len = i32::try_from(int_part.len()).unwrap_or(i32::MAX);
    let leading = i32::try_from(leading).unwrap_or(i32::MAX);
    (digits.to_owned(), exponent + int_len - 1 - leading)
}

// ---------------------------------------------------------------------------
// Python repr
// ---------------------------------------------------------------------------

/// Python `repr(value)` for a JSON-shaped value: `None`, `True`, `1.5`,
/// `'text'`, `[1, 2]`, `{'k': 'v'}`.
pub fn py_repr(value: &PyValue) -> String {
    let mut out = String::new();
    write_py_repr(&mut out, value);
    out
}

/// Append `repr(value)` to `out`.
pub fn write_py_repr(out: &mut String, value: &PyValue) {
    match value {
        PyValue::None => out.push_str("None"),
        PyValue::Bool(true) => out.push_str("True"),
        PyValue::Bool(false) => out.push_str("False"),
        PyValue::Int(int) => int.write_decimal(out),
        PyValue::Float(x) => out.push_str(&float_repr(*x)),
        PyValue::Str(text) => {
            let code_points: Vec<u32> = text.code_points().collect();
            write_py_repr_str(out, code_points.iter().copied());
        }
        PyValue::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_repr(out, item);
            }
            out.push(']');
        }
        PyValue::Dict(pairs) => {
            out.push('{');
            for (i, (key, item)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_repr(out, key);
                out.push_str(": ");
                write_py_repr(out, item);
            }
            out.push('}');
        }
    }
}

/// Python `repr(text)` for a `str`.
pub fn py_repr_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    write_py_repr_str(&mut out, text.chars().map(u32::from));
    out
}

fn write_py_repr_str(out: &mut String, code_points: impl Iterator<Item = u32> + Clone) {
    let has_single = code_points.clone().any(|cp| cp == u32::from('\''));
    let has_double = code_points.clone().any(|cp| cp == u32::from('"'));
    let quote = if has_single && !has_double { '"' } else { '\'' };
    out.push(quote);
    for cp in code_points {
        match char::from_u32(cp) {
            Some(c) if c == quote || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            Some('\n') => out.push_str("\\n"),
            Some('\r') => out.push_str("\\r"),
            Some('\t') => out.push_str("\\t"),
            Some(c) if is_printable(c) => out.push(c),
            _ => {
                if cp < 0x100 {
                    out.push_str(&format!("\\x{cp:02x}"));
                } else if cp < 0x1_0000 {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    out.push_str(&format!("\\U{cp:08x}"));
                }
            }
        }
    }
    out.push(quote);
}

/// `str.isprintable()` for one character: everything except the Unicode
/// categories Cc, Cf, Cs, Co, Cn, Zl, Zp and Zs (other than the ASCII space).
///
/// Assigned code points are classified from the ranges below; **unassigned**
/// code points (Cn) other than the noncharacters cannot be recognised without
/// the Unicode database and are treated as printable. They cannot occur in
/// operator input that a browser produced from visible text.
fn is_printable(c: char) -> bool {
    let cp = u32::from(c);
    if cp < 0x7f {
        return cp >= 0x20;
    }
    const NON_PRINTABLE: &[(u32, u32)] = &[
        (0x7f, 0xa0),   // DEL, C1 controls, NO-BREAK SPACE (Zs)
        (0xad, 0xad),   // SOFT HYPHEN (Cf)
        (0x600, 0x605), // Arabic number signs (Cf)
        (0x61c, 0x61c), // ARABIC LETTER MARK
        (0x6dd, 0x6dd),
        (0x70f, 0x70f),
        (0x890, 0x891),
        (0x8e2, 0x8e2),
        (0x1680, 0x1680), // OGHAM SPACE MARK (Zs)
        (0x180e, 0x180e),
        (0x2000, 0x200f), // spaces (Zs), ZWSP … RLM (Cf)
        (0x2028, 0x202f), // LINE/PARAGRAPH SEPARATOR, bidi controls, NNBSP
        (0x205f, 0x2064), // MMSP (Zs), WORD JOINER … (Cf)
        (0x2066, 0x206f),
        (0x3000, 0x3000), // IDEOGRAPHIC SPACE
        (0xd800, 0xf8ff), // surrogates (Cs), private use (Co)
        (0xfdd0, 0xfdef), // noncharacters
        (0xfeff, 0xfeff), // BOM / ZWNBSP (Cf)
        (0xfff9, 0xfffb), // interlinear annotation (Cf)
        (0xfffe, 0xffff),
        (0x110bd, 0x110bd),
        (0x110cd, 0x110cd),
        (0x13430, 0x1343f),
        (0x1bca0, 0x1bca3),
        (0x1d173, 0x1d17a),
        (0xe0001, 0xe0001),
        (0xe0020, 0xe007f),
        (0xf0000, 0x10_ffff), // private use planes
    ];
    if NON_PRINTABLE
        .iter()
        .any(|&(lo, hi)| (lo..=hi).contains(&cp))
    {
        return false;
    }
    // The last two code points of every plane are noncharacters.
    cp & 0xfffe != 0xfffe
}

/// Python `repr(data)` for `bytes`: `b'camera_index=1'`.
pub fn py_repr_bytes(data: &[u8]) -> String {
    let has_single = data.contains(&b'\'');
    let has_double = data.contains(&b'"');
    let quote = if has_single && !has_double {
        b'"'
    } else {
        b'\''
    };
    let mut out = String::with_capacity(data.len() + 3);
    out.push('b');
    out.push(char::from(quote));
    for &byte in data {
        match byte {
            b if b == quote || b == b'\\' => {
                out.push('\\');
                out.push(char::from(b));
            }
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            0x20..=0x7e => out.push(char::from(byte)),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push(char::from(quote));
    out
}

// ---------------------------------------------------------------------------
// Datetimes
// ---------------------------------------------------------------------------

/// A Python `datetime`: naive, or aware with a fixed UTC offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDateTime {
    /// The wall-clock fields.
    pub naive: NaiveDateTime,
    /// `utcoffset()` in seconds; `None` for a naive datetime.
    pub utc_offset_s: Option<i32>,
}

impl PyDateTime {
    /// A naive datetime.
    pub const fn naive(naive: NaiveDateTime) -> Self {
        Self {
            naive,
            utc_offset_s: None,
        }
    }

    /// An aware datetime with the given offset from UTC.
    pub const fn with_offset(naive: NaiveDateTime, utc_offset_s: i32) -> Self {
        Self {
            naive,
            utc_offset_s: Some(utc_offset_s),
        }
    }

    /// `datetime.isoformat()`: microseconds only when non-zero, offset as
    /// `+HH:MM` (what `jsonable_encoder` emits, [`Profile::RestJsonable`]).
    pub fn isoformat(&self) -> String {
        let mut out = pycompat::isoformat::isoformat(&self.naive);
        if let Some(offset) = self.utc_offset_s {
            push_offset(&mut out, offset);
        }
        out
    }

    /// pydantic-core's ISO text: as [`PyDateTime::isoformat`], but a zero
    /// offset is written `Z` ([`Profile::RestPydantic`]).
    pub fn pydantic_iso(&self) -> String {
        match self.utc_offset_s {
            Some(0) => {
                let mut out = pycompat::isoformat::isoformat(&self.naive);
                out.push('Z');
                out
            }
            _ => self.isoformat(),
        }
    }

    /// The text for `profile` ([`Profile::Ws`] never carries datetimes; it is
    /// treated like [`Profile::RestJsonable`]).
    pub fn to_wire(&self, profile: Profile) -> String {
        match profile {
            Profile::RestPydantic => self.pydantic_iso(),
            Profile::Ws | Profile::RestJsonable => self.isoformat(),
        }
    }

    /// `true` when hour, minute, second and microsecond are all zero.
    pub fn is_midnight(&self) -> bool {
        let t = self.naive.time();
        t.hour() == 0 && t.minute() == 0 && t.second() == 0 && t.nanosecond() == 0
    }
}

fn push_offset(out: &mut String, offset_s: i32) {
    let sign = if offset_s < 0 { '-' } else { '+' };
    let abs = offset_s.unsigned_abs();
    let (h, m, s) = (abs / 3600, (abs % 3600) / 60, abs % 60);
    out.push(sign);
    out.push_str(&format!("{h:02}:{m:02}"));
    if s != 0 {
        out.push_str(&format!(":{s:02}"));
    }
}

/// `date.isoformat()` (`YYYY-MM-DD`, year zero-padded to four digits). The
/// same text in every profile.
pub fn date_iso(date: NaiveDate) -> String {
    format!("{:04}-{:02}-{:02}", date.year(), date.month(), date.day())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_assets::test_support::{fixture_json, json_to_py};
    use serde_json::Value;

    fn f64_from_bits_hex(hex: &str) -> f64 {
        f64::from_bits(u64::from_str_radix(hex, 16).unwrap())
    }

    /// One fixture cell: a body string, `{"status": 500}` or `{"error": ...}`.
    fn check_cell(label: &str, cell: &Value, got: Result<String, WireError>) {
        match cell {
            Value::String(expected) => {
                assert_eq!(got.as_deref(), Ok(expected.as_str()), "{label}");
            }
            Value::Object(_) => assert!(got.is_err(), "{label}: expected a failure, got {got:?}"),
            other => panic!("{label}: unexpected fixture cell {other}"),
        }
    }

    /// `fixtures/wire/floats.json`: 1085 doubles in all three profiles.
    #[test]
    fn floats_match_python_in_every_profile() {
        let table = fixture_json("wire/floats.json");
        let rows = table["rows"].as_array().unwrap();
        assert!(rows.len() >= 1000, "fixture shrank: {}", rows.len());
        for row in rows {
            let bits = row[0].as_str().unwrap();
            let x = f64_from_bits_hex(bits);
            let value = PyValue::Float(x);
            check_cell(&format!("{bits} ws"), &row[1], dumps(&value, Profile::Ws));
            check_cell(
                &format!("{bits} rest-jsonable"),
                &row[2],
                dumps(&value, Profile::RestJsonable),
            );
            check_cell(
                &format!("{bits} rest-pydantic"),
                &row[3],
                dumps(&value, Profile::RestPydantic),
            );
        }
    }

    /// `fixtures/wire/strings.json`: escaping, non-ASCII and lone surrogates.
    #[test]
    fn strings_match_python_in_every_profile() {
        let table = fixture_json("wire/strings.json");
        let rows = table["rows"].as_array().unwrap();
        assert!(rows.len() >= 25);
        for row in rows {
            let cps: Vec<u32> = row["codepoints"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| u32::from_str_radix(&c.as_str().unwrap()[2..], 16).unwrap())
                .collect();
            let value = PyValue::Str(PyStr::from_code_points(&cps).unwrap());
            for profile in [Profile::Ws, Profile::RestJsonable, Profile::RestPydantic] {
                let label = format!("{:?} {}", row["codepoints"], profile.fixture_name());
                check_cell(&label, &row[profile.fixture_name()], dumps(&value, profile));
            }
        }
    }

    /// `fixtures/wire/values.json` containers: key order, nesting, big ints,
    /// NaN inside containers.
    #[test]
    fn containers_match_python_in_every_profile() {
        let table = fixture_json("wire/values.json");
        let cases = table["containers"].as_array().unwrap();
        assert!(cases.len() >= 9);
        let mut checked = 0;
        for case in cases {
            // The Python literal is evaluated by the generator; the cases
            // whose value is JSON-shaped are rebuilt from the `ws` text, which
            // is lossless for them (NaN/Infinity literals included).
            let name = case["case"].as_str().unwrap();
            let Some(ws_text) = case["ws"].as_str() else {
                continue;
            };
            if name == "int_keys" {
                continue; // non-string keys: covered by `scalar_dict_keys`
            }
            let value = pyjson::loads(ws_text).unwrap();
            for profile in [Profile::Ws, Profile::RestJsonable, Profile::RestPydantic] {
                let label = format!("{name} {}", profile.fixture_name());
                check_cell(
                    &label,
                    &case[profile.fixture_name()],
                    dumps(&value, profile),
                );
            }
            checked += 1;
        }
        assert!(
            checked >= 7,
            "only {checked} container cases were checkable"
        );
    }

    /// The `int_keys` container case: `{1: 'c', 2.5: 'd', True: ..}`-style
    /// keys as each profile writes them.
    #[test]
    fn scalar_dict_keys() {
        let table = fixture_json("wire/values.json");
        let case = table["containers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["case"] == "int_keys")
            .expect("int_keys case");
        // Rebuild the Python dict from its literal: `{1: 'c', 2.5: 'd', ...}`.
        let literal = case["python"].as_str().unwrap();
        let value = parse_scalar_key_dict(literal);
        for profile in [Profile::Ws, Profile::RestJsonable, Profile::RestPydantic] {
            let label = format!("int_keys {}", profile.fixture_name());
            check_cell(
                &label,
                &case[profile.fixture_name()],
                dumps(&value, profile),
            );
        }
    }

    /// Parses the tiny subset of Python dict literals the fixture uses:
    /// scalar keys (`1`, `2.5`, `True`, `None`, `'s'`) and `'str'` values.
    fn parse_scalar_key_dict(literal: &str) -> PyValue {
        let inner = literal.trim().trim_start_matches('{').trim_end_matches('}');
        let mut pairs = Vec::new();
        for item in inner.split(", ") {
            let (k, v) = item.split_once(": ").expect("key: value");
            let scalar = |t: &str| -> PyValue {
                let t = t.trim();
                if let Some(s) = t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
                    PyValue::str(s)
                } else if t == "True" {
                    PyValue::Bool(true)
                } else if t == "False" {
                    PyValue::Bool(false)
                } else if t == "None" {
                    PyValue::None
                } else if let Some(int) = pyjson::PyInt::parse_decimal(t) {
                    PyValue::Int(int)
                } else {
                    PyValue::Float(t.parse().expect("float key"))
                }
            };
            pairs.push((scalar(k), scalar(v)));
        }
        PyValue::Dict(pairs)
    }

    /// `fixtures/wire/values.json` datetimes: isoformat vs pydantic's `Z`.
    #[test]
    fn datetimes_match_python() {
        let table = fixture_json("wire/values.json");
        let cases = table["datetimes"].as_array().unwrap();
        assert!(cases.len() >= 9);
        for case in cases {
            let name = case["case"].as_str().unwrap();
            let jsonable = case["rest-jsonable"].as_str().unwrap();
            let pydantic = case["rest-pydantic"].as_str().unwrap();
            // The expected isoformat text itself defines the input value.
            let doc = pyjson::loads(jsonable).unwrap();
            let (key, text) = match doc.as_dict().unwrap() {
                [(k, v)] => (
                    k.as_str().unwrap().to_owned(),
                    v.as_str().unwrap().to_owned(),
                ),
                _ => panic!("{name}: one key expected"),
            };
            let (got_jsonable, got_pydantic) = if key == "session_date" {
                let date = NaiveDate::parse_from_str(&text, "%Y-%m-%d").unwrap();
                (date_iso(date), date_iso(date))
            } else {
                let value = crate::extract::lax_datetime_str(&text)
                    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
                (value.isoformat(), value.pydantic_iso())
            };
            let wrap = |v: &str| {
                dumps(
                    &PyValue::dict([(key.as_str(), PyValue::str(v))]),
                    Profile::RestJsonable,
                )
                .unwrap()
            };
            assert_eq!(wrap(&got_jsonable), jsonable, "{name} rest-jsonable");
            assert_eq!(wrap(&got_pydantic), pydantic, "{name} rest-pydantic");
        }
    }

    /// Response-model coercion of a float-typed field (plan §7.10:
    /// `SyncOffset` int → `123.0`), `fixtures/wire/values.json`.
    #[test]
    fn response_model_float_coercion() {
        use crate::models::coerce_response_float;
        let table = fixture_json("wire/values.json");
        let cases = table["response_model_coercion"].as_array().unwrap();
        assert!(cases.len() >= 13);
        for case in cases {
            let name = case["case"].as_str().unwrap();
            let into = case["into"].as_str().unwrap();
            let (field, optional) = match into.split_once(": ").unwrap() {
                (f, "float") => (f, false),
                (f, "Optional[float]") => (f, true),
                other => panic!("{name}: unknown target {other:?}"),
            };
            let input = json_to_py(
                &serde_json::from_str::<Value>(case["value_json"].as_str().unwrap())
                    .unwrap_or_else(|_| match case["value_json"].as_str().unwrap() {
                        "NaN" => Value::String("__nan__".into()),
                        other => panic!("unparsable value_json {other}"),
                    }),
            );
            let input = if input == PyValue::str("__nan__") {
                PyValue::Float(f64::NAN)
            } else {
                input
            };
            let got = coerce_response_float(&input, optional)
                .map_err(|_| WireError::Other("ResponseValidationError".into()))
                .and_then(|v| dumps(&PyValue::dict([(field, v)]), Profile::RestPydantic));
            let response = &case["response"];
            if response["status"] == 200 {
                assert_eq!(
                    got.as_deref(),
                    Ok(response["body"].as_str().unwrap()),
                    "{name} into {into}"
                );
            } else {
                assert!(
                    got.is_err(),
                    "{name} into {into}: expected the K20 500, got {got:?}"
                );
            }
        }
    }

    /// The plan §7.10 golden cases that are pure serialization, checked
    /// against the transcripts they are indexed into.
    #[test]
    fn plan_7_10_golden_cases_are_present_in_the_transcripts() {
        let profiles = fixture_json("wire/profiles.json");
        let cases = profiles["plan_7_10_golden_cases"].as_array().unwrap();
        assert_eq!(cases.len(), 15);
        let mut ws_checked = 0;
        for case in cases {
            let name = case["case"].as_str().unwrap();
            let contains = case["contains"].as_str().unwrap();
            let transcript = fixture_json(case["transcript"].as_str().unwrap());
            let raw = serde_json::to_string(&transcript).unwrap();
            let needle = serde_json::to_string(contains).unwrap();
            assert!(
                raw.contains(needle.trim_matches('"')),
                "{name}: transcript lost the golden text"
            );
            // WS progress frames are produced by this module alone.
            if let Some(rest) = contains.strip_prefix("{\"status\":\"Recording\",\"progress\":") {
                let progress_text = rest.trim_end_matches('}');
                let progress = pyjson::loads(progress_text).unwrap();
                let frame = PyValue::dict([
                    ("status", PyValue::str("Recording")),
                    ("progress", progress),
                ]);
                assert_eq!(dumps(&frame, Profile::Ws).unwrap(), contains, "{name}");
                ws_checked += 1;
            }
        }
        assert_eq!(
            ws_checked, 6,
            "WS progress goldens: 1/18000, 1/3, 0.0, 1.0, int 1, NaN"
        );
    }

    #[test]
    fn measured_profile_samples() {
        let profiles = fixture_json("wire/profiles.json");
        let sample = PyValue::dict([
            ("f", PyValue::Float(1.0 / 18000.0)),
            ("g", PyValue::Float(123.0)),
            ("s", PyValue::str("Zoë")),
            ("n", PyValue::None),
        ]);
        for profile in [Profile::Ws, Profile::RestJsonable, Profile::RestPydantic] {
            let expected = profiles["profiles"][profile.fixture_name()]["measured"]["sample"]
                .as_str()
                .unwrap();
            assert_eq!(dumps(&sample, profile).unwrap(), expected, "{profile:?}");
        }
        let nan = PyValue::Float(f64::NAN);
        assert_eq!(dumps(&nan, Profile::Ws).unwrap(), "NaN");
        assert_eq!(
            dumps(&nan, Profile::RestJsonable),
            Err(WireError::NanNotAllowed)
        );
        assert_eq!(dumps(&nan, Profile::RestPydantic).unwrap(), "null");
    }

    #[test]
    fn python_repr_of_json_values() {
        let v = pyjson::loads(
            r#"{"a": [1, 2.5, null, true, "x'y", "q\"r", "both'\""], "Zoë": 1e16, "n": -0.0}"#,
        )
        .unwrap();
        assert_eq!(
            py_repr(&v),
            r#"{'a': [1, 2.5, None, True, "x'y", 'q"r', 'both\'"'], 'Zoë': 1e+16, 'n': -0.0}"#
        );
        assert_eq!(
            py_repr_str("a\nb\t\\ \u{0}\u{7f}\u{a0}\u{2028}\u{feff}é日😀"),
            "'a\\nb\\t\\\\ \\x00\\x7f\\xa0\\u2028\\ufeffé日😀'"
        );
        assert_eq!(py_repr(&PyValue::Float(f64::NAN)), "nan");
        assert_eq!(py_repr(&PyValue::Float(f64::NEG_INFINITY)), "-inf");
        assert_eq!(py_repr_bytes(b"camera_index=1"), "b'camera_index=1'");
        assert_eq!(py_repr_bytes(b"{\"k\":1}"), "b'{\"k\":1}'");
        assert_eq!(py_repr_bytes(b"it's\x00\xff\n"), "b\"it's\\x00\\xff\\n\"");
        let lone = PyValue::Str(PyStr::from_code_points(&[0x61, 0xd800]).unwrap());
        assert_eq!(py_repr(&lone), "'a\\ud800'");
    }

    #[test]
    fn offsets_and_dates() {
        let naive = NaiveDate::from_ymd_opt(2026, 3, 7)
            .unwrap()
            .and_hms_micro_opt(14, 5, 10, 0)
            .unwrap();
        assert_eq!(
            PyDateTime::with_offset(naive, -8 * 3600).isoformat(),
            "2026-03-07T14:05:10-08:00"
        );
        assert_eq!(
            PyDateTime::with_offset(naive, 19800).pydantic_iso(),
            "2026-03-07T14:05:10+05:30"
        );
        assert_eq!(
            PyDateTime::with_offset(naive, 0).to_wire(Profile::RestPydantic),
            "2026-03-07T14:05:10Z"
        );
        assert_eq!(
            PyDateTime::with_offset(naive, 0).to_wire(Profile::RestJsonable),
            "2026-03-07T14:05:10+00:00"
        );
        assert_eq!(
            date_iso(NaiveDate::from_ymd_opt(999, 1, 2).unwrap()),
            "0999-01-02"
        );
        assert!(!PyDateTime::naive(naive).is_midnight());
    }
}
