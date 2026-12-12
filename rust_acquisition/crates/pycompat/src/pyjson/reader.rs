//! The `json.loads`-compatible reader.

use std::collections::HashMap;
use std::fmt;

use super::value::{PyInt, PyStr, PyValue};

/// Deepest nesting of lists and dicts [`loads`] accepts.
///
/// CPython fails with `RecursionError` somewhere below 1000 levels, depending
/// on the caller's stack depth. This reader stops earlier, at a fixed depth,
/// so the outcome does not depend on the call site.
pub const MAX_DEPTH: usize = 512;

/// CPython 3.10.7+ refuses to convert decimal strings longer than this to
/// `int` (`sys.get_int_max_str_digits()`), so `json.loads` raises
/// `ValueError` for such a literal.
const INT_MAX_STR_DIGITS: usize = 4300;

/// A document `json.loads` would reject (`json.JSONDecodeError`,
/// `RecursionError`, `UnicodeDecodeError` or `ValueError` in Python).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError {
    /// What was wrong, in the wording of CPython's `JSONDecodeError` where
    /// one exists.
    pub message: &'static str,
    /// Byte offset into the input at which the problem was found.
    pub offset: usize,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (byte {})", self.message, self.offset)
    }
}

impl std::error::Error for LoadError {}

/// `json.loads(text)` with Python's defaults.
///
/// Accepts `NaN`, `Infinity` and `-Infinity`, integers of any size (up to
/// CPython's 4300-digit limit), and `\uXXXX` escapes; a high and a low
/// surrogate escape in sequence combine into one character and any other
/// surrogate escape is kept as a lone surrogate, as in Python. For a repeated
/// key the first position and the last value are kept (dict semantics).
///
/// # Errors
///
/// Any input `json.loads` rejects (a leading U+FEFF, control characters in
/// strings, trailing commas, extra data, ...), and nesting deeper than
/// [`MAX_DEPTH`].
pub fn loads(text: &str) -> Result<PyValue, LoadError> {
    if text.starts_with('\u{FEFF}') {
        return Err(LoadError {
            message: "Unexpected UTF-8 BOM (decode using utf-8-sig)",
            offset: 0,
        });
    }
    let mut reader = Reader {
        bytes: text.as_bytes(),
        text,
        pos: 0,
    };
    reader.skip_whitespace();
    let value = reader.value(0)?;
    reader.skip_whitespace();
    if reader.pos != reader.bytes.len() {
        return Err(reader.error("Extra data"));
    }
    Ok(value)
}

/// `json.loads(bytes)` for UTF-8 input, with or without a BOM.
///
/// # Errors
///
/// Everything [`loads`] rejects, plus input that is not valid UTF-8. CPython
/// also auto-detects UTF-16 and UTF-32 and decodes with `surrogatepass`;
/// neither is produced by the acquisition code, and both are rejected here.
pub fn loads_bytes(bytes: &[u8]) -> Result<PyValue, LoadError> {
    let body = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    match std::str::from_utf8(body) {
        Ok(text) => loads(text).map_err(|error| LoadError {
            offset: error.offset + (bytes.len() - body.len()),
            ..error
        }),
        Err(error) => Err(LoadError {
            message: "input is not valid UTF-8",
            offset: error.valid_up_to() + (bytes.len() - body.len()),
        }),
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    text: &'a str,
    pos: usize,
}

impl Reader<'_> {
    fn error(&self, message: &'static str) -> LoadError {
        LoadError {
            message,
            offset: self.pos,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat_literal(&mut self, literal: &str) -> bool {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<PyValue, LoadError> {
        let Some(first) = self.peek() else {
            return Err(self.error("Expecting value"));
        };
        match first {
            b'"' => {
                self.pos += 1;
                Ok(PyValue::Str(self.string()?))
            }
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'n' if self.eat_literal("null") => Ok(PyValue::None),
            b't' if self.eat_literal("true") => Ok(PyValue::Bool(true)),
            b'f' if self.eat_literal("false") => Ok(PyValue::Bool(false)),
            b'N' if self.eat_literal("NaN") => Ok(PyValue::Float(f64::NAN)),
            b'I' if self.eat_literal("Infinity") => Ok(PyValue::Float(f64::INFINITY)),
            b'-' if self.eat_literal("-Infinity") => Ok(PyValue::Float(f64::NEG_INFINITY)),
            _ => self.number(),
        }
    }

    /// CPython's `_match_number_unicode`: the longest prefix matching
    /// `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?`.
    fn number(&mut self) -> Result<PyValue, LoadError> {
        let start = self.pos;
        let mut idx = start;
        let at = |i: usize| self.bytes.get(i).copied();
        if at(idx) == Some(b'-') {
            idx += 1;
        }
        match at(idx) {
            Some(b'1'..=b'9') => {
                while matches!(at(idx), Some(b'0'..=b'9')) {
                    idx += 1;
                }
            }
            Some(b'0') => idx += 1,
            _ => return Err(self.error("Expecting value")),
        }
        let mut is_float = false;
        if at(idx) == Some(b'.') && matches!(at(idx + 1), Some(b'0'..=b'9')) {
            is_float = true;
            idx += 2;
            while matches!(at(idx), Some(b'0'..=b'9')) {
                idx += 1;
            }
        }
        if matches!(at(idx), Some(b'e' | b'E')) {
            let mut exp = idx + 1;
            if matches!(at(exp), Some(b'-' | b'+')) {
                exp += 1;
            }
            if matches!(at(exp), Some(b'0'..=b'9')) {
                while matches!(at(exp), Some(b'0'..=b'9')) {
                    exp += 1;
                }
                is_float = true;
                idx = exp;
            }
        }
        let literal = &self.text[start..idx];
        let value = if is_float {
            // Correctly rounded, like PyFloat_FromString; overflow gives inf.
            PyValue::Float(literal.parse::<f64>().expect("validated float syntax"))
        } else {
            let digits = literal.trim_start_matches('-');
            if digits.len() > INT_MAX_STR_DIGITS {
                return Err(self.error("Exceeds the limit (4300 digits) for integer string conversion"));
            }
            PyValue::Int(PyInt::parse_decimal(literal).expect("validated integer syntax"))
        };
        self.pos = idx;
        Ok(value)
    }

    fn array(&mut self, depth: usize) -> Result<PyValue, LoadError> {
        if depth >= MAX_DEPTH {
            return Err(self.error("maximum nesting depth exceeded"));
        }
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(PyValue::List(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.skip_whitespace();
            match self.peek() {
                Some(b']') => {
                    self.pos += 1;
                    return Ok(PyValue::List(items));
                }
                Some(b',') => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                _ => return Err(self.error("Expecting ',' delimiter")),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<PyValue, LoadError> {
        if depth >= MAX_DEPTH {
            return Err(self.error("maximum nesting depth exceeded"));
        }
        self.pos += 1;
        let mut pairs: Vec<(PyValue, PyValue)> = Vec::new();
        let mut index: HashMap<PyStr, usize> = HashMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(PyValue::Dict(pairs));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(self.error("Expecting property name enclosed in double quotes"));
            }
            self.pos += 1;
            let key = self.string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return Err(self.error("Expecting ':' delimiter"));
            }
            self.pos += 1;
            self.skip_whitespace();
            let value = self.value(depth + 1)?;
            match index.get(&key) {
                Some(&slot) => pairs[slot].1 = value,
                None => {
                    index.insert(key.clone(), pairs.len());
                    pairs.push((PyValue::Str(key), value));
                }
            }
            self.skip_whitespace();
            match self.peek() {
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(PyValue::Dict(pairs));
                }
                Some(b',') => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                _ => return Err(self.error("Expecting ',' delimiter")),
            }
        }
    }

    /// Reads the four hex digits of a `\uXXXX` escape starting at `at`.
    fn hex4(&self, at: usize) -> Option<u32> {
        let digits = self.bytes.get(at..at + 4)?;
        let mut value = 0u32;
        for &digit in digits {
            value = value * 16 + char::from(digit).to_digit(16)?;
        }
        Some(value)
    }

    /// The body of a string literal; the opening quote is already consumed.
    fn string(&mut self) -> Result<PyStr, LoadError> {
        let start = self.pos;
        // Fast path: no escapes.
        let mut idx = start;
        loop {
            match self.bytes.get(idx) {
                None => {
                    self.pos = start - 1;
                    return Err(self.error("Unterminated string starting at"));
                }
                Some(b'"') => {
                    let text = &self.text[start..idx];
                    self.pos = idx + 1;
                    return Ok(PyStr::from(text));
                }
                Some(b'\\') => break,
                Some(0..=0x1F) => {
                    self.pos = idx;
                    return Err(self.error("Invalid control character at"));
                }
                Some(_) => idx += 1,
            }
        }
        // Slow path: collect code points, which may include lone surrogates.
        let mut points: Vec<u32> = self.text[start..idx].chars().map(u32::from).collect();
        loop {
            let run_start = idx;
            while let Some(&byte) = self.bytes.get(idx) {
                if byte == b'"' || byte == b'\\' {
                    break;
                }
                if byte <= 0x1F {
                    self.pos = idx;
                    return Err(self.error("Invalid control character at"));
                }
                idx += 1;
            }
            points.extend(self.text[run_start..idx].chars().map(u32::from));
            match self.bytes.get(idx) {
                None => {
                    self.pos = start - 1;
                    return Err(self.error("Unterminated string starting at"));
                }
                Some(b'"') => {
                    self.pos = idx + 1;
                    return Ok(PyStr::from_code_points(&points).expect("code points are in range"));
                }
                _ => {}
            }
            // A backslash.
            self.pos = idx;
            let Some(&escape) = self.bytes.get(idx + 1) else {
                self.pos = start - 1;
                return Err(self.error("Unterminated string starting at"));
            };
            idx += 2;
            let simple = match escape {
                b'"' => Some(0x22),
                b'\\' => Some(0x5C),
                b'/' => Some(0x2F),
                b'b' => Some(0x08),
                b'f' => Some(0x0C),
                b'n' => Some(0x0A),
                b'r' => Some(0x0D),
                b't' => Some(0x09),
                b'u' => None,
                _ => return Err(self.error("Invalid \\escape")),
            };
            if let Some(code_point) = simple {
                points.push(code_point);
                continue;
            }
            let Some(mut unit) = self.hex4(idx) else {
                return Err(self.error("Invalid \\uXXXX escape"));
            };
            idx += 4;
            if (0xD800..=0xDBFF).contains(&unit)
                && self.bytes.get(idx) == Some(&b'\\')
                && self.bytes.get(idx + 1) == Some(&b'u')
            {
                if let Some(low) = self.hex4(idx + 2) {
                    if (0xDC00..=0xDFFF).contains(&low) {
                        unit = 0x1_0000 + (((unit - 0xD800) << 10) | (low - 0xDC00));
                        idx += 6;
                    }
                }
            }
            points.push(unit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyjson::{dumps, Profile};

    fn round_trip(text: &str) -> String {
        dumps(&loads(text).unwrap(), &Profile::SIDECAR).unwrap()
    }

    #[test]
    fn accepts_python_extensions() {
        assert_eq!(round_trip("[NaN, Infinity, -Infinity]"), "[NaN, Infinity, -Infinity]");
        assert_eq!(
            round_trip(" {\"a\" : 123456789012345678901234567890 ,\"b\":[1.0,2e3,-0]}\r\n"),
            r#"{"a": 123456789012345678901234567890, "b": [1.0, 2000.0, 0]}"#
        );
        assert_eq!(loads("-0.0").unwrap().as_f64().unwrap().to_bits(), (-0.0f64).to_bits());
        assert_eq!(loads("1e400").unwrap(), PyValue::Float(f64::INFINITY));
        assert_eq!(loads("1E2").unwrap(), PyValue::Float(100.0));
    }

    #[test]
    fn strings_and_surrogates() {
        assert_eq!(loads(r#""a\/\"\\\b\f\n\r\tA""#).unwrap(), PyValue::from("a/\"\\\u{8}\u{c}\n\r\tA"));
        assert_eq!(loads(r#""\ud83d\ude00""#).unwrap(), PyValue::from("\u{1F600}"));
        let lone = loads(r#""x\ud83dy\ude00""#).unwrap();
        assert_eq!(lone.as_str(), None);
        assert_eq!(round_trip(r#""x\ud83dy\ude00""#), r#""x\ud83dy\ude00""#);
        // A high surrogate followed by a non-low escape stays lone; the
        // second escape is decoded on its own.
        assert_eq!(round_trip(r#""\ud83d\u0041""#), r#""\ud83dA""#);
        assert_eq!(loads("\"é\u{1F600}\"").unwrap(), PyValue::from("é\u{1F600}"));
        assert_eq!(loads("\"\u{7f}\"").unwrap(), PyValue::from("\u{7f}"));
    }

    #[test]
    fn duplicate_keys_keep_first_position_and_last_value() {
        assert_eq!(round_trip(r#"{"a": 1, "b": 2, "a": 3}"#), r#"{"a": 3, "b": 2}"#);
    }

    #[test]
    fn rejects_what_python_rejects() {
        for bad in [
            "", " ", "[1,]", "{\"a\":1,}", "{a:1}", "[1 2]", "01", "1.", ".5", "+1", "1e", "-",
            "nul", "nan", "\"a", "\"\\x\"", "\"\\u12g4\"", "\"a\nb\"", "\"\t\"", "[1] x", "{\"a\"}",
            "\u{FEFF}1", "'a'", "[", "{", "-Infinit", "\"\\", "\"\\u12",
        ] {
            assert!(loads(bad).is_err(), "{bad:?} must be rejected");
        }
        // The number scanner stops where CPython's does; the rest is extra data.
        assert_eq!(loads("1.5e").unwrap_err().message, "Extra data");
        assert_eq!(loads("1 ").unwrap(), PyValue::from(1));
    }

    #[test]
    fn depth_and_size_limits() {
        let ok = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(loads(&ok).is_ok());
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert!(loads(&deep).is_err());
        assert!(loads(&"9".repeat(4300)).is_ok());
        assert!(loads(&"9".repeat(4301)).is_err());
        assert!(loads(&format!("-{}", "9".repeat(4300))).is_ok());
    }

    #[test]
    fn bytes_input() {
        assert_eq!(loads_bytes(b"\xEF\xBB\xBF[1]").unwrap(), PyValue::list([1]));
        assert!(loads_bytes(b"\"\xff\"").is_err());
        assert_eq!(loads_bytes(b"[1,]").unwrap_err().offset, 3);
    }
}
