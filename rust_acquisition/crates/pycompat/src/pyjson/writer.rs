//! The `json.dumps`-compatible writer.

use std::cmp::Ordering;
use std::fmt;

use super::value::{PyStr, PyValue};
use crate::pyfloat::write_float_repr;

/// The `json.dumps` arguments that decide the output bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    /// Text between list items and between dict entries (`", "` or `","`).
    pub item_separator: &'static str,
    /// Text between a key and its value (`": "` or `":"`).
    pub key_separator: &'static str,
    /// Escape every character outside printable ASCII as `\uXXXX`.
    pub ensure_ascii: bool,
    /// Write `NaN` / `Infinity` / `-Infinity`; otherwise they are an error.
    pub allow_nan: bool,
    /// Sort every dict by key, with Python's ordering.
    pub sort_keys: bool,
}

impl Profile {
    /// `json.dump(obj, f)` with Python's defaults: the sidecar files
    /// (plan §6.2). The caller appends the trailing `"\n"` the writer adds.
    pub const SIDECAR: Profile = Profile {
        item_separator: ", ",
        key_separator: ": ",
        ensure_ascii: true,
        allow_nan: true,
        sort_keys: false,
    };

    /// `json.dumps(obj, sort_keys=True)`: the `camera_config_hash` pre-image
    /// (plan §7.4).
    pub const SIDECAR_SORTED: Profile = Profile {
        sort_keys: true,
        ..Profile::SIDECAR
    };

    /// "pyjson-compact" (plan §7.10, K36): Starlette `WebSocket.send_json`,
    /// i.e. `json.dumps(obj, separators=(",", ":"), ensure_ascii=False)`
    /// followed by UTF-8 encoding. NaN is allowed.
    pub const COMPACT: Profile = Profile {
        item_separator: ",",
        key_separator: ":",
        ensure_ascii: false,
        allow_nan: true,
        sort_keys: false,
    };

    /// "pyjson-compact-strict" (plan §7.10, K20): Starlette
    /// `JSONResponse.render`, the same as [`Profile::COMPACT`] with
    /// `allow_nan=False`.
    pub const COMPACT_STRICT: Profile = Profile {
        allow_nan: false,
        ..Profile::COMPACT
    };
}

/// Why a value cannot be serialized. Each variant corresponds to the Python
/// exception the oracle raises in the same situation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DumpError {
    /// `ValueError: Out of range float values are not JSON compliant`
    /// (NaN or infinity with `allow_nan=False`).
    NanNotAllowed,
    /// `TypeError: '<' not supported between instances of ...`: `sort_keys`
    /// met keys that Python cannot order (numbers with strings, or `None`
    /// with anything).
    UnorderableKeys {
        /// Python type name of one key.
        left: &'static str,
        /// Python type name of a key it cannot be compared with.
        right: &'static str,
    },
    /// `TypeError: keys must be str, int, float, bool or None`: a list or
    /// dict used as a key.
    InvalidKeyType(&'static str),
    /// `UnicodeEncodeError: surrogates not allowed`: with
    /// `ensure_ascii=False` the text is encoded as UTF-8 afterwards, which a
    /// lone surrogate cannot be.
    LoneSurrogate,
    /// Not a Python failure: `sort_keys` with two or more keys of which one
    /// is a NaN float. CPython sorts such keys in an order that depends on
    /// its sort implementation; this writer refuses rather than guess.
    NanKeyOrder,
}

impl DumpError {
    /// The class name of the Python exception (`ValueError`, `TypeError`,
    /// `UnicodeEncodeError`), or `None` for [`DumpError::NanKeyOrder`], where
    /// Python does not raise.
    #[must_use]
    pub fn python_exception(&self) -> Option<&'static str> {
        match self {
            DumpError::NanNotAllowed => Some("ValueError"),
            DumpError::UnorderableKeys { .. } | DumpError::InvalidKeyType(_) => Some("TypeError"),
            DumpError::LoneSurrogate => Some("UnicodeEncodeError"),
            DumpError::NanKeyOrder => None,
        }
    }
}

impl fmt::Display for DumpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DumpError::NanNotAllowed => {
                f.write_str("Out of range float values are not JSON compliant")
            }
            DumpError::UnorderableKeys { left, right } => write!(
                f,
                "'<' not supported between instances of '{left}' and '{right}'"
            ),
            DumpError::InvalidKeyType(name) => write!(
                f,
                "keys must be str, int, float, bool or None, not {name}"
            ),
            DumpError::LoneSurrogate => {
                f.write_str("'utf-8' codec can't encode character: surrogates not allowed")
            }
            DumpError::NanKeyOrder => {
                f.write_str("sort_keys with a NaN key has no defined order")
            }
        }
    }
}

impl std::error::Error for DumpError {}

/// `json.dumps(value, ...)` with the arguments of `profile`.
///
/// # Errors
///
/// See [`DumpError`]. When several failures are present, the one Python would
/// raise is returned: the first `ValueError`/`TypeError` in traversal order,
/// and [`DumpError::LoneSurrogate`] only if the whole value serializes
/// otherwise (Starlette encodes after `json.dumps` returns).
pub fn dumps(value: &PyValue, profile: &Profile) -> Result<String, DumpError> {
    let mut out = String::new();
    dumps_into(&mut out, value, profile)?;
    Ok(out)
}

/// Like [`dumps`], appending to `out`. On error `out` holds a partial
/// document and must be discarded or truncated by the caller.
///
/// # Errors
///
/// See [`dumps`].
pub fn dumps_into(out: &mut String, value: &PyValue, profile: &Profile) -> Result<(), DumpError> {
    let mut writer = Writer {
        out,
        profile,
        lone_surrogate: false,
    };
    writer.value(value)?;
    if writer.lone_surrogate {
        return Err(DumpError::LoneSurrogate);
    }
    Ok(())
}

/// Appends `text` as a JSON string literal, quotes included, exactly as
/// CPython's encoder does.
///
/// With `ensure_ascii` everything outside `' '..='~'` is escaped (`\n`,
/// `\u007f`, `\u00e9`, `\ud83d\ude00`); without it only `"`, `\` and the C0
/// controls are. Exposed for streaming writers that do not build a
/// [`PyValue`] tree.
pub fn write_str(out: &mut String, text: &str, ensure_ascii: bool) {
    out.push('"');
    // Copy runs of characters that need no escape in one go.
    let mut run_start = 0;
    for (index, ch) in text.char_indices() {
        let plain = if ensure_ascii {
            (' '..='~').contains(&ch) && ch != '"' && ch != '\\'
        } else {
            ch >= ' ' && ch != '"' && ch != '\\'
        };
        if plain {
            continue;
        }
        out.push_str(&text[run_start..index]);
        run_start = index + ch.len_utf8();
        push_escape(out, u32::from(ch));
    }
    out.push_str(&text[run_start..]);
    out.push('"');
}

/// Appends the escape sequence of one code point that needs escaping.
fn push_escape(out: &mut String, code_point: u32) {
    match code_point {
        0x22 => out.push_str("\\\""),
        0x5C => out.push_str("\\\\"),
        0x0A => out.push_str("\\n"),
        0x0D => out.push_str("\\r"),
        0x09 => out.push_str("\\t"),
        0x08 => out.push_str("\\b"),
        0x0C => out.push_str("\\f"),
        cp if cp >= 0x1_0000 => {
            let v = cp - 0x1_0000;
            push_u_escape(out, 0xD800 | ((v >> 10) & 0x3FF));
            push_u_escape(out, 0xDC00 | (v & 0x3FF));
        }
        cp => push_u_escape(out, cp),
    }
}

fn push_u_escape(out: &mut String, unit: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("\\u");
    for shift in [12u32, 8, 4, 0] {
        out.push(char::from(HEX[((unit >> shift) & 0xF) as usize]));
    }
}

/// Appends a float as `json.dumps` writes it: Python `repr`, or `NaN` /
/// `Infinity` / `-Infinity`.
///
/// # Errors
///
/// [`DumpError::NanNotAllowed`] for a non-finite value when `allow_nan` is
/// false.
pub fn write_float(out: &mut String, value: f64, allow_nan: bool) -> Result<(), DumpError> {
    if value.is_finite() {
        write_float_repr(out, value);
        return Ok(());
    }
    if !allow_nan {
        return Err(DumpError::NanNotAllowed);
    }
    out.push_str(if value.is_nan() {
        "NaN"
    } else if value > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    });
    Ok(())
}

/// Appends a dict key as `json.dumps` writes it: a string literal holding the
/// string itself, `str(int)`, the float text, `true`, `false` or `null`.
///
/// # Errors
///
/// [`DumpError::NanNotAllowed`] for a non-finite float key under
/// `allow_nan=False`; [`DumpError::InvalidKeyType`] for a list or dict;
/// [`DumpError::LoneSurrogate`] for a lone surrogate without `ensure_ascii`.
pub fn write_key(out: &mut String, key: &PyValue, profile: &Profile) -> Result<(), DumpError> {
    let mut writer = Writer {
        out,
        profile,
        lone_surrogate: false,
    };
    writer.key(key)?;
    if writer.lone_surrogate {
        return Err(DumpError::LoneSurrogate);
    }
    Ok(())
}

struct Writer<'a> {
    out: &'a mut String,
    profile: &'a Profile,
    /// Set instead of failing at once: a `ValueError` or `TypeError` later in
    /// the traversal takes precedence in Python.
    lone_surrogate: bool,
}

impl Writer<'_> {
    fn value(&mut self, value: &PyValue) -> Result<(), DumpError> {
        match value {
            PyValue::None => self.out.push_str("null"),
            PyValue::Bool(true) => self.out.push_str("true"),
            PyValue::Bool(false) => self.out.push_str("false"),
            PyValue::Int(int) => int.write_decimal(self.out),
            PyValue::Float(float) => write_float(self.out, *float, self.profile.allow_nan)?,
            PyValue::Str(text) => self.string(text),
            PyValue::List(items) => {
                self.out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        self.out.push_str(self.profile.item_separator);
                    }
                    self.value(item)?;
                }
                self.out.push(']');
            }
            PyValue::Dict(pairs) => {
                self.out.push('{');
                if self.profile.sort_keys && pairs.len() > 1 {
                    for (index, (key, item)) in sorted_pairs(pairs)?.into_iter().enumerate() {
                        self.entry(index, key, item)?;
                    }
                } else {
                    for (index, (key, item)) in pairs.iter().enumerate() {
                        self.entry(index, key, item)?;
                    }
                }
                self.out.push('}');
            }
        }
        Ok(())
    }

    fn entry(&mut self, index: usize, key: &PyValue, item: &PyValue) -> Result<(), DumpError> {
        if index > 0 {
            self.out.push_str(self.profile.item_separator);
        }
        self.key(key)?;
        self.out.push_str(self.profile.key_separator);
        self.value(item)
    }

    fn key(&mut self, key: &PyValue) -> Result<(), DumpError> {
        match key {
            PyValue::Str(text) => self.string(text),
            PyValue::Float(float) => {
                self.out.push('"');
                write_float(self.out, *float, self.profile.allow_nan)?;
                self.out.push('"');
            }
            PyValue::Bool(true) => self.out.push_str("\"true\""),
            PyValue::Bool(false) => self.out.push_str("\"false\""),
            PyValue::None => self.out.push_str("\"null\""),
            PyValue::Int(int) => {
                self.out.push('"');
                int.write_decimal(self.out);
                self.out.push('"');
            }
            PyValue::List(_) | PyValue::Dict(_) => {
                return Err(DumpError::InvalidKeyType(key.type_name()));
            }
        }
        Ok(())
    }

    fn string(&mut self, text: &PyStr) {
        if let Some(utf8) = text.as_str() {
            write_str(self.out, utf8, self.profile.ensure_ascii);
            return;
        }
        // The string holds at least one lone surrogate.
        if !self.profile.ensure_ascii {
            self.lone_surrogate = true;
            return;
        }
        self.out.push('"');
        for code_point in text.code_points() {
            let plain = (0x20..=0x7E).contains(&code_point) && code_point != 0x22 && code_point != 0x5C;
            if plain {
                self.out.push(char::from_u32(code_point).expect("printable ASCII"));
            } else {
                push_escape(self.out, code_point);
            }
        }
        self.out.push('"');
    }
}

/// The order class of a dict key under Python's `<`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyClass {
    Number,
    Str,
    /// `None`, lists and dicts: not comparable with anything here.
    Unorderable,
}

fn key_class(key: &PyValue) -> KeyClass {
    match key {
        PyValue::Bool(_) | PyValue::Int(_) | PyValue::Float(_) => KeyClass::Number,
        PyValue::Str(_) => KeyClass::Str,
        PyValue::None | PyValue::List(_) | PyValue::Dict(_) => KeyClass::Unorderable,
    }
}

/// `sorted(d.items())` for two or more entries.
///
/// Python sorts the `(key, value)` tuples; the keys of a real dict are never
/// equal, so only keys are compared. Any comparison sort of keys from two
/// order classes has to compare across the classes at least once, which is
/// where Python raises `TypeError`.
fn sorted_pairs(pairs: &[(PyValue, PyValue)]) -> Result<Vec<(&PyValue, &PyValue)>, DumpError> {
    let first_class = key_class(&pairs[0].0);
    for (key, _) in pairs {
        let class = key_class(key);
        if class != first_class || class == KeyClass::Unorderable {
            let (left, right) = if class == first_class {
                (pairs[0].0.type_name(), pairs[1].0.type_name())
            } else {
                (key.type_name(), pairs[0].0.type_name())
            };
            return Err(DumpError::UnorderableKeys { left, right });
        }
        if matches!(key, PyValue::Float(f) if f.is_nan()) {
            return Err(DumpError::NanKeyOrder);
        }
    }
    let mut sorted: Vec<(&PyValue, &PyValue)> = pairs.iter().map(|(k, v)| (k, v)).collect();
    // Stable, so pairs with equal keys (impossible in a Python dict) keep
    // their order.
    sorted.sort_by(|a, b| compare_keys(a.0, b.0));
    Ok(sorted)
}

/// Python's ordering of two keys of the same class (no NaN).
fn compare_keys(a: &PyValue, b: &PyValue) -> Ordering {
    use crate::pyjson::PyInt;
    let as_int = |value: &PyValue| match value {
        PyValue::Bool(flag) => Some(PyInt::from(i64::from(*flag))),
        PyValue::Int(int) => Some(int.clone()),
        _ => None,
    };
    match (a, b) {
        (PyValue::Str(x), PyValue::Str(y)) => x.cmp(y),
        (PyValue::Float(x), PyValue::Float(y)) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        (PyValue::Float(x), other) => as_int(other)
            .and_then(|int| int.partial_cmp_f64(*x))
            .map_or(Ordering::Equal, Ordering::reverse),
        (other, PyValue::Float(y)) => as_int(other)
            .and_then(|int| int.partial_cmp_f64(*y))
            .unwrap_or(Ordering::Equal),
        (x, y) => match (as_int(x), as_int(y)) {
            (Some(x), Some(y)) => x.cmp(&y),
            _ => Ordering::Equal,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyjson::PyInt;

    fn sidecar(value: &PyValue) -> String {
        dumps(value, &Profile::SIDECAR).unwrap()
    }

    #[test]
    fn scalars_and_separators() {
        let value = PyValue::dict([
            ("a", PyValue::list([1, 2])),
            ("b", PyValue::None),
            ("c", PyValue::Float(1e16)),
            ("d", PyValue::Bool(true)),
        ]);
        assert_eq!(sidecar(&value), r#"{"a": [1, 2], "b": null, "c": 1e+16, "d": true}"#);
        assert_eq!(
            dumps(&value, &Profile::COMPACT).unwrap(),
            r#"{"a":[1,2],"b":null,"c":1e+16,"d":true}"#
        );
        assert_eq!(sidecar(&PyValue::Dict(vec![])), "{}");
        assert_eq!(sidecar(&PyValue::List(vec![])), "[]");
    }

    #[test]
    fn string_escapes() {
        let text = "a\"b\\c\n\r\t\u{8}\u{c}\u{1}\u{7f}é\u{2028}\u{1F600}";
        assert_eq!(
            sidecar(&text.into()),
            r#""a\"b\\c\n\r\t\b\f\u0001\u007f\u00e9\u2028\ud83d\ude00""#
        );
        assert_eq!(
            dumps(&text.into(), &Profile::COMPACT).unwrap(),
            "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\u{7f}é\u{2028}\u{1F600}\""
        );
    }

    #[test]
    fn non_string_keys_are_stringified() {
        let value = PyValue::Dict(vec![
            (23336090.into(), 1.into()),
            (PyValue::Float(1.5), 2.into()),
            (PyValue::Bool(false), 3.into()),
            (PyValue::None, 4.into()),
            (PyValue::Float(f64::INFINITY), 5.into()),
        ]);
        assert_eq!(
            sidecar(&value),
            r#"{"23336090": 1, "1.5": 2, "false": 3, "null": 4, "Infinity": 5}"#
        );
        assert_eq!(
            dumps(&value, &Profile::COMPACT_STRICT),
            Err(DumpError::NanNotAllowed)
        );
        let bad = PyValue::Dict(vec![(PyValue::List(vec![]), 1.into())]);
        assert_eq!(
            dumps(&bad, &Profile::SIDECAR),
            Err(DumpError::InvalidKeyType("list"))
        );
    }

    #[test]
    fn nan_profiles() {
        let value = PyValue::list([f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(sidecar(&value), "[NaN, Infinity, -Infinity]");
        assert_eq!(dumps(&value, &Profile::COMPACT).unwrap(), "[NaN,Infinity,-Infinity]");
        let error = dumps(&value, &Profile::COMPACT_STRICT).unwrap_err();
        assert_eq!(error.python_exception(), Some("ValueError"));
    }

    #[test]
    fn sort_keys_orders_ints_numerically() {
        let value = PyValue::Dict(vec![
            (10.into(), "a".into()),
            (9.into(), "b".into()),
            (PyValue::Float(9.5), "c".into()),
            (PyValue::Bool(true), "d".into()),
            (PyValue::Int(PyInt::parse_decimal("-99999999999999999999").unwrap()), "e".into()),
        ]);
        assert_eq!(
            dumps(&value, &Profile::SIDECAR_SORTED).unwrap(),
            r#"{"-99999999999999999999": "e", "true": "d", "9": "b", "9.5": "c", "10": "a"}"#
        );
        let strings = PyValue::dict([("b", 1), ("a", 2), ("B", 3)]);
        assert_eq!(
            dumps(&strings, &Profile::SIDECAR_SORTED).unwrap(),
            r#"{"B": 3, "a": 2, "b": 1}"#
        );
    }

    #[test]
    fn sort_keys_failures() {
        let mixed = PyValue::Dict(vec![(1.into(), 1.into()), ("a".into(), 2.into())]);
        let error = dumps(&mixed, &Profile::SIDECAR_SORTED).unwrap_err();
        assert_eq!(error.python_exception(), Some("TypeError"));
        // A single key is never compared.
        let single = PyValue::Dict(vec![(PyValue::None, 1.into())]);
        assert_eq!(dumps(&single, &Profile::SIDECAR_SORTED).unwrap(), r#"{"null": 1}"#);
        let with_none = PyValue::Dict(vec![(PyValue::None, 1.into()), ("a".into(), 2.into())]);
        assert!(dumps(&with_none, &Profile::SIDECAR_SORTED).is_err());
        let nan = PyValue::Dict(vec![(PyValue::Float(f64::NAN), 1.into()), (1.into(), 2.into())]);
        assert_eq!(dumps(&nan, &Profile::SIDECAR_SORTED), Err(DumpError::NanKeyOrder));
    }

    #[test]
    fn lone_surrogate_needs_ensure_ascii() {
        let lone = PyValue::Str(PyStr::from_code_points(&[0x61, 0xDC80]).unwrap());
        assert_eq!(sidecar(&lone), r#""a\udc80""#);
        assert_eq!(dumps(&lone, &Profile::COMPACT), Err(DumpError::LoneSurrogate));
        // ValueError from json.dumps comes before the UTF-8 step.
        let both = PyValue::List(vec![lone, PyValue::Float(f64::NAN)]);
        assert_eq!(dumps(&both, &Profile::COMPACT_STRICT), Err(DumpError::NanNotAllowed));
        assert_eq!(dumps(&both, &Profile::COMPACT), Err(DumpError::LoneSurrogate));
    }
}
