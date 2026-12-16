//! The Python value model: [`PyInt`], [`PyStr`], [`PyValue`].

use std::cmp::Ordering;
use std::fmt;

use crate::pyfloat::{cmp_decimal_magnitude, exact_integer_decimal, float_repr};

// ---------------------------------------------------------------------------
// PyInt
// ---------------------------------------------------------------------------

/// A Python `int`: arbitrary precision, with a fast path for `i64`.
///
/// Only what serialization and ordering need is implemented (construction,
/// decimal text, comparison); it is not an arithmetic type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PyInt(IntRepr);

/// Invariant: `Big` is used only for values outside the `i64` range; its
/// digits are non-empty ASCII decimal without leading zeros.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum IntRepr {
    Small(i64),
    Big { negative: bool, digits: Box<str> },
}

impl PyInt {
    /// Zero.
    pub const ZERO: PyInt = PyInt(IntRepr::Small(0));

    /// Parses `[+-]?[0-9]+` (ASCII digits only, any length, leading zeros
    /// allowed). Returns `None` for anything else.
    ///
    /// This is deliberately stricter than Python's `int()`, which also accepts
    /// whitespace, underscores and Unicode digits; callers that need those
    /// rules handle them before calling.
    #[must_use]
    pub fn parse_decimal(text: &str) -> Option<PyInt> {
        let (negative, digits) = match text.as_bytes().first()? {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(Self::from_sign_magnitude(negative, digits))
    }

    /// Builds a value from a sign and a string of ASCII decimal digits.
    pub(crate) fn from_sign_magnitude(negative: bool, digits: &str) -> PyInt {
        debug_assert!(!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()));
        let trimmed = digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return PyInt::ZERO;
        }
        // 18 digits always fit; 19 digits may or may not.
        if trimmed.len() <= 19 {
            if let Ok(magnitude) = trimmed.parse::<u64>() {
                if negative {
                    if magnitude <= i64::MAX as u64 + 1 {
                        return PyInt(IntRepr::Small((magnitude as i64).wrapping_neg()));
                    }
                } else if let Ok(small) = i64::try_from(magnitude) {
                    return PyInt(IntRepr::Small(small));
                }
            }
        }
        PyInt(IntRepr::Big {
            negative,
            digits: trimmed.into(),
        })
    }

    /// The value as `i64` when it fits.
    #[must_use]
    pub fn to_i64(&self) -> Option<i64> {
        match &self.0 {
            IntRepr::Small(v) => Some(*v),
            IntRepr::Big { .. } => None,
        }
    }

    /// The value as `u64` when it fits.
    #[must_use]
    pub fn to_u64(&self) -> Option<u64> {
        match &self.0 {
            IntRepr::Small(v) => u64::try_from(*v).ok(),
            IntRepr::Big { negative, digits } => {
                if *negative {
                    None
                } else {
                    digits.parse().ok()
                }
            }
        }
    }

    /// Whether the value is negative.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        match &self.0 {
            IntRepr::Small(v) => *v < 0,
            IntRepr::Big { negative, .. } => *negative,
        }
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        matches!(self.0, IntRepr::Small(0))
    }

    /// Appends the decimal text (`str(int)`) to `out`.
    pub fn write_decimal(&self, out: &mut String) {
        match &self.0 {
            IntRepr::Small(v) => {
                use fmt::Write as _;
                let _ = write!(out, "{v}");
            }
            IntRepr::Big { negative, digits } => {
                if *negative {
                    out.push('-');
                }
                out.push_str(digits);
            }
        }
    }

    /// Sign and decimal magnitude digits.
    fn sign_magnitude(&self) -> (bool, std::borrow::Cow<'_, str>) {
        match &self.0 {
            IntRepr::Small(v) => (*v < 0, v.unsigned_abs().to_string().into()),
            IntRepr::Big { negative, digits } => (*negative, (&**digits).into()),
        }
    }

    /// Python's exact `int` versus `float` comparison (`None` when `other` is
    /// NaN). No precision is lost: `2**53 + 1 > float(2**53)` holds.
    #[must_use]
    pub fn partial_cmp_f64(&self, other: f64) -> Option<Ordering> {
        if other.is_nan() {
            return None;
        }
        if other == f64::INFINITY {
            return Some(Ordering::Less);
        }
        if other == f64::NEG_INFINITY {
            return Some(Ordering::Greater);
        }
        let floor = other.floor();
        let has_fraction = floor != other;
        // Compare with floor(other) exactly; a remaining fraction breaks ties.
        let floor_digits = exact_integer_decimal(floor).expect("floor of a finite double");
        let floor_negative = floor < 0.0;
        let (negative, digits) = self.sign_magnitude();
        let against_floor = match (negative, floor_negative) {
            (false, true) => Ordering::Greater,
            (true, false) => {
                if self.is_zero() && floor == 0.0 {
                    Ordering::Equal
                } else {
                    Ordering::Less
                }
            }
            (false, false) => cmp_decimal_magnitude(&digits, &floor_digits),
            (true, true) => cmp_decimal_magnitude(&floor_digits, &digits),
        };
        Some(match against_floor {
            Ordering::Equal if has_fraction => Ordering::Less,
            ordering => ordering,
        })
    }
}

impl Ord for PyInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            (IntRepr::Small(a), IntRepr::Small(b)) => a.cmp(b),
            _ => {
                let (a_neg, a_digits) = self.sign_magnitude();
                let (b_neg, b_digits) = other.sign_magnitude();
                match (a_neg, b_neg) {
                    (false, true) => Ordering::Greater,
                    (true, false) => Ordering::Less,
                    (false, false) => cmp_decimal_magnitude(&a_digits, &b_digits),
                    (true, true) => cmp_decimal_magnitude(&b_digits, &a_digits),
                }
            }
        }
    }
}

impl PartialOrd for PyInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for PyInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut text = String::new();
        self.write_decimal(&mut text);
        f.write_str(&text)
    }
}

macro_rules! pyint_from_small {
    ($($t:ty),*) => {$(
        impl From<$t> for PyInt {
            fn from(value: $t) -> Self {
                PyInt(IntRepr::Small(i64::from(value)))
            }
        }
    )*};
}
pyint_from_small!(i8, i16, i32, i64, u8, u16, u32);

macro_rules! pyint_from_wide {
    ($($t:ty),*) => {$(
        impl From<$t> for PyInt {
            fn from(value: $t) -> Self {
                match i64::try_from(value) {
                    Ok(small) => PyInt(IntRepr::Small(small)),
                    Err(_) => {
                        #[allow(unused_comparisons)]
                        let negative = value < 0;
                        let text = value.to_string();
                        PyInt::from_sign_magnitude(negative, text.trim_start_matches('-'))
                    }
                }
            }
        }
    )*};
}
pyint_from_wide!(u64, usize, isize, i128, u128);

// ---------------------------------------------------------------------------
// PyStr
// ---------------------------------------------------------------------------

/// A Python `str`: a sequence of Unicode code points that, unlike a Rust
/// `String`, may contain lone surrogates (U+D800..=U+DFFF).
///
/// Python produces such strings from `"\ud800"` escapes in JSON and YAML and
/// from `surrogateescape` decoding of camera serial data. They serialize with
/// `ensure_ascii=True` but cannot be encoded as UTF-8.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PyStr(StrRepr);

/// Invariant: `CodePoints` is used only when at least one code point is a
/// surrogate, so equal strings always have equal representations.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum StrRepr {
    Utf8(String),
    CodePoints(Vec<u32>),
}

fn is_surrogate(code_point: u32) -> bool {
    (0xD800..=0xDFFF).contains(&code_point)
}

impl PyStr {
    /// Builds a string from code points. Returns `None` when a value is above
    /// U+10FFFF (Python's `chr` raises `ValueError`).
    #[must_use]
    pub fn from_code_points(code_points: &[u32]) -> Option<PyStr> {
        if code_points.iter().any(|&cp| cp > 0x0010_FFFF) {
            return None;
        }
        if code_points.iter().copied().any(is_surrogate) {
            Some(PyStr(StrRepr::CodePoints(code_points.to_vec())))
        } else {
            let text = code_points
                .iter()
                .map(|&cp| char::from_u32(cp).expect("validated scalar value"))
                .collect();
            Some(PyStr(StrRepr::Utf8(text)))
        }
    }

    /// The string as `&str`, or `None` when it contains a lone surrogate.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match &self.0 {
            StrRepr::Utf8(text) => Some(text),
            StrRepr::CodePoints(_) => None,
        }
    }

    /// The code points, in order.
    pub fn code_points(&self) -> impl Iterator<Item = u32> + '_ {
        let (text, points) = match &self.0 {
            StrRepr::Utf8(text) => (Some(text.chars().map(u32::from)), None),
            StrRepr::CodePoints(points) => (None, Some(points.iter().copied())),
        };
        text.into_iter().flatten().chain(points.into_iter().flatten())
    }

    /// Number of code points (Python `len`).
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            StrRepr::Utf8(text) => text.chars().count(),
            StrRepr::CodePoints(points) => points.len(),
        }
    }

    /// Whether the string is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match &self.0 {
            StrRepr::Utf8(text) => text.is_empty(),
            StrRepr::CodePoints(points) => points.is_empty(),
        }
    }

    /// A lossy `String` for logs: lone surrogates become U+FFFD.
    #[must_use]
    pub fn to_string_lossy(&self) -> String {
        match &self.0 {
            StrRepr::Utf8(text) => text.clone(),
            StrRepr::CodePoints(points) => points
                .iter()
                .map(|&cp| char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect(),
        }
    }
}

/// Python orders strings by code point.
impl Ord for PyStr {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            // UTF-8 byte order equals code point order.
            (StrRepr::Utf8(a), StrRepr::Utf8(b)) => a.cmp(b),
            _ => self.code_points().cmp(other.code_points()),
        }
    }
}

impl PartialOrd for PyStr {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl From<&str> for PyStr {
    fn from(text: &str) -> Self {
        PyStr(StrRepr::Utf8(text.to_owned()))
    }
}

impl From<String> for PyStr {
    fn from(text: String) -> Self {
        PyStr(StrRepr::Utf8(text))
    }
}

impl PartialEq<str> for PyStr {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == Some(other)
    }
}

impl PartialEq<&str> for PyStr {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == Some(*other)
    }
}

// ---------------------------------------------------------------------------
// PyValue
// ---------------------------------------------------------------------------

/// A Python object as it reaches `json.dump`.
///
/// `Dict` keeps insertion order and holds its pairs as given: no deduplication
/// is done here (use [`PyValue::dict_insert`] for Python's `d[k] = v`).
/// `PartialEq` is structural, with floats compared by `==` (so NaN is not
/// equal to itself and `0.0 == -0.0`); it is not Python's `==`, which also
/// treats `1`, `1.0` and `True` as equal.
#[derive(Clone, Debug, PartialEq)]
pub enum PyValue {
    /// `None`.
    None,
    /// `True` / `False`.
    Bool(bool),
    /// `int`.
    Int(PyInt),
    /// `float`.
    Float(f64),
    /// `str`.
    Str(PyStr),
    /// `list` (tuples serialize the same way).
    List(Vec<PyValue>),
    /// `dict`, in insertion order. Keys must be scalars to be serializable.
    Dict(Vec<(PyValue, PyValue)>),
}

/// How Python hashes-and-compares a scalar dict key: `1`, `1.0` and `True`
/// are one key, and a string is never equal to a number.
#[derive(PartialEq, Eq, Hash)]
pub(crate) enum CanonicalKey {
    None,
    /// An integral numeric value: sign and decimal magnitude.
    Integer(bool, String),
    /// A non-integral or non-finite float, by bit pattern.
    Fraction(u64),
    Str(PyStr),
}

impl PyValue {
    /// A `dict` built from `(key, value)` pairs, in order.
    pub fn dict<K, V, I>(pairs: I) -> PyValue
    where
        K: Into<PyValue>,
        V: Into<PyValue>,
        I: IntoIterator<Item = (K, V)>,
    {
        PyValue::Dict(pairs.into_iter().map(|(k, v)| (k.into(), v.into())).collect())
    }

    /// A `list` built from the items, in order.
    pub fn list<V, I>(items: I) -> PyValue
    where
        V: Into<PyValue>,
        I: IntoIterator<Item = V>,
    {
        PyValue::List(items.into_iter().map(Into::into).collect())
    }

    /// A `str`.
    pub fn str(text: impl Into<PyStr>) -> PyValue {
        PyValue::Str(text.into())
    }

    /// The Python type name (`NoneType`, `bool`, `int`, `float`, `str`,
    /// `list`, `dict`), for error messages.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            PyValue::None => "NoneType",
            PyValue::Bool(_) => "bool",
            PyValue::Int(_) => "int",
            PyValue::Float(_) => "float",
            PyValue::Str(_) => "str",
            PyValue::List(_) => "list",
            PyValue::Dict(_) => "dict",
        }
    }

    /// Whether this is `None`.
    #[must_use]
    pub fn is_none(&self) -> bool {
        matches!(self, PyValue::None)
    }

    /// The `bool` payload (not Python truthiness).
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            PyValue::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The `int` payload.
    #[must_use]
    pub fn as_int(&self) -> Option<&PyInt> {
        match self {
            PyValue::Int(value) => Some(value),
            _ => None,
        }
    }

    /// The `int` payload as `i64` when it fits. `bool` is not an int here.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_int().and_then(PyInt::to_i64)
    }

    /// The `float` payload. An `int` is not converted.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            PyValue::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// The `str` payload.
    #[must_use]
    pub fn as_pystr(&self) -> Option<&PyStr> {
        match self {
            PyValue::Str(value) => Some(value),
            _ => None,
        }
    }

    /// The `str` payload as `&str` (`None` for non-strings and for strings
    /// with lone surrogates).
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        self.as_pystr().and_then(PyStr::as_str)
    }

    /// The `list` payload.
    #[must_use]
    pub fn as_list(&self) -> Option<&[PyValue]> {
        match self {
            PyValue::List(items) => Some(items),
            _ => None,
        }
    }

    /// The `dict` payload, in insertion order.
    #[must_use]
    pub fn as_dict(&self) -> Option<&[(PyValue, PyValue)]> {
        match self {
            PyValue::Dict(pairs) => Some(pairs),
            _ => None,
        }
    }

    /// Python truthiness (`bool(x)`).
    #[must_use]
    pub fn is_truthy(&self) -> bool {
        match self {
            PyValue::None => false,
            PyValue::Bool(value) => *value,
            PyValue::Int(value) => !value.is_zero(),
            PyValue::Float(value) => *value != 0.0,
            PyValue::Str(value) => !value.is_empty(),
            PyValue::List(items) => !items.is_empty(),
            PyValue::Dict(pairs) => !pairs.is_empty(),
        }
    }

    /// `d[key]` for a string key: the value of the first pair whose key is
    /// that `str`. `None` when this is not a dict or the key is absent.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&PyValue> {
        self.as_dict()?
            .iter()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v)
    }

    /// Mutable variant of [`PyValue::get`].
    pub fn get_mut(&mut self, key: &str) -> Option<&mut PyValue> {
        match self {
            PyValue::Dict(pairs) => pairs
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|(_, v)| v),
            _ => None,
        }
    }

    /// `d[key]` for any scalar key, with Python key equality (`1`, `1.0` and
    /// `True` address the same entry). `None` when this is not a dict, the
    /// key is absent, or `key` is not hashable (a list or dict).
    #[must_use]
    pub fn get_key(&self, key: &PyValue) -> Option<&PyValue> {
        let wanted = key.canonical_key()?;
        self.as_dict()?
            .iter()
            .find(|(k, _)| k.canonical_key().as_ref() == Some(&wanted))
            .map(|(_, v)| v)
    }

    /// Python's `d[key] = value` on a `Dict`: replaces the value of an equal
    /// key (keeping the original key object and position) or appends.
    ///
    /// Returns `false`, changing nothing, when this is not a dict or `key` is
    /// not hashable. A NaN key is never equal to an existing key.
    pub fn dict_insert(&mut self, key: PyValue, value: PyValue) -> bool {
        let PyValue::Dict(pairs) = self else {
            return false;
        };
        let Some(wanted) = key.canonical_key() else {
            return false;
        };
        let is_nan = matches!(key, PyValue::Float(f) if f.is_nan());
        if !is_nan {
            if let Some(slot) = pairs
                .iter_mut()
                .find(|(k, _)| k.canonical_key().as_ref() == Some(&wanted))
            {
                slot.1 = value;
                return true;
            }
        }
        pairs.push((key, value));
        true
    }

    /// The identity of a scalar under Python's `hash`/`==` (`None` for lists
    /// and dicts, which are unhashable).
    pub(crate) fn canonical_key(&self) -> Option<CanonicalKey> {
        Some(match self {
            PyValue::None => CanonicalKey::None,
            PyValue::Bool(value) => {
                CanonicalKey::Integer(false, if *value { "1" } else { "0" }.to_owned())
            }
            PyValue::Int(value) => {
                let (negative, digits) = value.sign_magnitude();
                CanonicalKey::Integer(negative && !value.is_zero(), digits.into_owned())
            }
            PyValue::Float(value) => match exact_integer_decimal(*value) {
                Some(digits) => CanonicalKey::Integer(*value < 0.0, digits),
                None => CanonicalKey::Fraction(value.to_bits()),
            },
            PyValue::Str(value) => CanonicalKey::Str(value.clone()),
            PyValue::List(_) | PyValue::Dict(_) => return None,
        })
    }

    /// Python `str(x)` of a scalar: `None`, `True`, `12`, `1.5`, the string
    /// itself. `None` for lists and dicts (their `repr` is not implemented).
    ///
    /// This is what `str(k) in excluded_serials` compares for a camera key.
    #[must_use]
    pub fn py_str(&self) -> Option<PyStr> {
        Some(match self {
            PyValue::None => PyStr::from("None"),
            PyValue::Bool(true) => PyStr::from("True"),
            PyValue::Bool(false) => PyStr::from("False"),
            PyValue::Int(value) => PyStr::from(value.to_string()),
            PyValue::Float(value) => PyStr::from(float_repr(*value)),
            PyValue::Str(value) => value.clone(),
            PyValue::List(_) | PyValue::Dict(_) => return None,
        })
    }
}

impl From<()> for PyValue {
    fn from((): ()) -> Self {
        PyValue::None
    }
}

impl From<bool> for PyValue {
    fn from(value: bool) -> Self {
        PyValue::Bool(value)
    }
}

impl From<f64> for PyValue {
    fn from(value: f64) -> Self {
        PyValue::Float(value)
    }
}

impl From<PyInt> for PyValue {
    fn from(value: PyInt) -> Self {
        PyValue::Int(value)
    }
}

impl From<PyStr> for PyValue {
    fn from(value: PyStr) -> Self {
        PyValue::Str(value)
    }
}

impl From<&str> for PyValue {
    fn from(value: &str) -> Self {
        PyValue::Str(value.into())
    }
}

impl From<String> for PyValue {
    fn from(value: String) -> Self {
        PyValue::Str(value.into())
    }
}

impl<T: Into<PyValue>> From<Option<T>> for PyValue {
    fn from(value: Option<T>) -> Self {
        value.map_or(PyValue::None, Into::into)
    }
}

impl<T: Into<PyValue>> From<Vec<T>> for PyValue {
    fn from(items: Vec<T>) -> Self {
        PyValue::list(items)
    }
}

macro_rules! pyvalue_from_int {
    ($($t:ty),*) => {$(
        impl From<$t> for PyValue {
            fn from(value: $t) -> Self {
                PyValue::Int(PyInt::from(value))
            }
        }
    )*};
}
pyvalue_from_int!(i8, i16, i32, i64, u8, u16, u32, u64, usize, isize, i128, u128);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyint_normalizes_and_orders() {
        let big = PyInt::parse_decimal("123456789012345678901234567890").unwrap();
        assert_eq!(big.to_i64(), None);
        assert_eq!(big.to_string(), "123456789012345678901234567890");
        assert_eq!(PyInt::parse_decimal("-0007").unwrap(), PyInt::from(-7));
        assert_eq!(PyInt::parse_decimal("-0").unwrap(), PyInt::ZERO);
        assert_eq!(
            PyInt::parse_decimal("-9223372036854775808").unwrap().to_i64(),
            Some(i64::MIN)
        );
        assert_eq!(PyInt::parse_decimal("9223372036854775808").unwrap().to_i64(), None);
        assert_eq!(PyInt::from(u64::MAX).to_u64(), Some(u64::MAX));
        assert_eq!(PyInt::from(i128::MIN).to_string(), i128::MIN.to_string());
        assert!(PyInt::parse_decimal("1_000").is_none());
        assert!(PyInt::parse_decimal("").is_none());
        assert!(PyInt::parse_decimal("+").is_none());

        let neg_big = PyInt::parse_decimal("-123456789012345678901234567890").unwrap();
        let mut values = vec![big.clone(), PyInt::from(5), neg_big.clone(), PyInt::from(-5)];
        values.sort();
        assert_eq!(values, vec![neg_big, PyInt::from(-5), PyInt::from(5), big]);
    }

    #[test]
    fn pyint_float_comparison_is_exact() {
        use Ordering::{Equal, Greater, Less};
        let two53 = 9_007_199_254_740_992_i64;
        assert_eq!(PyInt::from(two53 + 1).partial_cmp_f64(two53 as f64), Some(Greater));
        assert_eq!(PyInt::from(two53).partial_cmp_f64(two53 as f64), Some(Equal));
        assert_eq!(PyInt::from(1).partial_cmp_f64(1.5), Some(Less));
        assert_eq!(PyInt::from(-1).partial_cmp_f64(-1.5), Some(Greater));
        assert_eq!(PyInt::from(-2).partial_cmp_f64(-1.5), Some(Less));
        assert_eq!(PyInt::from(0).partial_cmp_f64(-0.0), Some(Equal));
        assert_eq!(PyInt::from(0).partial_cmp_f64(-0.5), Some(Greater));
        assert_eq!(PyInt::from(0).partial_cmp_f64(f64::NAN), None);
        assert_eq!(PyInt::from(i64::MAX).partial_cmp_f64(f64::INFINITY), Some(Less));
        let big = PyInt::parse_decimal("100000000000000000000000").unwrap();
        // 1e23 is 99999999999999991611392 exactly.
        assert_eq!(big.partial_cmp_f64(1e23), Some(Greater));
        assert_eq!(PyInt::from(i64::MAX).partial_cmp_f64(9_223_372_036_854_775_808.0), Some(Less));
    }

    #[test]
    fn pystr_keeps_lone_surrogates_distinct() {
        let lone = PyStr::from_code_points(&[0xD83D, 0xDE00]).unwrap();
        assert_eq!(lone.as_str(), None);
        assert_eq!(lone.len(), 2);
        let astral = PyStr::from_code_points(&[0x1F600]).unwrap();
        assert_eq!(astral.as_str(), Some("\u{1F600}"));
        assert_ne!(lone, astral);
        assert!(lone < astral, "code point order: U+D83D < U+1F600");
        assert!(PyStr::from_code_points(&[0x11_0000]).is_none());
        assert_eq!(PyStr::from("abc"), "abc");
    }

    #[test]
    fn dict_insert_follows_python_key_equality() {
        let mut dict = PyValue::Dict(Vec::new());
        assert!(dict.dict_insert(1.into(), "a".into()));
        assert!(dict.dict_insert(PyValue::Float(1.0), "b".into()));
        assert!(dict.dict_insert(true.into(), "c".into()));
        assert!(dict.dict_insert("1".into(), "d".into()));
        assert!(dict.dict_insert(PyValue::Float(f64::NAN), "e".into()));
        assert!(dict.dict_insert(PyValue::Float(f64::NAN), "f".into()));
        assert!(!dict.dict_insert(PyValue::List(vec![]), "g".into()));
        let pairs = dict.as_dict().unwrap();
        assert_eq!(pairs.len(), 4);
        assert_eq!(pairs[0], (PyValue::from(1), PyValue::from("c")));
        assert_eq!(dict.get("1"), Some(&PyValue::from("d")));
        assert_eq!(dict.get_key(&PyValue::Bool(true)), Some(&PyValue::from("c")));
    }

    #[test]
    fn py_str_of_scalars() {
        assert_eq!(PyValue::from(23336090).py_str().unwrap(), "23336090");
        assert_eq!(PyValue::Bool(true).py_str().unwrap(), "True");
        assert_eq!(PyValue::None.py_str().unwrap(), "None");
        assert_eq!(PyValue::Float(1e16).py_str().unwrap(), "1e+16");
        assert!(PyValue::List(vec![]).py_str().is_none());
    }
}
