//! [`PyInt`]: the Python `int` operations `system_monitor.py` applies to the
//! counters it reads.
//!
//! The counters go through `int(text)`, `sum`, `-` and `/`, and Python's `int`
//! is unbounded: a stat file holding `2**128` is reported as that number, and
//! tick totals above `2**63` still divide correctly. The kernel never writes
//! such values, but the goldens pin them, and a fixed-width port would have to
//! invent a behaviour (skip, saturate or fail) the reference does not have.
//! This is therefore a small sign-magnitude big integer with exactly the
//! operations needed: parse, print, add, subtract and true division.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Sub};

/// `sys.get_int_max_str_digits()`: `int(text)` raises `ValueError` for more
/// digits than this (CPython 3.10.7+, 3.11+).
pub const MAX_STR_DIGITS: usize = 4300;

/// The code points of the digit zero of every Unicode decimal-digit (`Nd`)
/// block; `int()` accepts any of them (`int("１２") == 12`). Each block is ten
/// consecutive code points. Generated with `unicodedata` of CPython 3.10.12
/// (Unicode 13.0.0), the interpreter the goldens were produced with.
const DECIMAL_ZEROS: [u32; 65] = [
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
    0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
    0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650,
    0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x16A60, 0x16B50, 0x1D7CE,
    0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E950, 0x1FBF0,
];

/// `unicodedata.decimal(c)`, or `None` if `c` is not a decimal digit.
fn decimal_value(c: char) -> Option<u32> {
    let code = c as u32;
    let index = DECIMAL_ZEROS
        .partition_point(|&zero| zero <= code)
        .checked_sub(1)?;
    let offset = code - DECIMAL_ZEROS[index];
    (offset < 10).then_some(offset)
}

/// `int(text)` rejected the text (`ValueError`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidLiteral;

/// A failed `a / b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DivisionError {
    /// `ZeroDivisionError`.
    DivisionByZero,
    /// `OverflowError`: the quotient is too large for a float.
    Overflow,
}

/// An arbitrary-precision integer with Python `int` semantics.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct PyInt {
    /// Never set for zero.
    negative: bool,
    /// Little-endian base-2^32 limbs without trailing zeros; empty for zero.
    magnitude: Vec<u32>,
}

impl PyInt {
    /// `0`.
    pub fn zero() -> Self {
        Self::default()
    }

    /// `int(token)` for a token that has already been through `str.strip()` or
    /// `str.split()`, as every call in `system_monitor.py` has.
    ///
    /// Accepts an optional `+`/`-`, then decimal digits of any Unicode script,
    /// with single `_` separators between digits; leading zeros are allowed.
    /// More than [`MAX_STR_DIGITS`] digits is an error. Whitespace anywhere is
    /// an error (the callers have removed it from both ends).
    pub fn parse(token: &str) -> Result<Self, InvalidLiteral> {
        let (negative, body) = match token.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, token.strip_prefix('+').unwrap_or(token)),
        };
        let mut digits: Vec<u32> = Vec::with_capacity(body.len());
        let mut after_underscore = false;
        for (index, c) in body.chars().enumerate() {
            if c == '_' {
                // Only between two digits: not first, not doubled, not last.
                if index == 0 || after_underscore {
                    return Err(InvalidLiteral);
                }
                after_underscore = true;
            } else {
                digits.push(decimal_value(c).ok_or(InvalidLiteral)?);
                after_underscore = false;
            }
        }
        if digits.is_empty() || after_underscore || digits.len() > MAX_STR_DIGITS {
            return Err(InvalidLiteral);
        }
        let mut magnitude = Vec::new();
        for chunk in digits.chunks(9) {
            let value = chunk.iter().fold(0u32, |acc, d| acc * 10 + d);
            mul_add_small(&mut magnitude, 10u32.pow(chunk.len() as u32), value);
        }
        Ok(Self::from_parts(negative, magnitude))
    }

    fn from_parts(negative: bool, mut magnitude: Vec<u32>) -> Self {
        normalize(&mut magnitude);
        Self {
            negative: negative && !magnitude.is_empty(),
            magnitude,
        }
    }

    /// True for `0`.
    pub fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    /// True for values below zero.
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// The value as a `u64`, if it is in range (every real kernel counter is).
    pub fn to_u64(&self) -> Option<u64> {
        u64::try_from(self.to_i128()?).ok()
    }

    /// The value as an `i128`, if it is in range.
    pub fn to_i128(&self) -> Option<i128> {
        if self.magnitude.len() > 4 {
            return None;
        }
        let magnitude = self
            .magnitude
            .iter()
            .rev()
            .fold(0u128, |acc, &limb| (acc << 32) | u128::from(limb));
        if self.negative {
            0i128.checked_sub_unsigned(magnitude)
        } else {
            i128::try_from(magnitude).ok()
        }
    }

    /// `sum(values)`.
    pub fn sum<'a>(values: impl IntoIterator<Item = &'a PyInt>) -> PyInt {
        values.into_iter().fold(PyInt::zero(), |acc, v| &acc + v)
    }

    /// `self / divisor`: Python's true division of two integers. The result is
    /// the **correctly rounded** quotient (round-half-even on the exact
    /// rational value), not `float(self) / float(divisor)`; the two differ once
    /// an operand exceeds 2^53.
    pub fn true_div(&self, divisor: &PyInt) -> Result<f64, DivisionError> {
        if divisor.is_zero() {
            return Err(DivisionError::DivisionByZero);
        }
        let negative = self.negative != divisor.negative;
        let signed = |magnitude: f64| if negative { -magnitude } else { magnitude };
        if self.is_zero() {
            return Ok(signed(0.0)); // `0 / -5` is `-0.0`
        }

        // Both operands exact as doubles: one IEEE division is correctly rounded.
        if let (Some(a), Some(b)) = (small(&self.magnitude), small(&divisor.magnitude)) {
            return Ok(signed(a / b));
        }

        // The quotient lies strictly between 2^(diff-1) and 2^(diff+1).
        let diff = bit_length(&self.magnitude) as i64 - bit_length(&divisor.magnitude) as i64;
        if diff > f64::MAX_EXP as i64 + 1 {
            return Err(DivisionError::Overflow);
        }
        if diff < -1077 {
            return Ok(signed(0.0)); // below half of the smallest subnormal
        }

        // Scale so that the integer quotient has 55 or 56 bits: enough for 53
        // significant bits plus a rounding bit, with the remainder as sticky.
        let shift = 55 - diff;
        let (numerator, denominator) = if shift >= 0 {
            (
                shift_left(&self.magnitude, shift as usize),
                divisor.magnitude.clone(),
            )
        } else {
            (
                self.magnitude.clone(),
                shift_left(&divisor.magnitude, (-shift) as usize),
            )
        };
        let (quotient, inexact) = div_small_quotient(&numerator, &denominator);
        let bits = 64 - i64::from(quotient.leading_zeros());
        debug_assert!((55..=56).contains(&bits));

        // The leading bit of the true quotient has weight 2^exponent. Normal
        // doubles keep 53 bits; subnormals keep fewer.
        let exponent = bits - 1 - shift;
        let precision = if exponent >= -1022 {
            53
        } else {
            exponent + 1075
        };
        let drop = bits - precision;
        if drop > bits {
            return Ok(signed(0.0));
        }
        let (kept, rest, half) = if drop == bits {
            (0u64, quotient, 1u64 << (drop - 1))
        } else {
            (
                quotient >> drop,
                quotient & ((1u64 << drop) - 1),
                1u64 << (drop - 1),
            )
        };
        let round_up = rest > half || (rest == half && (inexact || kept & 1 == 1));
        let rounded = kept + u64::from(round_up);

        // `rounded` has at most 54 bits with a zero low bit in that case, so
        // the conversion is exact, and so is each power-of-two scaling.
        let value = scale_by_power_of_two(rounded as f64, drop - shift);
        if value.is_infinite() {
            return Err(DivisionError::Overflow);
        }
        Ok(signed(value))
    }
}

/// The magnitude as an exactly representable `f64`, if it is below 2^53.
fn small(magnitude: &[u32]) -> Option<f64> {
    let value = match *magnitude {
        [] => 0u64,
        [lo] => u64::from(lo),
        [lo, hi] => u64::from(lo) | (u64::from(hi) << 32),
        _ => return None,
    };
    (value < 1 << 53).then_some(value as f64)
}

fn normalize(magnitude: &mut Vec<u32>) {
    while magnitude.last() == Some(&0) {
        magnitude.pop();
    }
}

/// `magnitude = magnitude * factor + addend`.
fn mul_add_small(magnitude: &mut Vec<u32>, factor: u32, addend: u32) {
    let mut carry = u64::from(addend);
    for limb in magnitude.iter_mut() {
        let wide = u64::from(*limb) * u64::from(factor) + carry;
        *limb = wide as u32;
        carry = wide >> 32;
    }
    if carry != 0 {
        magnitude.push(carry as u32);
    }
}

/// Divides `magnitude` by `divisor` in place and returns the remainder.
fn div_rem_small(magnitude: &mut Vec<u32>, divisor: u32) -> u32 {
    let mut remainder = 0u64;
    for limb in magnitude.iter_mut().rev() {
        let wide = (remainder << 32) | u64::from(*limb);
        *limb = (wide / u64::from(divisor)) as u32;
        remainder = wide % u64::from(divisor);
    }
    normalize(magnitude);
    remainder as u32
}

fn cmp_magnitude(a: &[u32], b: &[u32]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add_magnitude(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(long.len() + 1);
    let mut carry = 0u64;
    for (index, &limb) in long.iter().enumerate() {
        let wide = u64::from(limb) + u64::from(short.get(index).copied().unwrap_or(0)) + carry;
        out.push(wide as u32);
        carry = wide >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    out
}

/// `a -= b`; requires `a >= b`.
fn sub_assign_magnitude(a: &mut Vec<u32>, b: &[u32]) {
    debug_assert!(cmp_magnitude(a, b) != Ordering::Less);
    let mut borrow = false;
    for (index, limb) in a.iter_mut().enumerate() {
        let (first, under_a) = limb.overflowing_sub(b.get(index).copied().unwrap_or(0));
        let (second, under_b) = first.overflowing_sub(u32::from(borrow));
        *limb = second;
        borrow = under_a || under_b;
    }
    debug_assert!(!borrow);
    normalize(a);
}

fn bit_length(magnitude: &[u32]) -> usize {
    match magnitude.last() {
        Some(top) => magnitude.len() * 32 - top.leading_zeros() as usize,
        None => 0,
    }
}

fn shift_left(magnitude: &[u32], bits: usize) -> Vec<u32> {
    let (limbs, rest) = (bits / 32, bits % 32);
    let mut out = vec![0u32; limbs];
    let mut carry = 0u32;
    for &limb in magnitude {
        out.push(if rest == 0 {
            limb
        } else {
            (limb << rest) | carry
        });
        carry = if rest == 0 { 0 } else { limb >> (32 - rest) };
    }
    if carry != 0 {
        out.push(carry);
    }
    out
}

/// `(numerator // denominator, numerator % denominator != 0)` by binary long
/// division, for a quotient known to fit in 64 bits.
fn div_small_quotient(numerator: &[u32], denominator: &[u32]) -> (u64, bool) {
    let mut quotient = 0u64;
    let mut remainder: Vec<u32> = Vec::with_capacity(denominator.len() + 1);
    for index in (0..bit_length(numerator)).rev() {
        // remainder = remainder * 2 + bit
        let mut carry = (numerator[index / 32] >> (index % 32)) & 1;
        for limb in remainder.iter_mut() {
            let next = *limb >> 31;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if carry != 0 {
            remainder.push(carry);
        }
        quotient <<= 1;
        if cmp_magnitude(&remainder, denominator) != Ordering::Less {
            sub_assign_magnitude(&mut remainder, denominator);
            quotient |= 1;
        }
    }
    (quotient, !remainder.is_empty())
}

/// `value * 2^exponent` (C `ldexp`), in steps that are each exact as long as
/// the final result is representable.
fn scale_by_power_of_two(mut value: f64, mut exponent: i64) -> f64 {
    while exponent != 0 {
        let step = exponent.clamp(-1000, 1000);
        value *= f64::from_bits(((step + 1023) as u64) << 52);
        exponent -= step;
    }
    value
}

impl Add for &PyInt {
    type Output = PyInt;

    fn add(self, rhs: &PyInt) -> PyInt {
        if self.negative == rhs.negative {
            return PyInt::from_parts(
                self.negative,
                add_magnitude(&self.magnitude, &rhs.magnitude),
            );
        }
        let (larger, smaller) = match cmp_magnitude(&self.magnitude, &rhs.magnitude) {
            Ordering::Less => (rhs, self),
            _ => (self, rhs),
        };
        let mut magnitude = larger.magnitude.clone();
        sub_assign_magnitude(&mut magnitude, &smaller.magnitude);
        PyInt::from_parts(larger.negative, magnitude)
    }
}

impl Sub for &PyInt {
    type Output = PyInt;

    fn sub(self, rhs: &PyInt) -> PyInt {
        let negated = PyInt::from_parts(!rhs.negative, rhs.magnitude.clone());
        self + &negated
    }
}

impl From<u64> for PyInt {
    fn from(value: u64) -> Self {
        Self::from_parts(false, vec![value as u32, (value >> 32) as u32])
    }
}

impl From<i64> for PyInt {
    fn from(value: i64) -> Self {
        let magnitude = value.unsigned_abs();
        Self::from_parts(value < 0, vec![magnitude as u32, (magnitude >> 32) as u32])
    }
}

impl fmt::Display for PyInt {
    /// `str(value)`: decimal, with a leading `-` for negative values.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut rest = self.magnitude.clone();
        let mut chunks = Vec::new();
        while !rest.is_empty() {
            chunks.push(div_rem_small(&mut rest, 1_000_000_000));
        }
        let mut text = String::new();
        if self.negative {
            text.push('-');
        }
        match chunks.split_last() {
            None => text.push('0'),
            Some((top, lower)) => {
                text.push_str(&top.to_string());
                for chunk in lower.iter().rev() {
                    text.push_str(&format!("{chunk:09}"));
                }
            }
        }
        f.write_str(&text)
    }
}

impl fmt::Debug for PyInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PyInt({self})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(text: &str) -> PyInt {
        PyInt::parse(text).unwrap_or_else(|_| panic!("int({text:?}) should parse"))
    }

    #[test]
    fn parse_follows_python_int_syntax() {
        for (text, expected) in [
            ("0", "0"),
            ("-0", "0"),
            ("007", "7"),
            ("+5", "5"),
            ("-5", "-5"),
            ("1_000", "1000"),
            ("1_0_0", "100"),
            ("\u{ff11}\u{ff12}", "12"),
            ("\u{0663}\u{1d7d9}4", "314"),
            ("18446744073709551615", "18446744073709551615"),
            (
                "340282366920938463463374607431768211456",
                "340282366920938463463374607431768211456",
            ),
            (
                "-1000000000000000000000000000",
                "-1000000000000000000000000000",
            ),
            ("1000000000", "1000000000"),
            ("999999999999999999", "999999999999999999"),
        ] {
            assert_eq!(int(text).to_string(), expected, "int({text:?})");
        }
        for text in [
            "",
            "+",
            "-",
            "abc",
            "1.0",
            "0x10",
            "1 2",
            " 1",
            "1 ",
            "1__0",
            "_1",
            "1_",
            "+_1",
            "--1",
            "+-1",
            "1e3",
            "\u{00b2}",
            "\u{2160}",
            "1\u{0}",
            "\u{ff0b}1",
        ] {
            assert_eq!(PyInt::parse(text), Err(InvalidLiteral), "int({text:?})");
        }
    }

    #[test]
    fn parse_enforces_the_digit_limit() {
        // int('0' * 4300) and int('-' + '9' * 4300) succeed in CPython 3.10.12;
        // 4301 digits raise ValueError; underscores and the sign do not count.
        assert!(PyInt::parse(&"0".repeat(4300)).unwrap().is_zero());
        assert!(PyInt::parse(&format!("-{}", "9".repeat(4300))).is_ok());
        assert!(PyInt::parse(&"0".repeat(4301)).is_err());
        assert!(PyInt::parse(&format!("1{}", "_0".repeat(4299))).is_ok());
        assert!(PyInt::parse(&format!("1{}", "_0".repeat(4300))).is_err());
        let nines = "9".repeat(4300);
        assert_eq!(int(&nines).to_string(), nines);
    }

    #[test]
    fn decimal_digits_cover_every_block() {
        assert_eq!(decimal_value('0'), Some(0));
        assert_eq!(decimal_value('9'), Some(9));
        assert_eq!(decimal_value(':'), None);
        assert_eq!(decimal_value('/'), None);
        assert_eq!(decimal_value('\u{1fbf9}'), Some(9));
        assert_eq!(decimal_value('\u{1fbfa}'), None);
        let count = (0..=0x10FFFF)
            .filter_map(char::from_u32)
            .filter(|&c| decimal_value(c).is_some())
            .count();
        assert_eq!(count, 650); // len of category Nd in Unicode 13.0.0
        assert!(DECIMAL_ZEROS.windows(2).all(|w| w[0] + 10 <= w[1]));
    }

    #[test]
    fn add_sub_and_conversions() {
        let cases: [(i128, i128); 9] = [
            (0, 0),
            (1, -1),
            (-5, 3),
            (3, -5),
            (u64::MAX as i128, 1),
            (i64::MIN as i128, i64::MIN as i128),
            (1 << 100, -(1 << 100) + 1),
            (-(1 << 96), 1),
            (4_294_967_296, -1),
        ];
        for (a, b) in cases {
            let (x, y) = (int(&a.to_string()), int(&b.to_string()));
            assert_eq!((&x + &y).to_i128(), Some(a + b), "{a} + {b}");
            assert_eq!((&x - &y).to_i128(), Some(a - b), "{a} - {b}");
            assert_eq!((&x + &y).to_string(), (a + b).to_string());
        }
        assert_eq!(PyInt::from(u64::MAX).to_u64(), Some(u64::MAX));
        assert_eq!(PyInt::from(i64::MIN).to_i128(), Some(i128::from(i64::MIN)));
        assert_eq!(PyInt::from(-1i64).to_u64(), None);
        assert_eq!(
            int("340282366920938463463374607431768211456").to_i128(),
            None
        );
        assert_eq!(
            int("-170141183460469231731687303715884105728").to_i128(),
            Some(i128::MIN)
        );
        assert_eq!(
            int("170141183460469231731687303715884105728").to_i128(),
            None
        );
        assert_eq!(
            PyInt::sum([&int("1"), &int("-4"), &int("10")]).to_string(),
            "7"
        );
        assert!(!(&int("5") - &int("5")).is_negative());
    }

    /// `(a, b, IEEE-754 bits of a / b)` evaluated by CPython 3.10.12, chosen to reach
    /// the general path: ties, sticky bits, subnormals and the overflow edge.
    const TRUE_DIV: &[(&str, &str, &str)] = &include!("pyint_true_div_vectors.in");

    #[test]
    fn true_div_matches_cpython() {
        for &(a, b, expected) in TRUE_DIV {
            let got = int(a).true_div(&int(b));
            let text = match got {
                Ok(value) => format!("{:016x}", value.to_bits()),
                Err(DivisionError::Overflow) => "OverflowError".to_string(),
                Err(DivisionError::DivisionByZero) => "ZeroDivisionError".to_string(),
            };
            assert_eq!(text, expected, "{a} / {b}");
        }
        assert!(TRUE_DIV.len() > 300);
    }

    #[test]
    fn true_div_general_path_agrees_with_ieee_division_on_small_operands() {
        // Force the long-division path on operands the fast path also handles.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let a = next() >> (11 + next() % 40);
            let b = (next() >> (11 + next() % 40)).max(1);
            if a == 0 {
                continue;
            }
            let (x, y) = (PyInt::from(a), PyInt::from(b));
            let diff = bit_length(&x.magnitude) as i64 - bit_length(&y.magnitude) as i64;
            let shift = (55 - diff) as usize;
            let (q, inexact) = div_small_quotient(&shift_left(&x.magnitude, shift), &y.magnitude);
            let exact = (u128::from(a) << shift) / u128::from(b);
            assert_eq!(u128::from(q), exact);
            assert_eq!(
                inexact,
                !(u128::from(a) << shift).is_multiple_of(u128::from(b))
            );
            assert_eq!(x.true_div(&y), Ok(a as f64 / b as f64));
        }
    }

    #[test]
    fn true_div_signs_and_zero() {
        assert_eq!(
            int("0").true_div(&int("-5")).unwrap().to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(
            int("0").true_div(&int("5")).unwrap().to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(int("-1").true_div(&int("-4")), Ok(0.25));
        assert_eq!(
            int("1").true_div(&int("0")),
            Err(DivisionError::DivisionByZero)
        );
    }
}
