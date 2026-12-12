//! Python's built-in `round` for floats.
//!
//! * [`round_to_int`] is `round(x)`: the nearest integer as a Python `int`,
//!   ties to even (`round(0.5) == 0`, `round(2.5) == 2`). The engine uses it
//!   for rollover file names (K11).
//! * [`round_ndigits`] is `round(x, n)`: `x` rounded to `n` decimal places and
//!   returned as a float. CPython does this *correctly rounded*: it rounds the
//!   exact binary value of `x` (so `round(2.675, 2) == 2.67`, because the
//!   double nearest to 2.675 is slightly below it), breaks exact ties to even
//!   (`round(0.125, 2) == 0.12`), and converts the decimal result back to the
//!   nearest double. `(x * 10^n).round() / 10^n` gets none of these right.
//!
//! Both are computed here with exact integer arithmetic on the double's
//! mantissa and exponent, so the results equal CPython's bit for bit,
//! including the sign of zero (`round(-0.04, 1)` is `-0.0`).

use std::fmt;

use crate::pyfloat::{decompose, BigUint};
use crate::pyjson::PyInt;

/// The Python exception `round` raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundError {
    /// `ValueError: cannot convert float NaN to integer` (`round(nan)`).
    NanToInteger,
    /// `OverflowError: cannot convert float infinity to integer`
    /// (`round(inf)`).
    InfinityToInteger,
    /// `OverflowError: rounded value too large to represent`
    /// (`round(1.7976931348623157e308, -308)`).
    TooLarge,
}

impl RoundError {
    /// The class name of the Python exception.
    #[must_use]
    pub fn python_exception(self) -> &'static str {
        match self {
            RoundError::NanToInteger => "ValueError",
            RoundError::InfinityToInteger | RoundError::TooLarge => "OverflowError",
        }
    }
}

impl fmt::Display for RoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            RoundError::NanToInteger => "cannot convert float NaN to integer",
            RoundError::InfinityToInteger => "cannot convert float infinity to integer",
            RoundError::TooLarge => "rounded value too large to represent",
        })
    }
}

impl std::error::Error for RoundError {}

/// `round(x)`: the nearest integer, ties to even, as a Python `int`.
///
/// # Errors
///
/// [`RoundError::NanToInteger`] for NaN and [`RoundError::InfinityToInteger`]
/// for an infinity.
pub fn round_to_int(x: f64) -> Result<PyInt, RoundError> {
    if x.is_nan() {
        return Err(RoundError::NanToInteger);
    }
    if x.is_infinite() {
        return Err(RoundError::InfinityToInteger);
    }
    let digits = rounded_decimal(x, 0).integer_digits;
    Ok(PyInt::from_sign_magnitude(x.is_sign_negative(), &digits))
}

/// `round(x)` as an `i64`, for callers that know the value is small (frame
/// counts, seconds). `None` when the result does not fit.
///
/// # Errors
///
/// As [`round_to_int`].
pub fn round_to_i64(x: f64) -> Result<Option<i64>, RoundError> {
    round_to_int(x).map(|int| int.to_i64())
}

/// `round(x, ndigits)`: `x` correctly rounded to `ndigits` decimal places
/// (negative `ndigits` rounds to tens, hundreds, ...), ties to even.
///
/// NaN and infinities are returned unchanged, as in Python.
///
/// # Errors
///
/// [`RoundError::TooLarge`] when the rounded value exceeds the double range.
pub fn round_ndigits(x: f64, ndigits: i64) -> Result<f64, RoundError> {
    // CPython's `double_round` limits: beyond these the result is `x` itself
    // or a signed zero.
    const NDIGITS_MAX: i64 = 323; // (DBL_MANT_DIG - DBL_MIN_EXP) * log10(2)
    const NDIGITS_MIN: i64 = -308; // -((DBL_MAX_EXP + 1) * log10(2))
    if !x.is_finite() {
        return Ok(x);
    }
    if ndigits > NDIGITS_MAX {
        return Ok(x);
    }
    if ndigits < NDIGITS_MIN {
        return Ok(0.0 * x);
    }
    let ndigits = i32::try_from(ndigits).expect("bounded above");
    let rounded = rounded_decimal(x, ndigits);
    let mut text = String::with_capacity(rounded.integer_digits.len() + 8);
    if x.is_sign_negative() {
        text.push('-');
    }
    text.push_str(&rounded.integer_digits);
    // `integer_digits` is the rounded value scaled by 10^ndigits.
    if ndigits != 0 {
        text.push('e');
        text.push_str(&(-ndigits).to_string());
    }
    // Rust's parser is correctly rounded, like CPython's `_Py_dg_strtod`.
    let value: f64 = text.parse().expect("generated decimal literal");
    if value.is_infinite() {
        return Err(RoundError::TooLarge);
    }
    Ok(value)
}

struct Rounded {
    /// Decimal digits of `round_half_even(|x| * 10^ndigits)`.
    integer_digits: String,
}

/// Rounds `|x| * 10^ndigits` to an integer, half to even, exactly.
fn rounded_decimal(x: f64, ndigits: i32) -> Rounded {
    let (mantissa, exponent) = decompose(x);
    let mut big = BigUint::from_u64(mantissa);
    // Scale by the non-negative power of ten first; it keeps everything an
    // integer over a power of two.
    if ndigits > 0 {
        big.mul_pow10(ndigits.unsigned_abs());
    }
    // Apply the binary exponent, remembering the first dropped bit and
    // whether anything below it was set.
    let (mut half, mut sticky) = (false, false);
    if exponent >= 0 {
        big.shl(exponent.unsigned_abs());
    } else {
        let shift = exponent.unsigned_abs();
        half = big.bit(shift - 1);
        sticky = big.any_bit_below(shift - 1);
        big.shr(shift);
    }
    let mut digits = big.to_decimal();
    if ndigits < 0 {
        // Drop `ndigits` decimal digits; the binary remainder only matters
        // as "something non-zero below".
        let below_binary = half || sticky;
        let drop = ndigits.unsigned_abs() as usize;
        let (kept, dropped) = if digits.len() > drop {
            let split = digits.len() - drop;
            (digits[..split].to_owned(), digits[split..].to_owned())
        } else {
            ("0".to_owned(), format!("{digits:0>drop$}"))
        };
        let first = dropped.as_bytes()[0];
        let rest_nonzero = dropped.bytes().skip(1).any(|b| b != b'0') || below_binary;
        half = first >= b'5';
        sticky = first > b'5' || (first == b'5' && rest_nonzero);
        digits = kept;
    }
    let odd = digits.as_bytes()[digits.len() - 1] % 2 == 1;
    if half && (sticky || odd) {
        digits = increment_decimal(&digits);
    }
    Rounded {
        integer_digits: digits,
    }
}

/// Adds one to a string of decimal digits.
fn increment_decimal(digits: &str) -> String {
    let mut bytes = digits.as_bytes().to_vec();
    for byte in bytes.iter_mut().rev() {
        if *byte == b'9' {
            *byte = b'0';
        } else {
            *byte += 1;
            return String::from_utf8(bytes).expect("ASCII digits");
        }
    }
    let mut out = String::with_capacity(bytes.len() + 1);
    out.push('1');
    out.push_str(std::str::from_utf8(&bytes).expect("ASCII digits"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(x: f64) -> String {
        round_to_int(x).unwrap().to_string()
    }

    #[test]
    fn round_to_int_ties_to_even() {
        assert_eq!(int(0.5), "0");
        assert_eq!(int(1.5), "2");
        assert_eq!(int(2.5), "2");
        assert_eq!(int(-0.5), "0");
        assert_eq!(int(-1.5), "-2");
        assert_eq!(int(-2.5), "-2");
        assert_eq!(int(0.49999999999999994), "0");
        assert_eq!(int(0.5000000000000001), "1");
        assert_eq!(int(1000.0 / 29.08), "34");
        assert_eq!(int(1e23), "99999999999999991611392");
        assert_eq!(int(-0.0), "0");
        assert_eq!(int(5e-324), "0");
        assert_eq!(round_to_i64(4503599627370497.0), Ok(Some(4_503_599_627_370_497)));
        assert_eq!(round_to_i64(1e19), Ok(None));
    }

    #[test]
    fn round_to_int_errors() {
        assert_eq!(round_to_int(f64::NAN), Err(RoundError::NanToInteger));
        assert_eq!(round_to_int(f64::INFINITY), Err(RoundError::InfinityToInteger));
        assert_eq!(RoundError::NanToInteger.python_exception(), "ValueError");
        assert_eq!(RoundError::InfinityToInteger.python_exception(), "OverflowError");
    }

    #[test]
    fn round_ndigits_is_correctly_rounded() {
        let check = |x: f64, n: i64, expected: f64| {
            let got = round_ndigits(x, n).unwrap();
            assert_eq!(got.to_bits(), expected.to_bits(), "round({x:?}, {n}) = {got:?}");
        };
        check(2.675, 2, 2.67);
        check(0.125, 2, 0.12);
        check(0.375, 2, 0.38);
        check(2.5, 0, 2.0);
        check(3.5, 0, 4.0);
        check(-0.5, 0, -0.0);
        check(-0.04, 1, -0.0);
        check(0.05, 1, 0.1);
        check(1.005, 2, 1.0);
        check(1234.5678, -2, 1200.0);
        check(1250.0, -2, 1200.0);
        check(1350.0, -2, 1400.0);
        check(1250.0000001, -2, 1300.0);
        check(15.0, -1, 20.0);
        check(25.0, -1, 20.0);
        check(4.0, -1, 0.0);
        check(-4.0, -1, -0.0);
        check(5.0, -1, 0.0);
        check(5.5, -1, 10.0);
        check(1e300, 5, 1e300);
        check(1e-320, 3, 0.0);
        check(-1e-320, 3, -0.0);
        check(123.456, 400, 123.456);
        check(-123.456, -400, -0.0);
        check(f64::INFINITY, 2, f64::INFINITY);
        assert!(round_ndigits(f64::NAN, 2).unwrap().is_nan());
    }

    #[test]
    fn round_ndigits_overflow() {
        assert_eq!(round_ndigits(f64::MAX, -308), Err(RoundError::TooLarge));
        assert_eq!(round_ndigits(f64::MAX, -307), Err(RoundError::TooLarge));
        assert_eq!(round_ndigits(1.5e308, -307).unwrap(), 1.5e308);
    }
}
