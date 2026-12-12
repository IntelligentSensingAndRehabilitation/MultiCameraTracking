//! Python `repr(float)` and exact decimal helpers.
//!
//! CPython prints a float with the shortest decimal string that round-trips
//! (`float_repr_style == "short"`), and then lays the digits out with its own
//! rules: scientific notation when the decimal exponent is below `-4` or at
//! least `16`, a two-digit minimum exponent with an explicit sign (`1e-05`,
//! `1e+16`), and a trailing `.0` on integral values. Those layout rules differ
//! from every Rust formatter (`{}` prints `1e16` as `10000000000000000`, `ryu`
//! prints `5.555555555555556e-5`), so this module owns the layout.
//!
//! The shortest round-trip *digits* are computed here as well, with the
//! algorithm of David Gay's `dtoa` mode 0, which CPython uses: free-format
//! digit generation on exact big integers (Steele and White), where the last
//! digit is rounded half-to-even on the exact remainder. That tie rule is
//! observable: `679445847919125.25` is exactly halfway between the two
//! 16-digit candidates and CPython prints `679445847919125.2`, whereas Rust's
//! `{}`/`{:e}` (Grisu) and `ryu` print `...125.3`. No Rust float formatter is
//! used on this path.
//!
//! The module also holds the small unsigned big integer that [`crate::pyround`]
//! and the Python-exact int/float comparison need to expand a double exactly.

use std::cmp::Ordering;

/// Python `repr(x)` for a float: `1.0`, `-0.0`, `1e+16`,
/// `5.555555555555556e-05`, `nan`, `inf`, `-inf`.
///
/// This is also `str(x)` and what `json.dumps` writes for a finite float.
#[must_use]
pub fn float_repr(x: f64) -> String {
    let mut out = String::with_capacity(24);
    write_float_repr(&mut out, x);
    out
}

/// Appends [`float_repr`] of `x` to `out` without an intermediate allocation
/// for the common cases.
pub fn write_float_repr(out: &mut String, x: f64) {
    if x.is_nan() {
        out.push_str("nan");
        return;
    }
    if x.is_infinite() {
        out.push_str(if x > 0.0 { "inf" } else { "-inf" });
        return;
    }
    if x.is_sign_negative() {
        out.push('-');
    }
    let (digits, exp10) = shortest_digits(x.abs());
    layout_repr(out, digits.as_bytes(), exp10);
}

/// The shortest round-trip decimal digits of a finite, non-negative double and
/// the decimal exponent of the first digit (`d.ddd x 10^exp10`), as `dtoa`
/// mode 0 produces them. Zero yields `("0", 0)`.
fn shortest_digits(x: f64) -> (String, i32) {
    debug_assert!(x.is_finite() && x >= 0.0);
    if x == 0.0 {
        return ("0".to_owned(), 0);
    }
    // Integers below 2^53 are their own shortest representation: neighbouring
    // doubles are at most 1 apart, so no shorter decimal rounds to them.
    if x < 9_007_199_254_740_992.0 && x.fract() == 0.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let text = (x as u64).to_string();
        let exp10 = i32::try_from(text.len()).expect("at most 16 digits") - 1;
        let digits = text.trim_end_matches('0').to_owned();
        return (digits, exp10);
    }
    let (mantissa, exponent) = decompose(x);
    let even = mantissa % 2 == 0;
    // The gap to the next double below is half the gap above at a power of
    // two (except at the bottom of the subnormal range).
    let boundary = mantissa == 1u64 << 52 && exponent > -1074;
    let extra = u32::from(boundary);
    // value = b / s;  mlo, mhi = half the gap to the lower / upper neighbour,
    // over the same denominator.
    let mut b = BigUint::from_u64(mantissa);
    let mut s = BigUint::from_u64(1);
    let mut mlo = BigUint::from_u64(1);
    let mut mhi = BigUint::from_u64(1);
    if exponent >= 0 {
        b.shl(exponent.unsigned_abs() + 1 + extra);
        s.shl(1 + extra);
        mlo.shl(exponent.unsigned_abs());
        mhi.shl(exponent.unsigned_abs() + extra);
    } else {
        b.shl(1 + extra);
        s.shl(exponent.unsigned_abs() + 1 + extra);
        mhi.shl(extra);
    }
    // Scale so that 1 <= b / s < 10; `k` is the exponent of the first digit.
    // The floating-point estimate may be off by one; the loops fix it.
    #[allow(clippy::cast_possible_truncation)]
    let mut k = x.log10().floor() as i32;
    if k >= 0 {
        s.mul_pow10(k.unsigned_abs());
    } else {
        b.mul_pow10(k.unsigned_abs());
        mlo.mul_pow10(k.unsigned_abs());
        mhi.mul_pow10(k.unsigned_abs());
    }
    while b < s {
        k -= 1;
        b.mul_small(10);
        mlo.mul_small(10);
        mhi.mul_small(10);
    }
    loop {
        let mut ten_s = s.clone();
        ten_s.mul_small(10);
        if b < ten_s {
            break;
        }
        k += 1;
        s = ten_s;
    }

    let mut digits: Vec<u8> = Vec::with_capacity(17);
    // Set when the digits so far must be incremented as a decimal number.
    let mut round_up = false;
    loop {
        let mut digit = b.quorem(&s);
        let low = b.cmp(&mlo);
        // j1 = cmp(b, s - mhi), as a comparison of b + mhi with s.
        let mut b_plus_mhi = b.clone();
        b_plus_mhi.add(&mhi);
        let high = b_plus_mhi.cmp(&s);
        if high == Ordering::Equal && even {
            // Exactly on the upper boundary, which rounds to this double.
            if digit == 9 {
                digits.push(b'9');
                round_up = true;
            } else {
                if low == Ordering::Greater {
                    digit += 1;
                }
                digits.push(b'0' + digit);
            }
            break;
        }
        if low == Ordering::Less || (low == Ordering::Equal && even) {
            // The digits so far, with this digit, already identify the double.
            // Choose between `digit` and `digit + 1` by the remainder, half
            // to even.
            if !b.is_zero() && high == Ordering::Greater {
                let mut twice = b.clone();
                twice.shl(1);
                let half = twice.cmp(&s);
                if half == Ordering::Greater || (half == Ordering::Equal && digit % 2 == 1) {
                    if digit == 9 {
                        digits.push(b'9');
                        round_up = true;
                        break;
                    }
                    digit += 1;
                }
            }
            digits.push(b'0' + digit);
            break;
        }
        if high == Ordering::Greater {
            if digit == 9 {
                digits.push(b'9');
                round_up = true;
            } else {
                digits.push(b'0' + digit + 1);
            }
            break;
        }
        digits.push(b'0' + digit);
        b.mul_small(10);
        mlo.mul_small(10);
        mhi.mul_small(10);
    }
    if round_up {
        // dtoa's `roundoff`: drop trailing nines and carry.
        while digits.last() == Some(&b'9') {
            digits.pop();
        }
        match digits.last_mut() {
            Some(last) => *last += 1,
            None => {
                digits.push(b'1');
                k += 1;
            }
        }
    }
    (String::from_utf8(digits).expect("ASCII digits"), k)
}

/// CPython's `format_float_short` layout for the `'r'` format code.
fn layout_repr(out: &mut String, digits: &[u8], exp10: i32) {
    // `decpt` is the position of the decimal point relative to the first digit.
    let decpt = exp10 + 1;
    let ndigits = i32::try_from(digits.len()).expect("at most 17 digits");
    let push_digits = |out: &mut String, d: &[u8]| {
        out.extend(d.iter().map(|&b| char::from(b)));
    };
    if decpt <= -4 || decpt > 16 {
        // Scientific: d[.ddd]e±XX, at least two exponent digits.
        push_digits(out, &digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            push_digits(out, &digits[1..]);
        }
        out.push('e');
        out.push(if exp10 < 0 { '-' } else { '+' });
        let magnitude = exp10.unsigned_abs();
        if magnitude < 10 {
            out.push('0');
        }
        out.push_str(&magnitude.to_string());
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        push_digits(out, digits);
    } else if decpt >= ndigits {
        push_digits(out, digits);
        for _ in 0..(decpt - ndigits) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        let split = usize::try_from(decpt).expect("0 < decpt < ndigits");
        push_digits(out, &digits[..split]);
        out.push('.');
        push_digits(out, &digits[split..]);
    }
}

/// A finite double split into `mantissa × 2^exponent` with an integer
/// mantissa below `2^53`. The sign is dropped.
pub(crate) fn decompose(x: f64) -> (u64, i32) {
    debug_assert!(x.is_finite());
    let bits = x.to_bits();
    let fraction = bits & ((1u64 << 52) - 1);
    let biased = i32::try_from((bits >> 52) & 0x7ff).expect("11-bit field");
    if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), biased - 1075)
    }
}

/// The decimal digits of `|x|` when `x` is a finite double with an integral
/// value (`None` otherwise). No sign, no leading zeros; zero is `"0"`.
pub(crate) fn exact_integer_decimal(x: f64) -> Option<String> {
    if !x.is_finite() || x.fract() != 0.0 {
        return None;
    }
    let (mantissa, exponent) = decompose(x);
    let mut big = BigUint::from_u64(mantissa);
    if exponent >= 0 {
        big.shl(exponent.unsigned_abs());
    } else {
        // Integral, so the dropped bits are all zero.
        let sticky = big.shr(exponent.unsigned_abs());
        debug_assert!(!sticky);
    }
    Some(big.to_decimal())
}

/// Compares two non-negative decimal digit strings (no leading zeros)
/// numerically.
pub(crate) fn cmp_decimal_magnitude(a: &str, b: &str) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

/// A minimal unsigned big integer (little-endian base-2^32 limbs).
///
/// Only what exact double-to-decimal conversion needs: multiply by a small
/// factor, shift, and print in decimal. A double has at most 1074 fractional
/// bits and a magnitude below 2^1024, so the values stay under ~70 limbs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BigUint {
    limbs: Vec<u32>,
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> Ordering {
        // Limbs are trimmed, so a longer number is larger.
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl BigUint {
    pub(crate) fn from_u64(value: u64) -> Self {
        let mut big = Self {
            #[allow(clippy::cast_possible_truncation)]
            limbs: vec![value as u32, (value >> 32) as u32],
        };
        big.trim();
        big
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// `self *= factor`.
    pub(crate) fn mul_small(&mut self, factor: u32) {
        let mut carry: u64 = 0;
        for limb in &mut self.limbs {
            let product = u64::from(*limb) * u64::from(factor) + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                *limb = product as u32;
            }
            carry = product >> 32;
        }
        if carry != 0 {
            #[allow(clippy::cast_possible_truncation)]
            self.limbs.push(carry as u32);
        }
        self.trim();
    }

    /// `self *= 10^power`.
    pub(crate) fn mul_pow10(&mut self, mut power: u32) {
        while power >= 9 {
            self.mul_small(1_000_000_000);
            power -= 9;
        }
        if power > 0 {
            self.mul_small(10u32.pow(power));
        }
    }

    /// `self <<= bits`.
    pub(crate) fn shl(&mut self, bits: u32) {
        if self.is_zero() {
            return;
        }
        let limb_shift = (bits / 32) as usize;
        let bit_shift = bits % 32;
        if bit_shift != 0 {
            let mut carry = 0u32;
            for limb in &mut self.limbs {
                let next = *limb >> (32 - bit_shift);
                *limb = (*limb << bit_shift) | carry;
                carry = next;
            }
            if carry != 0 {
                self.limbs.push(carry);
            }
        }
        if limb_shift != 0 {
            let mut shifted = vec![0u32; limb_shift];
            shifted.append(&mut self.limbs);
            self.limbs = shifted;
        }
    }

    /// `self >>= bits`; returns whether any non-zero bit was shifted out.
    pub(crate) fn shr(&mut self, bits: u32) -> bool {
        let limb_shift = (bits / 32) as usize;
        let bit_shift = bits % 32;
        if limb_shift >= self.limbs.len() {
            let sticky = !self.is_zero();
            self.limbs.clear();
            return sticky;
        }
        let mut sticky = self.limbs[..limb_shift].iter().any(|&l| l != 0);
        self.limbs.drain(..limb_shift);
        if bit_shift != 0 {
            sticky |= self.limbs[0] & ((1u32 << bit_shift) - 1) != 0;
            let mut carry = 0u32;
            for limb in self.limbs.iter_mut().rev() {
                let next = *limb << (32 - bit_shift);
                *limb = (*limb >> bit_shift) | carry;
                carry = next;
            }
        }
        self.trim();
        sticky
    }

    /// Whether bit `index` (0 = least significant) is set.
    pub(crate) fn bit(&self, index: u32) -> bool {
        let limb = (index / 32) as usize;
        self.limbs
            .get(limb)
            .is_some_and(|l| l & (1u32 << (index % 32)) != 0)
    }

    /// Whether any bit strictly below `index` is set.
    pub(crate) fn any_bit_below(&self, index: u32) -> bool {
        let full = (index / 32) as usize;
        if self.limbs.iter().take(full).any(|&l| l != 0) {
            return true;
        }
        let rest = index % 32;
        rest != 0
            && self
                .limbs
                .get(full)
                .is_some_and(|l| l & ((1u32 << rest) - 1) != 0)
    }

    /// `self += other`.
    pub(crate) fn add(&mut self, other: &BigUint) {
        if self.limbs.len() < other.limbs.len() {
            self.limbs.resize(other.limbs.len(), 0);
        }
        let mut carry = 0u64;
        for (index, limb) in self.limbs.iter_mut().enumerate() {
            let sum = u64::from(*limb) + u64::from(other.limbs.get(index).copied().unwrap_or(0)) + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                *limb = sum as u32;
            }
            carry = sum >> 32;
        }
        if carry != 0 {
            #[allow(clippy::cast_possible_truncation)]
            self.limbs.push(carry as u32);
        }
    }

    /// `self -= other`; requires `self >= other`.
    fn sub(&mut self, other: &BigUint) {
        debug_assert!(*self >= *other);
        let mut borrow = 0i64;
        for (index, limb) in self.limbs.iter_mut().enumerate() {
            let diff = i64::from(*limb) - i64::from(other.limbs.get(index).copied().unwrap_or(0)) - borrow;
            if diff < 0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    *limb = (diff + (1i64 << 32)) as u32;
                }
                borrow = 1;
            } else {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    *limb = diff as u32;
                }
                borrow = 0;
            }
        }
        self.trim();
    }

    /// `self / divisor` for a quotient below 10; `self` becomes the
    /// remainder (dtoa's `quorem`).
    pub(crate) fn quorem(&mut self, divisor: &BigUint) -> u8 {
        let mut quotient = 0u8;
        while *self >= *divisor {
            self.sub(divisor);
            quotient += 1;
        }
        debug_assert!(quotient < 10);
        quotient
    }

    /// Divides in place by `divisor` and returns the remainder.
    fn divrem_small(&mut self, divisor: u32) -> u32 {
        let mut remainder: u64 = 0;
        for limb in self.limbs.iter_mut().rev() {
            let acc = (remainder << 32) | u64::from(*limb);
            #[allow(clippy::cast_possible_truncation)]
            {
                *limb = (acc / u64::from(divisor)) as u32;
            }
            remainder = acc % u64::from(divisor);
        }
        self.trim();
        #[allow(clippy::cast_possible_truncation)]
        {
            remainder as u32
        }
    }

    /// Decimal digits, no leading zeros (`"0"` for zero).
    pub(crate) fn to_decimal(&self) -> String {
        if self.is_zero() {
            return "0".to_owned();
        }
        let mut work = self.clone();
        let mut chunks: Vec<u32> = Vec::new();
        while !work.is_zero() {
            chunks.push(work.divrem_small(1_000_000_000));
        }
        let mut out = String::with_capacity(chunks.len() * 9);
        let mut iter = chunks.iter().rev();
        if let Some(first) = iter.next() {
            out.push_str(&first.to_string());
        }
        for chunk in iter {
            out.push_str(&format!("{chunk:09}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_layout_matches_cpython_examples() {
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-1.5, "-1.5"),
            (0.1, "0.1"),
            (1e15, "1000000000000000.0"),
            (9_999_999_999_999_998.0, "9999999999999998.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (1e22, "1e+22"),
            (1.2345e100, "1.2345e+100"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (5.555_555_555_555_556e-5, "5.555555555555556e-05"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
            (2.2250738585072014e-308, "2.2250738585072014e-308"),
            (123_456.789, "123456.789"),
            (0.3, "0.3"),
            (0.1 + 0.2, "0.30000000000000004"),
            // Exactly halfway between two 16-digit candidates: half to even.
            (679_445_847_919_125.0 + 0.25, "679445847919125.2"),
            (9_007_199_254_740_993.0, "9007199254740992.0"),
            (1e23, "1e+23"),
            (9.5e-322, "9.5e-322"),
            (4.35, "4.35"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (value, expected) in cases {
            assert_eq!(float_repr(*value), *expected, "bits {:016x}", value.to_bits());
        }
    }

    #[test]
    fn exact_integer_decimal_expands_large_doubles() {
        assert_eq!(exact_integer_decimal(0.0).as_deref(), Some("0"));
        assert_eq!(exact_integer_decimal(-3.0).as_deref(), Some("3"));
        assert_eq!(exact_integer_decimal(0.5), None);
        assert_eq!(
            exact_integer_decimal(1e23).as_deref(),
            Some("99999999999999991611392")
        );
        let max = exact_integer_decimal(f64::MAX).unwrap();
        assert_eq!(max.len(), 309);
        assert!(max.starts_with("17976931348623157081452742373170435679807056752584"));
    }

    #[test]
    fn biguint_shift_round_trip() {
        let mut big = BigUint::from_u64(0x1234_5678_9abc_def1);
        big.shl(77);
        assert!(big.bit(77));
        assert!(!big.any_bit_below(77));
        assert!(big.any_bit_below(78));
        assert!(!big.shr(77));
        assert_eq!(big, BigUint::from_u64(0x1234_5678_9abc_def1));
        assert!(big.shr(1));
        assert_eq!(big.to_decimal(), (0x1234_5678_9abc_def1u64 >> 1).to_string());
    }
}
