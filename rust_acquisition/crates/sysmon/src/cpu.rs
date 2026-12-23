//! `read_cpu_ticks` and `compute_cpu_utilization`: CPU load from `/proc/stat`.

use std::path::Path;

use crate::monitor::error::SysmonError;
use crate::monitor::fs::Fs;
use crate::monitor::pyint::{DivisionError, PyInt};
use crate::monitor::pytext;

/// The counters taken from the first line of `/proc/stat`, in order. Later
/// fields (irq, softirq, steal, ...) are ignored, so the tick total is the sum
/// of these five only.
pub const CPU_TICK_KEYS: [&str; 5] = ["user", "nice", "system", "idle", "iowait"];

/// The default `proc_stat`.
pub const DEFAULT_PROC_STAT: &str = "/proc/stat";

const IDLE: usize = 3;
const IOWAIT: usize = 4;

/// The result of [`read_cpu_ticks`]: a prefix of [`CPU_TICK_KEYS`] with its
/// values. A short first line gives fewer than five counters, and an empty or
/// label-only line gives none.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CpuTicks {
    values: Vec<PyInt>,
}

impl CpuTicks {
    /// Ticks from the first `values.len()` counters; values beyond the fifth
    /// are dropped.
    pub fn from_values(values: impl IntoIterator<Item = PyInt>) -> Self {
        Self {
            values: values.into_iter().take(CPU_TICK_KEYS.len()).collect(),
        }
    }

    /// The counter named `key`, if the line had it.
    pub fn get(&self, key: &str) -> Option<&PyInt> {
        self.values
            .get(CPU_TICK_KEYS.iter().position(|name| *name == key)?)
    }

    /// The counters as `(key, value)` in order: the items of the Python dict.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, &PyInt)> {
        CPU_TICK_KEYS.iter().copied().zip(&self.values)
    }

    /// True when the line had no counter (the Python dict is falsy).
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// `sum(ticks.values())`.
    fn total(&self) -> PyInt {
        PyInt::sum(&self.values)
    }

    /// `ticks.get(key, 0)` by position.
    fn get_or_zero(&self, index: usize) -> PyInt {
        self.values.get(index).cloned().unwrap_or_default()
    }
}

/// Parses the first line of `proc_stat`.
///
/// The first whitespace-separated field is taken to be the label, whatever it
/// is; the next up to five are converted with `int()`. Nothing is caught: a
/// missing or unreadable file, invalid UTF-8 or a non-integer among those
/// fields is an error, and inside a monitor it ends the monitor thread.
pub fn read_cpu_ticks(fs: &dyn Fs, proc_stat: &Path) -> Result<CpuTicks, SysmonError> {
    let text = pytext::read_text(fs, proc_stat)?;
    let line = text.split('\n').next().unwrap_or("");
    let values = pytext::split_whitespace(line)
        .skip(1)
        .take(CPU_TICK_KEYS.len())
        .map(|field| {
            PyInt::parse(field).map_err(|_| SysmonError::InvalidInt {
                text: field.to_string(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CpuTicks { values })
}

/// The result of [`compute_cpu_utilization`]; both values are `round(x, 1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuUtilization {
    /// `100 * (1 - Δidle / Δtotal)`.
    pub cpu_percent: f64,
    /// `100 * Δiowait / Δtotal`.
    pub iowait_percent: f64,
}

/// CPU utilisation between two tick readings; both percentages are `0.0` when
/// the tick total did not change.
///
/// The arithmetic is Python's, operation for operation: integer deltas, a
/// correctly rounded integer division, then float operations and
/// `round(x, 1)`. Counters that go backwards give percentages outside
/// 0..100, exactly as in Python. The only failure is `OverflowError`, for a
/// quotient no real `/proc/stat` can produce.
pub fn compute_cpu_utilization(
    prev: &CpuTicks,
    curr: &CpuTicks,
) -> Result<CpuUtilization, SysmonError> {
    let delta_total = &curr.total() - &prev.total();
    if delta_total.is_zero() {
        return Ok(CpuUtilization {
            cpu_percent: 0.0,
            iowait_percent: 0.0,
        });
    }
    let delta_idle = &curr.get_or_zero(IDLE) - &prev.get_or_zero(IDLE);
    let delta_iowait = &curr.get_or_zero(IOWAIT) - &prev.get_or_zero(IOWAIT);

    let ratio = |delta: &PyInt| match delta.true_div(&delta_total) {
        Ok(value) => Ok(value),
        Err(DivisionError::Overflow) => Err(SysmonError::Overflow),
        Err(DivisionError::DivisionByZero) => {
            unreachable!("delta_total was checked to be non-zero")
        }
    };
    let cpu_percent = 100.0 * (1.0 - ratio(&delta_idle)?);
    let iowait_percent = 100.0 * ratio(&delta_iowait)?;
    Ok(CpuUtilization {
        cpu_percent: round1(cpu_percent),
        iowait_percent: round1(iowait_percent),
    })
}

/// Python `round(x, 1)`.
///
/// CPython converts `x` to the correctly rounded decimal string with one
/// fractional digit (ties on the exact binary value go to even) and parses it
/// back. Rust's `{:.1}` formatting and `str::parse::<f64>` are both exact, so
/// the same two steps give the same bits, including `-0.0` for small negative
/// inputs. Non-finite values are returned unchanged, as in Python.
pub(crate) fn round1(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.1}")
        .parse()
        .expect("a formatted finite float parses")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round1_ties_and_signed_zero() {
        // round(x, 1) in CPython 3.10.12.
        for (x, expected) in [
            (0.25, 0.2),
            (0.35, 0.3), // 0.35 is below the tie in binary
            (0.75, 0.8),
            (0.05, 0.1), // 0.05 is above the tie in binary
            (0.15, 0.1),
            (66.65, 66.7),
            (33.35, 33.4),
            (2.5, 2.5),
            (1e22, 1e22),
            (100.0, 100.0),
            (-0.04, -0.0),
            (-0.25, -0.2),
        ] {
            assert_eq!(round1(x).to_bits(), f64::to_bits(expected), "round({x}, 1)");
        }
        assert!(round1(f64::NAN).is_nan());
        assert_eq!(round1(f64::INFINITY), f64::INFINITY);
    }

    /// Every `round(x, 1)` case of the oracle's pyround goldens (WP03).
    #[test]
    fn round1_matches_the_pyround_goldens() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/pure/pyround/cases.jsonl"
        );
        let text = std::fs::read_to_string(path).expect("pyround goldens");
        let mut checked = 0;
        for line in text.lines() {
            let (bits, ndigits, expected): (String, Option<i64>, String) =
                serde_json::from_str(line).unwrap();
            if ndigits != Some(1) {
                continue;
            }
            let x = f64::from_bits(u64::from_str_radix(&bits, 16).unwrap());
            assert_eq!(
                format!("f:{:016x}", round1(x).to_bits()),
                expected,
                "round({x:e}, 1)"
            );
            checked += 1;
        }
        assert!(checked > 1000, "only {checked} ndigits=1 cases found");
    }
}
