//! `calculate_timespread_drift` (`fra:609-659`), bit-equal to the Python oracle.
//!
//! The JSON writer calls this once per written sidecar file, on the file's
//! `timestamps` matrix (rows × cameras, PTP nanoseconds, `0` = placeholder).
//! The result is the `timestamp_spread` of the record and ends up in
//! `recordings.db`, so the value must have the **same float bits** as the
//! pandas computation (plan §2 E0, §6.2 "Records").
//!
//! # What pandas does, and what this module replicates
//!
//! ```python
//! ts = pd.DataFrame(timestamps)
//! ts.replace(0, np.nan, inplace=True)
//! ts.interpolate(method="linear", axis=0, limit=1, limit_direction="both", inplace=True)
//! initial_ts = ts.iloc[0, 0]
//! dt = (ts - initial_ts) / 1e9
//! spread = dt.max(axis=1) - dt.min(axis=1)
//! max_spread_ms = np.max(spread) * 1000        # NaN/inf -> the integer -1
//! ```
//!
//! The details that decide result bits:
//!
//! 1. **Column dtypes.** `replace` upcasts only the columns that contain a
//!    zero: those become `float64` (every value rounded to the nearest
//!    double), the zero-free columns stay `int64`. Above 2^53 ns (any PTP/TAI
//!    epoch timestamp) the rounding is visible in the result.
//! 2. **Interpolation.** A missing value is filled iff the row directly above
//!    or below holds a real value (`limit=1`, `limit_direction="both"`); longer
//!    runs keep NaN in their interior. The fill value is `np.interp` over *all*
//!    valid points of the column: `slope * (x - x0) + y0` between two valid
//!    rows, the first or last valid value outside them.
//! 3. **Origin.** `ts.iloc[0, 0]` is an `int64` or a `float64` (possibly NaN,
//!    which turns every spread into NaN). `int64 - int64` is exact and wraps;
//!    every other combination subtracts doubles.
//! 4. **Reductions skip NaN.** Row `max`/`min` skip NaN (an all-NaN row gives
//!    NaN), and so does `np.max(spread)`, which dispatches to `Series.max`.
//!
//! # Console text
//!
//! Python prints two to three lines per file. They are not part of the output
//! contract (plan §2 "Console stdout"), but operators read them, so
//! [`TimespreadReport::console_lines`] reproduces them and the fixture tests
//! pin them. The `Timestamp standard deviation` value follows pandas `nanops`
//! and NumPy's summation order (see `row_std`); an installation with
//! `bottleneck` computes it differently and may differ in the last bits.

use std::fmt;

/// Python's `max_spread_ms > 5.0` gate for the outlier-camera report.
const OUTLIER_REPORT_MIN_SPREAD_MS: f64 = 5.0;
/// A camera is the outlier when its largest offset from the reference camera
/// exceeds this fraction of the maximum spread.
const OUTLIER_FRACTION: f64 = 0.9;
/// `np.all(spread < 1e-6)` (seconds): the "well aligned" threshold.
const WELL_ALIGNED_SPREAD_S: f64 = 1e-6;

/// The value `calculate_timespread_drift` returns.
///
/// Python returns a `float` normally and the **integer** `-1` when the maximum
/// is NaN or infinite. The two serialise differently (`-1` and `-1.0` in JSON),
/// so the distinction is kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Timespread {
    /// Maximum spread in milliseconds (finite).
    Ms(f64),
    /// Python's integer `-1`: no row had a usable spread.
    Invalid,
}

impl Timespread {
    /// The value as a float; [`Timespread::Invalid`] is `-1.0`.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        match self {
            Timespread::Ms(ms) => ms,
            Timespread::Invalid => -1.0,
        }
    }

    /// The finite spread, or `None` for Python's `-1`.
    #[must_use]
    pub fn ms(self) -> Option<f64> {
        match self {
            Timespread::Ms(ms) => Some(ms),
            Timespread::Invalid => None,
        }
    }
}

/// Inputs the Python function cannot process either, or that the engine never
/// produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimespreadError {
    /// No rows, or rows without cameras. Python raises `IndexError` at
    /// `ts.iloc[0, 0]`.
    Empty,
    /// Row `row` has `len` values but the first row has `expected`. pandas
    /// would pad with NaN; the engine always produces rectangular matrices, so
    /// this is rejected instead of guessed at.
    Ragged {
        /// Index of the offending row.
        row: usize,
        /// Its length.
        len: usize,
        /// Length of row 0.
        expected: usize,
    },
}

impl fmt::Display for TimespreadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TimespreadError::Empty => write!(f, "timestamp matrix has no rows or no cameras"),
            TimespreadError::Ragged { row, len, expected } => write!(
                f,
                "timestamp row {row} has {len} values, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for TimespreadError {}

/// The camera Python blames in its `PTP jump detected` console line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutlierCamera {
    /// Column (index into `cam_serials`) of the first camera whose largest
    /// offset from camera 0 exceeds 90 % of the maximum spread. When camera 0
    /// itself is the outlier this is camera 1, as in Python.
    pub column: usize,
    /// Maximum spread in ms with that column removed (may be NaN).
    pub filtered_spread_ms: f64,
}

/// Everything `calculate_timespread_drift` computes: the return value and the
/// numbers behind its console lines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimespreadReport {
    /// `np.max(spread) * 1000` before the NaN/inf check (may be NaN).
    pub max_spread_ms: f64,
    /// `np.all(spread < 1e-6)`: every row's spread is below one microsecond.
    pub well_aligned: bool,
    /// The outlier camera, searched only when `max_spread_ms > 5.0`.
    pub outlier: Option<OutlierCamera>,
    /// `ts["std"].max() - ts["std"].min()`: the range over rows of the
    /// per-row sample standard deviation, in ms (NaN with a single camera).
    pub std_range_ms: f64,
}

impl TimespreadReport {
    /// The function's return value.
    #[must_use]
    pub fn result(&self) -> Timespread {
        if self.max_spread_ms.is_finite() {
            Timespread::Ms(self.max_spread_ms)
        } else {
            Timespread::Invalid
        }
    }

    /// The lines Python prints, without line ends.
    ///
    /// `camera_serials` is the argument of the same name (`None` suppresses the
    /// outlier line; a list shorter than the column index gives `col{N}`).
    /// `float_repr` must format like Python's `repr(float)`
    /// (`pycompat::pyfloat`); it is a parameter so that this module does not
    /// carry a second float formatter.
    pub fn console_lines<S: AsRef<str>>(
        &self,
        camera_serials: Option<&[S]>,
        float_repr: impl Fn(f64) -> String,
    ) -> Vec<String> {
        if self.well_aligned {
            return vec!["Timestamps well aligned and clean".to_owned()];
        }
        let mut lines = vec![format!(
            "Timestamps showed a maximum spread of {} ms",
            float_repr(self.max_spread_ms)
        )];
        if let (Some(serials), Some(outlier)) = (camera_serials, self.outlier) {
            let name = match serials.get(outlier.column) {
                Some(serial) => serial.as_ref().to_owned(),
                None => format!("col{}", outlier.column),
            };
            lines.push(format!(
                "  \u{21b3} Camera {name} PTP jump detected. Excl. outlier: max spread {} ms",
                py_fixed3(outlier.filtered_spread_ms)
            ));
        }
        lines.push(format!(
            "Timestamp standard deviation {} ms",
            float_repr(self.std_range_ms)
        ));
        lines
    }
}

/// Maximum cross-camera timestamp spread of one sidecar file, in ms.
///
/// `rows` is the file's `timestamps` list: one slice per synchronized row, one
/// `i64` nanosecond timestamp per camera, `0` for a missing frame.
///
/// # Errors
///
/// [`TimespreadError::Empty`] where Python raises `IndexError`;
/// [`TimespreadError::Ragged`] for a non-rectangular matrix.
pub fn calculate_timespread_drift<R: AsRef<[i64]>>(
    rows: &[R],
) -> Result<Timespread, TimespreadError> {
    analyze(rows).map(|report| report.result())
}

/// [`calculate_timespread_drift`] with the values behind the console lines.
///
/// # Errors
///
/// As [`calculate_timespread_drift`].
pub fn analyze<R: AsRef<[i64]>>(rows: &[R]) -> Result<TimespreadReport, TimespreadError> {
    let columns = build_columns(rows)?;
    let n_rows = rows.len();
    let all: Vec<&Column> = columns.iter().collect();

    let spread = row_spreads(&all, n_rows);
    let max_spread_ms = nan_max(spread.iter().copied()) * 1000.0;
    let well_aligned = spread.iter().all(|&s| s < WELL_ALIGNED_SPREAD_S);
    let outlier = if max_spread_ms > OUTLIER_REPORT_MIN_SPREAD_MS {
        find_outlier(&all, n_rows, max_spread_ms)
    } else {
        None
    };
    let std_ms: Vec<f64> = (0..n_rows).map(|r| row_std(&all, r) / 1e6).collect();
    let std_range_ms = nan_max(std_ms.iter().copied()) - nan_min(std_ms.iter().copied());

    Ok(TimespreadReport {
        max_spread_ms,
        well_aligned,
        outlier,
        std_range_ms,
    })
}

/// One DataFrame column after `replace` and `interpolate`.
enum Column {
    /// No zero in the column: pandas keeps `int64`.
    Int(Vec<i64>),
    /// At least one zero: `float64`, NaN where the value is still missing.
    Float(Vec<f64>),
}

/// `ts.iloc[0, 0]`: a NumPy scalar of the first column's dtype.
#[derive(Clone, Copy)]
enum Scalar {
    Int(i64),
    Float(f64),
}

impl Column {
    fn first(&self) -> Scalar {
        match self {
            Column::Int(v) => Scalar::Int(v[0]),
            Column::Float(v) => Scalar::Float(v[0]),
        }
    }

    /// The value as `float64` (`astype("f8")` for an integer column).
    fn as_f64(&self, row: usize) -> f64 {
        match self {
            Column::Int(v) => v[row] as f64,
            Column::Float(v) => v[row],
        }
    }

    /// `column[row] - origin` with NumPy's type rules, as `float64`:
    /// `int64 - int64` is exact and wraps, anything else subtracts doubles.
    fn minus_scalar(&self, row: usize, origin: Scalar) -> f64 {
        match (self, origin) {
            (Column::Int(v), Scalar::Int(o)) => v[row].wrapping_sub(o) as f64,
            (Column::Int(v), Scalar::Float(o)) => v[row] as f64 - o,
            (Column::Float(v), Scalar::Int(o)) => v[row] - o as f64,
            (Column::Float(v), Scalar::Float(o)) => v[row] - o,
        }
    }

    /// `(column - reference).abs()[row]` as `float64` (`np.abs` of an `int64`
    /// wraps at the minimum).
    fn abs_diff(&self, reference: &Column, row: usize) -> f64 {
        match (self, reference) {
            (Column::Int(a), Column::Int(b)) => a[row].wrapping_sub(b[row]).wrapping_abs() as f64,
            _ => (self.as_f64(row) - reference.as_f64(row)).abs(),
        }
    }
}

/// `pd.DataFrame(timestamps)`, `replace(0, nan)` and `interpolate(...)`.
fn build_columns<R: AsRef<[i64]>>(rows: &[R]) -> Result<Vec<Column>, TimespreadError> {
    let n_cols = rows.first().map_or(0, |row| row.as_ref().len());
    if n_cols == 0 {
        return Err(TimespreadError::Empty);
    }
    for (row, values) in rows.iter().enumerate() {
        let len = values.as_ref().len();
        if len != n_cols {
            return Err(TimespreadError::Ragged {
                row,
                len,
                expected: n_cols,
            });
        }
    }
    Ok((0..n_cols)
        .map(|c| {
            let raw: Vec<i64> = rows.iter().map(|row| row.as_ref()[c]).collect();
            if raw.contains(&0) {
                Column::Float(interpolate(&raw))
            } else {
                Column::Int(raw)
            }
        })
        .collect())
}

/// One column through `replace(0, nan)` and
/// `interpolate(method="linear", limit=1, limit_direction="both")`.
///
/// pandas first fills every NaN with `np.interp(row, valid_rows, valid_values)`
/// and then puts NaN back wherever neither the previous nor the next row was
/// valid (`_interp_limit` with a forward and a backward limit of 1).
fn interpolate(raw: &[i64]) -> Vec<f64> {
    let n = raw.len();
    let mut out: Vec<f64> = raw
        .iter()
        .map(|&v| if v == 0 { f64::NAN } else { v as f64 })
        .collect();
    let xp: Vec<usize> = (0..n).filter(|&i| raw[i] != 0).collect();
    if xp.is_empty() {
        return out;
    }
    let fp: Vec<f64> = xp.iter().map(|&i| out[i]).collect();
    // Index into `xp` of the first valid row after the current one.
    let mut next = 0;
    for i in 0..n {
        if raw[i] != 0 {
            next += 1;
            continue;
        }
        let prev_valid = i > 0 && raw[i - 1] != 0;
        let next_valid = i + 1 < n && raw[i + 1] != 0;
        if prev_valid || next_valid {
            out[i] = np_interp(i, next, &xp, &fp);
        }
    }
    out
}

/// `np.interp` at the integer position `x`, which is not one of `xp`.
/// `next` is the number of points of `xp` below `x`.
fn np_interp(x: usize, next: usize, xp: &[usize], fp: &[f64]) -> f64 {
    if next == 0 {
        return fp[0]; // left of the first point
    }
    if next == xp.len() {
        return fp[next - 1]; // right of the last point
    }
    let j = next - 1;
    // Row indices are far below 2^53: the conversions are exact.
    let (x, x0, x1) = (x as f64, xp[j] as f64, xp[j + 1] as f64);
    let slope = (fp[j + 1] - fp[j]) / (x1 - x0);
    let mut value = slope * (x - x0) + fp[j];
    // NumPy's guard against a non-finite intermediate; unreachable for values
    // that come from `i64`, kept so the formula is NumPy's in full.
    if value.is_nan() {
        value = slope * (x - x1) + fp[j + 1];
        if value.is_nan() && fp[j] == fp[j + 1] {
            value = fp[j];
        }
    }
    value
}

/// `dt.max(axis=1) - dt.min(axis=1)` for `dt = (ts - ts.iloc[0, 0]) / 1e9`.
fn row_spreads(columns: &[&Column], n_rows: usize) -> Vec<f64> {
    let origin = columns[0].first();
    (0..n_rows)
        .map(|r| {
            let dt = || columns.iter().map(|col| col.minus_scalar(r, origin) / 1e9);
            nan_max(dt()) - nan_min(dt())
        })
        .collect()
}

/// The outlier search of the `PTP jump detected` line (`fra:629-652`).
fn find_outlier(columns: &[&Column], n_rows: usize, max_spread_ms: f64) -> Option<OutlierCamera> {
    let reference = columns[0];
    for (column, col) in columns.iter().enumerate() {
        let cam_max = nan_max((0..n_rows).map(|r| col.abs_diff(reference, r) / 1e6));
        // `>` is false for NaN, as in Python.
        if cam_max > max_spread_ms * OUTLIER_FRACTION {
            let rest: Vec<&Column> = columns
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (i != column).then_some(*c))
                .collect();
            // Column 0 differs from itself by 0 (or NaN), so it never gets
            // here and `rest` keeps at least the reference column.
            debug_assert!(!rest.is_empty());
            if rest.is_empty() {
                return None;
            }
            let filtered_spread_ms = nan_max(row_spreads(&rest, n_rows).into_iter()) * 1000.0;
            return Some(OutlierCamera {
                column,
                filtered_spread_ms,
            });
        }
    }
    None
}

/// One row of `ts.std(axis=1)`: pandas `nanops.nanstd` with `ddof=1`.
///
/// Two passes: `avg = sum / count`, then `sqrt(sum((avg - x)^2) / (count - 1))`,
/// with NaN replaced by 0 in both sums. Fewer than two values give NaN.
///
/// The order of the additions follows the memory layout pandas hands to NumPy.
/// The frame's values arrive column-major. With a float column present,
/// `nanvar` copies them row-major to zero the NaNs, and NumPy sums each row
/// with its pairwise routine ([`numpy_sum`]). An all-integer frame is only
/// converted (`astype`, layout kept), so NumPy adds column after column: a
/// plain left-to-right sum per row. (With a single row both layouts coincide,
/// but then the range over rows does not depend on the order.)
fn row_std(columns: &[&Column], row: usize) -> f64 {
    let all_int = columns.iter().all(|col| matches!(col, Column::Int(_)));
    let sum = |a: &[f64]| {
        if all_int {
            a.iter().fold(0.0, |acc, &v| acc + v)
        } else {
            numpy_sum(a)
        }
    };
    let values: Vec<f64> = columns.iter().map(|col| col.as_f64(row)).collect();
    let count = values.iter().filter(|v| !v.is_nan()).count();
    if count <= 1 {
        return f64::NAN;
    }
    let zeroed: Vec<f64> = values
        .iter()
        .map(|&v| if v.is_nan() { 0.0 } else { v })
        .collect();
    let avg = sum(&zeroed) / count as f64;
    let squares: Vec<f64> = values
        .iter()
        .map(|&v| {
            if v.is_nan() {
                0.0
            } else {
                (avg - v) * (avg - v)
            }
        })
        .collect();
    (sum(&squares) / (count - 1) as f64).sqrt()
}

/// NumPy's `add.reduce` over a contiguous `float64` run of at most 128 values:
/// sequential below 8 values, otherwise eight interleaved accumulators that
/// are combined pairwise, then the remainder sequentially. Longer runs split
/// recursively.
fn numpy_sum(a: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |acc, &v| acc + v);
    }
    if n <= BLOCK {
        let mut r = [0.0_f64; 8];
        r.copy_from_slice(&a[..8]);
        let full = n - n % 8;
        for chunk in a[8..full].as_chunks::<8>().0 {
            for (acc, &v) in r.iter_mut().zip(chunk) {
                *acc += v;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[full..].iter().fold(head, |acc, &v| acc + v);
    }
    let mut half = n / 2;
    half -= half % 8;
    numpy_sum(&a[..half]) + numpy_sum(&a[half..])
}

/// Maximum that skips NaN; NaN when there is no other value.
fn nan_max(values: impl Iterator<Item = f64>) -> f64 {
    values
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, |acc, v| if acc >= v { acc } else { v })
}

/// Minimum that skips NaN; NaN when there is no other value.
fn nan_min(values: impl Iterator<Item = f64>) -> f64 {
    values
        .filter(|v| !v.is_nan())
        .fold(f64::NAN, |acc, v| if acc <= v { acc } else { v })
}

/// Python's `f"{x:.3f}"`. Both sides round the exact binary value correctly;
/// only the spelling of NaN differs.
fn py_fixed3(x: f64) -> String {
    if x.is_nan() {
        "nan".to_owned()
    } else {
        format!("{x:.3}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BIG: i64 = 1_765_238_400_000_000_000;
    const PERIOD: i64 = 34_388_583;

    fn bits(rows: &[Vec<i64>]) -> u64 {
        match calculate_timespread_drift(rows).unwrap() {
            Timespread::Ms(ms) => ms.to_bits(),
            Timespread::Invalid => panic!("expected a float result"),
        }
    }

    #[test]
    fn empty_inputs_are_errors() {
        let none: [Vec<i64>; 0] = [];
        assert_eq!(
            calculate_timespread_drift(&none),
            Err(TimespreadError::Empty)
        );
        assert_eq!(
            calculate_timespread_drift(&[Vec::<i64>::new()]),
            Err(TimespreadError::Empty)
        );
        assert_eq!(
            calculate_timespread_drift(&[vec![1, 2], vec![3]]),
            Err(TimespreadError::Ragged {
                row: 1,
                len: 1,
                expected: 2
            })
        );
        assert_eq!(
            TimespreadError::Ragged {
                row: 1,
                len: 1,
                expected: 2
            }
            .to_string(),
            "timestamp row 1 has 1 values, expected 2"
        );
    }

    /// Fixture `mask4x2/big/00` and `/01`: a zero-free matrix is exact integer
    /// arithmetic; one zero turns its column into rounded doubles.
    #[test]
    fn integer_and_float_columns_differ_in_bits() {
        let mut rows: Vec<Vec<i64>> = (0..4)
            .map(|r| vec![BIG + r * PERIOD, BIG + r * PERIOD + 1500])
            .collect();
        assert_eq!(bits(&rows), 0x3f58_9374_bc6a_9a00);
        rows[0][0] = 0;
        assert_eq!(bits(&rows), 0x4041_3187_6188_b114);
    }

    #[test]
    fn nan_origin_and_dead_matrix_are_invalid() {
        // Rows 0 and 1 of camera 0 are missing: row 0 has no valid neighbour,
        // so the origin stays NaN.
        let rows = vec![vec![0, 5], vec![0, 6], vec![7, 8]];
        assert_eq!(calculate_timespread_drift(&rows), Ok(Timespread::Invalid));
        assert_eq!(
            calculate_timespread_drift(&[vec![0, 0], vec![0, 0]]),
            Ok(Timespread::Invalid)
        );
        assert_eq!(Timespread::Invalid.as_f64(), -1.0);
        assert_eq!(Timespread::Invalid.ms(), None);
        assert_eq!(Timespread::Ms(2.5).ms(), Some(2.5));
    }

    #[test]
    fn interpolation_fills_only_next_to_valid_rows() {
        let nan = f64::NAN;
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        // Leading and trailing gaps take the nearest valid value.
        assert!(same(
            &interpolate(&[0, 0, 10, 0, 0]),
            &[nan, 10.0, 10.0, 10.0, nan]
        ));
        // A run of three keeps its middle; the ends lie on the line.
        assert!(same(
            &interpolate(&[10, 0, 0, 0, 50]),
            &[10.0, 20.0, nan, 40.0, 50.0]
        ));
        assert!(same(&interpolate(&[10, 0, 30]), &[10.0, 20.0, 30.0]));
        assert!(same(&interpolate(&[0, 0]), &[nan, nan]));
        assert!(same(&interpolate(&[0, 7]), &[7.0, 7.0]));
    }

    #[test]
    fn int64_subtraction_wraps_like_numpy() {
        // Fixture `int64_min`.
        let rows = vec![vec![i64::MIN, i64::MIN + 1], vec![1, 2]];
        assert_eq!(bits(&rows), 0x3eb0_c6f7_a0b5_ed8e);
    }

    #[test]
    fn numpy_sum_orders() {
        let a: Vec<f64> = (0..7).map(|i| 0.1 * f64::from(i)).collect();
        assert_eq!(numpy_sum(&a), a.iter().fold(0.0, |s, &v| s + v));
        // 12 values: pairwise head of 8, then 4 sequential.
        let a = [
            1e16, 1.0, -1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5,
        ];
        let head = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        assert_eq!(numpy_sum(&a), head + 0.5 + 0.5 + 0.5 + 0.5);
        assert_ne!(numpy_sum(&a), a.iter().fold(0.0, |s, &v| s + v));
        // Above the block size the halves are summed separately.
        let long: Vec<f64> = (0..300).map(|i| 1.0 / f64::from(i + 1)).collect();
        assert_eq!(
            numpy_sum(&long),
            numpy_sum(&long[..144]) + numpy_sum(&long[144..])
        );
    }

    #[test]
    fn console_lines_follow_python() {
        let repr = |x: f64| format!("<{x}>");
        let aligned = analyze(&[vec![5, 5], vec![9, 9]]).unwrap();
        assert!(aligned.well_aligned);
        assert_eq!(
            aligned.console_lines(Some(&["a", "b"]), repr),
            ["Timestamps well aligned and clean"]
        );

        // Camera 2 jumps by 20 ms from row 2 on.
        let rows: Vec<Vec<i64>> = (0..6)
            .map(|r| {
                let t = 5_000_000_000 + r * PERIOD;
                vec![t, t + 300, t - 200 + if r >= 2 { 20_000_000 } else { 0 }]
            })
            .collect();
        let report = analyze(&rows).unwrap();
        let outlier = report.outlier.unwrap();
        assert_eq!(outlier.column, 2);
        let none: Option<&[&str]> = None;
        assert_eq!(report.console_lines(none, repr).len(), 2);
        let short = report.console_lines(Some(&["21182016"]), repr);
        assert_eq!(
            short[1],
            "  \u{21b3} Camera col2 PTP jump detected. Excl. outlier: max spread 0.000 ms"
        );
        let named = report.console_lines(Some(&["x", "y", "z"]), repr);
        assert!(named[1].starts_with("  \u{21b3} Camera z PTP jump detected."));
        assert!(named[0].starts_with("Timestamps showed a maximum spread of <"));
        assert!(named[2].starts_with("Timestamp standard deviation <"));
        assert_eq!(py_fixed3(f64::NAN), "nan");
        assert_eq!(py_fixed3(0.0005), "0.001"); // 0.0005 is just above the tie
        assert_eq!(py_fixed3(2.5e-4), "0.000");
    }
}
