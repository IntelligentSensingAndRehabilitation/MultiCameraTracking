//! Image sources and the bilinear resize of the preview compositor.
//!
//! # Resize
//!
//! [`resize_linear`] is a bit-exact port of `cv2.resize(src, (w, h))` (default
//! `INTER_LINEAR`) for 8-bit, 3-channel images, which is the only resize
//! Python's preview uses (`downsample_image` and the grid cells,
//! `fastapi.py:1864-1865`, `1933`). OpenCV's algorithm, per axis with
//! `scale = 1 / (dst / src)` (doubles):
//!
//! ```text
//! f  = (float)((d + 0.5) * scale - 0.5);  s = floor(f);  f -= s
//! columns only:  s < 0 -> (s, f) = (0, 0);   s >= src - 1 -> (s, f) = (src - 1, 0)
//! c0 = round_half_even((1 - f) * 2048),  c1 = round_half_even(f * 2048)     (float math)
//! taps: s and s + 1, clamped to [0, src - 1]
//!
//! horizontal:  H[y][d] = S[y][s] * c0 + S[y][s + 1] * c1                    (int32)
//! vertical:    out = (((b0 * (H0 >> 4)) >> 16) + ((b1 * (H1 >> 4)) >> 16) + 2) >> 2
//! ```
//!
//! One special case: when the source is **exactly** twice the destination in
//! both directions, OpenCV replaces `INTER_LINEAR` by the fast `INTER_AREA`,
//! the rounded mean of each 2x2 block, `(a + b + c + d + 2) >> 2`.
//!
//! The port is verified against `cv2.resize` outputs in `fixtures/preview/`
//! (`tests/resize_goldens.rs`), with OpenCV 4.11 and 5.0 giving the same bytes.
//!
//! # Sources
//!
//! The resize reads its input through [`RowSource`], so the compositor can
//! resize straight from a raw camera frame without materialising an
//! intermediate image:
//!
//! * [`PackedBgr`]: an ordinary packed 3-byte image.
//! * [`BayerHalf`]: the **superpixel** half-resolution view of a Bayer mosaic
//!   (owner decision D24): each 2x2 cell `R G / G B` becomes one pixel with the
//!   cell's red and blue samples and the rounded mean of its two greens.
//!   There is no interpolation, so it costs a fraction of the full demosaic the
//!   Python preview runs per camera. The view of a `W x H` frame is
//!   `floor(W/2) x floor(H/2)`; an odd last column or row is ignored. The
//!   superpixel centre is the centre of its 2x2 cell, so resizing the view by
//!   `s/2` is geometrically the same as resizing the full frame by `s`.
//! * [`MonoHalf`] / [`MonoFull`]: `Mono8` frames, as the 2x2 rounded mean or
//!   unchanged, with the grey value in all three channels
//!   (`cv2.COLOR_GRAY2RGB`).
//!
//! Channel order everywhere is the one of `encoder::debayer`: channel 0 blue,
//! 1 green, 2 red, i.e. the array Python hands to `cv2.imencode`.
//!
//! # Performance
//!
//! Each kernel exists as portable scalar code and as an AVX2 copy selected at
//! run time ([`Isa::detect`]); both give the same bytes
//! (`tests::simd_kernels_equal_scalar`). The horizontal pass stores its result
//! already shifted by 4 as `i16`, which is all OpenCV's vertical pass uses, so
//! the vertical pass is one `pmulhw` per term. For Bayer sources the
//! horizontal pass reads the two raw rows directly and builds only the
//! superpixels it samples. `unsafe` is limited to the AVX2 dispatch after the
//! CPU check and the unaligned loads and stores of the vertical pass.

use encoder::debayer::BayerPattern;

/// `INTER_RESIZE_COEF_BITS` of OpenCV: coefficients are scaled by 2^11.
const COEF_BITS: u32 = 11;
const COEF_ONE: f32 = (1 << COEF_BITS) as f32;

/// A read-only image the resize can pull packed 3-byte rows from.
pub trait RowSource {
    /// Width in pixels.
    fn width(&self) -> usize;
    /// Height in pixels.
    fn height(&self) -> usize;
    /// Write row `y` (`y < height()`) as `width() * 3` bytes into `out`.
    fn read_row(&self, y: usize, out: &mut [u8]);
    /// Row `y` as stored, when the source already holds packed pixels; lets
    /// the resize skip the copy.
    fn row_ref(&self, _y: usize) -> Option<&[u8]> {
        None
    }
    /// The horizontal resize pass of row `y`: for every tap of `taps`,
    /// `out[3d + c] = (row[s0][c] * c0 + row[s1][c] * c1) >> 4`.
    ///
    /// The default reads the row (through `row_ref` or `read_row` into
    /// `scratch`); a source may override it to compute the same values
    /// without materialising the row, as [`BayerHalf`] does.
    fn hpass(&self, isa: Isa, y: usize, taps: &ColumnTaps, out: &mut [i16], scratch: &mut Vec<u8>) {
        let row = fetch(self, y, scratch);
        hpass_packed(isa, row, taps, out);
    }
}

/// A packed 3-byte image: `height` rows of `width * 3` bytes, `stride` apart.
#[derive(Debug, Clone, Copy)]
pub struct PackedBgr<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
}

/// Why a source view could not be built: the buffer does not hold the stated
/// geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadGeometry {
    /// What the buffer was meant to be.
    pub what: &'static str,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Row stride in bytes.
    pub stride: usize,
    /// Buffer length in bytes.
    pub len: usize,
}

impl std::fmt::Display for BadGeometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {} bytes cannot hold {}x{} at stride {}",
            self.what, self.len, self.width, self.height, self.stride
        )
    }
}

impl std::error::Error for BadGeometry {}

/// Check that `len` bytes hold `height` rows of `row_bytes`, `stride` apart.
fn check(
    what: &'static str,
    len: usize,
    width: usize,
    height: usize,
    stride: usize,
    bytes_per_pixel: usize,
) -> Result<(), BadGeometry> {
    let bad = BadGeometry {
        what,
        width,
        height,
        stride,
        len,
    };
    let row = width.checked_mul(bytes_per_pixel).ok_or(bad)?;
    if stride < row {
        return Err(bad);
    }
    if height == 0 || width == 0 {
        return Ok(());
    }
    let need = (height - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row))
        .ok_or(bad)?;
    if len < need {
        return Err(bad);
    }
    Ok(())
}

impl<'a> PackedBgr<'a> {
    /// View `data` as a packed image.
    pub fn new(
        data: &'a [u8],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self, BadGeometry> {
        check("packed image", data.len(), width, height, stride, 3)?;
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }
}

impl RowSource for PackedBgr<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn read_row(&self, y: usize, out: &mut [u8]) {
        out[..self.width * 3].copy_from_slice(&self.data[y * self.stride..][..self.width * 3]);
    }
    fn row_ref(&self, y: usize) -> Option<&[u8]> {
        Some(&self.data[y * self.stride..][..self.width * 3])
    }
}

/// The superpixel half-resolution view of a raw Bayer frame (module docs).
#[derive(Debug, Clone, Copy)]
pub struct BayerHalf<'a> {
    raw: &'a [u8],
    stride: usize,
    half_width: usize,
    half_height: usize,
    /// Whether the cell's top-left sample is output channel 0.
    top_left_is_channel0: bool,
}

impl<'a> BayerHalf<'a> {
    /// View the `width x height` mosaic `raw` (rows `stride` bytes apart).
    pub fn new(
        raw: &'a [u8],
        stride: usize,
        width: usize,
        height: usize,
        pattern: BayerPattern,
    ) -> Result<Self, BadGeometry> {
        check("bayer frame", raw.len(), width, height, stride, 1)?;
        Ok(Self {
            raw,
            stride,
            half_width: width / 2,
            half_height: height / 2,
            top_left_is_channel0: top_left_is_channel0(pattern),
        })
    }
}

/// Which output channel the top-left sample of a 2x2 cell belongs to.
///
/// `encoder::debayer::cv_bilinear` (bit-exact with `cv2.cvtColor`) copies the
/// non-green sample of an even row into channel 2 for `Rg` (code 46) and into
/// channel 0 for `Bg` (code 48). `tests::superpixel_channels_match_demosaic`
/// pins this against the demosaic itself.
const fn top_left_is_channel0(pattern: BayerPattern) -> bool {
    matches!(pattern, BayerPattern::Bg)
}

impl RowSource for BayerHalf<'_> {
    fn width(&self) -> usize {
        self.half_width
    }
    fn height(&self) -> usize {
        self.half_height
    }
    fn read_row(&self, y: usize, out: &mut [u8]) {
        let top = &self.raw[2 * y * self.stride..][..self.half_width * 2];
        let bottom = &self.raw[(2 * y + 1) * self.stride..][..self.half_width * 2];
        let (c_top, c_bottom) = if self.top_left_is_channel0 {
            (0, 2)
        } else {
            (2, 0)
        };
        for ((px, t), b) in out[..self.half_width * 3]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(top.as_chunks::<2>().0)
            .zip(bottom.as_chunks::<2>().0)
        {
            px[c_top] = t[0];
            px[1] = ((u16::from(t[1]) + u16::from(b[0]) + 1) >> 1) as u8;
            px[c_bottom] = b[1];
        }
    }
    fn hpass(
        &self,
        isa: Isa,
        y: usize,
        taps: &ColumnTaps,
        out: &mut [i16],
        _scratch: &mut Vec<u8>,
    ) {
        let top = &self.raw[2 * y * self.stride..][..self.half_width * 2];
        let bottom = &self.raw[(2 * y + 1) * self.stride..][..self.half_width * 2];
        if taps.halving {
            hpass_bayer_halving(isa, top, bottom, self.top_left_is_channel0, out);
        } else {
            hpass_bayer(isa, top, bottom, self.top_left_is_channel0, &taps.taps, out);
        }
    }
}

/// A `Mono8` frame at half resolution: the rounded mean of each 2x2 block in
/// all three channels.
#[derive(Debug, Clone, Copy)]
pub struct MonoHalf<'a> {
    raw: &'a [u8],
    stride: usize,
    half_width: usize,
    half_height: usize,
}

impl<'a> MonoHalf<'a> {
    /// View the `width x height` grey frame `raw` (rows `stride` bytes apart).
    pub fn new(
        raw: &'a [u8],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Result<Self, BadGeometry> {
        check("mono frame", raw.len(), width, height, stride, 1)?;
        Ok(Self {
            raw,
            stride,
            half_width: width / 2,
            half_height: height / 2,
        })
    }
}

impl RowSource for MonoHalf<'_> {
    fn width(&self) -> usize {
        self.half_width
    }
    fn height(&self) -> usize {
        self.half_height
    }
    fn read_row(&self, y: usize, out: &mut [u8]) {
        let top = &self.raw[2 * y * self.stride..][..self.half_width * 2];
        let bottom = &self.raw[(2 * y + 1) * self.stride..][..self.half_width * 2];
        for ((px, t), b) in out[..self.half_width * 3]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(top.as_chunks::<2>().0)
            .zip(bottom.as_chunks::<2>().0)
        {
            let sum = u16::from(t[0]) + u16::from(t[1]) + u16::from(b[0]) + u16::from(b[1]);
            px.fill(((sum + 2) >> 2) as u8);
        }
    }
}

/// A `Mono8` frame at full resolution, grey in all three channels
/// (`cv2.COLOR_GRAY2RGB`).
#[derive(Debug, Clone, Copy)]
pub struct MonoFull<'a> {
    raw: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> MonoFull<'a> {
    /// View the `width x height` grey frame `raw` (rows `stride` bytes apart).
    pub fn new(
        raw: &'a [u8],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Result<Self, BadGeometry> {
        check("mono frame", raw.len(), width, height, stride, 1)?;
        Ok(Self {
            raw,
            stride,
            width,
            height,
        })
    }
}

impl RowSource for MonoFull<'_> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn read_row(&self, y: usize, out: &mut [u8]) {
        let row = &self.raw[y * self.stride..][..self.width];
        for (px, &g) in out[..self.width * 3]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(row)
        {
            px.fill(g);
        }
    }
}

/// One destination coordinate of one axis: the two source taps and weights.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tap {
    /// First source index (a column or a row).
    s0: u32,
    /// Second source index, clamped to the last sample.
    s1: u32,
    /// Weight of `s0`, scaled by 2^11.
    c0: i16,
    /// Weight of `s1`, scaled by 2^11.
    c1: i16,
}

/// OpenCV's per-axis table for `INTER_LINEAR`. `columns` applies the two
/// border rules that only the horizontal axis has.
fn build_taps(src: usize, dst: usize, columns: bool, out: &mut Vec<Tap>) {
    out.clear();
    let scale = 1.0 / (dst as f64 / src as f64);
    let last = src as i64 - 1;
    for d in 0..dst {
        let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
        let mut s = f.floor() as i64;
        f -= s as f32;
        if columns {
            if s < 0 {
                s = 0;
                f = 0.0;
            }
            if s >= last {
                s = last;
                f = 0.0;
            }
        }
        // 0 <= f <= 1, so both weights are in 0..=2048.
        let c0 = ((1.0f32 - f) * COEF_ONE).round_ties_even() as i16;
        let c1 = (f * COEF_ONE).round_ties_even() as i16;
        out.push(Tap {
            s0: s.clamp(0, last) as u32,
            s1: (s + 1).clamp(0, last) as u32,
            c0,
            c1,
        });
    }
}

/// The horizontal taps of one resize, as [`RowSource::hpass`] receives them.
#[derive(Debug, Default)]
pub struct ColumnTaps {
    /// One tap per destination column.
    taps: Vec<Tap>,
    /// The weights again, as `[c0, c1]` per destination **sample** (three per
    /// column): the layout the run kernel multiplies with.
    pairs: Vec<i16>,
    /// `runs[d]`: columns `d..=d + RUN` read consecutive source pixels
    /// (`s0 = base + k`, `s1 = base + k + 1`), so the run kernel may compute
    /// the 16 samples starting at column `d` from two contiguous loads.
    runs: Vec<bool>,
    /// Every column `d` averages source pixels `2d` and `2d + 1` (weights
    /// 1024, 1024): the source is exactly twice as wide as the destination.
    /// This is the cell resize of a four-column grid (10 to 16 cameras).
    halving: bool,
}

/// Pixels per iteration of the run kernel: 16 samples are computed, the 15 of
/// five pixels plus the first of the sixth.
const RUN: usize = 5;

impl ColumnTaps {
    fn build(&mut self, src: usize, dst: usize) {
        build_taps(src, dst, true, &mut self.taps);
        self.pairs.clear();
        for t in &self.taps {
            self.pairs
                .extend_from_slice(&[t.c0, t.c1, t.c0, t.c1, t.c0, t.c1]);
        }
        let taps = &self.taps;
        self.halving = taps.iter().enumerate().all(|(d, t)| {
            (t.s0 as usize, t.s1 as usize, t.c0, t.c1) == (2 * d, 2 * d + 1, 1024, 1024)
        });
        self.runs.clear();
        self.runs.extend((0..taps.len()).map(|d| {
            d + RUN < taps.len()
                && (0..=RUN).all(|k| {
                    let (t, base) = (&taps[d + k], taps[d].s0 + k as u32);
                    t.s0 == base && t.s1 == base + 1
                })
        }));
    }
}

/// Reusable buffers of [`resize_linear`]; keeping one per render thread makes
/// the resize allocation-free after the first frame of a given geometry.
#[derive(Debug, Default)]
pub struct ResizeScratch {
    xtaps: ColumnTaps,
    ytaps: Vec<Tap>,
    /// Horizontal-pass results (already `>> 4`) of the two source rows in use.
    hrows: [Vec<i16>; 2],
    /// Packed source rows (sources without `row_ref`).
    src_rows: [Vec<u8>; 2],
}

impl ResizeScratch {
    /// Empty scratch space; buffers grow on first use.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Which copy of the kernels runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    /// Portable scalar code.
    Scalar,
    /// AVX2 (x86-64), selected when the CPU reports it.
    Avx2,
}

impl Isa {
    /// The best kernel set for this CPU.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        Self::Scalar
    }
}

/// The horizontal pass of one output pixel from two packed source pixels:
/// `(a * c0 + b * c1) >> 4` per channel. The sum is at most `255 * 2048`, so
/// the shifted value fits `i16`; OpenCV's vertical pass only ever uses it
/// shifted (module docs).
#[inline(always)]
fn hpixel(a: [u8; 3], b: [u8; 3], t: &Tap, out: &mut [i16]) {
    for c in 0..3 {
        out[c] =
            ((i32::from(a[c]) * i32::from(t.c0) + i32::from(b[c]) * i32::from(t.c1)) >> 4) as i16;
    }
}

/// Scalar horizontal pass over a packed row.
fn hpass_packed_scalar(row: &[u8], taps: &[Tap], out: &mut [i16]) {
    for (o, t) in out.as_chunks_mut::<3>().0.iter_mut().zip(taps) {
        let (s0, s1) = (t.s0 as usize * 3, t.s1 as usize * 3);
        hpixel(
            [row[s0], row[s0 + 1], row[s0 + 2]],
            [row[s1], row[s1 + 1], row[s1 + 2]],
            t,
            o,
        );
    }
}

/// One superpixel of a Bayer row pair, in output channel order.
#[inline(always)]
fn superpixel(top: &[u8], bottom: &[u8], s: usize, top_left_is_channel0: bool) -> [u8; 3] {
    let green = ((u16::from(top[2 * s + 1]) + u16::from(bottom[2 * s]) + 1) >> 1) as u8;
    if top_left_is_channel0 {
        [top[2 * s], green, bottom[2 * s + 1]]
    } else {
        [bottom[2 * s + 1], green, top[2 * s]]
    }
}

/// Scalar horizontal pass straight from two raw Bayer rows (the superpixel
/// view is never materialised).
fn hpass_bayer_scalar(top: &[u8], bottom: &[u8], tl0: bool, taps: &[Tap], out: &mut [i16]) {
    for (o, t) in out.as_chunks_mut::<3>().0.iter_mut().zip(taps) {
        let a = superpixel(top, bottom, t.s0 as usize, tl0);
        let b = superpixel(top, bottom, t.s1 as usize, tl0);
        hpixel(a, b, t, o);
    }
}

/// The Bayer horizontal pass when every column averages superpixels `2d` and
/// `2d + 1` ([`ColumnTaps::halving`]): `(a * 1024 + b * 1024) >> 4` is
/// `(a + b) * 64`, and the two superpixels are the raw bytes `4d..4d + 4` of
/// both rows. Written as straight-line code over fixed-size chunks so that it
/// vectorises; same values as [`hpass_bayer_scalar`].
#[inline(always)]
fn hpass_bayer_halving_body(top: &[u8], bottom: &[u8], tl0: bool, out: &mut [i16]) {
    // The channel positions are compile-time constants in each copy of the
    // loop; with a run-time index the loop does not vectorise.
    #[inline(always)]
    fn pass<const C_TOP: usize, const C_BOTTOM: usize>(top: &[u8], bottom: &[u8], out: &mut [i16]) {
        for ((o, t), b) in out
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(top.as_chunks::<4>().0)
            .zip(bottom.as_chunks::<4>().0)
        {
            let green0 = (u16::from(t[1]) + u16::from(b[0]) + 1) >> 1;
            let green1 = (u16::from(t[3]) + u16::from(b[2]) + 1) >> 1;
            o[C_TOP] = ((u16::from(t[0]) + u16::from(t[2])) << 6) as i16;
            o[1] = ((green0 + green1) << 6) as i16;
            o[C_BOTTOM] = ((u16::from(b[1]) + u16::from(b[3])) << 6) as i16;
        }
    }
    if tl0 {
        pass::<0, 2>(top, bottom, out);
    } else {
        pass::<2, 0>(top, bottom, out);
    }
}

/// Scalar vertical pass of one row (module docs formula; `h` values are
/// already `>> 4`).
#[inline(always)]
fn vpass_scalar(h0: &[i16], h1: &[i16], b0: i16, b1: i16, out: &mut [u8]) {
    let (b0, b1) = (i32::from(b0), i32::from(b1));
    for ((o, &a), &b) in out.iter_mut().zip(h0).zip(h1) {
        let v = (((b0 * i32::from(a)) >> 16) + ((b1 * i32::from(b)) >> 16) + 2) >> 2;
        *o = v.clamp(0, 255) as u8;
    }
}

/// 2x2 rounded block mean of two packed rows.
#[inline(always)]
fn area2_scalar(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    for ((o, t), b) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(top.as_chunks::<6>().0)
        .zip(bottom.as_chunks::<6>().0)
    {
        for c in 0..3 {
            let sum = u16::from(t[c]) + u16::from(t[c + 3]) + u16::from(b[c]) + u16::from(b[c + 3]);
            o[c] = ((sum + 2) >> 2) as u8;
        }
    }
}

/// AVX2 copies of the kernels. Every function gives exactly the bytes of its
/// scalar counterpart (`tests::simd_kernels_equal_scalar`).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{ColumnTaps, Tap, RUN};
    use std::arch::x86_64::*;

    /// `(a * c0 + b * c1) >> 4` for the three channels of one pixel, as four
    /// `i16` in the low half of the result (the fourth is garbage). `ab` holds
    /// the interleaved bytes `a0 b0 a1 b1 a2 b2 ..` in its low 8 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn madd(ab: __m128i, t: &Tap) -> __m128i {
        let coef = _mm_set1_epi32(i32::from(t.c0 as u16) | (i32::from(t.c1 as u16) << 16));
        let sum = _mm_madd_epi16(_mm_cvtepu8_epi16(ab), coef);
        _mm_packs_epi32(_mm_srai_epi32::<4>(sum), _mm_setzero_si128())
    }

    /// How many leading pixels the vector loops may handle: each stores four
    /// `i16` at `out[3d..]` (one more than the pixel has), so the last pixel
    /// is always left to the scalar tail.
    fn vector_len(taps: &[Tap], out: &[i16]) -> usize {
        taps.len().min(out.len() / 3).saturating_sub(1)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn hpass_packed(row: &[u8], columns: &ColumnTaps, out: &mut [i16]) {
        let ColumnTaps {
            taps, pairs, runs, ..
        } = columns;
        // The single-pixel path reads four bytes per tap, one more than a pixel
        // has. Taps are non-decreasing, so the pixels that may do so form a prefix.
        let readable = taps.partition_point(|t| t.s1 as usize * 3 + 4 <= row.len());
        let n = vector_len(taps, out).min(readable);
        let mut d = 0;
        while d < n {
            let t = &taps[d];
            let (s0, s1) = (t.s0 as usize * 3, t.s1 as usize * 3);
            // A run: six columns in a row read consecutive source pixels (the
            // usual case when the scale is close to 1, e.g. canvas -> output).
            // Then 16 samples come from two contiguous 16-byte loads.
            if runs[d]
                && s1 + 16 <= row.len()
                && 3 * d + 16 <= out.len()
                && 6 * d + 32 <= pairs.len()
            {
                // SAFETY: the loads of 16 bytes at `s0` and `s1 = s0 + 3` end at
                // `s1 + 16 <= row.len()`; the two 16-element loads from `pairs`
                // end at `6d + 32 <= pairs.len()`; the 16-element store ends at
                // `3d + 16 <= out.len()` (all checked above). Unaligned accesses.
                // `runs[d]` says columns `d..=d + RUN` read consecutive pixels,
                // so sample `j` of the run reads bytes `s0 + j` and `s1 + j`
                // (`s1 = s0 + 3`), including the 16th, which is channel 0 of
                // column `d + RUN`.
                unsafe {
                    let a = _mm_loadu_si128(row.as_ptr().add(s0).cast());
                    let b = _mm_loadu_si128(row.as_ptr().add(s1).cast());
                    let lo = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(a, b));
                    let hi = _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(a, b));
                    let c = pairs.as_ptr().add(6 * d).cast::<__m256i>();
                    let lo = _mm256_srai_epi32::<4>(_mm256_madd_epi16(lo, _mm256_loadu_si256(c)));
                    let hi =
                        _mm256_srai_epi32::<4>(_mm256_madd_epi16(hi, _mm256_loadu_si256(c.add(1))));
                    let v = _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_packs_epi32(lo, hi));
                    _mm256_storeu_si256(out.as_mut_ptr().add(3 * d).cast(), v);
                }
                d += RUN;
                continue;
            }
            // SAFETY: `d < n <= readable`, so `s0 <= s1` and `s1 + 4 <= row.len()`:
            // both 4-byte reads are in bounds. `d < n <= out.len() / 3 - 1`, so
            // the 8-byte store at `out[3d..]` ends at `3d + 4 <= out.len()`.
            unsafe {
                let a = _mm_cvtsi32_si128(row.as_ptr().add(s0).cast::<i32>().read_unaligned());
                let b = _mm_cvtsi32_si128(row.as_ptr().add(s1).cast::<i32>().read_unaligned());
                let v = madd(_mm_unpacklo_epi8(a, b), t);
                _mm_storel_epi64(out.as_mut_ptr().add(3 * d).cast::<__m128i>(), v);
            }
            d += 1;
        }
        // A run may have carried `d` past `n`; everything before `d` is written.
        super::hpass_packed_scalar(row, &taps[d..], &mut out[3 * d..]);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn hpass_bayer(top: &[u8], bottom: &[u8], tl0: bool, taps: &[Tap], out: &mut [i16]) {
        // Bytes of `cells`: tl_a tr_a tl_b tr_b bl_a br_a bl_b br_b (words:
        // top a, top b, bottom a, bottom b). The two shuffles put (tl, tr, br)
        // and (tl, bl, br) of taps a and b next to each other in output
        // channel order; their rounded byte average is then
        // (tl, round((tr + bl) / 2), br), the superpixel.
        let (k1, k2) = if tl0 {
            (
                _mm_setr_epi8(0, 2, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
                _mm_setr_epi8(0, 2, 4, 6, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
            )
        } else {
            (
                _mm_setr_epi8(5, 7, 1, 3, 0, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
                _mm_setr_epi8(5, 7, 4, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
            )
        };
        // Every tap reads the two bytes of its cell from both rows.
        let cells = top.len().min(bottom.len()) / 2;
        let readable = taps.partition_point(|t| (t.s1 as usize) < cells);
        let n = vector_len(taps, out).min(readable);
        for (d, t) in taps[..n].iter().enumerate() {
            // SAFETY: `s0 <= s1 < cells` for every tap of the prefix, so the
            // 2-byte reads at `2 * s` are inside both rows; the store is in
            // bounds as in `hpass_packed`. Unaligned accesses throughout.
            unsafe {
                let word = |row: &[u8], s: u32| {
                    i32::from(
                        row.as_ptr()
                            .add(s as usize * 2)
                            .cast::<u16>()
                            .read_unaligned(),
                    )
                };
                let mut v = _mm_cvtsi32_si128(word(top, t.s0));
                v = _mm_insert_epi16::<1>(v, word(top, t.s1));
                v = _mm_insert_epi16::<2>(v, word(bottom, t.s0));
                v = _mm_insert_epi16::<3>(v, word(bottom, t.s1));
                let ab = _mm_avg_epu8(_mm_shuffle_epi8(v, k1), _mm_shuffle_epi8(v, k2));
                _mm_storel_epi64(out.as_mut_ptr().add(3 * d).cast::<__m128i>(), madd(ab, t));
            }
        }
        super::hpass_bayer_scalar(top, bottom, tl0, &taps[n..], &mut out[3 * n..]);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn vpass(h0: &[i16], h1: &[i16], b0: i16, b1: i16, out: &mut [u8]) {
        let n = out.len().min(h0.len()).min(h1.len());
        let (w0, w1, two) = (
            _mm256_set1_epi16(b0),
            _mm256_set1_epi16(b1),
            _mm256_set1_epi16(2),
        );
        // `mulhi` is `(b * h) >> 16`, exactly the term of the scalar formula.
        let blend = |a: __m256i, b: __m256i| {
            let sum = _mm256_add_epi16(_mm256_mulhi_epi16(a, w0), _mm256_mulhi_epi16(b, w1));
            _mm256_srai_epi16::<2>(_mm256_add_epi16(sum, two))
        };
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` and `n` is at most the length of all three
            // slices, so the two 16-element loads per input and the 32-byte
            // store are in bounds; unaligned loads and stores are used.
            unsafe {
                let p0 = h0.as_ptr().add(i).cast::<__m256i>();
                let p1 = h1.as_ptr().add(i).cast::<__m256i>();
                let lo = blend(_mm256_loadu_si256(p0), _mm256_loadu_si256(p1));
                let hi = blend(_mm256_loadu_si256(p0.add(1)), _mm256_loadu_si256(p1.add(1)));
                // packus works per 128-bit lane; the permute restores the order.
                let bytes = _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_packus_epi16(lo, hi));
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast::<__m256i>(), bytes);
            }
            i += 32;
        }
        super::vpass_scalar(&h0[i..n], &h1[i..n], b0, b1, &mut out[i..n]);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn hpass_bayer_halving(top: &[u8], bottom: &[u8], tl0: bool, out: &mut [i16]) {
        super::hpass_bayer_halving_body(top, bottom, tl0, out);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn area2(top: &[u8], bottom: &[u8], out: &mut [u8]) {
        super::area2_scalar(top, bottom, out);
    }
}

/// Horizontal pass over a packed row with the selected kernels.
#[inline]
fn hpass_packed(isa: Isa, row: &[u8], taps: &ColumnTaps, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2 {
        // SAFETY: `Isa::Avx2` is only produced by `Isa::detect` after the CPU
        // reported AVX2 (tests construct it under the same check).
        unsafe { avx2::hpass_packed(row, taps, out) };
        return;
    }
    let _ = isa;
    hpass_packed_scalar(row, &taps.taps, out);
}

/// Horizontal pass from two raw Bayer rows with the selected kernels.
#[inline]
fn hpass_bayer(isa: Isa, top: &[u8], bottom: &[u8], tl0: bool, taps: &[Tap], out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2 {
        // SAFETY: see `hpass_packed`.
        unsafe { avx2::hpass_bayer(top, bottom, tl0, taps, out) };
        return;
    }
    let _ = isa;
    hpass_bayer_scalar(top, bottom, tl0, taps, out);
}

/// The halving Bayer pass ([`hpass_bayer_halving_body`]) with the selected kernels.
#[inline]
fn hpass_bayer_halving(isa: Isa, top: &[u8], bottom: &[u8], tl0: bool, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2 {
        // SAFETY: see `hpass_packed`.
        unsafe { avx2::hpass_bayer_halving(top, bottom, tl0, out) };
        return;
    }
    let _ = isa;
    hpass_bayer_halving_body(top, bottom, tl0, out);
}

#[inline]
fn vpass(isa: Isa, h0: &[i16], h1: &[i16], b0: i16, b1: i16, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2 {
        // SAFETY: see `hpass_packed`.
        unsafe { avx2::vpass(h0, h1, b0, b1, out) };
        return;
    }
    let _ = isa;
    vpass_scalar(h0, h1, b0, b1, out);
}

#[inline]
fn area2(isa: Isa, top: &[u8], bottom: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if isa == Isa::Avx2 {
        // SAFETY: see `hpass_packed`.
        unsafe { avx2::area2(top, bottom, out) };
        return;
    }
    let _ = isa;
    area2_scalar(top, bottom, out);
}

/// Fetch source row `y`, borrowing it when the source can lend it.
fn fetch<'a, S: RowSource + ?Sized>(src: &'a S, y: usize, buf: &'a mut Vec<u8>) -> &'a [u8] {
    match src.row_ref(y) {
        Some(row) => row,
        None => {
            buf.resize(src.width() * 3, 0);
            src.read_row(y, buf);
            buf
        }
    }
}

/// Resize `src` to `dst_width x dst_height` into `dst` (rows `dst_stride`
/// bytes apart), bit-exact with `cv2.resize(src, (dst_width, dst_height))`.
///
/// # Panics
///
/// If the source or destination is empty, or `dst` is too small for the
/// stated geometry. The compositor checks both before calling.
pub fn resize_linear<S: RowSource>(
    src: &S,
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    dst_stride: usize,
    scratch: &mut ResizeScratch,
) {
    resize_linear_with(
        Isa::detect(),
        src,
        dst,
        dst_width,
        dst_height,
        dst_stride,
        scratch,
    );
}

/// [`resize_linear`] with an explicit kernel set (tests compare the sets).
fn resize_linear_with<S: RowSource>(
    isa: Isa,
    src: &S,
    dst: &mut [u8],
    dst_width: usize,
    dst_height: usize,
    dst_stride: usize,
    scratch: &mut ResizeScratch,
) {
    let (sw, sh) = (src.width(), src.height());
    assert!(sw > 0 && sh > 0, "resize_linear: empty source {sw}x{sh}");
    assert!(
        dst_width > 0 && dst_height > 0,
        "resize_linear: empty destination"
    );
    let row_bytes = dst_width * 3;
    assert!(
        dst_stride >= row_bytes && dst.len() >= (dst_height - 1) * dst_stride + row_bytes,
        "resize_linear: destination buffer too small"
    );
    let ResizeScratch {
        xtaps,
        ytaps,
        hrows,
        src_rows,
    } = scratch;

    // Exactly half size in both directions: OpenCV switches to INTER_AREA.
    if sw == 2 * dst_width && sh == 2 * dst_height {
        let [buf0, buf1] = src_rows;
        for (dy, out) in dst.chunks_mut(dst_stride).take(dst_height).enumerate() {
            let top = fetch(src, 2 * dy, buf0);
            let bottom = fetch(src, 2 * dy + 1, buf1);
            area2(isa, top, bottom, &mut out[..row_bytes]);
        }
        return;
    }

    xtaps.build(sw, dst_width);
    build_taps(sh, dst_height, false, ytaps);
    for h in hrows.iter_mut() {
        h.resize(row_bytes, 0);
    }
    // Which source row each horizontal buffer holds.
    let mut held: [Option<u32>; 2] = [None, None];
    for (out, t) in dst.chunks_mut(dst_stride).zip(ytaps.iter()) {
        if held[0] != Some(t.s0) {
            if held[1] == Some(t.s0) {
                hrows.swap(0, 1);
                held.swap(0, 1);
            } else {
                src.hpass(isa, t.s0 as usize, xtaps, &mut hrows[0], &mut src_rows[0]);
                held[0] = Some(t.s0);
            }
        }
        if t.s1 != t.s0 && held[1] != Some(t.s1) {
            src.hpass(isa, t.s1 as usize, xtaps, &mut hrows[1], &mut src_rows[0]);
            held[1] = Some(t.s1);
        }
        let h1 = if t.s1 == t.s0 { &hrows[0] } else { &hrows[1] };
        vpass(isa, &hrows[0], h1, t.c0, t.c1, &mut out[..row_bytes]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use encoder::debayer::cv_bilinear;

    fn read_all<S: RowSource>(s: &S) -> Vec<u8> {
        let mut out = vec![0u8; s.width() * s.height() * 3];
        for (y, row) in out.chunks_exact_mut((s.width() * 3).max(1)).enumerate() {
            s.read_row(y, row);
        }
        out
    }

    /// A mosaic of one flat colour per Bayer site class.
    fn flat_mosaic(w: usize, h: usize, sites: [u8; 4]) -> Vec<u8> {
        let mut raw = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                raw[y * w + x] = sites[(y & 1) * 2 + (x & 1)];
            }
        }
        raw
    }

    #[test]
    fn superpixel_channels_match_demosaic() {
        // On a flat field the superpixel view must give the colour the
        // bit-exact cv2 demosaic gives in the interior, for both patterns.
        let (w, h) = (16usize, 12usize);
        let raw = flat_mosaic(w, h, [200, 90, 110, 30]);
        for pattern in [BayerPattern::Rg, BayerPattern::Bg] {
            let mut full = vec![0u8; w * h * 3];
            cv_bilinear(&raw, w, w, h, pattern, &mut full).unwrap();
            // (6, 6) is a non-green site: its green is the mean of the four neighbours.
            let centre = &full[(6 * w + 6) * 3..][..3];
            let half = BayerHalf::new(&raw, w, w, h, pattern).unwrap();
            assert_eq!((half.width(), half.height()), (8, 6));
            let img = read_all(&half);
            for px in img.as_chunks::<3>().0 {
                assert_eq!(px, centre, "{pattern:?}");
            }
            assert_eq!(centre[1], 100, "green is the mean of both green sites");
        }
    }

    #[test]
    fn half_views_ignore_an_odd_last_row_and_column() {
        let (w, h, stride) = (7usize, 5usize, 9usize);
        let mut raw = vec![0u8; h * stride];
        for y in 0..h {
            for x in 0..w {
                raw[y * stride + x] = (10 * y + x) as u8;
            }
        }
        let half = BayerHalf::new(&raw, stride, w, h, BayerPattern::Rg).unwrap();
        assert_eq!((half.width(), half.height()), (3, 2));
        // Cell (1, 1): samples 22 23 / 32 33 -> ch2 = 22, G = round((23 + 32) / 2) = 28, ch0 = 33.
        assert_eq!(&read_all(&half)[(3 + 1) * 3..][..3], &[33, 28, 22]);
        let mono = MonoHalf::new(&raw, stride, w, h).unwrap();
        // (22 + 23 + 32 + 33 + 2) >> 2 = 28
        assert_eq!(&read_all(&mono)[(3 + 1) * 3..][..3], &[28, 28, 28]);
        let full = MonoFull::new(&raw, stride, w, h).unwrap();
        assert_eq!(&read_all(&full)[(2 * 7 + 3) * 3..][..3], &[23, 23, 23]);
    }

    #[test]
    fn views_reject_short_buffers() {
        assert!(BayerHalf::new(&[0; 10], 4, 4, 3, BayerPattern::Rg).is_err());
        assert!(BayerHalf::new(&[0; 12], 3, 4, 3, BayerPattern::Rg).is_err());
        assert!(BayerHalf::new(&[0; 12], 4, 4, 3, BayerPattern::Rg).is_ok());
        assert!(MonoHalf::new(&[0; 11], 4, 4, 3).is_err());
        assert!(MonoFull::new(&[0; 11], 4, 4, 3).is_err());
        assert!(PackedBgr::new(&[0; 35], 4, 3, 12).is_err());
        assert!(PackedBgr::new(&[0; 36], 4, 3, 12).is_ok());
        let e = PackedBgr::new(&[0; 35], 4, 3, 12).unwrap_err();
        assert!(e
            .to_string()
            .contains("35 bytes cannot hold 4x3 at stride 12"));
    }

    #[test]
    fn identity_and_flat_resizes() {
        let (w, h) = (9usize, 5usize);
        let img: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
        let src = PackedBgr::new(&img, w, h, w * 3).unwrap();
        let mut out = vec![0u8; img.len()];
        let mut scratch = ResizeScratch::new();
        resize_linear(&src, &mut out, w, h, w * 3, &mut scratch);
        assert_eq!(out, img, "same-size resize is the identity");

        let flat = vec![173u8; 31 * 17 * 3];
        let src = PackedBgr::new(&flat, 31, 17, 93).unwrap();
        for (dw, dh) in [(64usize, 40usize), (7, 3), (31, 5), (1, 1), (62, 34)] {
            let stride = dw * 3 + 4;
            let mut out = vec![9u8; dh * stride];
            resize_linear(&src, &mut out, dw, dh, stride, &mut scratch);
            for row in out.chunks(stride) {
                assert!(row[..dw * 3].iter().all(|&v| v == 173), "{dw}x{dh}");
                assert!(row[dw * 3..].iter().all(|&v| v == 9), "padding touched");
            }
        }
    }

    #[test]
    fn exact_half_is_the_block_mean() {
        let img: Vec<u8> = vec![
            10, 20, 30, 11, 21, 31, 100, 0, 255, 101, 1, 255, //
            12, 22, 32, 13, 23, 33, 102, 2, 255, 103, 3, 254,
        ];
        let src = PackedBgr::new(&img, 4, 2, 12).unwrap();
        let mut out = vec![0u8; 6];
        resize_linear(&src, &mut out, 2, 1, 6, &mut ResizeScratch::new());
        assert_eq!(out, [12, 22, 32, 102, 2, 255]);
    }

    /// Deterministic pseudo-random bytes.
    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                // Mostly extremes, so that every rounding carry occurs.
                match x & 7 {
                    0 | 1 => 0,
                    2 | 3 => 255,
                    _ => (x >> 8) as u8,
                }
            })
            .collect()
    }

    #[test]
    fn simd_kernels_equal_scalar() {
        if Isa::detect() == Isa::Scalar {
            eprintln!("no AVX2 on this CPU: nothing to compare");
            return;
        }
        let mut s1 = ResizeScratch::new();
        let mut s2 = ResizeScratch::new();
        let shapes = [
            (67usize, 41usize, 50usize, 33usize),
            (67, 41, 131, 90),
            (64, 48, 32, 24),
            (64, 48, 33, 47),
            (5, 3, 70, 2),
            (2, 2, 1, 1),
            (130, 9, 129, 9),
            (33, 70, 35, 3),
            (64, 48, 32, 32), // half width only: the halving pass, as in a 4x3 grid
            (70, 9, 35, 20),
        ];
        for (i, &(sw, sh, dw, dh)) in shapes.iter().enumerate() {
            // Packed source.
            let img = noise(sw * sh * 3, i as u32);
            let src = PackedBgr::new(&img, sw, sh, sw * 3).unwrap();
            let (mut a, mut b) = (vec![0u8; dw * dh * 3], vec![0u8; dw * dh * 3]);
            resize_linear_with(Isa::Scalar, &src, &mut a, dw, dh, dw * 3, &mut s1);
            resize_linear_with(Isa::Avx2, &src, &mut b, dw, dh, dw * 3, &mut s2);
            assert_eq!(a, b, "packed {sw}x{sh} -> {dw}x{dh}");

            // Bayer and mono sources at twice the size (their half views are sw x sh).
            let (rw, rh) = (2 * sw + (i & 1), 2 * sh + (i >> 1 & 1));
            let raw = noise(rw * rh, 100 + i as u32);
            for pattern in [BayerPattern::Rg, BayerPattern::Bg] {
                let half = BayerHalf::new(&raw, rw, rw, rh, pattern).unwrap();
                resize_linear_with(Isa::Scalar, &half, &mut a, dw, dh, dw * 3, &mut s1);
                resize_linear_with(Isa::Avx2, &half, &mut b, dw, dh, dw * 3, &mut s2);
                assert_eq!(a, b, "bayer {pattern:?} {rw}x{rh} -> {dw}x{dh}");
                // The fused pass equals resizing the materialised view.
                let view = read_all(&half);
                let packed = PackedBgr::new(&view, sw, sh, sw * 3).unwrap();
                resize_linear_with(Isa::Scalar, &packed, &mut b, dw, dh, dw * 3, &mut s2);
                assert_eq!(
                    a, b,
                    "bayer {pattern:?} fused vs materialised, {rw}x{rh} -> {dw}x{dh}"
                );
            }
            let mono = MonoHalf::new(&raw, rw, rw, rh).unwrap();
            resize_linear_with(Isa::Scalar, &mono, &mut a, dw, dh, dw * 3, &mut s1);
            resize_linear_with(Isa::Avx2, &mono, &mut b, dw, dh, dw * 3, &mut s2);
            assert_eq!(a, b, "mono {rw}x{rh} -> {dw}x{dh}");
        }
    }

    #[test]
    fn vertical_pass_matches_opencv_formula_on_all_inputs() {
        // The i16 form (values pre-shifted by 4, mulhi) against OpenCV's int form.
        let isa = Isa::detect();
        let hs: Vec<i32> = (0..=255 * 2048).step_by(97).chain([255 * 2048]).collect();
        for (b0, b1) in [
            (2048i16, 0i16),
            (0, 2048),
            (1024, 1024),
            (700, 1348),
            (1, 2047),
            (683, 1365),
        ] {
            let h0: Vec<i16> = hs.iter().map(|&h| (h >> 4) as i16).collect();
            let h1: Vec<i16> = hs.iter().rev().map(|&h| (h >> 4) as i16).collect();
            let mut got = vec![0u8; hs.len()];
            vpass(isa, &h0, &h1, b0, b1, &mut got);
            for (i, (&a, &b)) in hs.iter().zip(hs.iter().rev()).enumerate() {
                let want =
                    (((i32::from(b0) * (a >> 4)) >> 16) + ((i32::from(b1) * (b >> 4)) >> 16) + 2)
                        >> 2;
                assert_eq!(
                    i32::from(got[i]),
                    want.clamp(0, 255),
                    "b0={b0} b1={b1} a={a} b={b}"
                );
            }
        }
    }
}
