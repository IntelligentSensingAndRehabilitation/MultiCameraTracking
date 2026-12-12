//! BGR to YUV 4:2:0 colour conversion (BT.601, limited range) and the fused
//! raw-frame converter the encode threads use (plan §6.4 "Pixel path", WP30).
//!
//! Python hands BGR frames to `cv2.VideoWriter` and lets FFmpeg's swscale
//! convert them. The Rust recorder converts itself, with a fixed integer
//! formula, so that the encoder input is deterministic and can be verified
//! byte for byte on every host and with every encoder backend.
//!
//! # The conversion (normative)
//!
//! Integer BT.601 with limited ("tv") range, 20 fractional bits, the constants
//! of OpenCV's `cv2.COLOR_BGR2YUV_I420`:
//!
//! ```text
//! Y = ( 269484*R + 528482*G + 102760*B +  16*2^20 + 2^19) >> 20      16..=235
//! U = (-155188*R - 305135*G + 460324*B + 128*2^20 + 2^19) >> 20      16..=240
//! V = ( 460324*R - 385875*G -  74448*B + 128*2^20 + 2^19) >> 20      16..=240
//! ```
//!
//! * **Luma** is computed for every pixel. The Y plane is therefore bit-exact
//!   with the Y plane of `cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)`.
//! * **Chroma** is computed from the rounded mean of each 2x2 block,
//!   `m = (p00 + p01 + p10 + p11 + 2) >> 2` per channel, then the U and V
//!   formulas on `(m_B, m_G, m_R)`. (OpenCV takes the top-left pixel of the
//!   block instead; the mean keeps more of the sensor's chroma samples and less
//!   of their noise. On an image whose 2x2 blocks are constant the two agree,
//!   which is how the chroma constants are cross-checked against cv2.)
//! * **Odd sizes.** The chroma planes have `ceil(w/2) x ceil(h/2)` samples; a
//!   block that sticks out of the frame repeats the last column and/or row.
//! * The chroma sample sits at the centre of its block ([`CHROMA_SITING`]).
//!   Streams are tagged `smpte170m` / `tv` ([`COLOR_MATRIX`], [`COLOR_RANGE`]).
//!
//! The reference implementation is the NumPy one in
//! `rust_acquisition/oracle/gen_debayer.py`, which also proves the statements
//! about cv2 above when it generates `fixtures/debayer/`: all 2^24 colours go
//! through `cv2.cvtColor`, and the block mean is checked against
//! `cv2.resize(..., INTER_AREA)`. The integer result is within 0.61 code
//! values of the real-valued BT.601 conversion (OpenCV's constants are BT.601
//! rounded to three decimals).
//!
//! # Fused conversion
//!
//! [`FrameConverter`] turns one raw camera frame (`BayerRG8`, `BayerBG8` or
//! `Mono8`) into I420 or NV12 without an intermediate full-size BGR image. It
//! demosaics two rows at a time into planar row buffers that stay in the L1
//! cache and converts them immediately. The result is, by construction and by
//! test, identical to [`crate::debayer::cv_bilinear`] followed by
//! [`bgr24_to_yuv420`]. It allocates only in [`FrameConverter::new`].
//!
//! Target (plan §11 WP30): at most 3 ms per 2048x1536 frame on one P-core,
//! single thread. The ignored test `throughput_fused_3mp` measures it: about
//! 1.5 ms with the AVX2 kernel copy on the development host (i9-12900K), about
//! 4 ms with the SSE2 baseline copy, which therefore only serves CPUs without
//! AVX2 and does not meet the target.

use crate::debayer::{self, check_plane, BayerPattern, Isa, PixelError};
use crate::mono;
use crate::sink::RawPixelFormat;

/// Fractional bits of the fixed-point coefficients.
pub const SHIFT: u32 = 20;
/// Luma weights of blue, green and red, scaled by `2^SHIFT`.
pub const Y_FROM_BGR: [i32; 3] = [102_760, 528_482, 269_484];
/// U (Cb) weights of blue, green and red, scaled by `2^SHIFT`.
pub const U_FROM_BGR: [i32; 3] = [460_324, -305_135, -155_188];
/// V (Cr) weights of blue, green and red, scaled by `2^SHIFT`.
pub const V_FROM_BGR: [i32; 3] = [-74_448, -385_875, 460_324];
/// Luma offset (16) plus the rounding half, scaled by `2^SHIFT`.
pub const Y_OFFSET: i32 = (16 << SHIFT) + (1 << (SHIFT - 1));
/// Chroma offset (128) plus the rounding half, scaled by `2^SHIFT`.
pub const UV_OFFSET: i32 = (128 << SHIFT) + (1 << (SHIFT - 1));

/// Luma of black (`B = G = R = 0`); with [`BLACK_UV`] the colour of a
/// placeholder frame.
pub const BLACK_Y: u8 = 16;
/// Chroma of every grey, including black.
pub const BLACK_UV: u8 = 128;

/// Sample range of a YUV stream, as tagged in the video (VUI `video_full_range_flag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorRange {
    /// Luma 16..=235, chroma 16..=240 (FFmpeg `tv`).
    Limited,
    /// 0..=255 (FFmpeg `pc`).
    Full,
}

impl ColorRange {
    /// The FFmpeg `color_range` name.
    pub const fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Limited => "tv",
            Self::Full => "pc",
        }
    }
}

/// Where a chroma sample sits relative to its 2x2 luma block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChromaSiting {
    /// The centre of the block (MPEG-1/JPEG; FFmpeg `center`).
    Center,
}

/// The range of the frames this module produces.
pub const COLOR_RANGE: ColorRange = ColorRange::Limited;
/// The FFmpeg name of the colour matrix, primaries and transfer to tag
/// (BT.601 525-line).
pub const COLOR_MATRIX: &str = "smpte170m";
/// The chroma siting of the frames this module produces.
pub const CHROMA_SITING: ChromaSiting = ChromaSiting::Center;

/// Luma of one pixel.
#[inline(always)]
pub const fn y_of(b: u8, g: u8, r: u8) -> u8 {
    ((Y_FROM_BGR[0] * b as i32 + Y_FROM_BGR[1] * g as i32 + Y_FROM_BGR[2] * r as i32 + Y_OFFSET)
        >> SHIFT) as u8
}

/// U (Cb) of one colour (for a frame: of a 2x2 block mean).
#[inline(always)]
pub const fn u_of(b: u8, g: u8, r: u8) -> u8 {
    ((U_FROM_BGR[0] * b as i32 + U_FROM_BGR[1] * g as i32 + U_FROM_BGR[2] * r as i32 + UV_OFFSET)
        >> SHIFT) as u8
}

/// V (Cr) of one colour (for a frame: of a 2x2 block mean).
#[inline(always)]
pub const fn v_of(b: u8, g: u8, r: u8) -> u8 {
    ((V_FROM_BGR[0] * b as i32 + V_FROM_BGR[1] * g as i32 + V_FROM_BGR[2] * r as i32 + UV_OFFSET)
        >> SHIFT) as u8
}

/// Width and height of the chroma planes of a `width x height` 4:2:0 frame.
pub const fn chroma_dims(width: usize, height: usize) -> (usize, usize) {
    (width.div_ceil(2), height.div_ceil(2))
}

/// How the two chroma planes are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChromaLayout {
    /// Separate U and V planes (`yuv420p`, I420): the CPU encoders.
    Planar,
    /// One plane of interleaved U, V pairs (NV12): the NVENC input.
    Nv12,
}

/// The chroma destination of a conversion.
#[derive(Debug)]
pub enum ChromaMut<'a> {
    /// Separate planes; row `i` of each starts at `i * stride`.
    Planar {
        /// The U (Cb) plane.
        u: &'a mut [u8],
        /// The V (Cr) plane.
        v: &'a mut [u8],
        /// Bytes between rows of either plane, at least the chroma width.
        stride: usize,
    },
    /// One interleaved plane; row `i` starts at `i * stride`.
    Nv12 {
        /// U, V byte pairs.
        uv: &'a mut [u8],
        /// Bytes between rows, at least twice the chroma width.
        stride: usize,
    },
}

/// The destination of a conversion: caller-owned planes, typically those of an
/// encoder frame. Bytes between the end of a row and the next stride boundary
/// are never written.
#[derive(Debug)]
pub struct Yuv420Mut<'a> {
    /// The luma plane; row `i` starts at `i * y_stride`.
    pub y: &'a mut [u8],
    /// Bytes between luma rows, at least the frame width.
    pub y_stride: usize,
    /// The chroma plane or planes.
    pub chroma: ChromaMut<'a>,
}

impl Yuv420Mut<'_> {
    /// Check that every plane can hold a `width x height` frame.
    pub fn check(&self, width: usize, height: usize) -> Result<(), PixelError> {
        let dims = (width, height);
        let (cw, ch) = chroma_dims(width, height);
        check_plane("y plane", self.y.len(), width, height, self.y_stride, dims)?;
        match &self.chroma {
            ChromaMut::Planar { u, v, stride } => {
                check_plane("u plane", u.len(), cw, ch, *stride, dims)?;
                check_plane("v plane", v.len(), cw, ch, *stride, dims)
            }
            ChromaMut::Nv12 { uv, stride } => {
                check_plane("uv plane", uv.len(), 2 * cw, ch, *stride, dims)
            }
        }
    }

    /// Fill a `width x height` frame with black ([`BLACK_Y`], [`BLACK_UV`]):
    /// what a placeholder frame (all-zero raw data, `fra:1831`) converts to for
    /// every pixel format.
    pub fn fill_black(&mut self, width: usize, height: usize) -> Result<(), PixelError> {
        self.check(width, height)?;
        let (cw, ch) = chroma_dims(width, height);
        if width == 0 || height == 0 {
            return Ok(());
        }
        for row in self.y.chunks_mut(self.y_stride).take(height) {
            row[..width].fill(BLACK_Y);
        }
        match &mut self.chroma {
            ChromaMut::Planar { u, v, stride } => {
                for plane in [u, v] {
                    for row in plane.chunks_mut(*stride).take(ch) {
                        row[..cw].fill(BLACK_UV);
                    }
                }
            }
            ChromaMut::Nv12 { uv, stride } => {
                for row in uv.chunks_mut(*stride).take(ch) {
                    row[..2 * cw].fill(BLACK_UV);
                }
            }
        }
        Ok(())
    }
}

/// An owned 4:2:0 frame without row padding. The encoders write straight into
/// their own frame buffers through [`Yuv420Mut`]; this type serves tests,
/// tools and the preview.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Yuv420Buf {
    width: usize,
    height: usize,
    layout: ChromaLayout,
    y: Vec<u8>,
    /// Planar: U. NV12: the interleaved plane.
    c0: Vec<u8>,
    /// Planar: V. NV12: empty.
    c1: Vec<u8>,
}

impl Yuv420Buf {
    /// A black frame of the given geometry and layout.
    pub fn new(width: usize, height: usize, layout: ChromaLayout) -> Result<Self, PixelError> {
        let too_large = PixelError::DimensionsTooLarge { width, height };
        let luma = width.checked_mul(height).ok_or(too_large)?;
        let (cw, ch) = chroma_dims(width, height);
        let chroma = cw.checked_mul(ch).ok_or(too_large)?;
        let (c0, c1) = match layout {
            ChromaLayout::Planar => (vec![BLACK_UV; chroma], vec![BLACK_UV; chroma]),
            ChromaLayout::Nv12 => (
                vec![BLACK_UV; chroma.checked_mul(2).ok_or(too_large)?],
                Vec::new(),
            ),
        };
        Ok(Self {
            width,
            height,
            layout,
            y: vec![BLACK_Y; luma],
            c0,
            c1,
        })
    }

    /// Frame width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The chroma layout.
    pub fn layout(&self) -> ChromaLayout {
        self.layout
    }

    /// The luma plane, `width * height` bytes.
    pub fn y(&self) -> &[u8] {
        &self.y
    }

    /// The planes as a conversion destination.
    pub fn as_mut(&mut self) -> Yuv420Mut<'_> {
        let (cw, _) = chroma_dims(self.width, self.height);
        let chroma = match self.layout {
            ChromaLayout::Planar => ChromaMut::Planar {
                u: &mut self.c0,
                v: &mut self.c1,
                stride: cw,
            },
            ChromaLayout::Nv12 => ChromaMut::Nv12 {
                uv: &mut self.c0,
                stride: 2 * cw,
            },
        };
        Yuv420Mut {
            y: &mut self.y,
            y_stride: self.width,
            chroma,
        }
    }

    /// The frame as I420 bytes (Y, then U, then V), whatever the layout.
    pub fn to_i420(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.y.len() + self.c0.len() + self.c1.len());
        out.extend_from_slice(&self.y);
        match self.layout {
            ChromaLayout::Planar => {
                out.extend_from_slice(&self.c0);
                out.extend_from_slice(&self.c1);
            }
            ChromaLayout::Nv12 => {
                out.extend(self.c0.iter().step_by(2));
                out.extend(self.c0.iter().skip(1).step_by(2));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Row kernels. All are `inline(always)` so that they are compiled once per
// instruction set, inside the frame loops below.
// ---------------------------------------------------------------------------

/// Luma of one row of planar pixels.
#[inline(always)]
fn y_row(b: &[u8], g: &[u8], r: &[u8], out: &mut [u8]) {
    let n = out.len();
    let (b, g, r) = (&b[..n], &g[..n], &r[..n]);
    for i in 0..n {
        out[i] = y_of(b[i], g[i], r[i]);
    }
}

/// Rounded 2x2 block means of one channel: `out[k]` covers columns `2k` and
/// `2k + 1` of the rows `top` and `bottom` (the same row twice below the last
/// row of an odd-height frame). An odd last column is repeated.
#[inline(always)]
fn block_means(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let w = top.len();
    let bottom = &bottom[..w];
    let pairs = w / 2;
    let (full, tail) = out.split_at_mut(pairs);
    for (o, (t, b)) in full
        .iter_mut()
        .zip(top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0))
    {
        *o = ((u16::from(t[0]) + u16::from(t[1]) + u16::from(b[0]) + u16::from(b[1]) + 2) >> 2)
            as u8;
    }
    if w % 2 == 1 {
        tail[0] = ((2 * u16::from(top[w - 1]) + 2 * u16::from(bottom[w - 1]) + 2) >> 2) as u8;
    }
}

/// U and V of one row of block means.
#[inline(always)]
fn uv_row(mb: &[u8], mg: &[u8], mr: &[u8], u: &mut [u8], v: &mut [u8]) {
    let n = u.len();
    let (mb, mg, mr) = (&mb[..n], &mg[..n], &mr[..n]);
    let v = &mut v[..n];
    for i in 0..n {
        u[i] = u_of(mb[i], mg[i], mr[i]);
        v[i] = v_of(mb[i], mg[i], mr[i]);
    }
}

/// Interleave a U and a V row into an NV12 row.
#[inline(always)]
fn interleave2(u: &[u8], v: &[u8], uv: &mut [u8]) {
    let n = u.len();
    let v = &v[..n];
    for (i, pair) in uv[..2 * n].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        pair[0] = u[i];
        pair[1] = v[i];
    }
}

/// Row buffers of the chroma stage.
#[derive(Debug, Clone, Default)]
struct ChromaScratch {
    /// Block means of blue, green and red, `ceil(w/2)` bytes each.
    means: [Vec<u8>; 3],
    /// U and V rows for the NV12 layout.
    uv: [Vec<u8>; 2],
}

impl ChromaScratch {
    fn new(width: usize) -> Self {
        let cw = width.div_ceil(2);
        Self {
            means: std::array::from_fn(|_| vec![0; cw]),
            uv: std::array::from_fn(|_| vec![0; cw]),
        }
    }
}

/// Write chroma row `row` from two rows of planar pixels (`[b, g, r]` each).
#[inline(always)]
fn chroma_row(
    top: [&[u8]; 3],
    bottom: [&[u8]; 3],
    row: usize,
    scratch: &mut ChromaScratch,
    chroma: &mut ChromaMut<'_>,
) {
    let cw = scratch.means[0].len();
    for c in 0..3 {
        block_means(top[c], bottom[c], &mut scratch.means[c]);
    }
    let [mb, mg, mr] = &scratch.means;
    match chroma {
        ChromaMut::Planar { u, v, stride } => {
            let at = row * *stride;
            uv_row(mb, mg, mr, &mut u[at..at + cw], &mut v[at..at + cw]);
        }
        ChromaMut::Nv12 { uv, stride } => {
            let [tu, tv] = &mut scratch.uv;
            uv_row(mb, mg, mr, tu, tv);
            let at = row * *stride;
            interleave2(tu, tv, &mut uv[at..at + 2 * cw]);
        }
    }
}

// ---------------------------------------------------------------------------
// Packed BGR -> YUV 4:2:0 (the unfused reference path).
// ---------------------------------------------------------------------------

/// Split one packed row into planar rows.
#[inline(always)]
fn deinterleave3(packed: &[u8], planes: &mut [Vec<u8>; 3]) {
    let [c0, c1, c2] = planes;
    let n = c0.len();
    let (c1, c2) = (&mut c1[..n], &mut c2[..n]);
    for (i, px) in packed[..3 * n].as_chunks::<3>().0.iter().enumerate() {
        c0[i] = px[0];
        c1[i] = px[1];
        c2[i] = px[2];
    }
}

#[inline(always)]
fn bgr24_frame(bgr: &[u8], stride: usize, width: usize, height: usize, out: &mut Yuv420Mut<'_>) {
    let mut rows: [[Vec<u8>; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![0; width]));
    let mut scratch = ChromaScratch::new(width);
    for pair in 0..height.div_ceil(2) {
        let y0 = 2 * pair;
        let have_second = y0 + 1 < height;
        deinterleave3(&bgr[y0 * stride..], &mut rows[0]);
        if have_second {
            deinterleave3(&bgr[(y0 + 1) * stride..], &mut rows[1]);
        }
        let top = &rows[0];
        let bottom = if have_second { &rows[1] } else { &rows[0] };
        let at = y0 * out.y_stride;
        y_row(&top[0], &top[1], &top[2], &mut out.y[at..at + width]);
        if have_second {
            let at = (y0 + 1) * out.y_stride;
            y_row(
                &bottom[0],
                &bottom[1],
                &bottom[2],
                &mut out.y[at..at + width],
            );
        }
        chroma_row(
            [&top[0], &top[1], &top[2]],
            [&bottom[0], &bottom[1], &bottom[2]],
            pair,
            &mut scratch,
            &mut out.chroma,
        );
    }
}

/// [`bgr24_frame`] compiled with AVX2 enabled.
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bgr24_frame_avx2(
    bgr: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    out: &mut Yuv420Mut<'_>,
) {
    bgr24_frame(bgr, stride, width, height, out);
}

/// Convert a packed BGR frame (3 bytes per pixel, rows `stride` bytes apart)
/// to YUV 4:2:0 with the module's formula.
///
/// This is the unfused path: use it for frames that already are BGR. Raw
/// camera frames go through [`FrameConverter`]. It allocates row buffers on
/// every call.
pub fn bgr24_to_yuv420(
    bgr: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    out: &mut Yuv420Mut<'_>,
) -> Result<(), PixelError> {
    bgr24_to_yuv420_with(Isa::detect(), bgr, stride, width, height, out)
}

fn bgr24_to_yuv420_with(
    isa: Isa,
    bgr: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    out: &mut Yuv420Mut<'_>,
) -> Result<(), PixelError> {
    let row_len = width
        .checked_mul(3)
        .ok_or(PixelError::DimensionsTooLarge { width, height })?;
    check_plane(
        "bgr source",
        bgr.len(),
        row_len,
        height,
        stride,
        (width, height),
    )?;
    out.check(width, height)?;
    if width == 0 || height == 0 {
        return Ok(());
    }
    match isa {
        Isa::Baseline => bgr24_frame(bgr, stride, width, height, out),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `Isa::Avx2` only comes from `Isa::detect`, which checked the CPU.
        Isa::Avx2 => unsafe { bgr24_frame_avx2(bgr, stride, width, height, out) },
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fused raw frame -> YUV 4:2:0.
// ---------------------------------------------------------------------------

/// Row buffers of the fused Bayer conversion.
#[derive(Debug, Clone)]
struct BayerScratch {
    /// [`debayer::green_mask`] for the frame width.
    mask: Vec<u8>,
    /// Two demosaiced rows as planar `[b, g, r]`; slot `y & 1` holds row `y`.
    rows: [[Vec<u8>; 3]; 2],
    chroma: ChromaScratch,
}

/// The frame loop of the fused Bayer conversion. `width >= 3`, `height >= 3`,
/// buffers already checked.
///
/// Output row `y` of the demosaiced image is interior row `clamp(y, 1, h-2)`
/// (rows 0 and `h-1` are copies), so the loop walks output row pairs, computes
/// each interior row once into the slot of its parity and reads it for one or
/// two output rows.
#[inline(always)]
fn bayer_frame(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    scratch: &mut BayerScratch,
    out: &mut Yuv420Mut<'_>,
) {
    let BayerScratch { mask, rows, chroma } = scratch;
    // Which interior row each slot currently holds.
    let mut held = [usize::MAX; 2];
    let mut ensure = |rows: &mut [[Vec<u8>; 3]; 2], y: usize| {
        let slot = y & 1;
        if held[slot] != y {
            let [c0, c1, c2] = &mut rows[slot];
            debayer::planar_row(
                &src[(y - 1) * stride..],
                &src[y * stride..],
                &src[(y + 1) * stride..],
                y,
                pattern,
                mask,
                [&mut c0[..], &mut c1[..], &mut c2[..]],
            );
            held[slot] = y;
        }
    };
    for pair in 0..height.div_ceil(2) {
        let y0 = 2 * pair;
        let have_second = y0 + 1 < height;
        let s0 = y0.clamp(1, height - 2);
        let s1 = if have_second {
            (y0 + 1).clamp(1, height - 2)
        } else {
            s0
        };
        ensure(rows, s0);
        ensure(rows, s1);
        let (top, bottom) = (&rows[s0 & 1], &rows[s1 & 1]);
        let at = y0 * out.y_stride;
        y_row(&top[0], &top[1], &top[2], &mut out.y[at..at + width]);
        if have_second {
            let at = (y0 + 1) * out.y_stride;
            y_row(
                &bottom[0],
                &bottom[1],
                &bottom[2],
                &mut out.y[at..at + width],
            );
        }
        chroma_row(
            [&top[0], &top[1], &top[2]],
            [&bottom[0], &bottom[1], &bottom[2]],
            pair,
            chroma,
            &mut out.chroma,
        );
    }
}

/// [`bayer_frame`] compiled with AVX2 enabled.
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bayer_frame_avx2(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    scratch: &mut BayerScratch,
    out: &mut Yuv420Mut<'_>,
) {
    bayer_frame(src, stride, width, height, pattern, scratch, out);
}

/// Converts the raw frames of one camera to YUV 4:2:0: fused bilinear demosaic
/// and colour conversion for the Bayer formats, the Mono LUT for `Mono8`.
///
/// One converter belongs to one lane (one encode thread). It is built once per
/// geometry and allocates nothing afterwards.
///
/// ```
/// use encoder::csc::{ChromaLayout, FrameConverter, Yuv420Buf};
/// use encoder::RawPixelFormat;
///
/// let (w, h) = (8, 6);
/// let raw = vec![0u8; w * h];
/// let mut frame = Yuv420Buf::new(w, h, ChromaLayout::Planar).unwrap();
/// let mut converter = FrameConverter::new(RawPixelFormat::BayerRG8, w, h).unwrap();
/// converter.convert(&raw, w, &mut frame.as_mut()).unwrap();
/// assert!(frame.y().iter().all(|&y| y == 16));
/// ```
#[derive(Debug, Clone)]
pub struct FrameConverter {
    format: RawPixelFormat,
    width: usize,
    height: usize,
    isa: Isa,
    /// `None` for `Mono8`.
    bayer: Option<BayerScratch>,
}

impl FrameConverter {
    /// A converter for `width x height` frames of `format`.
    pub fn new(format: RawPixelFormat, width: usize, height: usize) -> Result<Self, PixelError> {
        width
            .checked_mul(height)
            .ok_or(PixelError::DimensionsTooLarge { width, height })?;
        let bayer = format.is_bayer().then(|| BayerScratch {
            mask: debayer::green_mask(width + 1),
            rows: std::array::from_fn(|_| std::array::from_fn(|_| vec![0; width])),
            chroma: ChromaScratch::new(width),
        });
        Ok(Self {
            format,
            width,
            height,
            isa: Isa::detect(),
            bayer,
        })
    }

    /// The pixel format of the frames this converter accepts.
    pub fn format(&self) -> RawPixelFormat {
        self.format
    }

    /// Frame width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The sample range of the output, for the stream's VUI tag. Both the
    /// colour conversion and the Mono LUT are limited range.
    pub fn color_range(&self) -> ColorRange {
        match self.format {
            RawPixelFormat::Mono8 => mono::COLOR_RANGE,
            RawPixelFormat::BayerRG8 | RawPixelFormat::BayerBG8 => COLOR_RANGE,
        }
    }

    /// Use a specific kernel copy (tests compare them).
    #[cfg(test)]
    fn with_isa(mut self, isa: Isa) -> Self {
        self.isa = isa;
        self
    }

    /// Convert one raw frame: `height` rows of `width` bytes, `stride` bytes
    /// apart (`stride >= width`), into `out`.
    ///
    /// For the Bayer formats the result equals
    /// [`cv_bilinear`](crate::debayer::cv_bilinear) followed by
    /// [`bgr24_to_yuv420`]; for `Mono8` it is
    /// [`mono_to_yuv420`](crate::mono::mono_to_yuv420).
    pub fn convert(
        &mut self,
        raw: &[u8],
        stride: usize,
        out: &mut Yuv420Mut<'_>,
    ) -> Result<(), PixelError> {
        let (width, height) = (self.width, self.height);
        let Some(pattern) = BayerPattern::from_pixel_format(self.format) else {
            return mono::mono_to_yuv420(raw, stride, width, height, out);
        };
        check_plane(
            "bayer source",
            raw.len(),
            width,
            height,
            stride,
            (width, height),
        )?;
        if width <= 2 || height <= 2 {
            // OpenCV's demosaic gives an all-zero image for these sizes.
            return out.fill_black(width, height);
        }
        out.check(width, height)?;
        let scratch = self
            .bayer
            .as_mut()
            .expect("Bayer converters own Bayer scratch rows");
        match self.isa {
            Isa::Baseline => bayer_frame(raw, stride, width, height, pattern, scratch, out),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Isa::Avx2` only comes from `Isa::detect`, which checked the CPU.
            Isa::Avx2 => unsafe {
                bayer_frame_avx2(raw, stride, width, height, pattern, scratch, out);
            },
        }
        Ok(())
    }

    /// Write a placeholder (black) frame into `out`; the same bytes as
    /// converting an all-zero raw frame, for every pixel format.
    pub fn fill_black(&self, out: &mut Yuv420Mut<'_>) -> Result<(), PixelError> {
        out.fill_black(self.width, self.height)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde::Deserialize;

    use super::*;
    use crate::debayer::cv_bilinear;
    use crate::debayer::testutil::*;

    fn convert_packed(isa: Isa, bgr: &[u8], w: usize, h: usize, layout: ChromaLayout) -> Yuv420Buf {
        let mut buf = Yuv420Buf::new(w, h, layout).unwrap();
        bgr24_to_yuv420_with(isa, bgr, w * 3, w, h, &mut buf.as_mut()).unwrap();
        buf
    }

    fn convert_fused(
        isa: Isa,
        format: RawPixelFormat,
        raw: &[u8],
        w: usize,
        h: usize,
        layout: ChromaLayout,
    ) -> Yuv420Buf {
        let mut buf = Yuv420Buf::new(w, h, layout).unwrap();
        let mut converter = FrameConverter::new(format, w, h).unwrap().with_isa(isa);
        converter.convert(raw, w, &mut buf.as_mut()).unwrap();
        buf
    }

    #[derive(Debug, Deserialize)]
    struct CscCase {
        id: String,
        width: usize,
        height: usize,
        bgr_file: String,
        i420_file: String,
        i420_sha256: String,
    }

    #[derive(Debug, Deserialize)]
    struct CubeDigests {
        y_sha256: String,
        u_sha256: String,
        v_sha256: String,
    }

    #[derive(Debug, Deserialize)]
    struct CscConstants {
        shift: u32,
        y_from_bgr: [i32; 3],
        u_from_bgr: [i32; 3],
        v_from_bgr: [i32; 3],
        y_offset: i32,
        uv_offset: i32,
    }

    #[derive(Debug, Deserialize)]
    struct CscFile {
        constants: CscConstants,
        cube: CubeDigests,
        cases: Vec<CscCase>,
    }

    fn load_csc(dir: &Path) -> CscFile {
        let text = std::fs::read_to_string(dir.join("csc_cases.json")).expect("csc_cases.json");
        serde_json::from_str(&text).expect("parse csc_cases.json")
    }

    #[test]
    fn constants_equal_the_reference_implementation() {
        let c = load_csc(&fixture_dir()).constants;
        assert_eq!(c.shift, SHIFT);
        assert_eq!(c.y_from_bgr, Y_FROM_BGR);
        assert_eq!(c.u_from_bgr, U_FROM_BGR);
        assert_eq!(c.v_from_bgr, V_FROM_BGR);
        assert_eq!(c.y_offset, Y_OFFSET);
        assert_eq!(c.uv_offset, UV_OFFSET);
        assert_eq!(
            (y_of(0, 0, 0), u_of(0, 0, 0), v_of(0, 0, 0)),
            (BLACK_Y, BLACK_UV, BLACK_UV)
        );
        assert_eq!(
            (
                y_of(255, 255, 255),
                u_of(255, 255, 255),
                v_of(255, 255, 255)
            ),
            (235, 128, 128)
        );
        // The extremes of the limited range are reached and never exceeded.
        assert_eq!((u_of(255, 0, 0), v_of(0, 0, 255)), (240, 240));
        assert_eq!((u_of(0, 255, 255), v_of(255, 255, 0)), (16, 16));
    }

    /// The per-pixel formulas on all 2^24 colours, against digests of the
    /// reference implementation (which the generator checked against
    /// `cv2.cvtColor` for the same 2^24 colours). Index = `r << 16 | g << 8 | b`.
    #[test]
    fn per_pixel_formulas_match_the_reference_on_every_colour() {
        let cube = load_csc(&fixture_dir()).cube;
        let n = 1usize << 24;
        let (mut y, mut u, mut v) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
        for i in 0..n {
            let (r, g, b) = ((i >> 16) as u8, (i >> 8) as u8, i as u8);
            y[i] = y_of(b, g, r);
            u[i] = u_of(b, g, r);
            v[i] = v_of(b, g, r);
        }
        assert_eq!(sha256_hex(&[&y]), cube.y_sha256, "Y over the colour cube");
        assert_eq!(sha256_hex(&[&u]), cube.u_sha256, "U over the colour cube");
        assert_eq!(sha256_hex(&[&v]), cube.v_sha256, "V over the colour cube");
    }

    /// WP30 acceptance: the packed conversion equals the reference BT.601
    /// limited-range implementation on the committed BGR cases (random,
    /// extreme and odd-sized), in both layouts and every kernel copy.
    #[test]
    fn bgr24_to_yuv420_matches_reference_goldens() {
        let dir = fixture_dir();
        let cases = load_csc(&dir).cases;
        assert!(
            cases.len() >= 20,
            "expected at least 20 CSC cases, found {}",
            cases.len()
        );
        for case in &cases {
            let (shape, bgr) = read_npy_u8(&dir.join(&case.bgr_file));
            assert_eq!(
                shape,
                [case.height, case.width, 3],
                "{}: input shape",
                case.id
            );
            for isa in Isa::available() {
                for layout in [ChromaLayout::Planar, ChromaLayout::Nv12] {
                    let got = convert_packed(isa, &bgr, case.width, case.height, layout).to_i420();
                    assert_matches_golden(
                        &format!("{} {isa:?} {layout:?}", case.id),
                        &got,
                        &case.i420_sha256,
                        Some(&case.i420_file),
                        &dir,
                        case.width,
                    );
                }
            }
        }
    }

    /// WP30 acceptance: the fused conversion equals the reference pipeline
    /// `cv2 demosaic -> reference CSC` on every demosaic case, and equals the
    /// unfused Rust path.
    #[test]
    fn fused_conversion_matches_goldens_and_the_unfused_path() {
        let dir = fixture_dir();
        for case in &load_cases(&dir).cases {
            let raw = case.bayer(&dir);
            let (w, h) = (case.width, case.height);
            for (format, pattern) in [
                (RawPixelFormat::BayerRG8, BayerPattern::Rg),
                (RawPixelFormat::BayerBG8, BayerPattern::Bg),
            ] {
                let golden = case.golden(pattern);
                let mut bgr = vec![0u8; w * h * 3];
                cv_bilinear(&raw, w, w, h, pattern, &mut bgr).unwrap();
                let unfused = convert_packed(Isa::Baseline, &bgr, w, h, ChromaLayout::Planar);
                for isa in Isa::available() {
                    for layout in [ChromaLayout::Planar, ChromaLayout::Nv12] {
                        let what = format!("{} {format:?} {isa:?} {layout:?}", case.id);
                        let fused = convert_fused(isa, format, &raw, w, h, layout).to_i420();
                        assert!(
                            fused == unfused.to_i420(),
                            "{what}: fused differs from unfused"
                        );
                        assert_matches_golden(
                            &what,
                            &fused,
                            &golden.i420_sha256,
                            golden.i420_file.as_ref(),
                            &dir,
                            w,
                        );
                    }
                }
            }
        }
    }

    /// The real-frame half of the fused acceptance (see
    /// `debayer::tests::cv_bilinear_matches_cv2_on_real_frames`).
    #[test]
    #[ignore = "needs the real-frame set (PHI, not committed): set MCT_DEBAYER_REAL_DIR"]
    fn fused_conversion_matches_goldens_on_real_frames() {
        let dir = std::path::PathBuf::from(
            std::env::var("MCT_DEBAYER_REAL_DIR").expect("MCT_DEBAYER_REAL_DIR is not set"),
        );
        let cases = load_cases(&dir).cases;
        assert!(
            cases.len() >= 20,
            "expected at least 20 real frames, found {}",
            cases.len()
        );
        for case in &cases {
            let raw = case.bayer(&dir);
            for (format, pattern) in [
                (RawPixelFormat::BayerRG8, BayerPattern::Rg),
                (RawPixelFormat::BayerBG8, BayerPattern::Bg),
            ] {
                let golden = case.golden(pattern);
                for isa in Isa::available() {
                    let fused = convert_fused(
                        isa,
                        format,
                        &raw,
                        case.width,
                        case.height,
                        ChromaLayout::Planar,
                    );
                    assert_eq!(
                        sha256_hex(&[&fused.to_i420()]),
                        golden.i420_sha256,
                        "{} {format:?} {isa:?}",
                        case.id
                    );
                }
            }
        }
        println!(
            "real frames: {} cases, fused I420 equal to the reference",
            cases.len()
        );
    }

    /// Fused against unfused on every small geometry, including the
    /// degenerate ones and padded strides on both sides.
    #[test]
    fn fused_equals_unfused_on_all_small_sizes_with_padded_strides() {
        for h in 1..=9usize {
            for w in (1..=40usize).chain([63, 64, 65, 66, 67]) {
                let stride = w + (w + h) % 4;
                let raw = splitmix_bytes((h * 977 + w) as u64, stride * h);
                let (cw, ch) = chroma_dims(w, h);
                for pattern in [BayerPattern::Rg, BayerPattern::Bg] {
                    let format = match pattern {
                        BayerPattern::Rg => RawPixelFormat::BayerRG8,
                        BayerPattern::Bg => RawPixelFormat::BayerBG8,
                    };
                    let mut bgr = vec![0u8; w * h * 3];
                    cv_bilinear(&raw, stride, w, h, pattern, &mut bgr).unwrap();
                    let want = convert_packed(Isa::Baseline, &bgr, w, h, ChromaLayout::Planar);
                    for isa in Isa::available() {
                        // Padded destination planes; the padding must survive.
                        let (ys, cs) = (w + 3, cw + 5);
                        let mut y = vec![0xC3u8; ys * h];
                        let mut u = vec![0xC3u8; cs * ch];
                        let mut v = vec![0xC3u8; cs * ch];
                        let mut converter =
                            FrameConverter::new(format, w, h).unwrap().with_isa(isa);
                        let mut out = Yuv420Mut {
                            y: &mut y,
                            y_stride: ys,
                            chroma: ChromaMut::Planar {
                                u: &mut u,
                                v: &mut v,
                                stride: cs,
                            },
                        };
                        converter.convert(&raw, stride, &mut out).unwrap();
                        let mut got = Vec::new();
                        for row in y.chunks(ys) {
                            got.extend_from_slice(&row[..w]);
                            assert!(row[w..].iter().all(|&b| b == 0xC3), "{w}x{h}: y padding");
                        }
                        for plane in [&u, &v] {
                            for row in plane.chunks(cs) {
                                got.extend_from_slice(&row[..cw]);
                                assert!(row[cw..].iter().all(|&b| b == 0xC3), "{w}x{h}: c padding");
                            }
                        }
                        assert!(got == want.to_i420(), "{w}x{h} {pattern:?} {isa:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn nv12_holds_the_same_samples_as_planar() {
        let (w, h) = (21usize, 13usize);
        let bgr = splitmix_bytes(99, w * h * 3);
        let planar = convert_packed(Isa::detect(), &bgr, w, h, ChromaLayout::Planar);
        let nv12 = convert_packed(Isa::detect(), &bgr, w, h, ChromaLayout::Nv12);
        assert_eq!(planar.y(), nv12.y());
        assert_eq!(planar.to_i420(), nv12.to_i420());
        let (cw, ch) = chroma_dims(w, h);
        assert_eq!(nv12.c0.len(), 2 * cw * ch);
        assert_eq!(nv12.c0[0], planar.c0[0]);
        assert_eq!(nv12.c0[1], planar.c1[0]);
    }

    #[test]
    fn placeholder_frames_are_black_and_equal_a_converted_zero_frame() {
        for format in [
            RawPixelFormat::BayerRG8,
            RawPixelFormat::BayerBG8,
            RawPixelFormat::Mono8,
        ] {
            for (w, h) in [(16usize, 12usize), (7, 5), (2, 2)] {
                let zero = vec![0u8; w * h];
                let converted =
                    convert_fused(Isa::detect(), format, &zero, w, h, ChromaLayout::Nv12);
                let mut black = Yuv420Buf::new(w, h, ChromaLayout::Nv12).unwrap();
                black.y.fill(0);
                black.c0.fill(0);
                let converter = FrameConverter::new(format, w, h).unwrap();
                converter.fill_black(&mut black.as_mut()).unwrap();
                assert_eq!(black, converted, "{format:?} {w}x{h}");
                assert!(black.y().iter().all(|&y| y == BLACK_Y));
                assert!(black.c0.iter().all(|&c| c == BLACK_UV));
                assert_eq!(converter.color_range(), ColorRange::Limited);
            }
        }
        assert_eq!(COLOR_RANGE.ffmpeg_name(), "tv");
        assert_eq!(ColorRange::Full.ffmpeg_name(), "pc");
    }

    #[test]
    fn bad_geometry_is_reported_not_panicked() {
        let (w, h) = (10usize, 6usize);
        let raw = vec![0u8; w * h];
        let mut converter = FrameConverter::new(RawPixelFormat::BayerRG8, w, h).unwrap();
        let mut frame = Yuv420Buf::new(w, h, ChromaLayout::Planar).unwrap();
        assert_eq!(
            converter.convert(&raw[..59], w, &mut frame.as_mut()),
            Err(PixelError::BufferTooSmall {
                what: "bayer source",
                len: 59,
                need: 60
            })
        );
        assert_eq!(
            converter.convert(&raw, 9, &mut frame.as_mut()),
            Err(PixelError::StrideTooSmall {
                what: "bayer source",
                stride: 9,
                min: 10
            })
        );
        let (mut y, mut u, mut v) = (vec![0u8; 60], vec![0u8; 15], vec![0u8; 14]);
        let mut short_v = Yuv420Mut {
            y: &mut y,
            y_stride: w,
            chroma: ChromaMut::Planar {
                u: &mut u,
                v: &mut v,
                stride: 5,
            },
        };
        assert_eq!(
            converter.convert(&raw, w, &mut short_v),
            Err(PixelError::BufferTooSmall {
                what: "v plane",
                len: 14,
                need: 15
            })
        );
        let mut uv = vec![0u8; 30];
        let mut narrow = Yuv420Mut {
            y: &mut y,
            y_stride: w,
            chroma: ChromaMut::Nv12 {
                uv: &mut uv,
                stride: 9,
            },
        };
        assert_eq!(
            converter.convert(&raw, w, &mut narrow),
            Err(PixelError::StrideTooSmall {
                what: "uv plane",
                stride: 9,
                min: 10
            })
        );
        assert_eq!(
            bgr24_to_yuv420(&raw, 3 * w, w, h, &mut frame.as_mut()),
            Err(PixelError::BufferTooSmall {
                what: "bgr source",
                len: 60,
                need: 180
            })
        );
        assert!(matches!(
            FrameConverter::new(RawPixelFormat::BayerRG8, usize::MAX, 2),
            Err(PixelError::DimensionsTooLarge { .. })
        ));
        // Empty frames are accepted and write nothing.
        let mut empty = Yuv420Buf::new(0, 0, ChromaLayout::Planar).unwrap();
        let mut zero = FrameConverter::new(RawPixelFormat::BayerBG8, 0, 0).unwrap();
        assert_eq!(zero.convert(&[], 0, &mut empty.as_mut()), Ok(()));
    }

    /// WP30 throughput acceptance: fused demosaic + CSC of a 2048x1536 frame
    /// in at most 3 ms on one P-core, single thread. Run in release mode:
    ///
    /// ```text
    /// cargo test -p encoder --release -- --ignored throughput_fused_3mp --nocapture
    /// ```
    ///
    /// `MCT_BENCH_CPU` pins the thread (default 10, the first core of the enc
    /// set); `MCT_BENCH_BUDGET_MS` overrides the 3 ms limit on the median.
    #[test]
    #[ignore = "throughput measurement: run with --release on an otherwise idle P-core"]
    fn throughput_fused_3mp() {
        let (w, h) = (2048usize, 1536usize);
        let cpu: usize = std::env::var("MCT_BENCH_CPU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        let budget_ms: f64 = std::env::var("MCT_BENCH_BUDGET_MS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3.0);
        let pinned = pin_to_cpu(cpu);
        // Eight distinct source frames (25 MB) so that the source is not served
        // from the L2 cache, as in a recording.
        let sources: Vec<Vec<u8>> = (0..8)
            .map(|i| splitmix_bytes(1000 + i as u64, w * h))
            .collect();
        let configs = [
            (
                "BayerRG8 -> NV12",
                RawPixelFormat::BayerRG8,
                ChromaLayout::Nv12,
            ),
            (
                "BayerRG8 -> I420",
                RawPixelFormat::BayerRG8,
                ChromaLayout::Planar,
            ),
            (
                "BayerBG8 -> NV12",
                RawPixelFormat::BayerBG8,
                ChromaLayout::Nv12,
            ),
            (
                "BayerBG8 -> I420",
                RawPixelFormat::BayerBG8,
                ChromaLayout::Planar,
            ),
            (
                "Mono8    -> I420",
                RawPixelFormat::Mono8,
                ChromaLayout::Planar,
            ),
        ];
        let best = Isa::detect();
        let mut over_budget = Vec::new();
        for isa in Isa::available() {
            for (name, format, layout) in configs {
                let mut frame = Yuv420Buf::new(w, h, layout).unwrap();
                let mut converter = FrameConverter::new(format, w, h).unwrap().with_isa(isa);
                let mut times_ms = Vec::with_capacity(300);
                for i in 0..320 {
                    let start = std::time::Instant::now();
                    converter
                        .convert(&sources[i % sources.len()], w, &mut frame.as_mut())
                        .unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1e3;
                    if i >= 20 {
                        times_ms.push(elapsed);
                    }
                    std::hint::black_box(frame.y()[i]);
                }
                times_ms.sort_by(f64::total_cmp);
                let pick = |q: f64| times_ms[((times_ms.len() - 1) as f64 * q) as usize];
                let median = pick(0.5);
                println!(
                    "{name} [{isa:?}]: min {:.3} ms, median {median:.3} ms, p95 {:.3} ms, \
                     max {:.3} ms; 12 lanes at 29.08 fps = {:.2} cores",
                    pick(0.0),
                    pick(0.95),
                    pick(1.0),
                    median * 1e-3 * 29.08 * 12.0,
                );
                // The budget applies to the kernel copy the recorder would use.
                if isa == best && median > budget_ms {
                    over_budget.push(format!("{name}: median {median:.3} ms"));
                }
            }
        }
        println!(
            "{w}x{h}, 300 frames per row after 20 warm-up, cpu {cpu} (pinned: {pinned}), \
             selected kernel {best:?}, budget {budget_ms} ms on the median"
        );
        if cfg!(debug_assertions) {
            panic!("throughput must be measured with --release");
        }
        assert!(
            over_budget.is_empty(),
            "over the {budget_ms} ms budget: {over_budget:?}"
        );
    }

    /// Pin the calling thread to one CPU; `false` if the kernel refuses.
    fn pin_to_cpu(cpu: usize) -> bool {
        // SAFETY: `set` is a plain bitmask initialised by CPU_ZERO/CPU_SET, and
        // sched_setaffinity only reads it; pid 0 is the calling thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }
}
