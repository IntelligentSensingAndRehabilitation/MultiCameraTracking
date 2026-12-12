//! Bilinear demosaic, a bit-exact port of OpenCV's `cv2.cvtColor` for the two
//! Bayer codes the Python recorder uses (plan §6.4 "Pixel path", WP30).
//!
//! | Camera `PixelFormat` | Python (`flir_recording_api.py:528-531`) | cv2 code |
//! |---|---|---|
//! | `BayerRG8` | `cv2.COLOR_BAYER_RG2RGB` | 46 |
//! | `BayerBG8` | `cv2.COLOR_BAYER_BG2RGB` | 48 |
//!
//! Python hands the 3-channel result to `cv2.VideoWriter`, which reads it as
//! BGR. With OpenCV's (shifted) Bayer naming the two codes do produce true
//! B, G, R for the two sensor layouts, so everywhere in this crate channel 0 is
//! blue, channel 1 green and channel 2 red.
//!
//! # The algorithm (OpenCV `Bayer2RGB_`, 8-bit, 3 channels)
//!
//! For an interior pixel `(x, y)` (`1 <= x <= w-2`, `1 <= y <= h-2`), with `s`
//! the raw mosaic:
//!
//! * `x + y` odd (a green site):
//!   `G = s[y][x]`,
//!   `P = (s[y-1][x] + s[y+1][x] + 1) >> 1` (vertical neighbours),
//!   `Q = (s[y][x-1] + s[y][x+1] + 1) >> 1` (horizontal neighbours).
//! * `x + y` even (a red or blue site):
//!   `Q = s[y][x]`,
//!   `G = (s[y-1][x] + s[y+1][x] + s[y][x-1] + s[y][x+1] + 2) >> 2`,
//!   `P = (s[y-1][x-1] + s[y-1][x+1] + s[y+1][x-1] + s[y+1][x+1] + 2) >> 2`.
//!
//! `Q` is the colour of the non-green sites of row `y` and `P` the other
//! non-green colour. Which of them is channel 0 alternates with the row and
//! depends on the code: for code 46 `P` is channel 0 on even rows, for code 48
//! on odd rows (`BayerPattern::p_is_channel0`).
//!
//! Borders are replicated, not interpolated: column 0 copies column 1, column
//! `w-1` copies column `w-2`, then row 0 copies row 1 and row `h-1` copies row
//! `h-2`. A frame with `w <= 2` or `h <= 2` is all zeros.
//!
//! OpenCV's SIMD paths give the same bytes as its scalar code; the port is
//! verified against goldens produced by `cv2.cvtColor` itself
//! (`rust_acquisition/oracle/gen_debayer.py`, `fixtures/debayer/`), on sizes
//! that cross every vector-width boundary.
//!
//! # Performance
//!
//! The row kernel is branch-free scalar code written so that LLVM vectorises
//! it. It is compiled twice, once for the build's baseline target and once with
//! AVX2 enabled, and the AVX2 copy is selected at run time when the CPU has it
//! (`Isa::detect`). Both copies come from the same source, so they cannot
//! differ in results; a test checks it anyway. The hot path of a recording does
//! not go through [`cv_bilinear`] but through the fused demosaic + colour
//! conversion in [`crate::csc::FrameConverter`], which uses the same kernel.

use crate::sink::RawPixelFormat;

/// Errors of the pixel conversion functions in [`crate::debayer`],
/// [`crate::csc`] and [`crate::mono`]. All of them are caller mistakes about
/// geometry or buffer sizes; no conversion can fail on pixel content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelError {
    /// A stride is smaller than the number of bytes one row needs.
    StrideTooSmall {
        /// Which buffer the stride belongs to.
        what: &'static str,
        /// The stride given.
        stride: usize,
        /// The smallest valid stride.
        min: usize,
    },
    /// A buffer is shorter than the geometry requires.
    BufferTooSmall {
        /// Which buffer is too short.
        what: &'static str,
        /// Its length.
        len: usize,
        /// The length the geometry requires.
        need: usize,
    },
    /// `width * height` (times the channel count) does not fit in `usize`.
    DimensionsTooLarge {
        /// Frame width in pixels.
        width: usize,
        /// Frame height in pixels.
        height: usize,
    },
}

impl std::fmt::Display for PixelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::StrideTooSmall { what, stride, min } => {
                write!(
                    f,
                    "{what}: stride {stride} is smaller than the row length {min}"
                )
            }
            Self::BufferTooSmall { what, len, need } => {
                write!(
                    f,
                    "{what}: buffer holds {len} bytes, the geometry needs {need}"
                )
            }
            Self::DimensionsTooLarge { width, height } => {
                write!(
                    f,
                    "frame dimensions {width}x{height} overflow the address space"
                )
            }
        }
    }
}

impl std::error::Error for PixelError {}

/// Bytes a plane of `rows` rows needs when every row holds `row_len` used
/// bytes and rows are `stride` apart: the last row does not need its padding.
/// Returns 0 for an empty plane.
pub(crate) fn plane_len(
    row_len: usize,
    rows: usize,
    stride: usize,
    width: usize,
    height: usize,
) -> Result<usize, PixelError> {
    if rows == 0 || row_len == 0 {
        return Ok(0);
    }
    stride
        .checked_mul(rows - 1)
        .and_then(|n| n.checked_add(row_len))
        .ok_or(PixelError::DimensionsTooLarge { width, height })
}

/// Check one plane: `stride >= row_len` and `len` covers `rows` rows.
pub(crate) fn check_plane(
    what: &'static str,
    len: usize,
    row_len: usize,
    rows: usize,
    stride: usize,
    (width, height): (usize, usize),
) -> Result<(), PixelError> {
    if rows == 0 || row_len == 0 {
        return Ok(());
    }
    if stride < row_len {
        return Err(PixelError::StrideTooSmall {
            what,
            stride,
            min: row_len,
        });
    }
    let need = plane_len(row_len, rows, stride, width, height)?;
    if len < need {
        return Err(PixelError::BufferTooSmall { what, len, need });
    }
    Ok(())
}

/// The two colour filter layouts the recorder accepts, named after the camera
/// `PixelFormat` (GenICam naming: the first two pixels of the first row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BayerPattern {
    /// `BayerRG8` (R G / G B). Python: `cv2.COLOR_BAYER_RG2RGB`, code 46.
    Rg,
    /// `BayerBG8` (B G / G R). Python: `cv2.COLOR_BAYER_BG2RGB`, code 48.
    Bg,
}

impl BayerPattern {
    /// The pattern of a camera pixel format; `None` for `Mono8`.
    pub const fn from_pixel_format(format: RawPixelFormat) -> Option<Self> {
        match format {
            RawPixelFormat::BayerRG8 => Some(Self::Rg),
            RawPixelFormat::BayerBG8 => Some(Self::Bg),
            RawPixelFormat::Mono8 => None,
        }
    }

    /// The `cv2.cvtColor` conversion code Python uses for this pattern.
    pub const fn cv2_code(self) -> i32 {
        match self {
            Self::Rg => 46,
            Self::Bg => 48,
        }
    }

    /// Whether the `P` value of row `y` (module docs) is output channel 0
    /// (blue); otherwise it is channel 2 and `Q` is channel 0.
    #[inline(always)]
    pub(crate) const fn p_is_channel0(self, y: usize) -> bool {
        matches!(self, Self::Rg) ^ (y & 1 == 1)
    }
}

/// The instruction set a kernel copy was compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Isa {
    /// The build's baseline target features.
    Baseline,
    /// AVX2 (x86-64 only), selected when the CPU reports it.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Isa {
    /// The best kernel copy this CPU can run.
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        Self::Baseline
    }

    /// Every kernel copy this CPU can run (tests compare them).
    #[cfg(test)]
    pub(crate) fn available() -> Vec<Self> {
        let mut all = vec![Self::Baseline];
        if Self::detect() != Self::Baseline {
            all.push(Self::detect());
        }
        all
    }
}

/// A row of alternating `0xFF, 0x00, ...` bytes, long enough to mask the
/// interior of a `width`-pixel row at either phase.
pub(crate) fn green_mask(width: usize) -> Vec<u8> {
    (0..width)
        .map(|i| if i & 1 == 0 { 0xFF } else { 0x00 })
        .collect()
}

/// The interpolation of the interior pixels of one row.
///
/// `above`, `mid` and `below` are the raw rows `y-1`, `y`, `y+1` (at least
/// `n + 2` bytes each); `p`, `g`, `q` receive the `n = w - 2` interior values,
/// i.e. index `i` is pixel `x = i + 1`. `mask[i]` is `0xFF` where pixel `i + 1`
/// is a green site and `0x00` elsewhere.
///
/// All four interpolants are computed for every pixel and selected with the
/// mask, which keeps the loop free of branches and of strided stores so that
/// it vectorises.
#[inline(always)]
fn interior_kernel(
    above: &[u8],
    mid: &[u8],
    below: &[u8],
    mask: &[u8],
    p: &mut [u8],
    g: &mut [u8],
    q: &mut [u8],
) {
    let n = p.len();
    let (a0, a1, a2) = (&above[..n], &above[1..n + 1], &above[2..n + 2]);
    let (m0, m1, m2) = (&mid[..n], &mid[1..n + 1], &mid[2..n + 2]);
    let (c0, c1, c2) = (&below[..n], &below[1..n + 1], &below[2..n + 2]);
    let mask = &mask[..n];
    let g = &mut g[..n];
    let q = &mut q[..n];
    for i in 0..n {
        let (up, down) = (u16::from(a1[i]), u16::from(c1[i]));
        let (left, right) = (u16::from(m0[i]), u16::from(m2[i]));
        let own = m1[i];
        let vert = ((up + down + 1) >> 1) as u8;
        let horz = ((left + right + 1) >> 1) as u8;
        let cross = ((up + down + left + right + 2) >> 2) as u8;
        let diag = ((u16::from(a0[i]) + u16::from(a2[i]) + u16::from(c0[i]) + u16::from(c2[i]) + 2)
            >> 2) as u8;
        let k = mask[i];
        p[i] = (vert & k) | (diag & !k);
        g[i] = (own & k) | (cross & !k);
        q[i] = (horz & k) | (own & !k);
    }
}

/// Demosaic row `y` (`1 <= y <= h-2`) into three planar rows of `w` bytes
/// (`planes[0]` blue, `[1]` green, `[2]` red), including the two replicated
/// border columns. `w >= 3`. `mask` is [`green_mask`] for at least `w` pixels.
#[inline(always)]
pub(crate) fn planar_row(
    above: &[u8],
    mid: &[u8],
    below: &[u8],
    y: usize,
    pattern: BayerPattern,
    mask: &[u8],
    planes: [&mut [u8]; 3],
) {
    let [c0, c1, c2] = planes;
    let w = c1.len();
    debug_assert!(w >= 3 && c0.len() == w && c2.len() == w);
    let (p, q) = if pattern.p_is_channel0(y) {
        (c0, c2)
    } else {
        (c2, c0)
    };
    // Pixel x = i + 1 is a green site iff x + y is odd, i.e. iff i + y is even.
    interior_kernel(
        &above[..w],
        &mid[..w],
        &below[..w],
        &mask[y & 1..],
        &mut p[1..w - 1],
        &mut c1[1..w - 1],
        &mut q[1..w - 1],
    );
    for plane in [p, c1, q] {
        plane[0] = plane[1];
        plane[w - 1] = plane[w - 2];
    }
}

/// Interleave three planar rows into packed 3-byte pixels.
#[inline(always)]
fn interleave3(c0: &[u8], c1: &[u8], c2: &[u8], packed: &mut [u8]) {
    let n = c0.len();
    let (c1, c2) = (&c1[..n], &c2[..n]);
    for (i, px) in packed[..3 * n]
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        px[0] = c0[i];
        px[1] = c1[i];
        px[2] = c2[i];
    }
}

/// The frame loop of [`cv_bilinear`]; `width >= 3`, `height >= 3`, buffers
/// already checked.
#[inline(always)]
fn packed_frame(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    dst: &mut [u8],
) {
    let mask = green_mask(width);
    let mut scratch = vec![0u8; 3 * width];
    let row_bytes = 3 * width;
    for y in 1..height - 1 {
        let (c0, rest) = scratch.split_at_mut(width);
        let (c1, c2) = rest.split_at_mut(width);
        planar_row(
            &src[(y - 1) * stride..],
            &src[y * stride..],
            &src[(y + 1) * stride..],
            y,
            pattern,
            &mask,
            [&mut *c0, &mut *c1, &mut *c2],
        );
        interleave3(c0, c1, c2, &mut dst[y * row_bytes..(y + 1) * row_bytes]);
    }
    dst.copy_within(row_bytes..2 * row_bytes, 0);
    dst.copy_within(
        (height - 2) * row_bytes..(height - 1) * row_bytes,
        (height - 1) * row_bytes,
    );
}

/// [`packed_frame`] compiled with AVX2 enabled.
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_frame_avx2(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    dst: &mut [u8],
) {
    packed_frame(src, stride, width, height, pattern, dst);
}

/// Demosaic one raw Bayer frame into packed 3-byte pixels, bit-exact with
/// `cv2.cvtColor(raw, pattern.cv2_code())`.
///
/// * `src` holds `height` rows of `width` bytes, `stride` bytes apart
///   (`stride >= width`; the last row needs no padding).
/// * `dst` receives `width * height * 3` bytes without row padding, channel
///   order blue, green, red (the array Python passes to `cv2.VideoWriter`).
///
/// Frames with `width <= 2` or `height <= 2` come out all zero, as in OpenCV.
/// This function allocates two small row buffers per call; the recording path
/// uses [`crate::csc::FrameConverter`] instead, which allocates nothing.
pub fn cv_bilinear(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    dst: &mut [u8],
) -> Result<(), PixelError> {
    cv_bilinear_with(Isa::detect(), src, stride, width, height, pattern, dst)
}

/// [`cv_bilinear`] with an explicit kernel copy.
pub(crate) fn cv_bilinear_with(
    isa: Isa,
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    dst: &mut [u8],
) -> Result<(), PixelError> {
    let dims = (width, height);
    check_plane("bayer source", src.len(), width, height, stride, dims)?;
    let need = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or(PixelError::DimensionsTooLarge { width, height })?;
    if dst.len() < need {
        return Err(PixelError::BufferTooSmall {
            what: "bgr destination",
            len: dst.len(),
            need,
        });
    }
    let dst = &mut dst[..need];
    if width <= 2 || height <= 2 {
        dst.fill(0);
        return Ok(());
    }
    match isa {
        Isa::Baseline => packed_frame(src, stride, width, height, pattern, dst),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `Isa::Avx2` is only ever produced by `Isa::detect`, which
        // checked that the CPU supports AVX2.
        Isa::Avx2 => unsafe { packed_frame_avx2(src, stride, width, height, pattern, dst) },
    }
    Ok(())
}

/// Shared helpers of the WP30 tests: fixture access, SHA-256 and the
/// deterministic byte generator of `oracle/gen_debayer.py`.
#[cfg(test)]
pub(crate) mod testutil {
    use std::path::{Path, PathBuf};

    use serde::Deserialize;

    /// `rust_acquisition/fixtures/debayer`.
    pub(crate) fn fixture_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/debayer")
    }

    /// SHA-256 (FIPS 180-4) as lowercase hex. The crate has no hashing
    /// dependency, and the large goldens are stored as digests.
    pub(crate) fn sha256_hex(parts: &[&[u8]]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        fn compress(h: &mut [u32; 8], block: &[u8]) {
            let mut w = [0u32; 64];
            for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
                w[i] = u32::from_be_bytes(*c);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ (!e & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (s, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *s = s.wrapping_add(v);
            }
        }
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut pending: Vec<u8> = Vec::with_capacity(128);
        let mut total: u64 = 0;
        for part in parts {
            total += part.len() as u64;
            let mut rest: &[u8] = part;
            if !pending.is_empty() {
                let take = (64 - pending.len()).min(rest.len());
                pending.extend_from_slice(&rest[..take]);
                rest = &rest[take..];
                if pending.len() == 64 {
                    compress(&mut h, &pending);
                    pending.clear();
                }
            }
            let (blocks, remainder) = rest.as_chunks::<64>();
            for block in blocks {
                compress(&mut h, block);
            }
            pending.extend_from_slice(remainder);
        }
        pending.push(0x80);
        while pending.len() % 64 != 56 {
            pending.push(0);
        }
        pending.extend_from_slice(&(total * 8).to_be_bytes());
        for block in pending.as_chunks::<64>().0 {
            compress(&mut h, block);
        }
        h.iter().map(|v| format!("{v:08x}")).collect()
    }

    /// `n` bytes of the generator documented in `fixtures/debayer/README.md`:
    /// SplitMix64 outputs, each contributing 8 bytes little-endian.
    pub(crate) fn splitmix_bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n + 8);
        let mut state = seed;
        while out.len() < n {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.extend_from_slice(&z.to_le_bytes());
        }
        out.truncate(n);
        out
    }

    /// The pixel content of a generated case (`content` in `cases.json`).
    pub(crate) fn generated_content(content: &str, seed: u64, n: usize) -> Vec<u8> {
        let mut bytes = splitmix_bytes(seed, n);
        match content {
            "uniform" => {}
            "extremes" => {
                for b in &mut bytes {
                    *b = if *b & 0x80 != 0 { 255 } else { 0 };
                }
            }
            "high" => {
                for b in &mut bytes {
                    *b |= 0xFC;
                }
            }
            other => panic!("unknown generated content kind {other:?}"),
        }
        bytes
    }

    /// Read a C-ordered `uint8` `.npy` (format 1.0/2.0) and return its shape
    /// and data.
    pub(crate) fn read_npy_u8(path: &Path) -> (Vec<usize>, Vec<u8>) {
        let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(
            &raw[..6],
            b"\x93NUMPY",
            "{}: not an npy file",
            path.display()
        );
        let (header_len, start) = match raw[6] {
            1 => (usize::from(u16::from_le_bytes([raw[8], raw[9]])), 10),
            2 | 3 => (
                u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
                12,
            ),
            v => panic!("{}: unsupported npy version {v}", path.display()),
        };
        let header = std::str::from_utf8(&raw[start..start + header_len]).expect("npy header");
        assert!(
            header.contains("'descr': '|u1'"),
            "{}: not uint8: {header}",
            path.display()
        );
        assert!(
            header.contains("'fortran_order': False"),
            "{}: {header}",
            path.display()
        );
        let open = header.find("'shape': (").expect("npy shape") + "'shape': (".len();
        let close = open + header[open..].find(')').expect("npy shape end");
        let shape: Vec<usize> = header[open..close]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().expect("npy dimension"))
            .collect();
        let data = raw[start + header_len..].to_vec();
        assert_eq!(
            data.len(),
            shape.iter().product::<usize>(),
            "{}: size",
            path.display()
        );
        (shape, data)
    }

    /// The golden outputs of one cv2 code for one case.
    #[derive(Debug, Deserialize)]
    pub(crate) struct CodeGolden {
        /// SHA-256 of the packed `cv2.cvtColor` output (`h * w * 3` bytes).
        pub bgr_sha256: String,
        /// SHA-256 of the reference I420 frame (Y, then U, then V, no padding).
        pub i420_sha256: String,
        /// The packed output as `.npy`, relative to the case file (stored cases).
        pub bgr_file: Option<String>,
        /// The I420 frame as `.npy` (stored cases).
        pub i420_file: Option<String>,
    }

    /// One demosaic case of `cases.json`.
    #[derive(Debug, Deserialize)]
    pub(crate) struct BayerCase {
        pub id: String,
        pub width: usize,
        pub height: usize,
        /// `stored` (the input is a `.npy` file) or `generated` (from `seed`).
        pub input: String,
        pub content: String,
        pub seed: Option<String>,
        pub bayer_file: Option<String>,
        pub bayer_sha256: String,
        pub cv46: CodeGolden,
        pub cv48: CodeGolden,
    }

    /// The case list written by `gen_debayer.py` (`cases.json`, or the
    /// `cases.json` of a real-frame directory).
    #[derive(Debug, Deserialize)]
    pub(crate) struct CaseFile {
        pub cases: Vec<BayerCase>,
    }

    pub(crate) fn load_cases(dir: &Path) -> CaseFile {
        let path = dir.join("cases.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
    }

    impl BayerCase {
        /// The raw mosaic (`width * height` bytes), verified against its digest.
        pub(crate) fn bayer(&self, dir: &Path) -> Vec<u8> {
            let n = self.width * self.height;
            let data = match self.input.as_str() {
                "stored" => {
                    let file = self
                        .bayer_file
                        .as_ref()
                        .expect("stored case has bayer_file");
                    let (shape, data) = read_npy_u8(&dir.join(file));
                    assert_eq!(shape, [self.height, self.width], "{}: input shape", self.id);
                    data
                }
                "generated" => {
                    let seed = self.seed.as_ref().expect("generated case has a seed");
                    let seed = u64::from_str_radix(seed, 16).expect("hex seed");
                    generated_content(&self.content, seed, n)
                }
                other => panic!("{}: unknown input kind {other:?}", self.id),
            };
            assert_eq!(
                sha256_hex(&[&data]),
                self.bayer_sha256,
                "{}: input digest",
                self.id
            );
            data
        }

        pub(crate) fn golden(&self, pattern: super::BayerPattern) -> &CodeGolden {
            match pattern {
                super::BayerPattern::Rg => &self.cv46,
                super::BayerPattern::Bg => &self.cv48,
            }
        }
    }

    /// Compare `got` with a golden: byte by byte when the golden is stored
    /// (reporting the first difference), always by digest.
    pub(crate) fn assert_matches_golden(
        what: &str,
        got: &[u8],
        sha256: &str,
        file: Option<&String>,
        dir: &Path,
        row_len: usize,
    ) {
        if let Some(file) = file {
            let (_, want) = read_npy_u8(&dir.join(file));
            assert_eq!(got.len(), want.len(), "{what}: length");
            if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
                panic!(
                    "{what}: first difference at byte {i} (row {}, offset {}): got {}, golden {}",
                    i / row_len.max(1),
                    i % row_len.max(1),
                    got[i],
                    want[i]
                );
            }
        }
        assert_eq!(sha256_hex(&[got]), sha256, "{what}: digest");
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(&[b""]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&[b"a", b"bc"]),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let million = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&[&million[..333_333], &million[333_333..]]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn patterns_map_to_the_python_codes() {
        assert_eq!(
            BayerPattern::from_pixel_format(RawPixelFormat::BayerRG8),
            Some(BayerPattern::Rg)
        );
        assert_eq!(
            BayerPattern::from_pixel_format(RawPixelFormat::BayerBG8),
            Some(BayerPattern::Bg)
        );
        assert_eq!(BayerPattern::from_pixel_format(RawPixelFormat::Mono8), None);
        assert_eq!(BayerPattern::Rg.cv2_code(), 46);
        assert_eq!(BayerPattern::Bg.cv2_code(), 48);
    }

    /// WP30 acceptance: bit-exact against `cv2.cvtColor` codes 46 and 48 on
    /// the 50 committed random cases (odd and even sizes, degenerate sizes,
    /// borders), with every kernel copy this CPU can run.
    #[test]
    fn cv_bilinear_matches_cv2_goldens() {
        let dir = fixture_dir();
        let cases = load_cases(&dir).cases;
        assert!(
            cases.len() >= 50,
            "expected at least 50 random cases, found {}",
            cases.len()
        );
        let mut checked = 0;
        for case in &cases {
            let bayer = case.bayer(&dir);
            for pattern in [BayerPattern::Rg, BayerPattern::Bg] {
                let golden = case.golden(pattern);
                for isa in Isa::available() {
                    let mut bgr = vec![0xA5u8; case.width * case.height * 3];
                    cv_bilinear_with(
                        isa,
                        &bayer,
                        case.width,
                        case.width,
                        case.height,
                        pattern,
                        &mut bgr,
                    )
                    .unwrap();
                    assert_matches_golden(
                        &format!("{} code {} {isa:?}", case.id, pattern.cv2_code()),
                        &bgr,
                        &golden.bgr_sha256,
                        golden.bgr_file.as_ref(),
                        &dir,
                        case.width * 3,
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 100);
    }

    /// The fixture set must contain what the acceptance row asks for.
    #[test]
    fn fixture_set_covers_odd_even_degenerate_and_camera_sizes() {
        let cases = load_cases(&fixture_dir()).cases;
        let has = |w: usize, h: usize| cases.iter().any(|c| c.width == w && c.height == h);
        assert!(has(2048, 1536) && has(1024, 768), "camera geometries");
        assert!(cases
            .iter()
            .any(|c| c.width % 2 == 1 && c.height % 2 == 1 && c.width > 1000));
        assert!(cases.iter().any(|c| c.width % 2 == 1 && c.height % 2 == 0));
        assert!(cases.iter().any(|c| c.width % 2 == 0 && c.height % 2 == 1));
        assert!(
            cases.iter().any(|c| c.width <= 2 || c.height <= 2),
            "degenerate sizes"
        );
        assert!(
            cases.iter().any(|c| c.width == 3 && c.height == 3),
            "smallest interpolated size"
        );
    }

    /// WP30 acceptance, real frames: 20 frames derived from recorded video.
    /// They are PHI and are never committed; `gen_debayer.py --real-out`
    /// writes them under `/data/rust-acq-test/` and this test reads the
    /// directory named by `MCT_DEBAYER_REAL_DIR`.
    #[test]
    #[ignore = "needs the real-frame set (PHI, not committed): set MCT_DEBAYER_REAL_DIR"]
    fn cv_bilinear_matches_cv2_on_real_frames() {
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
            let bayer = case.bayer(&dir);
            for pattern in [BayerPattern::Rg, BayerPattern::Bg] {
                let golden = case.golden(pattern);
                for isa in Isa::available() {
                    let mut bgr = vec![0u8; case.width * case.height * 3];
                    cv_bilinear_with(
                        isa,
                        &bayer,
                        case.width,
                        case.width,
                        case.height,
                        pattern,
                        &mut bgr,
                    )
                    .unwrap();
                    assert_matches_golden(
                        &format!("{} code {} {isa:?}", case.id, pattern.cv2_code()),
                        &bgr,
                        &golden.bgr_sha256,
                        golden.bgr_file.as_ref(),
                        &dir,
                        case.width * 3,
                    );
                }
            }
        }
        println!(
            "real frames: {} cases bit-exact for codes 46 and 48",
            cases.len()
        );
    }

    /// A straightforward per-pixel transcription of the module docs, used to
    /// cross-check the vectorised kernel on sizes the fixtures do not hold.
    fn model(src: &[u8], stride: usize, w: usize, h: usize, pattern: BayerPattern) -> Vec<u8> {
        let mut dst = vec![0u8; w * h * 3];
        if w <= 2 || h <= 2 {
            return dst;
        }
        let s = |x: usize, y: usize| u32::from(src[y * stride + x]);
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let (p, g, q) = if (x + y) % 2 == 1 {
                    (
                        (s(x, y - 1) + s(x, y + 1) + 1) >> 1,
                        s(x, y),
                        (s(x - 1, y) + s(x + 1, y) + 1) >> 1,
                    )
                } else {
                    (
                        (s(x - 1, y - 1) + s(x + 1, y - 1) + s(x - 1, y + 1) + s(x + 1, y + 1) + 2)
                            >> 2,
                        (s(x, y - 1) + s(x, y + 1) + s(x - 1, y) + s(x + 1, y) + 2) >> 2,
                        s(x, y),
                    )
                };
                let (c0, c2) = if pattern.p_is_channel0(y) {
                    (p, q)
                } else {
                    (q, p)
                };
                dst[(y * w + x) * 3..][..3].copy_from_slice(&[c0 as u8, g as u8, c2 as u8]);
            }
            dst.copy_within((y * w + 1) * 3..(y * w + 2) * 3, y * w * 3);
            dst.copy_within(
                (y * w + w - 2) * 3..(y * w + w - 1) * 3,
                (y * w + w - 1) * 3,
            );
        }
        dst.copy_within(w * 3..2 * w * 3, 0);
        dst.copy_within((h - 2) * w * 3..(h - 1) * w * 3, (h - 1) * w * 3);
        dst
    }

    #[test]
    fn kernel_copies_agree_with_the_per_pixel_model_on_all_small_sizes() {
        for h in 1..=9usize {
            for w in (1..=70usize).chain([95, 96, 97, 127, 128, 129, 130]) {
                let stride = w + (w * 7 + h) % 5;
                let src = splitmix_bytes((w * 1000 + h) as u64, stride * h);
                for pattern in [BayerPattern::Rg, BayerPattern::Bg] {
                    let want = model(&src, stride, w, h, pattern);
                    for isa in Isa::available() {
                        let mut got = vec![0x5Au8; w * h * 3];
                        cv_bilinear_with(isa, &src, stride, w, h, pattern, &mut got).unwrap();
                        assert_eq!(got, want, "{w}x{h} stride {stride} {pattern:?} {isa:?}");
                    }
                }
            }
        }
    }

    /// Colour identity: on true RGGB data a red-only scene comes out with
    /// channel 2 dominant, i.e. the output really is B, G, R.
    #[test]
    fn output_channel_order_is_blue_green_red() {
        let (w, h) = (8usize, 8usize);
        // BayerRG8: red at (even x, even y). BayerBG8: red at (odd x, odd y).
        for (pattern, red_parity) in [(BayerPattern::Rg, 0usize), (BayerPattern::Bg, 1)] {
            let mut raw = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    if x % 2 == red_parity && y % 2 == red_parity {
                        raw[y * w + x] = 200;
                    }
                }
            }
            let mut bgr = vec![0u8; w * h * 3];
            cv_bilinear(&raw, w, w, h, pattern, &mut bgr).unwrap();
            for px in bgr.as_chunks::<3>().0 {
                assert_eq!(
                    (px[0], px[1]),
                    (0, 0),
                    "{pattern:?}: blue and green stay zero"
                );
                assert!(
                    px[2] >= 50,
                    "{pattern:?}: red channel carries the signal, got {}",
                    px[2]
                );
            }
        }
    }

    #[test]
    fn padded_source_rows_are_ignored_and_extra_destination_is_untouched() {
        let (w, h, stride) = (37usize, 11usize, 64usize);
        let tight = splitmix_bytes(7, w * h);
        let mut padded = vec![0xEEu8; stride * (h - 1) + w];
        for y in 0..h {
            padded[y * stride..y * stride + w].copy_from_slice(&tight[y * w..(y + 1) * w]);
        }
        let mut a = vec![0u8; w * h * 3];
        let mut b = vec![0x77u8; w * h * 3 + 5];
        cv_bilinear(&tight, w, w, h, BayerPattern::Rg, &mut a).unwrap();
        cv_bilinear(&padded, stride, w, h, BayerPattern::Rg, &mut b).unwrap();
        assert_eq!(a, b[..w * h * 3]);
        assert_eq!(&b[w * h * 3..], [0x77; 5]);
    }

    #[test]
    fn bad_geometry_is_reported_not_panicked() {
        let src = vec![0u8; 100];
        let mut dst = vec![0u8; 300];
        assert_eq!(
            cv_bilinear(&src, 9, 10, 10, BayerPattern::Rg, &mut dst),
            Err(PixelError::StrideTooSmall {
                what: "bayer source",
                stride: 9,
                min: 10
            })
        );
        assert_eq!(
            cv_bilinear(&src[..99], 10, 10, 10, BayerPattern::Rg, &mut dst),
            Err(PixelError::BufferTooSmall {
                what: "bayer source",
                len: 99,
                need: 100
            })
        );
        assert_eq!(
            cv_bilinear(&src, 10, 10, 10, BayerPattern::Rg, &mut dst[..299]),
            Err(PixelError::BufferTooSmall {
                what: "bgr destination",
                len: 299,
                need: 300
            })
        );
        assert_eq!(
            cv_bilinear(
                &src,
                usize::MAX,
                10,
                usize::MAX / 2,
                BayerPattern::Rg,
                &mut dst
            ),
            Err(PixelError::DimensionsTooLarge {
                width: 10,
                height: usize::MAX / 2
            })
        );
        assert_eq!(cv_bilinear(&[], 0, 0, 0, BayerPattern::Rg, &mut []), Ok(()));
        let message = PixelError::StrideTooSmall {
            what: "bayer source",
            stride: 9,
            min: 10,
        };
        assert_eq!(
            message.to_string(),
            "bayer source: stride 9 is smaller than the row length 10"
        );
    }
}
