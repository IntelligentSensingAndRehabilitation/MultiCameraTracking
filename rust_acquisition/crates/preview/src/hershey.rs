//! The camera-serial label: Hershey Simplex text, a port of OpenCV 4.x
//! `cv2.putText(..., cv2.FONT_HERSHEY_SIMPLEX, ..., cv2.LINE_AA)`.
//!
//! Python draws the label with `draw_serial_label` (`fastapi.py:1873-1882`):
//!
//! ```text
//! scale     = max(0.6, w / 600)            # w = width of the image being labelled
//! thickness = max(1, int(scale * 2))
//! pos       = (10, int(30 * scale + 10))   # left end of the baseline
//! putText(frame, serial, pos, SIMPLEX, scale, (0, 0, 0),       thickness + 2, LINE_AA)
//! putText(frame, serial, pos, SIMPLEX, scale, (255, 255, 255), thickness,     LINE_AA)
//! ```
//!
//! [`draw_serial_label`] is that function. To make the label match the oracle
//! pixel for pixel, the rasteriser below is a line-for-line port of the OpenCV
//! 4.x drawing code the call goes through (`modules/imgproc/src/drawing.cpp`:
//! `putText`, `PolyLine`, `ThickLine`, `EllipseEx`/`ellipse2Poly`,
//! `FillConvexPoly`, `LineAA`, `clipLine`), including its quirks:
//!
//! * coordinates are 16.16 fixed point, and a thick stroke is a filled quad
//!   whose half-width is `thickness / 2` (+ 0.5 px for an odd thickness), with
//!   anti-aliased edges and a filled "circle" at each joint;
//! * that circle is a polygon with a vertex every 90, 30, 18 or 5 degrees
//!   depending on the radius, so thin strokes get diamond-shaped joints;
//! * the anti-aliased line blends each pixel **twice** with the same alpha.
//!
//! The glyph table is the Hershey Simplex subset of OpenCV's
//! `hershey_fonts.cpp` for printable ASCII (the Hershey fonts were developed by
//! Dr. A. V. Hershey at the U.S. National Bureau of Standards and are freely
//! distributable). Bytes outside `' '..='~'` are drawn as `?`, one per byte,
//! as OpenCV does for this font.
//!
//! **OpenCV 5 differs.** `cv2` 5.x renders `FONT_HERSHEY_SIMPLEX` with a
//! built-in TrueType face, not with these strokes. The goldens in
//! `fixtures/preview/` are generated with OpenCV 4.11 (plan §7.10 specifies the
//! Hershey label); which version production runs is owner decision D11.
//!
//! All functions draw into a packed 3-byte image (`height` rows of
//! `width * 3` bytes, `stride` bytes apart) and clip to it; nothing here can
//! fail on content.

const XY_SHIFT: u32 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// A point in 16.16 fixed-point pixel coordinates (OpenCV `Point2l`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pt {
    x: i64,
    y: i64,
}

/// The image being drawn into.
struct Surface<'a> {
    data: &'a mut [u8],
    width: i64,
    height: i64,
    stride: usize,
}

impl Surface<'_> {
    /// OpenCV's `ICV_PUT_POINT` for 3 channels: blend twice with alpha `a`.
    #[inline]
    fn blend(&mut self, x: i64, y: i64, color: [u8; 3], a: i32) {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return;
        }
        let at = y as usize * self.stride + x as usize * 3;
        for (px, &c) in self.data[at..at + 3].iter_mut().zip(color.iter()) {
            let c = i32::from(c);
            let mut v = i32::from(*px);
            v += ((c - v) * a + 127) >> 8;
            v += ((c - v) * a + 127) >> 8;
            *px = v as u8;
        }
    }

    /// OpenCV's `ICV_HLINE`: columns `x1..=x2` of row `y`, already clipped.
    #[inline]
    fn hline(&mut self, y: i64, x1: i64, x2: i64, color: [u8; 3]) {
        if x1 > x2 {
            return;
        }
        let at = y as usize * self.stride;
        let row = &mut self.data[at + x1 as usize * 3..at + (x2 as usize + 1) * 3];
        for px in row.as_chunks_mut::<3>().0 {
            px.copy_from_slice(&color);
        }
    }
}

/// `cvRound` for doubles: round half to even (the default FP rounding mode).
#[inline]
fn cv_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// OpenCV's `SinTable[deg]`: `sin(deg)` rounded to seven decimals, as `f32`.
/// (Checked against all 451 literals of `drawing.cpp`.)
fn sin_table(deg: i32) -> f32 {
    let s = f64::from(deg).to_radians().sin();
    ((s * 1e7).round() / 1e7) as f32
}

/// `SlopeCorrTable` of `drawing.cpp`.
const SLOPE_CORR: [i32; 32] = [
    181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201, 203, 206, 209,
    211, 214, 218, 221, 224, 227, 231, 235, 238, 242, 246, 250, 254,
];

/// `FilterTable` of `drawing.cpp` (a Gaussian profile across the line).
const FILTER: [i32; 64] = [
    168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254, 254, 254, 252,
    249, 246, 241, 236, 231, 224, 218, 210, 202, 194, 185, 177, 168, 158, 149, 140, 131, 122, 114,
    105, 97, 89, 82, 75, 68, 62, 56, 50, 45, 40, 36, 32, 28, 25, 22, 19, 16, 14, 12, 11, 9, 8, 7,
    5, 5,
];

/// `clipLine(Size2l, Point2l&, Point2l&)`: clip a segment to
/// `[0, width) x [0, height)`; `false` when nothing is left.
fn clip_line(width: i64, height: i64, p1: &mut Pt, p2: &mut Pt) -> bool {
    if width <= 0 || height <= 0 {
        return false;
    }
    let (right, bottom) = (width - 1, height - 1);
    let code = |p: &Pt| {
        i32::from(p.x < 0)
            + i32::from(p.x > right) * 2
            + i32::from(p.y < 0) * 4
            + i32::from(p.y > bottom) * 8
    };
    let xcode = |x: i64| i32::from(x < 0) + i32::from(x > right) * 2;
    let mut c1 = code(p1);
    let mut c2 = code(p2);

    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            p1.x += ((a - p1.y) as f64 * (p2.x - p1.x) as f64 / (p2.y - p1.y) as f64) as i64;
            p1.y = a;
            c1 = xcode(p1.x);
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            p2.x += ((a - p2.y) as f64 * (p2.x - p1.x) as f64 / (p2.y - p1.y) as f64) as i64;
            p2.y = a;
            c2 = xcode(p2.x);
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                p1.y += ((a - p1.x) as f64 * (p2.y - p1.y) as f64 / (p2.x - p1.x) as f64) as i64;
                p1.x = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                p2.y += ((a - p2.x) as f64 * (p2.y - p1.y) as f64 / (p2.x - p1.x) as f64) as i64;
                p2.x = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// `LineAA`: a one-pixel anti-aliased line, three pixels wide across its
/// minor axis with a Gaussian profile and end-point corrections.
fn line_aa(s: &mut Surface<'_>, mut p1: Pt, mut p2: Pt, color: [u8; 3]) {
    if !clip_line(s.width << XY_SHIFT, s.height << XY_SHIFT, &mut p1, &mut p2) {
        return;
    }
    let dx = p2.x - p1.x;
    let dy = p2.y - p1.y;
    let ax = dx.abs();
    let ay = dy.abs();
    let x_major = ax > ay;

    // Work in (major, minor) coordinates so both orientations share one body.
    let (mut a1, mut a2) = if x_major {
        ((p1.x, p1.y), (p2.x, p2.y))
    } else {
        ((p1.y, p1.x), (p2.y, p2.x))
    };
    let (d_major, d_minor, a_major) = if x_major { (dx, dy, ax) } else { (dy, dx, ay) };
    // Walk in the direction of increasing major coordinate.
    let d_minor = if d_major < 0 {
        std::mem::swap(&mut a1, &mut a2);
        -d_minor
    } else {
        d_minor
    };
    let (mut major1, mut minor1) = a1;
    let (mut major2, _) = a2;

    let step = (((d_minor as u64) << XY_SHIFT) as i64) / (a_major | 1);
    major2 += XY_ONE;
    let mut ecount = (major2 >> XY_SHIFT) - (major1 >> XY_SHIFT);
    let frac = -(major1 & (XY_ONE - 1));
    minor1 += ((step * frac) >> XY_SHIFT) + (XY_ONE >> 1);
    let mut slope = ((step >> (XY_SHIFT - 5)) & 0x3f) as i32;
    if step < 0 {
        slope ^= 0x3f;
    }
    // 4-bit fractions for the end-point adjustments.
    let i = ((major1 >> (XY_SHIFT - 7)) & 0x78) as i32;
    let j = ((major2 >> (XY_SHIFT - 7)) & 0x78) as i32;
    major1 >>= XY_SHIFT;

    let slope = if slope & 0x20 != 0 {
        0x100
    } else {
        SLOPE_CORR[slope as usize]
    };
    let t0 = slope << 7;
    let t1 = ((0x78 - i) | 4) * slope;
    let t2 = (j | 4) * slope;
    let mut ep = [0i32; 9];
    ep[8] = slope;
    ep[1] = (((((j - i) & 0x78) | 4) * slope) >> 8) & 0x1ff;
    ep[3] = ep[1];
    ep[2] = (t1 >> 8) & 0x1ff;
    ep[4] = (((((j - i) + 0x80) | 4) * slope) >> 8) & 0x1ff;
    ep[5] = ((t1 + t0) >> 8) & 0x1ff;
    ep[6] = (t2 >> 8) & 0x1ff;
    ep[7] = ((t2 + t0) >> 8) & 0x1ff;

    let major_limit = if x_major { s.width } else { s.height };
    let mut scount: i64 = 0;
    let mut major = major1;
    while ecount >= 0 {
        if major >= 0 && major < major_limit {
            let minor = (minor1 >> XY_SHIFT) - 1;
            let sc = (i64::from(scount >= 2) + 1) & (scount | 2);
            let ec = (i64::from(ecount >= 2) + 1) & (ecount | 2);
            let ep_corr = ep[(sc * 3 + ec) as usize];
            let dist = ((minor1 >> (XY_SHIFT - 5)) & 31) as usize;
            let alphas = [FILTER[dist + 32], FILTER[dist], FILTER[63 - dist]];
            for (k, f) in alphas.into_iter().enumerate() {
                let a = ((ep_corr * f) >> 8) & 0xff;
                let m = minor + k as i64;
                if x_major {
                    s.blend(major, m, color, a);
                } else {
                    s.blend(m, major, color, a);
                }
            }
        }
        major += 1;
        minor1 += step;
        scount += 1;
        ecount -= 1;
    }
}

/// `FillConvexPoly` with `LINE_AA` and `shift == XY_SHIFT`: anti-aliased
/// outline, then the interior as horizontal spans.
fn fill_convex_poly(s: &mut Surface<'_>, v: &[Pt], color: [u8; 3]) {
    #[derive(Clone, Copy)]
    struct Edge {
        idx: usize,
        di: usize,
        x: i64,
        dx: i64,
        ye: i64,
    }
    let npts = v.len();
    if npts == 0 {
        return;
    }
    let delta: i64 = XY_ONE >> 1;
    let (delta1, delta2) = (XY_ONE - 1, 0);

    let mut imin = 0;
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].x, v[0].x, v[0].y, v[0].y);
    let mut p0 = v[npts - 1];
    for (i, &p) in v.iter().enumerate() {
        if p.y < ymin {
            ymin = p.y;
            imin = i;
        }
        ymax = ymax.max(p.y);
        xmax = xmax.max(p.x);
        xmin = xmin.min(p.x);
        line_aa(s, p0, p, color);
        p0 = p;
    }
    let xmin = (xmin + delta) >> XY_SHIFT;
    let xmax = (xmax + delta) >> XY_SHIFT;
    let ymin = (ymin + delta) >> XY_SHIFT;
    let mut ymax = (ymax + delta) >> XY_SHIFT;
    if npts < 3 || xmax < 0 || ymax < 0 || xmin >= s.width || ymin >= s.height {
        return;
    }
    ymax = ymax.min(s.height - 1);

    let start = Edge {
        idx: imin,
        di: 1,
        x: -XY_ONE,
        dx: 0,
        ye: ymin,
    };
    let mut edge = [
        start,
        Edge {
            di: npts - 1,
            ..start
        },
    ];
    let mut edges = npts as i64;
    let mut y = ymin;
    loop {
        if y < ymax || y == ymin {
            for e in &mut edge {
                if y < e.ye {
                    continue;
                }
                let mut idx0 = e.idx;
                let mut idx = (idx0 + e.di) % npts;
                loop {
                    let more = edges > 0;
                    edges -= 1;
                    if !more {
                        break;
                    }
                    let ty = (v[idx].y + delta) >> XY_SHIFT;
                    if ty > y {
                        let (xs, xe) = (v[idx0].x, v[idx].x);
                        e.ye = ty;
                        e.dx = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                        e.x = xs;
                        e.idx = idx;
                        break;
                    }
                    idx0 = idx;
                    idx = (idx + e.di) % npts;
                }
            }
        }
        if edges < 0 {
            break;
        }
        if y >= 0 {
            let (left, right) = if edge[0].x > edge[1].x {
                (1, 0)
            } else {
                (0, 1)
            };
            let xx1 = (edge[left].x + delta1) >> XY_SHIFT;
            let xx2 = (edge[right].x + delta2) >> XY_SHIFT;
            if xx2 >= 0 && xx1 < s.width {
                s.hline(y, xx1.max(0), xx2.min(s.width - 1), color);
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
        y += 1;
        if y > ymax {
            break;
        }
    }
}

/// `EllipseEx(img, center, Size(r, r), 0, 0, 360, color, FILLED, LINE_AA)`:
/// the filled joint "circle" of a thick stroke, radius `r` in 16.16 units.
fn fill_circle(s: &mut Surface<'_>, center: Pt, r: i64, color: [u8; 3]) {
    let r = r.abs();
    let delta = (r + (XY_ONE >> 1)) >> XY_SHIFT;
    let delta: i32 = match delta {
        d if d < 3 => 90,
        d if d < 10 => 30,
        d if d < 15 => 18,
        _ => 5,
    };
    // ellipse2Poly with angle 0: cos = SinTable[450] = 1, sin = SinTable[0] = 0.
    let (alpha, beta) = (f64::from(sin_table(450)), f64::from(sin_table(0)));
    let mut v: Vec<Pt> = Vec::with_capacity(76);
    let mut i = 0;
    while i < 360 + delta {
        let angle = i.min(360);
        let x = r as f64 * f64::from(sin_table(450 - angle));
        let y = r as f64 * f64::from(sin_table(angle));
        let fx = center.x as f64 + x * alpha - y * beta;
        let fy = center.y as f64 + x * beta + y * alpha;
        // EllipseEx rounds in two steps (whole pixels, then the remainder).
        let to_fixed = |f: f64| {
            let whole = cv_round(f / XY_ONE as f64) << XY_SHIFT;
            whole + cv_round(f - whole as f64)
        };
        let pt = Pt {
            x: to_fixed(fx),
            y: to_fixed(fy),
        };
        if v.last() != Some(&pt) {
            v.push(pt);
        }
        i += delta;
    }
    if v.len() <= 1 {
        v = vec![center, center];
    }
    fill_convex_poly(s, &v, color);
}

/// `ThickLine` with `LINE_AA` and `shift == XY_SHIFT`. `flags` bit 0 draws the
/// joint at `p0`, bit 1 the joint at `p1`.
fn thick_line(s: &mut Surface<'_>, p0: Pt, p1: Pt, color: [u8; 3], thickness: i32, flags: u8) {
    if thickness <= 1 {
        line_aa(s, p0, p1, color);
        return;
    }
    let inv = 1.0 / XY_ONE as f64;
    let dx = (p0.x - p1.x) as f64 * inv;
    let dy = (p1.y - p0.y) as f64 * inv;
    let r = dx * dx + dy * dy;
    let odd = i64::from(thickness & 1);
    let half = i64::from(thickness) << (XY_SHIFT - 1);

    if r.abs() > f64::EPSILON {
        let r = (half as f64 + odd as f64 * XY_ONE as f64 * 0.5) / r.sqrt();
        let dp = Pt {
            x: cv_round(dy * r),
            y: cv_round(dx * r),
        };
        let quad = [
            Pt {
                x: p0.x + dp.x,
                y: p0.y + dp.y,
            },
            Pt {
                x: p0.x - dp.x,
                y: p0.y - dp.y,
            },
            Pt {
                x: p1.x - dp.x,
                y: p1.y - dp.y,
            },
            Pt {
                x: p1.x + dp.x,
                y: p1.y + dp.y,
            },
        ];
        fill_convex_poly(s, &quad, color);
    }
    if flags & 1 != 0 {
        fill_circle(s, p0, half, color);
    }
    if flags & 2 != 0 {
        fill_circle(s, p1, half, color);
    }
}

/// `PolyLine` (open): the first segment draws both joints, later ones only
/// their end joint.
fn poly_line(s: &mut Surface<'_>, pts: &[Pt], color: [u8; 3], thickness: i32) {
    let mut flags = 3;
    for pair in pts.windows(2) {
        thick_line(s, pair[0], pair[1], color, thickness, flags);
        flags = 2;
    }
}

/// Hershey Simplex baseline offset (`ascii[0] & 15` of `HersheySimplex`).
const BASE_LINE: i64 = 9;

/// Hershey Simplex cap height (`(ascii[0] >> 4) & 15`).
const CAP_LINE: i64 = 12;

/// Draw `text` like `cv2.putText(img, text, org, FONT_HERSHEY_SIMPLEX, scale,
/// color, thickness, cv2.LINE_AA)` of OpenCV 4.x.
///
/// `org` is the left end of the text baseline in pixels. `buf` holds `height`
/// rows of `width * 3` bytes, `stride` bytes apart; `color` is written in
/// buffer channel order. Anything outside the image is clipped.
///
/// # Panics
///
/// If `buf` is too small for the stated geometry.
#[allow(clippy::too_many_arguments)]
pub fn put_text(
    buf: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
    text: &[u8],
    org: (i32, i32),
    scale: f64,
    color: [u8; 3],
    thickness: i32,
) {
    if text.is_empty() || width == 0 || height == 0 {
        return;
    }
    assert!(
        stride >= width * 3,
        "put_text: stride {stride} < {} bytes per row",
        width * 3
    );
    assert!(
        buf.len() >= (height - 1) * stride + width * 3,
        "put_text: buffer of {} bytes is too small for {width}x{height} at stride {stride}",
        buf.len()
    );
    let mut s = Surface {
        data: buf,
        width: width as i64,
        height: height as i64,
        stride,
    };
    let hscale = cv_round(scale * XY_ONE as f64);
    let vscale = hscale;
    let mut view_x = i64::from(org.0) << XY_SHIFT;
    let view_y = (i64::from(org.1) << XY_SHIFT) - BASE_LINE * vscale;
    let mut pts: Vec<Pt> = Vec::with_capacity(64);

    for &byte in text {
        let glyph = glyph(byte);
        let left = i64::from(glyph[0]) - i64::from(b'R');
        let right = i64::from(glyph[1]) - i64::from(b'R');
        view_x -= left * hscale;
        // Strokes are separated by a space; each vertex is two bytes.
        for stroke in glyph[2..].split(|&b| b == b' ') {
            pts.clear();
            for xy in stroke.as_chunks::<2>().0 {
                let px = i64::from(xy[0]) - i64::from(b'R');
                let py = i64::from(xy[1]) - i64::from(b'R');
                pts.push(Pt {
                    x: px * hscale + view_x,
                    y: py * vscale + view_y,
                });
            }
            if pts.len() > 1 {
                poly_line(&mut s, &pts, color, thickness);
            }
        }
        view_x += right * hscale;
    }
}

/// The label parameters Python derives from the image width
/// (`draw_serial_label`, `fastapi.py:1873-1882`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelStyle {
    /// `max(0.6, w / 600)`.
    pub scale: f64,
    /// `max(1, int(scale * 2))`: stroke width of the white text; the black
    /// outline is two wider.
    pub thickness: i32,
    /// `(10, int(30 * scale + 10))`: left end of the baseline.
    pub origin: (i32, i32),
}

impl LabelStyle {
    /// The style for an image `width` pixels wide.
    pub fn for_width(width: usize) -> Self {
        let scale = f64::max(0.6, width as f64 / 600.0);
        let thickness = i32::max(1, (scale * 2.0) as i32);
        let origin = (10, (30.0 * scale + 10.0) as i32);
        Self {
            scale,
            thickness,
            origin,
        }
    }

    /// A rectangle `(x0, y0, x1, y1)` (exclusive ends, not clipped to any
    /// image) that contains every pixel the label of `text` can touch.
    pub fn bounds(&self, text: &[u8]) -> (i64, i64, i64, i64) {
        // Joints reach thickness/2 + 0.5 px from the stroke axis, the AA line
        // one more pixel; the outline is two wider than `thickness`.
        let pad = f64::from(self.thickness + 2) / 2.0 + 3.0;
        let advance: i64 = text
            .iter()
            .map(|&b| {
                let g = glyph(b);
                i64::from(g[1]) - i64::from(g[0])
            })
            .sum();
        let (ox, oy) = (f64::from(self.origin.0), f64::from(self.origin.1));
        // Glyph rows span 16 units above the cap line's top to 16 below it at
        // most (the tallest glyphs, brackets, run from -16 to +16 around 'R').
        let top = oy - (BASE_LINE + 16) as f64 * self.scale - pad;
        let bottom = oy + (16 - BASE_LINE) as f64 * self.scale + pad;
        let x0 = ox - pad;
        let x1 = ox + advance as f64 * self.scale + pad;
        (
            x0.floor() as i64,
            top.floor() as i64,
            x1.ceil() as i64 + 1,
            bottom.ceil() as i64 + 1,
        )
    }
}

/// Draw the camera-serial label exactly as Python's `draw_serial_label`:
/// black outline first, then the white text on top.
///
/// # Panics
///
/// If `buf` is too small for the stated geometry.
pub fn draw_serial_label(buf: &mut [u8], width: usize, height: usize, stride: usize, serial: &str) {
    let style = LabelStyle::for_width(width);
    let text = serial.as_bytes();
    put_text(
        buf,
        width,
        height,
        stride,
        text,
        style.origin,
        style.scale,
        [0, 0, 0],
        style.thickness + 2,
    );
    put_text(
        buf,
        width,
        height,
        stride,
        text,
        style.origin,
        style.scale,
        [255, 255, 255],
        style.thickness,
    );
}

/// The size of `text` as `cv2.getTextSize(text, FONT_HERSHEY_SIMPLEX, scale,
/// thickness)` reports it: `((width, height), baseline)`.
pub fn text_size(text: &[u8], scale: f64, thickness: i32) -> ((i32, i32), i32) {
    let mut view_x = 0.0f64;
    for &b in text {
        let g = glyph(b);
        view_x += (f64::from(g[1]) - f64::from(g[0])) * scale;
    }
    let t = f64::from(thickness);
    let width = cv_round(view_x + t) as i32;
    // `(thickness + 1) / 2` is an integer division in OpenCV.
    let height =
        cv_round((CAP_LINE + BASE_LINE) as f64 * scale + f64::from((thickness + 1) / 2)) as i32;
    let baseline = cv_round(BASE_LINE as f64 * scale + t * 0.5) as i32;
    ((width, height), baseline)
}

/// The glyph of one text byte; anything outside printable ASCII is `?`.
fn glyph(byte: u8) -> &'static [u8] {
    let c = if (b' '..0x7f).contains(&byte) {
        byte
    } else {
        b'?'
    };
    SIMPLEX[usize::from(c - b' ')].as_bytes()
}

/// Hershey Simplex glyphs for `' '..='~'` in OpenCV's encoding: the first two
/// bytes are the left and right bearing, then strokes separated by a space,
/// each vertex two bytes; every byte is a coordinate offset from `'R'`.
#[rustfmt::skip]
const SIMPLEX: [&str; 95] = [
    "JZ", // space
    "MWRFRT RYQZR[SZRY", // !
    "JZNFNM VFVM", // "
    "G]OFOb UFUb JQZQ JWZW", // #
    "H\\PBP_ TBT_ YIWGTFPFMGKIKKLMMNOOUQWRXSYUYXWZT[P[MZKX", // $
    "F^[FYGVHSHPGNFLFJGIIIKKMMMOLPJPHNF [FI[ YTWTUUTWTYV[X[ZZ[X[VYT", // %
    "E_\\O\\N[MZMYNXPVUTXRZP[L[JZIYHWHUISJRQNRMSKSIRGPFNGMIMKNNPQUXWZY[[[\\Z\\Y", // &
    "NVRFRM", // apostrophe
    "KYVBTDRGPKOPOTPYR]T`Vb", // (
    "KYNBPDRGTKUPUTTYR]P`Nb", // )
    "JZRLRX MOWU WOMU", // *
    "E_RIR[ IR[R", // +
    "MWSZR[QZRYSZS\\R^Q_", // ,
    "E_IR[R", // -
    "MWRYQZR[SZRY", // .
    "G][BIb", // /
    "H\\QFNGLJKOKRLWNZQ[S[VZXWYRYOXJVGSFQF", // 0
    "H\\NJPISFS[", // 1
    "H\\LKLJMHNGPFTFVGWHXJXLWNUQK[Y[", // 2
    "H\\MFXFRNUNWOXPYSYUXXVZS[P[MZLYKW", // 3
    "H\\UFKTZT UFU[", // 4
    "H\\WFMFLOMNPMSMVNXPYSYUXXVZS[P[MZLYKW", // 5
    "H\\XIWGTFRFOGMJLOLTMXOZR[S[VZXXYUYTXQVOSNRNOOMQLT", // 6
    "H\\YFO[ KFYF", // 7
    "H\\PFMGLILKMMONSOVPXRYTYWXYWZT[P[MZLYKWKTLRNPQOUNWMXKXIWGTFPF", // 8
    "H\\XMWPURRSQSNRLPKMKLLINGQFRFUGWIXMXRWWUZR[P[MZLX", // 9
    "MWRMQNROSNRM RYQZR[SZRY", // :
    "MWRMQNROSNRM SZR[QZRYSZS\\R^Q_", // ;
    "F^ZIJRZ[", // <
    "E_IO[O IU[U", // =
    "F^JIZRJ[", // >
    "I[LKLJMHNGPFTFVGWHXJXLWNVORQRT RYQZR[SZRY", // ?
    "DaWNVLTKQKOLNMMOMRNTOUQVTVVUWS WKWSXUYV[V\\U]S]O\\L[JYHWGTFQFNGLHJJILHOHRIUJWLYNZQ[T[WZYY", // @
    "I[RFJ[ RFZ[ MTWT", // A
    "G\\KFK[ KFTFWGXHYJYLXNWOTP KPTPWQXRYTYWXYWZT[K[", // B
    "H]ZKYIWGUFQFOGMILKKNKSLVMXOZQ[U[WZYXZV", // C
    "G\\KFK[ KFRFUGWIXKYNYSXVWXUZR[K[", // D
    "H[LFL[ LFYF LPTP L[Y[", // E
    "HZLFL[ LFYF LPTP", // F
    "H]ZKYIWGUFQFOGMILKKNKSLVMXOZQ[U[WZYXZVZS USZS", // G
    "G]KFK[ YFY[ KPYP", // H
    "NVRFR[", // I
    "JZVFVVUYTZR[P[NZMYLVLT", // J
    "G\\KFK[ YFKT POY[", // K
    "HYLFL[ L[X[", // L
    "F^JFJ[ JFR[ ZFR[ ZFZ[", // M
    "G]KFK[ KFY[ YFY[", // N
    "G]PFNGLIKKJNJSKVLXNZP[T[VZXXYVZSZNYKXIVGTFPF", // O
    "G\\KFK[ KFTFWGXHYJYMXOWPTQKQ", // P
    "G]PFNGLIKKJNJSKVLXNZP[T[VZXXYVZSZNYKXIVGTFPF SWY]", // Q
    "G\\KFK[ KFTFWGXHYJYLXNWOTPKP RPY[", // R
    "H\\YIWGTFPFMGKIKKLMMNOOUQWRXSYUYXWZT[P[MZKX", // S
    "JZRFR[ KFYF", // T
    "G]KFKULXNZQ[S[VZXXYUYF", // U
    "I[JFR[ ZFR[", // V
    "F^HFM[ RFM[ RFW[ \\FW[", // W
    "H\\KFY[ YFK[", // X
    "I[JFRPR[ ZFRP", // Y
    "H\\YFK[ KFYF K[Y[", // Z
    "KYOBOb OBVB ObVb", // [
    "G]IL[b", // backslash
    "KYUBUb NBUB NbUb", // ]
    "G]JTROZT JTRPZT", // ^
    "I[J[Z[", // _
    "LXPFUL PFOGUL", // `
    "I\\XMX[ XPVNTMQMONMPLSLUMXOZQ[T[VZXX", // a
    "H[LFL[ LPNNPMSMUNWPXSXUWXUZS[P[NZLX", // b
    "I[XPVNTMQMONMPLSLUMXOZQ[T[VZXX", // c
    "I\\XFX[ XPVNTMQMONMPLSLUMXOZQ[T[VZXX", // d
    "I[LSXSXQWOVNTMQMONMPLSLUMXOZQ[T[VZXX", // e
    "MYWFUFSGRJR[ OMVM", // f
    "I\\XMX]W`VaTbQbOa XPVNTMQMONMPLSLUMXOZQ[T[VZXX", // g
    "I\\MFM[ MQPNRMUMWNXQX[", // h
    "NVQFRGSFREQF RMR[", // i
    "MWRFSGTFSERF SMS^RaPbNb", // j
    "IZMFM[ WMMW QSX[", // k
    "NVRFR[", // l
    "CaGMG[ GQJNLMOMQNRQR[ RQUNWMZM\\N]Q][", // m
    "I\\MMM[ MQPNRMUMWNXQX[", // n
    "I\\QMONMPLSLUMXOZQ[T[VZXXYUYSXPVNTMQM", // o
    "H[LMLb LPNNPMSMUNWPXSXUWXUZS[P[NZLX", // p
    "I\\XMXb XPVNTMQMONMPLSLUMXOZQ[T[VZXX", // q
    "KXOMO[ OSPPRNTMWM", // r
    "J[XPWNTMQMNNMPNRPSUTWUXWXXWZT[Q[NZMX", // s
    "MYRFRWSZU[W[ OMVM", // t
    "I\\MMMWNZP[S[UZXW XMX[", // u
    "JZLMR[ XMR[", // v
    "G]JMN[ RMN[ RMV[ ZMV[", // w
    "J[MMX[ XMM[", // x
    "JZLMR[ XMR[P_NaLbKb", // y
    "J[XMM[ MMXM M[X[", // z
    "KYTBQEPHPJQMSOSPORSTSUQWPZP\\Q_Tb", // {
    "NVRBRb", // |
    "KYPBSETHTJSMQOQPURQTQUSWTZT\\S_Pb", // }
    "F^IUISJPLONOPPTSVTXTZS[Q ISJQLPNPPQTTVUXUZT[Q[O", // ~
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_table_matches_opencv_literals() {
        // Spot values copied from drawing.cpp's SinTable.
        for (deg, lit) in [
            (0, 0.0f32),
            (1, 0.017_452_4),
            (23, 0.390_731_1),
            (44, 0.694_658_4),
            (89, 0.999_847_7),
            (90, 1.0),
            (180, 0.0),
            (270, -1.0),
            (450, 1.0),
        ] {
            assert_eq!(sin_table(deg), lit, "SinTable[{deg}]");
        }
    }

    #[test]
    fn glyph_table_is_well_formed() {
        for (i, g) in SIMPLEX.iter().enumerate() {
            let b = g.as_bytes();
            assert!(b.len() >= 2, "glyph {i}");
            for stroke in b[2..].split(|&c| c == b' ') {
                assert_eq!(stroke.len() % 2, 0, "glyph {i} has an odd stroke");
            }
        }
        // '0' and 'A' as in hershey_fonts.cpp (glyphs 700 and 501).
        assert_eq!(
            SIMPLEX[usize::from(b'0' - b' ')],
            "H\\QFNGLJKOKRLWNZQ[S[VZXWYRYOXJVGSFQF"
        );
        assert_eq!(SIMPLEX[usize::from(b'A' - b' ')], "I[RFJ[ RFZ[ MTWT");
    }

    #[test]
    fn style_matches_python_formulas() {
        let s = LabelStyle::for_width(512);
        assert_eq!((s.thickness, s.origin), (1, (10, 35)));
        assert!((s.scale - 512.0 / 600.0).abs() < 1e-15);
        let s = LabelStyle::for_width(1080);
        assert_eq!((s.scale, s.thickness, s.origin), (1.8, 3, (10, 64)));
        let s = LabelStyle::for_width(100);
        assert_eq!((s.scale, s.thickness, s.origin), (0.6, 1, (10, 28)));
        let s = LabelStyle::for_width(2048);
        assert_eq!((s.thickness, s.origin), (6, (10, 112)));
    }

    #[test]
    fn text_size_matches_cv2() {
        // cv2 4.11: getTextSize("2425 Ag", FONT_HERSHEY_SIMPLEX, 1.0, 1) == ((134, 22), 10)
        assert_eq!(text_size(b"2425 Ag", 1.0, 1), ((134, 22), 10));
    }

    #[test]
    fn drawing_stays_inside_bounds_and_buffer() {
        // Long text on a tiny image: everything must clip, nothing may panic.
        for (w, h) in [(1usize, 1usize), (7, 3), (40, 12), (64, 200), (300, 40)] {
            let stride = w * 3 + 5;
            let mut buf = vec![7u8; h * stride];
            draw_serial_label(&mut buf, w, h, stride, "23336091 {long} label ~|\u{e9}");
            for row in buf.chunks(stride) {
                assert!(
                    row[w * 3..].iter().all(|&b| b == 7),
                    "padding touched at {w}x{h}"
                );
            }
        }
        // The label only touches pixels inside LabelStyle::bounds.
        let (w, h) = (700usize, 200usize);
        let mut buf = vec![100u8; w * h * 3];
        draw_serial_label(&mut buf, w, h, w * 3, "(g)j|Q_0189");
        let (x0, y0, x1, y1) = LabelStyle::for_width(w).bounds(b"(g)j|Q_0189");
        let mut touched = 0;
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let at = (y as usize * w + x as usize) * 3;
                if buf[at..at + 3] != [100, 100, 100] {
                    touched += 1;
                    assert!(
                        x >= x0 && x < x1 && y >= y0 && y < y1,
                        "pixel ({x},{y}) outside bounds"
                    );
                }
            }
        }
        assert!(touched > 500);
    }

    #[test]
    fn non_ascii_bytes_draw_question_marks() {
        let draw = |text: &[u8]| {
            let mut buf = vec![0u8; 200 * 60 * 3];
            put_text(
                &mut buf,
                200,
                60,
                600,
                text,
                (10, 40),
                1.0,
                [255, 255, 255],
                2,
            );
            buf
        };
        assert_eq!(draw(&[0xC3, 0xA9, 0x07]), draw(b"???"));
        assert_ne!(draw(b"??"), draw(b"???"));
    }
}
