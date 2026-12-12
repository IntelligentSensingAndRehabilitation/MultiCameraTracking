//! The preview compositor: Python's `receive_frames` (`fastapi.py:1885-1954`)
//! as a pure function from one row of raw camera frames to one JPEG.
//!
//! # Layouts (geometry is exact against the oracle)
//!
//! **Single camera** (`selected_camera` is a valid index into the row's
//! frames): full bilinear demosaic of that frame, resize to
//! `1080 x int(1080 * h / w)`, label, JPEG.
//!
//! **Grid** (no selection, or an index that is negative or `>= len(frames)`;
//! Python falls through, `fastapi.py:1894-1906`):
//!
//! ```text
//! cols = ceil(sqrt(n))            rows = ceil(n / cols)
//! (W, H) = size of the FIRST frame
//! cell   = (W // cols, H // rows)
//! canvas = zeros(H, W);  cell i at (i % cols * cell_w, i // cols * cell_h)
//!          each cell = frame resized to the cell size, then labelled
//! output = resize(canvas, (int((W / H) * (cols / rows) * 1080), 1080))
//! ```
//!
//! The canvas has the first frame's size, so the cells are squashed and the
//! final resize stretches them back; unused cells and the `W % cols` /
//! `H % rows` remainder strips stay black. The label is drawn at cell
//! resolution, before the final resize. All of this is replicated.
//!
//! An **empty row** renders nothing (`Ok(None)`): in Python
//! `receive_frames([])` dies with `ZeroDivisionError` inside a task nobody
//! awaits, so no JPEG is produced (K34).
//!
//! # What differs from Python (owner decision D24, DV13)
//!
//! Grid cells are resized from the **superpixel half-resolution view** of each
//! raw frame ([`crate::resize::BayerHalf`]) instead of from a full bilinear
//! demosaic. Geometry is unchanged; pixels differ slightly (they are compared
//! with a tolerance, and bit-exactly against a reference of this path, see
//! `tests/pixel_goldens.rs`). The selected camera keeps the full-resolution
//! demosaic and is pixel-identical to Python before the JPEG step.
//!
//! Where Python raises inside the un-awaited task (a cell or output dimension
//! of zero), [`Compositor::compose`] returns [`PreviewError::Degenerate`]; the
//! caller drops the row, which is the same observable result.
//!
//! # Channel order
//!
//! Buffers are in the order of the array Python passes to `cv2.imencode`
//! (channel 0 blue, 1 green, 2 red; see `encoder::debayer`), so the JPEG shows
//! what the Python preview shows.
//!
//! # Use
//!
//! One [`Renderer`] lives on the `preview-render` thread (plan §4.2); it owns
//! and reuses every image-sized buffer (demosaic, canvas, output, resize
//! rows), so steady-state rendering allocates only small label vectors and
//! whatever the JPEG library needs. [`default_max_fps`] and [`Pacer`]
//! implement the `preview.max_fps` default (15 for rigs with 10 or more
//! cameras).
//!
//! # Cost
//!
//! 12 cameras at 2048x1536, one thread of an i9-12900K, measured by
//! `tests/render_cost.rs` (end to end, including the JPEG):
//!
//! | JPEG backend | P-core | E-core |
//! |---|---|---|
//! | libjpeg-turbo with SIMD (`turbojpeg` feature, nasm at build time) | 13 ms | 23 ms |
//! | `jpeg-encoder` (default build) | 22 ms | 37 ms |
//!
//! Composition alone is about 8.5 ms (P) / 14 ms (E). The budget is 25 ms.

use std::time::{Duration, Instant};

use encoder::debayer::{cv_bilinear, BayerPattern, PixelError};
use encoder::sink::RawPixelFormat;

use crate::hershey::draw_serial_label;
use crate::jpeg::{Backend, JpegEncoder, JpegError};
use crate::resize::{
    resize_linear, BadGeometry, BayerHalf, MonoFull, MonoHalf, PackedBgr, ResizeScratch,
};

/// Output width of the single-camera view (`target_width`, `fastapi.py:1900`).
pub const SINGLE_WIDTH: usize = 1080;

/// Output height of the grid view (`width = 1080`, `fastapi.py:1949`; Python
/// passes it as the height).
pub const GRID_HEIGHT: usize = 1080;

/// Default `preview.max_fps` for rigs with at least this many cameras (D24).
pub const MAX_FPS_CAMERA_THRESHOLD: usize = 10;

/// The default `preview.max_fps` for large rigs (D24).
pub const DEFAULT_MAX_FPS_LARGE_RIG: f64 = 15.0;

/// One camera's raw frame, as the aligner hands it to the preview: Python's
/// `(image, conversion, serial)` tuple (`flir_recording_api.py:2088-2097`).
#[derive(Debug, Clone, Copy)]
pub struct PreviewFrame<'a> {
    /// Raw sensor bytes: `height` rows of `width` bytes, `stride` apart.
    pub data: &'a [u8],
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Distance between rows in bytes (`>= width`).
    pub stride: usize,
    /// The camera's pixel format (selects Python's `conversion` code).
    pub format: RawPixelFormat,
    /// The label text: the camera serial.
    pub serial: &'a str,
}

/// The grid layout of `receive_frames` for `n` frames whose first frame is
/// `frame_width x frame_height`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridGeometry {
    /// `ceil(sqrt(n))`.
    pub cols: usize,
    /// `ceil(n / cols)`.
    pub rows: usize,
    /// Canvas width: the first frame's width.
    pub canvas_width: usize,
    /// Canvas height: the first frame's height.
    pub canvas_height: usize,
    /// `canvas_width // cols`.
    pub cell_width: usize,
    /// `canvas_height // rows`.
    pub cell_height: usize,
    /// `int((W / H) * (cols / rows) * 1080)`.
    pub out_width: usize,
    /// Always [`GRID_HEIGHT`].
    pub out_height: usize,
}

impl GridGeometry {
    /// The layout for `n >= 1` frames; `None` for `n == 0` (K34) or a frame
    /// without pixels.
    pub fn new(n: usize, frame_width: usize, frame_height: usize) -> Option<Self> {
        if n == 0 || frame_width == 0 || frame_height == 0 {
            return None;
        }
        let cols = (n as f64).sqrt().ceil() as usize;
        let rows = n.div_ceil(cols);
        // Python floats, in Python's order of operations.
        let frame_ratio = frame_width as f64 / frame_height as f64;
        let grid_ratio = cols as f64 / rows as f64;
        let ratio = frame_ratio * grid_ratio;
        Some(Self {
            cols,
            rows,
            canvas_width: frame_width,
            canvas_height: frame_height,
            cell_width: frame_width / cols,
            cell_height: frame_height / rows,
            out_width: (ratio * GRID_HEIGHT as f64) as usize,
            out_height: GRID_HEIGHT,
        })
    }

    /// Top-left corner of cell `i` on the canvas.
    pub fn cell_origin(&self, i: usize) -> (usize, usize) {
        (
            (i % self.cols) * self.cell_width,
            (i / self.cols) * self.cell_height,
        )
    }
}

/// Output size of the single-camera view for a `width x height` frame:
/// `(1080, int(1080 * height / width))`. `None` for a frame without pixels.
pub fn single_size(width: usize, height: usize) -> Option<(usize, usize)> {
    if width == 0 || height == 0 {
        return None;
    }
    let target_height = (SINGLE_WIDTH as f64 * height as f64 / width as f64) as usize;
    Some((SINGLE_WIDTH, target_height))
}

/// Which layout a row renders in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// One camera at full resolution; `index` is its position in the row.
    Single {
        /// Index into the frames of the row.
        index: usize,
    },
    /// All cameras of the row in a grid.
    Grid(GridGeometry),
}

/// Python's mode selection: single-camera only for `0 <= selected < n`.
///
/// `selected` indexes the row's **non-placeholder** frames, as in Python, so
/// it can point at a different camera while another camera is dropping frames.
pub fn selected_index(selected: Option<i64>, n: usize) -> Option<usize> {
    let idx = usize::try_from(selected?).ok()?;
    (idx < n).then_some(idx)
}

/// Why a row could not be rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewError {
    /// A frame's buffer does not hold its stated geometry.
    Geometry {
        /// The camera serial.
        serial: String,
        /// What is wrong.
        source: BadGeometry,
    },
    /// The demosaic rejected a frame.
    Pixel {
        /// The camera serial.
        serial: String,
        /// What is wrong.
        source: PixelError,
    },
    /// A dimension of the layout is zero (frames smaller than the grid, or a
    /// frame too small to halve). Python raises inside the preview task and
    /// produces nothing.
    Degenerate {
        /// Which dimension collapsed.
        what: &'static str,
        /// Width involved.
        width: usize,
        /// Height involved.
        height: usize,
    },
    /// JPEG encoding failed.
    Jpeg(JpegError),
}

impl std::fmt::Display for PreviewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Geometry { serial, source } => {
                write!(f, "preview frame of camera {serial}: {source}")
            }
            Self::Pixel { serial, source } => {
                write!(f, "preview frame of camera {serial}: {source}")
            }
            Self::Degenerate {
                what,
                width,
                height,
            } => {
                write!(
                    f,
                    "preview layout is degenerate: {what} is {width}x{height}"
                )
            }
            Self::Jpeg(e) => write!(f, "preview JPEG: {e}"),
        }
    }
}

impl std::error::Error for PreviewError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Geometry { source, .. } => Some(source),
            Self::Pixel { source, .. } => Some(source),
            Self::Jpeg(e) => Some(e),
            Self::Degenerate { .. } => None,
        }
    }
}

impl From<JpegError> for PreviewError {
    fn from(e: JpegError) -> Self {
        Self::Jpeg(e)
    }
}

/// A composed image before JPEG encoding: packed, no row padding, channel
/// order as passed to `cv2.imencode` (blue, green, red).
#[derive(Debug, Clone, Copy)]
pub struct Composed<'a> {
    /// `width * height * 3` bytes.
    pub pixels: &'a [u8],
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The layout that was rendered.
    pub layout: Layout,
}

/// Composes rows of raw frames into the preview image. Owns all scratch
/// buffers; reuse one instance per render thread.
#[derive(Debug, Default)]
pub struct Compositor {
    scratch: ResizeScratch,
    /// Full-resolution demosaic of the selected camera.
    full: Vec<u8>,
    /// The grid canvas (first frame's size).
    canvas: Vec<u8>,
    /// `(n, canvas_width, canvas_height)` the canvas was last laid out for;
    /// while it is unchanged every non-black canvas byte is overwritten by the
    /// next render and the black parts need no clearing.
    canvas_layout: Option<(usize, usize, usize)>,
    /// The output image.
    out: Vec<u8>,
}

fn geometry_err(serial: &str) -> impl Fn(BadGeometry) -> PreviewError + '_ {
    move |source| PreviewError::Geometry {
        serial: serial.to_owned(),
        source,
    }
}

impl Compositor {
    /// A compositor with empty buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Compose one row. `frames` are the row's non-placeholder frames in
    /// camera order; `selected` is `state.selected_camera`.
    ///
    /// Returns `Ok(None)` for an empty row (K34).
    pub fn compose(
        &mut self,
        frames: &[PreviewFrame<'_>],
        selected: Option<i64>,
    ) -> Result<Option<Composed<'_>>, PreviewError> {
        if frames.is_empty() {
            return Ok(None);
        }
        match selected_index(selected, frames.len()) {
            Some(index) => self.compose_single(&frames[index], index).map(Some),
            None => self.compose_grid(frames).map(Some),
        }
    }

    fn compose_single(
        &mut self,
        frame: &PreviewFrame<'_>,
        index: usize,
    ) -> Result<Composed<'_>, PreviewError> {
        let (w, h) = (frame.width, frame.height);
        let (out_w, out_h) = match single_size(w, h) {
            Some((ow, oh)) if oh > 0 => (ow, oh),
            _ => {
                return Err(PreviewError::Degenerate {
                    what: "single-camera output",
                    width: w,
                    height: h,
                })
            }
        };
        self.out.resize(out_w * out_h * 3, 0);
        match BayerPattern::from_pixel_format(frame.format) {
            Some(pattern) => {
                self.full.resize(w * h * 3, 0);
                cv_bilinear(frame.data, frame.stride, w, h, pattern, &mut self.full).map_err(
                    |source| PreviewError::Pixel {
                        serial: frame.serial.to_owned(),
                        source,
                    },
                )?;
                let src =
                    PackedBgr::new(&self.full, w, h, w * 3).map_err(geometry_err(frame.serial))?;
                resize_linear(
                    &src,
                    &mut self.out,
                    out_w,
                    out_h,
                    out_w * 3,
                    &mut self.scratch,
                );
            }
            None => {
                let src = MonoFull::new(frame.data, frame.stride, w, h)
                    .map_err(geometry_err(frame.serial))?;
                resize_linear(
                    &src,
                    &mut self.out,
                    out_w,
                    out_h,
                    out_w * 3,
                    &mut self.scratch,
                );
            }
        }
        draw_serial_label(&mut self.out, out_w, out_h, out_w * 3, frame.serial);
        Ok(Composed {
            pixels: &self.out,
            width: out_w,
            height: out_h,
            layout: Layout::Single { index },
        })
    }

    fn compose_grid(&mut self, frames: &[PreviewFrame<'_>]) -> Result<Composed<'_>, PreviewError> {
        let first = &frames[0];
        let degenerate = |what, width, height| PreviewError::Degenerate {
            what,
            width,
            height,
        };
        let g = GridGeometry::new(frames.len(), first.width, first.height)
            .ok_or_else(|| degenerate("first frame", first.width, first.height))?;
        if g.cell_width == 0 || g.cell_height == 0 {
            return Err(degenerate("grid cell", g.cell_width, g.cell_height));
        }
        if g.out_width == 0 {
            return Err(degenerate("grid output", g.out_width, g.out_height));
        }
        // Validate every frame before touching the canvas.
        for f in frames {
            if f.width < 2 || f.height < 2 {
                return Err(degenerate(
                    "half-resolution frame",
                    f.width / 2,
                    f.height / 2,
                ));
            }
        }

        let canvas_stride = g.canvas_width * 3;
        let layout_key = (frames.len(), g.canvas_width, g.canvas_height);
        if self.canvas_layout != Some(layout_key) {
            self.canvas.clear();
            self.canvas.resize(canvas_stride * g.canvas_height, 0);
            // Invalid until every cell has been written once.
            self.canvas_layout = None;
        }

        for (i, f) in frames.iter().enumerate() {
            let (x0, y0) = g.cell_origin(i);
            // The cell as a sub-image of the canvas: resize and label in place.
            let cell = &mut self.canvas[y0 * canvas_stride + x0 * 3..];
            match BayerPattern::from_pixel_format(f.format) {
                Some(pattern) => {
                    let src = BayerHalf::new(f.data, f.stride, f.width, f.height, pattern)
                        .map_err(geometry_err(f.serial))?;
                    resize_linear(
                        &src,
                        cell,
                        g.cell_width,
                        g.cell_height,
                        canvas_stride,
                        &mut self.scratch,
                    );
                }
                None => {
                    let src = MonoHalf::new(f.data, f.stride, f.width, f.height)
                        .map_err(geometry_err(f.serial))?;
                    resize_linear(
                        &src,
                        cell,
                        g.cell_width,
                        g.cell_height,
                        canvas_stride,
                        &mut self.scratch,
                    );
                }
            }
            draw_serial_label(cell, g.cell_width, g.cell_height, canvas_stride, f.serial);
        }
        self.canvas_layout = Some(layout_key);

        self.out.resize(g.out_width * g.out_height * 3, 0);
        let canvas = PackedBgr::new(&self.canvas, g.canvas_width, g.canvas_height, canvas_stride)
            .map_err(geometry_err(first.serial))?;
        resize_linear(
            &canvas,
            &mut self.out,
            g.out_width,
            g.out_height,
            g.out_width * 3,
            &mut self.scratch,
        );
        Ok(Composed {
            pixels: &self.out,
            width: g.out_width,
            height: g.out_height,
            layout: Layout::Grid(g),
        })
    }
}

/// Compositor plus JPEG encoder: the whole of `receive_frames`.
#[derive(Debug, Default)]
pub struct Renderer {
    compositor: Compositor,
    jpeg: JpegEncoder,
}

impl Renderer {
    /// A renderer on the preferred JPEG backend ([`Backend::preferred`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// A renderer on a specific JPEG backend.
    pub fn with_backend(backend: Backend) -> Result<Self, PreviewError> {
        Ok(Self {
            compositor: Compositor::new(),
            jpeg: JpegEncoder::with_backend(backend)?,
        })
    }

    /// The JPEG backend in use.
    pub fn backend(&self) -> Backend {
        self.jpeg.backend()
    }

    /// Render one row into `jpeg` (replacing its contents).
    ///
    /// Returns `Ok(None)` and leaves `jpeg` untouched for an empty row (K34:
    /// nothing is produced, the caller must not publish anything); otherwise
    /// the layout that was rendered.
    pub fn render_into(
        &mut self,
        frames: &[PreviewFrame<'_>],
        selected: Option<i64>,
        jpeg: &mut Vec<u8>,
    ) -> Result<Option<Layout>, PreviewError> {
        let Some(img) = self.compositor.compose(frames, selected)? else {
            return Ok(None);
        };
        self.jpeg
            .encode_bgr(img.pixels, img.width, img.height, jpeg)?;
        Ok(Some(img.layout))
    }

    /// Compose one row once and hand the image to up to two consumers: the
    /// JPEG encoder (when `jpeg` is `Some`; its contents are replaced) and
    /// `on_image` (the H.264 preview, DV29), which sees the composed BGR
    /// image before it is encoded. With `jpeg = None` and an `on_image` that
    /// does nothing, only the composition runs.
    ///
    /// Returns `Ok(None)` for an empty row (K34): neither consumer is
    /// called.
    pub fn render_with(
        &mut self,
        frames: &[PreviewFrame<'_>],
        selected: Option<i64>,
        jpeg: Option<&mut Vec<u8>>,
        on_image: impl FnOnce(&Composed<'_>),
    ) -> Result<Option<Layout>, PreviewError> {
        let Some(img) = self.compositor.compose(frames, selected)? else {
            return Ok(None);
        };
        if let Some(jpeg) = jpeg {
            self.jpeg
                .encode_bgr(img.pixels, img.width, img.height, jpeg)?;
        }
        on_image(&img);
        Ok(Some(img.layout))
    }

    /// Render one row to a new JPEG buffer; `Ok(None)` for an empty row (K34).
    pub fn render(
        &mut self,
        frames: &[PreviewFrame<'_>],
        selected: Option<i64>,
    ) -> Result<Option<Vec<u8>>, PreviewError> {
        let mut jpeg = Vec::new();
        Ok(self.render_into(frames, selected, &mut jpeg)?.map(|_| jpeg))
    }
}

/// The default `preview.max_fps` for a rig of `n_cameras` (D24): 15 for ten or
/// more cameras, unlimited (`None`) below.
pub fn default_max_fps(n_cameras: usize) -> Option<f64> {
    (n_cameras >= MAX_FPS_CAMERA_THRESHOLD).then_some(DEFAULT_MAX_FPS_LARGE_RIG)
}

/// `preview.max_fps` pacing for the render thread: a render may start when
/// at least `1 / max_fps` has passed since the previous one started.
#[derive(Debug, Clone, Copy)]
pub struct Pacer {
    min_interval: Duration,
    last: Option<Instant>,
}

impl Pacer {
    /// A pacer for `max_fps`; `None`, zero, negative or non-finite values mean
    /// unlimited.
    pub fn new(max_fps: Option<f64>) -> Self {
        let min_interval = match max_fps {
            Some(fps) if fps.is_finite() && fps > 0.0 => Duration::from_secs_f64(1.0 / fps),
            _ => Duration::ZERO,
        };
        Self {
            min_interval,
            last: None,
        }
    }

    /// The smallest allowed time between two render starts.
    pub fn min_interval(&self) -> Duration {
        self.min_interval
    }

    /// How long to wait at `now` before the next render may start (zero when
    /// it may start immediately).
    pub fn wait(&self, now: Instant) -> Duration {
        match self.last {
            Some(last) => (last + self.min_interval).saturating_duration_since(now),
            None => Duration::ZERO,
        }
    }

    /// If a render may start at `now`, record it and return `true`.
    pub fn try_start(&mut self, now: Instant) -> bool {
        if self.wait(now).is_zero() {
            self.last = Some(now);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame<'a>(
        data: &'a [u8],
        w: usize,
        h: usize,
        format: RawPixelFormat,
        serial: &'a str,
    ) -> PreviewFrame<'a> {
        PreviewFrame {
            data,
            width: w,
            height: h,
            stride: w,
            format,
            serial,
        }
    }

    #[test]
    fn grid_shape_follows_python() {
        let shape = |n| {
            let g = GridGeometry::new(n, 2048, 1536).unwrap();
            (g.cols, g.rows)
        };
        let expect = [
            (1, 1),
            (2, 1),
            (2, 2),
            (2, 2),
            (3, 2),
            (3, 2),
            (3, 3),
            (3, 3),
            (3, 3),
            (4, 3),
            (4, 3),
            (4, 3),
            (4, 4),
            (4, 4),
            (4, 4),
            (4, 4),
            (5, 4),
        ];
        for (n, want) in (1..).zip(expect) {
            assert_eq!(shape(n), want, "n = {n}");
        }
        assert_eq!(GridGeometry::new(0, 2048, 1536), None);
        assert_eq!(GridGeometry::new(3, 0, 1536), None);
    }

    #[test]
    fn production_geometry() {
        // 12 cameras at 2048x1536: 4x3 grid of 512x512 cells, 1920x1080 out.
        let g = GridGeometry::new(12, 2048, 1536).unwrap();
        assert_eq!((g.cell_width, g.cell_height), (512, 512));
        assert_eq!((g.out_width, g.out_height), (1920, 1080));
        assert_eq!(g.cell_origin(0), (0, 0));
        assert_eq!(g.cell_origin(7), (1536, 512));
        assert_eq!(g.cell_origin(11), (1536, 1024));
        assert_eq!(single_size(2048, 1536), Some((1080, 810)));
        assert_eq!(single_size(0, 5), None);
    }

    #[test]
    fn selection_rules() {
        assert_eq!(selected_index(None, 4), None);
        assert_eq!(selected_index(Some(0), 4), Some(0));
        assert_eq!(selected_index(Some(3), 4), Some(3));
        assert_eq!(selected_index(Some(4), 4), None);
        assert_eq!(selected_index(Some(-1), 4), None);
        assert_eq!(selected_index(Some(i64::MAX), 4), None);
        assert_eq!(selected_index(Some(0), 0), None);
    }

    #[test]
    fn empty_row_is_a_no_op() {
        let mut r = Renderer::new();
        let mut jpeg = vec![1u8, 2, 3];
        for selected in [None, Some(0), Some(-1), Some(5)] {
            assert_eq!(r.render_into(&[], selected, &mut jpeg), Ok(None));
            assert_eq!(jpeg, [1, 2, 3], "the output buffer must be untouched");
            assert_eq!(r.render(&[], selected), Ok(None));
        }
        assert!(Compositor::new().compose(&[], None).unwrap().is_none());
    }

    /// `render_with` composes once and feeds the JPEG encoder and the
    /// image consumer; with no JPEG buffer only the consumer runs (DV29).
    #[test]
    fn render_with_matches_render_into_and_can_skip_the_jpeg() {
        let raw: Vec<u8> = (0..64 * 48).map(|i| (i * 7 % 251) as u8).collect();
        let frames = [frame(&raw, 64, 48, RawPixelFormat::BayerRG8, "20000001")];
        let mut r = Renderer::new();
        let mut want = Vec::new();
        let layout = r.render_into(&frames, None, &mut want).unwrap();
        let mut got = Vec::new();
        let mut seen = None;
        let layout2 = r
            .render_with(&frames, None, Some(&mut got), |img| {
                seen = Some((img.width, img.height, img.pixels.len()));
            })
            .unwrap();
        assert_eq!(layout, layout2);
        assert_eq!(got, want);
        let (w, h, len) = seen.expect("the image consumer ran");
        assert_eq!(len, w * h * 3);
        let mut called = false;
        assert!(r.render_with(&frames, None, None, |_| called = true).unwrap().is_some());
        assert!(called);
        let mut called = false;
        assert_eq!(r.render_with(&[], None, None, |_| called = true), Ok(None));
        assert!(!called, "K34: an empty row reaches no consumer");
    }

    #[test]
    fn degenerate_layouts_are_errors() {
        let raw = vec![0u8; 64];
        let mut c = Compositor::new();
        // Five 2x2 frames: 3 columns, cell width 0.
        let frames = vec![frame(&raw, 2, 2, RawPixelFormat::BayerRG8, "a"); 5];
        assert!(matches!(
            c.compose(&frames, None),
            Err(PreviewError::Degenerate {
                what: "grid cell",
                ..
            })
        ));
        // A 1-pixel-wide frame cannot be halved.
        let frames = [frame(&raw, 1, 8, RawPixelFormat::Mono8, "a")];
        assert!(matches!(
            c.compose(&frames, None),
            Err(PreviewError::Degenerate { .. })
        ));
        // Single view of a very wide frame: int(1080 * 1 / 2000) == 0.
        let wide = vec![0u8; 4000];
        let frames = [frame(&wide, 2000, 1, RawPixelFormat::Mono8, "a")];
        let err = c.compose(&frames, Some(0)).unwrap_err();
        assert!(matches!(
            err,
            PreviewError::Degenerate {
                what: "single-camera output",
                ..
            }
        ));
        assert!(err.to_string().contains("degenerate"));
    }

    #[test]
    fn short_buffers_are_errors() {
        let raw = vec![0u8; 100];
        let mut c = Compositor::new();
        let frames = [frame(&raw, 16, 8, RawPixelFormat::BayerBG8, "S1")];
        let err = c.compose(&frames, None).unwrap_err();
        assert!(
            matches!(&err, PreviewError::Geometry { serial, .. } if serial == "S1"),
            "{err}"
        );
        let err = c.compose(&frames, Some(0)).unwrap_err();
        assert!(
            matches!(&err, PreviewError::Pixel { serial, .. } if serial == "S1"),
            "{err}"
        );
        let frames = [frame(&raw, 16, 8, RawPixelFormat::Mono8, "S2")];
        assert!(matches!(
            c.compose(&frames, Some(0)),
            Err(PreviewError::Geometry { .. })
        ));
    }

    #[test]
    fn canvas_is_black_outside_cells_and_reused_safely() {
        // 3 frames of 10x6 -> 2x2 grid, cells 5x3; cell 3 and nothing else is black.
        let white = vec![255u8; 60];
        let frames = vec![frame(&white, 10, 6, RawPixelFormat::Mono8, ""); 3];
        let mut c = Compositor::new();
        let first: Vec<u8> = c.compose(&frames, None).unwrap().unwrap().pixels.to_vec();
        // Switch to another layout and back: stale cells must not survive.
        let four = vec![frame(&white, 10, 6, RawPixelFormat::Mono8, ""); 4];
        let all_white = c.compose(&four, None).unwrap().unwrap();
        assert!(all_white.pixels.iter().all(|&v| v == 255));
        let again = c.compose(&frames, None).unwrap().unwrap();
        assert_eq!(again.pixels, &first[..]);
        let (w, h) = (again.width, again.height);
        assert_eq!((w, h), (1800, 1080));
        assert_eq!(again.pixels[..3], [255, 255, 255]);
        assert_eq!(again.pixels[((h - 1) * w + (w - 1)) * 3..], [0, 0, 0]);
        assert!(matches!(again.layout, Layout::Grid(g) if (g.cols, g.rows) == (2, 2)));
    }

    #[test]
    fn mixed_frame_sizes_use_the_first_frames_geometry() {
        let a = vec![40u8; 16 * 12];
        let b = vec![200u8; 8 * 20];
        let frames = [
            frame(&a, 16, 12, RawPixelFormat::Mono8, ""),
            frame(&b, 8, 20, RawPixelFormat::Mono8, ""),
        ];
        let mut c = Compositor::new();
        let img = c.compose(&frames, None).unwrap().unwrap();
        let g = GridGeometry::new(2, 16, 12).unwrap();
        assert_eq!((img.width, img.height), (g.out_width, 1080));
        assert_eq!(img.pixels[..3], [40, 40, 40]);
        assert_eq!(
            img.pixels[(img.width - 1) * 3..img.width * 3],
            [200, 200, 200]
        );
    }

    #[test]
    fn max_fps_default_and_pacing() {
        assert_eq!(default_max_fps(9), None);
        assert_eq!(default_max_fps(10), Some(15.0));
        assert_eq!(default_max_fps(12), Some(15.0));

        let t0 = Instant::now();
        let mut p = Pacer::new(default_max_fps(12));
        assert_eq!(p.min_interval(), Duration::from_secs_f64(1.0 / 15.0));
        assert!(p.try_start(t0));
        assert!(
            !p.try_start(t0 + Duration::from_millis(34)),
            "29 Hz rows: every other one renders"
        );
        assert_eq!(
            p.wait(t0 + Duration::from_millis(34)),
            p.min_interval() - Duration::from_millis(34)
        );
        assert!(p.try_start(t0 + Duration::from_millis(69)));
        assert!(!p.try_start(t0 + Duration::from_millis(103)));

        for unlimited in [
            None,
            Some(0.0),
            Some(-3.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            let mut p = Pacer::new(unlimited);
            assert!(p.try_start(t0) && p.try_start(t0) && p.wait(t0).is_zero());
        }
    }
}
