//! JPEG encoding of the composed preview image.
//!
//! Python encodes with `cv2.imencode(".jpg", frame)` (`fastapi.py:1868-1870`):
//! libjpeg defaults, i.e. baseline JPEG, quality 95, 4:2:0 chroma subsampling,
//! standard Huffman tables. The input array is read as **BGR**. This module
//! produces a JPEG with the same parameters from the same channel order.
//!
//! Two backends:
//!
//! * [`Backend::JpegEncoder`]: the pure-Rust `jpeg-encoder` crate. Always
//!   available; the fallback.
//! * `Backend::TurboJpeg`: libjpeg-turbo through the `turbojpeg` crate, behind
//!   the `turbojpeg` cargo feature (owner decision D24). It needs cmake at
//!   build time, and **nasm** for its SIMD code. Measured on a 1920x1080
//!   preview (i9-12900K P-core): 3.6 ms with SIMD, against 13 ms for
//!   `jpeg-encoder`; but built **without nasm** libjpeg-turbo is plain C and
//!   takes about 19 ms, slower than the fallback. Enable the feature only on
//!   build hosts that have nasm. With the same parameters libjpeg-turbo writes
//!   the same file sizes as cv2 (which bundles libjpeg-turbo too).
//!
//! [`Backend::preferred`] is libjpeg-turbo when it is compiled in. The JPEG
//! bytes of the two backends (and of cv2) differ; the decoded images agree to
//! within rounding, which is what the preview parity contract measures (plan
//! §7.10: same dimensions, MAE <= 2, SSIM >= 0.98).

/// JPEG quality of the preview (`cv2.imencode` default).
pub const QUALITY: u8 = 95;

/// Which JPEG library encodes the preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// The pure-Rust `jpeg-encoder` crate.
    JpegEncoder,
    /// libjpeg-turbo (`turbojpeg` feature).
    #[cfg(feature = "turbojpeg")]
    TurboJpeg,
}

impl Backend {
    /// libjpeg-turbo when this build has it, otherwise `jpeg-encoder`.
    pub const fn preferred() -> Self {
        #[cfg(feature = "turbojpeg")]
        {
            Self::TurboJpeg
        }
        #[cfg(not(feature = "turbojpeg"))]
        {
            Self::JpegEncoder
        }
    }

    /// Every backend compiled into this build.
    pub fn available() -> &'static [Backend] {
        &[
            Self::JpegEncoder,
            #[cfg(feature = "turbojpeg")]
            Self::TurboJpeg,
        ]
    }

    /// A short name for logs and benchmark output.
    pub const fn name(self) -> &'static str {
        match self {
            Self::JpegEncoder => "jpeg-encoder",
            #[cfg(feature = "turbojpeg")]
            Self::TurboJpeg => "libjpeg-turbo",
        }
    }
}

/// Why an image could not be encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JpegError {
    /// A JPEG dimension must be in `1..=65535`.
    BadDimensions {
        /// Image width in pixels.
        width: usize,
        /// Image height in pixels.
        height: usize,
    },
    /// The pixel buffer is not `width * height * 3` bytes.
    BadBuffer {
        /// Bytes given.
        len: usize,
        /// Bytes the geometry needs.
        need: usize,
    },
    /// The JPEG library reported an error.
    Library {
        /// Which backend failed.
        backend: &'static str,
        /// The library's message.
        message: String,
    },
}

impl std::fmt::Display for JpegError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadDimensions { width, height } => {
                write!(f, "JPEG dimensions {width}x{height} are outside 1..=65535")
            }
            Self::BadBuffer { len, need } => {
                write!(f, "JPEG input holds {len} bytes, the geometry needs {need}")
            }
            Self::Library { backend, message } => write!(f, "{backend}: {message}"),
        }
    }
}

impl std::error::Error for JpegError {}

/// A reusable JPEG encoder with the preview's fixed parameters.
pub struct JpegEncoder {
    backend: Backend,
    #[cfg(feature = "turbojpeg")]
    turbo: Option<turbojpeg::Compressor>,
}

impl std::fmt::Debug for JpegEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JpegEncoder")
            .field("backend", &self.backend)
            .finish()
    }
}

impl Default for JpegEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JpegEncoder {
    /// An encoder on [`Backend::preferred`]. If libjpeg-turbo cannot be
    /// initialised the encoder falls back to `jpeg-encoder` and logs it once.
    pub fn new() -> Self {
        match Self::with_backend(Backend::preferred()) {
            Ok(enc) => enc,
            Err(err) => {
                tracing::warn!(error = %err, "preview: falling back to the jpeg-encoder backend");
                Self::fallback()
            }
        }
    }

    /// The always-available pure-Rust encoder.
    fn fallback() -> Self {
        Self {
            backend: Backend::JpegEncoder,
            #[cfg(feature = "turbojpeg")]
            turbo: None,
        }
    }

    /// An encoder on a specific backend.
    pub fn with_backend(backend: Backend) -> Result<Self, JpegError> {
        match backend {
            Backend::JpegEncoder => Ok(Self::fallback()),
            #[cfg(feature = "turbojpeg")]
            Backend::TurboJpeg => {
                let mut c = turbojpeg::Compressor::new().map_err(turbo_err)?;
                c.set_quality(i32::from(QUALITY)).map_err(turbo_err)?;
                c.set_subsamp(turbojpeg::Subsamp::Sub2x2)
                    .map_err(turbo_err)?;
                Ok(Self {
                    backend,
                    turbo: Some(c),
                })
            }
        }
    }

    /// The backend in use.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Encode a packed BGR image (`width * height * 3` bytes, no row padding)
    /// as `cv2.imencode(".jpg", image)` would, replacing the contents of `out`.
    pub fn encode_bgr(
        &mut self,
        bgr: &[u8],
        width: usize,
        height: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), JpegError> {
        let dims = JpegError::BadDimensions { width, height };
        let (w16, h16) = match (u16::try_from(width), u16::try_from(height)) {
            (Ok(w), Ok(h)) if w > 0 && h > 0 => (w, h),
            _ => return Err(dims),
        };
        let need = width * height * 3;
        if bgr.len() != need {
            return Err(JpegError::BadBuffer {
                len: bgr.len(),
                need,
            });
        }
        out.clear();
        match self.backend {
            Backend::JpegEncoder => {
                let mut enc = jpeg_encoder::Encoder::new(&mut *out, QUALITY);
                enc.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_2_0);
                enc.encode(bgr, w16, h16, jpeg_encoder::ColorType::Bgr)
                    .map_err(|e| JpegError::Library {
                        backend: Backend::JpegEncoder.name(),
                        message: e.to_string(),
                    })
            }
            #[cfg(feature = "turbojpeg")]
            Backend::TurboJpeg => {
                let Some(c) = self.turbo.as_mut() else {
                    return Err(JpegError::Library {
                        backend: Backend::TurboJpeg.name(),
                        message: "compressor not initialised".into(),
                    });
                };
                let image = turbojpeg::Image {
                    pixels: bgr,
                    width,
                    pitch: width * 3,
                    height,
                    format: turbojpeg::PixelFormat::BGR,
                };
                let cap = c.buf_len(width, height).map_err(turbo_err)?;
                out.resize(cap, 0);
                let len = c.compress_to_slice(image, out).map_err(turbo_err)?;
                out.truncate(len);
                Ok(())
            }
        }
    }
}

#[cfg(feature = "turbojpeg")]
fn turbo_err(e: turbojpeg::Error) -> JpegError {
    JpegError::Library {
        backend: Backend::TurboJpeg.name(),
        message: e.to_string(),
    }
}

/// What a JPEG's frame header says: `(width, height, components, luma
/// sampling byte)`. `None` if `jpeg` has no baseline/progressive SOF marker.
/// Used by tests and diagnostics to check the stream parameters.
pub fn frame_header(jpeg: &[u8]) -> Option<(usize, usize, u8, u8)> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return None;
    }
    let mut at = 2;
    while at + 4 <= jpeg.len() {
        if jpeg[at] != 0xFF {
            return None;
        }
        let marker = jpeg[at + 1];
        let len = usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        if matches!(marker, 0xC0..=0xC2) {
            let seg = jpeg.get(at + 4..at + 2 + len)?;
            if seg.len() < 9 {
                return None;
            }
            let height = usize::from(u16::from_be_bytes([seg[1], seg[2]]));
            let width = usize::from(u16::from_be_bytes([seg[3], seg[4]]));
            return Some((width, height, seg[5], seg[7]));
        }
        if marker == 0xDA {
            return None;
        }
        at += 2 + len;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                v.extend_from_slice(&[
                    (x * 255 / w) as u8,
                    (y * 255 / h) as u8,
                    ((x + y) % 256) as u8,
                ]);
            }
        }
        v
    }

    #[test]
    fn every_backend_writes_a_baseline_420_jpeg() {
        let (w, h) = (130usize, 71usize);
        let img = gradient(w, h);
        for &backend in Backend::available() {
            let mut enc = JpegEncoder::with_backend(backend).unwrap();
            assert_eq!(enc.backend(), backend);
            let mut out = vec![1, 2, 3];
            enc.encode_bgr(&img, w, h, &mut out).unwrap();
            assert_eq!(&out[..2], &[0xFF, 0xD8], "{}", backend.name());
            assert_eq!(&out[out.len() - 2..], &[0xFF, 0xD9]);
            // 3 components, luma sampled 2x2 = 4:2:0, as cv2.imencode writes.
            assert_eq!(
                frame_header(&out),
                Some((w, h, 3, 0x22)),
                "{}",
                backend.name()
            );
            // The encoder is reusable and deterministic.
            let mut again = Vec::new();
            enc.encode_bgr(&img, w, h, &mut again).unwrap();
            assert_eq!(out, again);
        }
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        let mut enc = JpegEncoder::new();
        let mut out = Vec::new();
        assert_eq!(
            enc.encode_bgr(&[0; 11], 2, 2, &mut out),
            Err(JpegError::BadBuffer { len: 11, need: 12 })
        );
        assert_eq!(
            enc.encode_bgr(&[], 0, 4, &mut out),
            Err(JpegError::BadDimensions {
                width: 0,
                height: 4
            })
        );
        assert!(matches!(
            enc.encode_bgr(&[], 70_000, 1, &mut out),
            Err(JpegError::BadDimensions { .. })
        ));
        assert!(JpegError::BadBuffer { len: 1, need: 2 }
            .to_string()
            .contains("needs 2"));
    }

    #[test]
    fn preferred_backend_follows_the_feature() {
        assert_eq!(
            Backend::preferred() == Backend::JpegEncoder,
            !cfg!(feature = "turbojpeg")
        );
        assert!(Backend::available().contains(&Backend::preferred()));
        assert_eq!(frame_header(b"not a jpeg"), None);
    }
}
