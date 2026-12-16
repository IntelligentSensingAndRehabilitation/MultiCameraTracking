//! `Mono8` frames to YUV 4:2:0 through the Mono LUT (plan §6.4 "Pixel path",
//! WP30).
//!
//! Python writes `Mono8` cameras with `cv2.VideoWriter(..., isColor=False)`
//! (`flir_recording_api.py:545-552`). The FFmpeg backend then feeds GRAY8 to
//! swscale, which treats grey input as full range and converts it to the
//! limited-range `yuv420p` the codec stores. The mapping is per pixel:
//!
//! ```text
//! Y = L[raw],  L[x] = round(16 + x * 219 / 255)      U = V = 128
//! ```
//!
//! `L` was not assumed but **measured** by `oracle/gen_debayer.py`, three ways
//! that agree on all 256 entries: (1) 256 flat frames written by
//! `cv2.VideoWriter(isColor=False)` with the `mp4v` codec and the raw decoded Y
//! plane read back, (2) `sws_scale` GRAY8 -> YUV420P on a 0..255 ramp through
//! the FFmpeg command line, (3) the closed form above. The measured table is
//! committed as `fixtures/debayer/mono_lut.npy`, and a test compares
//! [`MONO_LUT`] with it.
//!
//! Since `L` maps 0..=255 onto 16..=235, Mono streams are tagged limited range
//! ([`COLOR_RANGE`]), like the colour streams.

use crate::csc::{chroma_dims, ChromaMut, ColorRange, Yuv420Mut, BLACK_UV};
use crate::debayer::{check_plane, PixelError};

/// The sample range of Mono streams: the LUT maps onto 16..=235.
pub const COLOR_RANGE: ColorRange = ColorRange::Limited;

const fn build_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut x = 0usize;
    while x < 256 {
        // round(x * 219 / 255) in integers; the quotient is never a tie
        // because 2 * 219 * x is even and 255 is odd.
        lut[x] = (16 + (2 * 219 * x + 255) / (2 * 255)) as u8;
        x += 1;
    }
    lut
}

/// The luma of each raw `Mono8` value (module docs).
pub const MONO_LUT: [u8; 256] = build_lut();

/// Convert a `Mono8` frame (`height` rows of `width` bytes, `stride` bytes
/// apart) to YUV 4:2:0: `Y = MONO_LUT[raw]`, `U = V = 128`.
pub fn mono_to_yuv420(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    out: &mut Yuv420Mut<'_>,
) -> Result<(), PixelError> {
    check_plane(
        "mono source",
        src.len(),
        width,
        height,
        stride,
        (width, height),
    )?;
    out.check(width, height)?;
    if width == 0 || height == 0 {
        return Ok(());
    }
    for (src_row, dst_row) in src
        .chunks(stride)
        .zip(out.y.chunks_mut(out.y_stride))
        .take(height)
    {
        for (d, &s) in dst_row[..width].iter_mut().zip(&src_row[..width]) {
            *d = MONO_LUT[usize::from(s)];
        }
    }
    let (cw, ch) = chroma_dims(width, height);
    match &mut out.chroma {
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

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::csc::{ChromaLayout, FrameConverter, Yuv420Buf, BLACK_Y};
    use crate::debayer::testutil::*;
    use crate::sink::RawPixelFormat;

    #[derive(Debug, Deserialize)]
    struct MonoCase {
        id: String,
        width: usize,
        height: usize,
        mono_file: String,
        i420_file: String,
        i420_sha256: String,
    }

    #[derive(Debug, Deserialize)]
    struct MonoFile {
        lut_file: String,
        lut_sha256: String,
        color_range: String,
        cases: Vec<MonoCase>,
    }

    fn load() -> MonoFile {
        let text = std::fs::read_to_string(fixture_dir().join("mono_cases.json"))
            .expect("mono_cases.json");
        serde_json::from_str(&text).expect("parse mono_cases.json")
    }

    /// WP30 acceptance: the LUT equals the table measured through
    /// `cv2.VideoWriter(isColor=False)` and swscale.
    #[test]
    fn lut_matches_the_measured_table() {
        let dir = fixture_dir();
        let file = load();
        let (shape, lut) = read_npy_u8(&dir.join(&file.lut_file));
        assert_eq!(shape, [256]);
        assert_eq!(sha256_hex(&[&lut]), file.lut_sha256);
        assert_eq!(MONO_LUT.as_slice(), lut.as_slice());
        // The range tag follows what the table implies (plan §6.4).
        let implied = if lut[0] == 16 && lut[255] == 235 {
            "tv"
        } else if lut.iter().enumerate().all(|(i, &v)| usize::from(v) == i) {
            "pc"
        } else {
            "neither"
        };
        assert_eq!(implied, file.color_range);
        assert_eq!(COLOR_RANGE.ffmpeg_name(), file.color_range);
        assert_eq!(
            MONO_LUT[0], BLACK_Y,
            "a placeholder is the same black in mono and colour"
        );
    }

    #[test]
    fn lut_is_monotonic_and_limited_range() {
        assert!(MONO_LUT
            .windows(2)
            .all(|w| w[0] <= w[1] && w[1] - w[0] <= 1));
        assert_eq!((MONO_LUT[0], MONO_LUT[128], MONO_LUT[255]), (16, 126, 235));
    }

    /// Mono frames against the reference frames written by the generator
    /// (swscale GRAY8 -> YUV420P output on the same input), through both the
    /// direct function and the [`FrameConverter`].
    #[test]
    fn mono_frames_match_swscale_goldens() {
        let dir = fixture_dir();
        let cases = load().cases;
        assert!(cases.len() >= 4);
        for case in &cases {
            let (shape, mono) = read_npy_u8(&dir.join(&case.mono_file));
            assert_eq!(shape, [case.height, case.width], "{}", case.id);
            for layout in [ChromaLayout::Planar, ChromaLayout::Nv12] {
                let mut direct = Yuv420Buf::new(case.width, case.height, layout).unwrap();
                mono_to_yuv420(
                    &mono,
                    case.width,
                    case.width,
                    case.height,
                    &mut direct.as_mut(),
                )
                .unwrap();
                assert_matches_golden(
                    &format!("{} {layout:?}", case.id),
                    &direct.to_i420(),
                    &case.i420_sha256,
                    Some(&case.i420_file),
                    &dir,
                    case.width,
                );
                let mut via = Yuv420Buf::new(case.width, case.height, layout).unwrap();
                FrameConverter::new(RawPixelFormat::Mono8, case.width, case.height)
                    .unwrap()
                    .convert(&mono, case.width, &mut via.as_mut())
                    .unwrap();
                assert_eq!(via, direct, "{}", case.id);
            }
        }
    }

    #[test]
    fn strides_and_errors() {
        let (w, h, stride) = (5usize, 3usize, 8usize);
        let mut src = vec![0xFFu8; stride * (h - 1) + w];
        for y in 0..h {
            for x in 0..w {
                src[y * stride + x] = (y * 50 + x) as u8;
            }
        }
        let (mut y, mut uv) = (vec![1u8; 7 * h], vec![2u8; 9 * 2]);
        let mut out = Yuv420Mut {
            y: &mut y,
            y_stride: 7,
            chroma: ChromaMut::Nv12 {
                uv: &mut uv,
                stride: 9,
            },
        };
        mono_to_yuv420(&src, stride, w, h, &mut out).unwrap();
        for (r, row) in y.chunks(7).enumerate() {
            for x in 0..w {
                assert_eq!(row[x], MONO_LUT[r * 50 + x]);
            }
            assert_eq!(&row[w..], [1, 1], "y padding untouched");
        }
        for row in uv.chunks(9) {
            assert_eq!(&row[..6], [128; 6]);
            assert_eq!(&row[6..], [2; 3], "uv padding untouched");
        }
        let mut out = Yuv420Mut {
            y: &mut y,
            y_stride: 7,
            chroma: ChromaMut::Nv12 {
                uv: &mut uv,
                stride: 9,
            },
        };
        assert_eq!(
            mono_to_yuv420(&src[..10], stride, w, h, &mut out),
            Err(PixelError::BufferTooSmall {
                what: "mono source",
                len: 10,
                need: 21
            })
        );
    }
}
