//! Low-latency H.264 encoder for the `/video_ws?codec=h264|auto` preview
//! (issue #155, DV29).
//!
//! The preview compositor produces one packed BGR image per rendered row;
//! [`PreviewH264`] converts it to I420 with the crate's BT.601 converter
//! ([`crate::csc::bgr24_to_yuv420`]) and encodes it as one Annex-B access
//! unit. Keyframe access units carry the SPS and PPS in front of the IDR
//! slice (the encoder is opened with a global header, which is then
//! prepended to every keyframe), so a client can join at any keyframe.
//!
//! Encoder settings ([`PreviewH264Backend`]):
//!
//! * **CPU (default)**: `libx264`, `preset=ultrafast`, `tune=zerolatency`
//!   (no B-frames, no lookahead, one frame in, one access unit out),
//!   `crf=28`, at most four threads.
//! * **NVENC (opt-in)**: `h264_nvenc`, `preset=p1`, `tune=ull`,
//!   `zerolatency=1`, `bf=0`. Not the default because the recording lanes
//!   size their NVENC sessions at configure (`session_pool`); a preview
//!   session opened behind their back could make a lane's open fail.
//!
//! Both: GOP 30 frames, `forced-idr=1` so that [`PreviewH264::encode_bgr`]
//! with `force_idr` yields an IDR (sent when a new viewer connects).
//! H.264 4:2:0 needs even dimensions: an odd last column or row of the
//! composed image is dropped.
//!
//! Without the `ffmpeg-nvenc` feature the encoder does not exist and
//! [`available`] is `false`; the server then answers every
//! `/video_ws` connection with JPEG.

/// Which libavcodec H.264 encoder the preview uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PreviewH264Backend {
    /// `libx264` (`ultrafast`, `zerolatency`).
    #[default]
    Cpu,
    /// `h264_nvenc` (`p1`, `ull`), opt-in.
    Nvenc,
}

impl PreviewH264Backend {
    /// The libavcodec encoder name.
    pub const fn encoder_name(self) -> &'static str {
        match self {
            Self::Cpu => "libx264",
            Self::Nvenc => "h264_nvenc",
        }
    }

    /// `MCT_PREVIEW_H264_ENCODER`: `libx264`/`cpu` (default when unset or
    /// empty), `h264_nvenc`/`nvenc`, or `off`/`none` for no H.264 preview
    /// (`None`). An unknown value is `Err` with the value.
    pub fn from_setting(value: Option<&str>) -> Result<Option<Self>, String> {
        match value.map(str::trim).unwrap_or("") {
            "" | "libx264" | "cpu" => Ok(Some(Self::Cpu)),
            "h264_nvenc" | "nvenc" => Ok(Some(Self::Nvenc)),
            "off" | "none" => Ok(None),
            other => Err(other.to_owned()),
        }
    }

    /// The encoder options (besides geometry, GOP and frame rate).
    pub fn options(self) -> Vec<(String, String)> {
        let pairs: &[(&str, &str)] = match self {
            Self::Cpu => &[
                ("preset", "ultrafast"),
                ("tune", "zerolatency"),
                ("crf", "28"),
                ("forced-idr", "1"),
            ],
            Self::Nvenc => &[
                ("preset", "p1"),
                ("tune", "ull"),
                ("zerolatency", "1"),
                ("bf", "0"),
                ("forced-idr", "1"),
            ],
        };
        pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }
}

/// Keyframe interval of the preview stream, in frames.
pub const PREVIEW_GOP: u32 = 30;
/// The nominal frame rate the encoder is opened with (rate control only;
/// the preview is paced by the renderer).
pub const PREVIEW_NOMINAL_FPS: u32 = 15;

/// The coded size for a composed image of `width x height`: both rounded
/// down to even. `None` if either would be zero or exceeds `u16` (the
/// `CV01` header field).
pub fn coded_size(width: usize, height: usize) -> Option<(u16, u16)> {
    let (w, h) = (width & !1, height & !1);
    if w == 0 || h == 0 {
        return None;
    }
    Some((u16::try_from(w).ok()?, u16::try_from(h).ok()?))
}

/// One encoded access unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessUnit {
    /// Annex-B bytes; a keyframe starts with the SPS and PPS.
    pub data: Vec<u8>,
    /// The encoder flagged the packet as a keyframe.
    pub key: bool,
}

/// `true` if this build can encode the H.264 preview with `backend`
/// (FFmpeg linked and the encoder present). Does not open an encoder, so
/// it never touches a GPU.
pub fn available(backend: PreviewH264Backend) -> bool {
    imp::available(backend)
}

#[cfg(feature = "ffmpeg-nvenc")]
pub use imp::PreviewH264;

#[cfg(not(feature = "ffmpeg-nvenc"))]
mod imp {
    use super::PreviewH264Backend;

    pub(super) fn available(_backend: PreviewH264Backend) -> bool {
        false
    }
}

#[cfg(feature = "ffmpeg-nvenc")]
mod imp {
    use super::{coded_size, AccessUnit, PreviewH264Backend, PREVIEW_GOP, PREVIEW_NOMINAL_FPS};
    use crate::csc::{bgr24_to_yuv420, ChromaLayout, ColorRange};
    use crate::ffi::enc::{Encoder, EncoderParams, Received, VideoFrame};
    use crate::ffi::{cstring, init, sys, AvError};

    pub(super) fn available(backend: PreviewH264Backend) -> bool {
        init();
        let Ok(name) = cstring(backend.encoder_name(), "avcodec_find_encoder_by_name") else {
            return false;
        };
        // SAFETY: a lookup in libavcodec's static encoder table.
        !unsafe { sys::avcodec_find_encoder_by_name(name.as_ptr()) }.is_null()
    }

    /// One open preview encoder for a fixed coded size.
    pub struct PreviewH264 {
        encoder: Encoder,
        frame: VideoFrame,
        /// The SPS/PPS (Annex-B) from the encoder's global header.
        config: Vec<u8>,
        width: u16,
        height: u16,
        next_pts: i64,
    }

    impl std::fmt::Debug for PreviewH264 {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PreviewH264")
                .field("encoder", &self.encoder.name())
                .field("width", &self.width)
                .field("height", &self.height)
                .finish_non_exhaustive()
        }
    }

    impl PreviewH264 {
        /// Open an encoder for composed images of `width x height` (the
        /// coded size is [`coded_size`]).
        pub fn open(backend: PreviewH264Backend, width: usize, height: usize) -> Result<Self, AvError> {
            let invalid = || {
                AvError::new(sys::AVERROR(libc::EINVAL), format!("preview size {width}x{height}"))
            };
            let (w, h) = coded_size(width, height).ok_or_else(invalid)?;
            let params = EncoderParams {
                name: backend.encoder_name().to_owned(),
                width: u32::from(w),
                height: u32::from(h),
                layout: ChromaLayout::Planar,
                fps: (PREVIEW_NOMINAL_FPS, 1),
                gop: PREVIEW_GOP,
                color_range: ColorRange::Limited,
                qscale: None,
                threads: match backend {
                    PreviewH264Backend::Cpu => Some(4),
                    PreviewH264Backend::Nvenc => None,
                },
                options: backend.options(),
            };
            let encoder = Encoder::open(&params)?;
            // SAFETY: `open` checked that the global header exists.
            let config = unsafe {
                let ctx = encoder.context();
                std::slice::from_raw_parts((*ctx).extradata, (*ctx).extradata_size as usize).to_vec()
            };
            let frame = VideoFrame::new(u32::from(w), u32::from(h), ChromaLayout::Planar)?;
            Ok(Self { encoder, frame, config, width: w, height: h, next_pts: 0 })
        }

        /// The coded size.
        pub fn size(&self) -> (u16, u16) {
            (self.width, self.height)
        }

        /// The libavcodec encoder name.
        pub fn encoder_name(&self) -> &str {
            self.encoder.name()
        }

        /// Encode one packed BGR image (`width * 3` bytes per row) of the
        /// size the encoder was opened for, appending the access units it
        /// produced to `out` (one with the zero-latency settings).
        /// `force_idr` makes this frame an IDR.
        pub fn encode_bgr(
            &mut self,
            bgr: &[u8],
            width: usize,
            height: usize,
            force_idr: bool,
            out: &mut Vec<AccessUnit>,
        ) -> Result<(), AvError> {
            if coded_size(width, height) != Some((self.width, self.height)) || bgr.len() < width * height * 3
            {
                return Err(AvError::new(
                    sys::AVERROR(libc::EINVAL),
                    format!(
                        "preview image {width}x{height} for an encoder of {}x{}",
                        self.width, self.height
                    ),
                ));
            }
            {
                let mut planes = self.frame.planes_mut()?;
                bgr24_to_yuv420(
                    bgr,
                    width * 3,
                    usize::from(self.width),
                    usize::from(self.height),
                    &mut planes,
                )
                .map_err(|e| AvError::new(sys::AVERROR(libc::EINVAL), e.to_string()))?;
            }
            let pts = self.next_pts;
            self.next_pts += 1;
            loop {
                if self.encoder.send(&mut self.frame, pts, force_idr)? {
                    break;
                }
                // EAGAIN: read what is ready, then send again.
                self.drain(out)?;
            }
            self.drain(out)
        }

        fn drain(&mut self, out: &mut Vec<AccessUnit>) -> Result<(), AvError> {
            loop {
                match self.encoder.receive()? {
                    Received::Packet { key, size } => {
                        let packet = self.encoder.packet();
                        // SAFETY: a received packet holds `size` bytes at `data`.
                        let bytes = unsafe { std::slice::from_raw_parts((*packet).data, size) };
                        let mut data = Vec::with_capacity(size + if key { self.config.len() } else { 0 });
                        if key {
                            data.extend_from_slice(&self.config);
                        }
                        data.extend_from_slice(bytes);
                        out.push(AccessUnit { data, key });
                    }
                    Received::Again | Received::Eof => return Ok(()),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_and_coded_size() {
        assert_eq!(PreviewH264Backend::from_setting(None), Ok(Some(PreviewH264Backend::Cpu)));
        assert_eq!(PreviewH264Backend::from_setting(Some(" ")), Ok(Some(PreviewH264Backend::Cpu)));
        assert_eq!(
            PreviewH264Backend::from_setting(Some("h264_nvenc")),
            Ok(Some(PreviewH264Backend::Nvenc))
        );
        assert_eq!(PreviewH264Backend::from_setting(Some("off")), Ok(None));
        assert_eq!(PreviewH264Backend::from_setting(Some("x")), Err("x".to_owned()));
        assert_eq!(coded_size(1919, 1081), Some((1918, 1080)));
        assert_eq!(coded_size(1, 10), None);
        assert_eq!(coded_size(70_000, 10), None);
        let cpu = PreviewH264Backend::Cpu.options();
        assert!(cpu.contains(&("tune".to_owned(), "zerolatency".to_owned())));
        assert!(cpu.contains(&("forced-idr".to_owned(), "1".to_owned())));
        let nvenc = PreviewH264Backend::Nvenc.options();
        assert!(nvenc.contains(&("bf".to_owned(), "0".to_owned())));
    }

    #[cfg(not(feature = "ffmpeg-nvenc"))]
    #[test]
    fn unavailable_without_ffmpeg() {
        assert!(!available(PreviewH264Backend::Cpu));
        assert!(!available(PreviewH264Backend::Nvenc));
    }

    /// libx264 only: NVENC is never opened by the tests (no GPU use).
    #[cfg(feature = "ffmpeg-nvenc")]
    mod libx264 {
        use super::super::*;

        fn nal_types(stream: &[u8]) -> Vec<u8> {
            let mut types = Vec::new();
            let mut i = 0;
            while i + 3 < stream.len() {
                if stream[i..i + 3] == [0, 0, 1] {
                    types.push(stream[i + 3] & 0x1f);
                    i += 3;
                } else {
                    i += 1;
                }
            }
            types
        }

        fn image(w: usize, h: usize, t: usize) -> Vec<u8> {
            (0..w * h * 3).map(|i| ((i / 3 + t * 5) % 256) as u8).collect()
        }

        #[test]
        fn first_unit_is_sps_pps_idr_and_forced_idr_works() {
            assert!(available(PreviewH264Backend::Cpu));
            // Odd size: coded 160x90.
            let (w, h) = (161, 91);
            let mut enc = PreviewH264::open(PreviewH264Backend::Cpu, w, h).unwrap();
            assert_eq!(enc.size(), (160, 90));
            assert_eq!(enc.encoder_name(), "libx264");
            let mut units = Vec::new();
            for t in 0..5 {
                let before = units.len();
                enc.encode_bgr(&image(w, h, t), w, h, t == 3, &mut units).unwrap();
                assert_eq!(units.len(), before + 1, "zero latency: one unit per frame (t = {t})");
            }
            let first = nal_types(&units[0].data);
            assert!(units[0].key);
            let (sps, pps, idr) = (
                first.iter().position(|&t| t == 7).unwrap(),
                first.iter().position(|&t| t == 8).unwrap(),
                first.iter().position(|&t| t == 5).unwrap(),
            );
            assert!(sps < idr && pps < idr, "{first:?}");
            for t in [1, 2, 4] {
                assert!(!units[t].key, "t = {t}");
                let types = nal_types(&units[t].data);
                assert!(!types.contains(&5) && !types.contains(&7), "t = {t}: {types:?}");
            }
            assert!(units[3].key, "forced IDR");
            let forced = nal_types(&units[3].data);
            assert!(forced.contains(&7) && forced.contains(&8) && forced.contains(&5), "{forced:?}");
        }

        #[test]
        fn wrong_size_is_an_error() {
            let mut enc = PreviewH264::open(PreviewH264Backend::Cpu, 64, 48).unwrap();
            let mut units = Vec::new();
            assert!(enc.encode_bgr(&image(32, 48, 0), 32, 48, false, &mut units).is_err());
            assert!(PreviewH264::open(PreviewH264Backend::Cpu, 1, 48).is_err());
        }
    }
}
