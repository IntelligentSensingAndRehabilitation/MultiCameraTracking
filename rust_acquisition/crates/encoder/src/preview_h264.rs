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
//! * **VAAPI (opt-in)**: `h264_vaapi` on the recorder's default render node
//!   ([`VaapiSettings`](crate::vaapi::VaapiSettings)), constrained baseline,
//!   constant quantiser, `async_depth=1` where the FFmpeg release has it. The
//!   low-power entrypoint is tried first; GPUs without one for H.264 (Arrow
//!   Lake) use the normal one. Opt-in like NVENC: on such hosts the recording
//!   lanes share the same engine.
//!
//! All: no B-frames, a GOP of at most 30 frames, and
//! [`PreviewH264::encode_bgr`] with `force_idr` yields an IDR (sent when a new
//! viewer connects and at least once per second).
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
    /// `h264_vaapi` (low power where the GPU has it), opt-in.
    Vaapi,
}

impl PreviewH264Backend {
    /// The libavcodec encoder name.
    pub const fn encoder_name(self) -> &'static str {
        match self {
            Self::Cpu => "libx264",
            Self::Nvenc => "h264_nvenc",
            Self::Vaapi => "h264_vaapi",
        }
    }

    /// `MCT_PREVIEW_H264_ENCODER`: `libx264`/`cpu` (default when unset or
    /// empty), `h264_nvenc`/`nvenc`, `h264_vaapi`/`vaapi`, or `off`/`none` for
    /// no H.264 preview (`None`). An unknown value is `Err` with the value.
    pub fn from_setting(value: Option<&str>) -> Result<Option<Self>, String> {
        match value.map(str::trim).unwrap_or("") {
            "" | "libx264" | "cpu" => Ok(Some(Self::Cpu)),
            "h264_nvenc" | "nvenc" => Ok(Some(Self::Nvenc)),
            "h264_vaapi" | "vaapi" => Ok(Some(Self::Vaapi)),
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
            // A frame submitted as intra is always an IDR.
            Self::Vaapi => &[("profile", "constrained_baseline"), ("rc_mode", "CQP"), ("qp", "28")],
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
    use crate::ffi::hw::{HwFrames, VaapiFrames};
    use crate::ffi::{cstring, init, sys, with_quiet_log, AvError};
    use crate::vaapi::VaapiSettings;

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
        /// VAAPI: the surfaces `frame` is uploaded to.
        surfaces: Option<VaapiFrames>,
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
            let layout = match backend {
                PreviewH264Backend::Vaapi => ChromaLayout::Nv12,
                PreviewH264Backend::Cpu | PreviewH264Backend::Nvenc => ChromaLayout::Planar,
            };
            let mut params = EncoderParams {
                name: backend.encoder_name().to_owned(),
                width: u32::from(w),
                height: u32::from(h),
                layout,
                fps: (PREVIEW_NOMINAL_FPS, 1),
                gop: PREVIEW_GOP,
                color_range: ColorRange::Limited,
                qscale: None,
                threads: match backend {
                    PreviewH264Backend::Cpu => Some(4),
                    PreviewH264Backend::Nvenc | PreviewH264Backend::Vaapi => None,
                },
                options: backend.options(),
            };
            let (encoder, surfaces) = match backend {
                PreviewH264Backend::Cpu | PreviewH264Backend::Nvenc => (Encoder::open(&params)?, None),
                PreviewH264Backend::Vaapi => {
                    let frames = VaapiFrames::new(&VaapiSettings::default().device, u32::from(w), u32::from(h))?;
                    // One frame in, one out: newer FFmpeg releases queue two
                    // by default; 4.4 has no such option and no queue.
                    if sys::LIBAVCODEC_VERSION_MAJOR >= 60 {
                        params.options.push(("async_depth".to_owned(), "1".to_owned()));
                    }
                    let hw = Some(HwFrames::Vaapi(&frames));
                    let mut low_power = params.clone();
                    low_power.options.push(("low_power".to_owned(), "1".to_owned()));
                    let encoder = with_quiet_log(|| Encoder::open_with(&low_power, hw))
                        .or_else(|_| Encoder::open_with(&params, hw))?;
                    (encoder, Some(frames))
                }
            };
            // SAFETY: `open` checked that the global header exists.
            let config = unsafe {
                let ctx = encoder.context();
                std::slice::from_raw_parts((*ctx).extradata, (*ctx).extradata_size as usize).to_vec()
            };
            let frame = VideoFrame::new(u32::from(w), u32::from(h), layout)?;
            Ok(Self { encoder, frame, surfaces, config, width: w, height: h, next_pts: 0 })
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
            let mut surface = match &self.surfaces {
                Some(surfaces) => Some(surfaces.upload(&self.frame)?),
                None => None,
            };
            loop {
                let sent = match &mut surface {
                    Some(surface) => self.encoder.send_device(surface, pts, force_idr)?,
                    None => self.encoder.send(&mut self.frame, pts, force_idr)?,
                };
                if sent {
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
        assert_eq!(
            PreviewH264Backend::from_setting(Some("vaapi")),
            Ok(Some(PreviewH264Backend::Vaapi))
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
        assert!(!available(PreviewH264Backend::Vaapi));
    }

    /// libx264, and VAAPI where the host has it. NVENC is never opened by the
    /// tests.
    #[cfg(feature = "ffmpeg-nvenc")]
    mod libav {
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
        fn libx264_stream_contract() {
            assert!(available(PreviewH264Backend::Cpu));
            // Odd size: coded 320x240.
            let enc = PreviewH264::open(PreviewH264Backend::Cpu, 321, 241).unwrap();
            assert_eq!(enc.encoder_name(), "libx264");
            assert_stream_contract(enc);
        }

        /// Not run on a host without a VAAPI H.264 encoder, unless
        /// `MCT_REQUIRE_VAAPI` is set.
        #[test]
        fn vaapi_stream_contract() {
            match PreviewH264::open(PreviewH264Backend::Vaapi, 321, 241) {
                Ok(enc) => {
                    assert_eq!(enc.encoder_name(), "h264_vaapi");
                    assert_stream_contract(enc);
                }
                Err(reason) => {
                    assert!(std::env::var_os("MCT_REQUIRE_VAAPI").is_none(), "VAAPI unavailable: {reason}");
                    println!("VAAPI test not run: {reason}");
                }
            }
        }

        /// One access unit per frame; the first and the forced one are
        /// SPS + PPS + IDR, the others P slices.
        fn assert_stream_contract(mut enc: PreviewH264) {
            let (w, h) = (321, 241);
            assert_eq!(enc.size(), (320, 240));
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
