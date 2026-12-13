//! H.264 preview on `/api/v1/video_ws` (issue #155, DV29).
//!
//! Python's `/video_ws` streams one standalone JPEG per rendered row
//! (`fa:1987`). That is still the default here, byte for byte. A client may
//! ask for a low-latency H.264 stream instead with `?codec=h264` or
//! `?codec=auto`; it then receives `CV01`-framed Annex-B access units
//! ([`preview::cv01`]), starting at an IDR with SPS/PPS that is forced when
//! it connects.
//!
//! Negotiation ([`negotiate`]):
//!
//! | Query | Encoder available | Stream |
//! |---|---|---|
//! | none, `codec=jpeg`, anything unknown | – | JPEG (unchanged) |
//! | `codec=h264` or `codec=auto` | yes | H.264 (`CV01`) |
//! | `codec=h264` or `codec=auto` | no | JPEG |
//!
//! Falling back to JPEG never breaks a client: clients tell the formats
//! apart by the first bytes of each message (`FF D8` vs `"CV01"`).
//!
//! The encoder is available when the server is built with `ffmpeg-nvenc`
//! (libavcodec linked) and `MCT_PREVIEW_H264_ENCODER` is not `off`
//! ([`ServerConfig::preview_h264`](crate::state::ServerConfig)). It is opened
//! only while an H.264 viewer is connected.

use std::sync::Arc;

pub use encoder::preview_h264::{AccessUnit, PreviewH264Backend};

/// The stream a `/video_ws` connection gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// Python's standalone JPEG frames.
    Jpeg,
    /// `CV01`-framed H.264 access units.
    H264,
}

/// The `codec` parameter of a raw query string (`a=b&codec=h264`), if any.
/// The first occurrence wins; the value is compared case-insensitively.
pub fn codec_param(raw_query: Option<&str>) -> Option<String> {
    raw_query?
        .split('&')
        .filter_map(|pair| pair.split_once('=').or(Some((pair, ""))))
        .find(|(key, _)| *key == "codec")
        .map(|(_, value)| value.trim().to_ascii_lowercase())
}

/// The stream for a requested `codec` (see the module table).
pub fn negotiate(requested: Option<&str>, h264_available: bool) -> VideoCodec {
    match requested {
        Some("h264" | "auto") if h264_available => VideoCodec::H264,
        _ => VideoCodec::Jpeg,
    }
}

/// One open H.264 preview encoder for a fixed composed-image size.
pub trait H264Encoder: Send {
    /// The coded size (both even).
    fn size(&self) -> (u16, u16);
    /// Encode one packed BGR image of `width x height` (the size the
    /// encoder was opened for), appending the access units to `out`.
    fn encode(
        &mut self,
        bgr: &[u8],
        width: usize,
        height: usize,
        force_idr: bool,
        out: &mut Vec<AccessUnit>,
    ) -> Result<(), String>;
}

/// Opens [`H264Encoder`]s; the server holds one while H.264 is available.
pub trait H264EncoderFactory: Send + Sync {
    /// An encoder for composed images of `width x height`.
    fn open(&self, width: usize, height: usize) -> Result<Box<dyn H264Encoder>, String>;
    /// For logs: the encoder name.
    fn name(&self) -> &str;
}

/// The libavcodec factory for `backend`, or `None` if this build cannot
/// encode with it (no `ffmpeg-nvenc` feature, or the encoder is missing
/// from the FFmpeg build) or the preview is switched off (`None`).
pub fn default_factory(backend: Option<PreviewH264Backend>) -> Option<Arc<dyn H264EncoderFactory>> {
    let backend = backend?;
    if !encoder::preview_h264::available(backend) {
        return None;
    }
    libav::factory(backend)
}

#[cfg(not(feature = "ffmpeg-nvenc"))]
mod libav {
    use super::{H264EncoderFactory, PreviewH264Backend};
    use std::sync::Arc;

    pub(super) fn factory(_backend: PreviewH264Backend) -> Option<Arc<dyn H264EncoderFactory>> {
        None
    }
}

#[cfg(feature = "ffmpeg-nvenc")]
mod libav {
    use super::{AccessUnit, H264Encoder, H264EncoderFactory, PreviewH264Backend};
    use encoder::preview_h264::PreviewH264;
    use std::sync::Arc;

    struct Factory(PreviewH264Backend);

    impl H264EncoderFactory for Factory {
        fn open(&self, width: usize, height: usize) -> Result<Box<dyn H264Encoder>, String> {
            let opened = PreviewH264::open(self.0, width, height).or_else(|error| {
                if self.0 == PreviewH264Backend::Cpu {
                    return Err(error);
                }
                tracing::warn!("H.264 preview: cannot open {}: {error}; using libx264", self.name());
                PreviewH264::open(PreviewH264Backend::Cpu, width, height)
            });
            Ok(Box::new(Libav(opened.map_err(|e| e.to_string())?)))
        }

        fn name(&self) -> &str {
            self.0.encoder_name()
        }
    }

    struct Libav(PreviewH264);

    impl H264Encoder for Libav {
        fn size(&self) -> (u16, u16) {
            self.0.size()
        }

        fn encode(
            &mut self,
            bgr: &[u8],
            width: usize,
            height: usize,
            force_idr: bool,
            out: &mut Vec<AccessUnit>,
        ) -> Result<(), String> {
            self.0
                .encode_bgr(bgr, width, height, force_idr, out)
                .map_err(|e| e.to_string())
        }
    }

    pub(super) fn factory(backend: PreviewH264Backend) -> Option<Arc<dyn H264EncoderFactory>> {
        Some(Arc::new(Factory(backend)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_parsing() {
        assert_eq!(codec_param(None), None);
        assert_eq!(codec_param(Some("")), None);
        assert_eq!(codec_param(Some("codec=h264")).as_deref(), Some("h264"));
        assert_eq!(codec_param(Some("x=1&codec=AUTO&codec=jpeg")).as_deref(), Some("auto"));
        assert_eq!(codec_param(Some("codec")).as_deref(), Some(""));
        assert_eq!(codec_param(Some("codecs=h264")), None);
    }

    #[test]
    fn negotiation_table() {
        for available in [false, true] {
            assert_eq!(negotiate(None, available), VideoCodec::Jpeg);
            assert_eq!(negotiate(Some("jpeg"), available), VideoCodec::Jpeg);
            assert_eq!(negotiate(Some("vp9"), available), VideoCodec::Jpeg);
        }
        assert_eq!(negotiate(Some("h264"), true), VideoCodec::H264);
        assert_eq!(negotiate(Some("auto"), true), VideoCodec::H264);
        assert_eq!(negotiate(Some("h264"), false), VideoCodec::Jpeg);
        assert_eq!(negotiate(Some("auto"), false), VideoCodec::Jpeg);
    }

    #[test]
    fn default_factory_follows_the_build() {
        assert!(default_factory(None).is_none());
        let cpu = default_factory(Some(PreviewH264Backend::Cpu));
        assert_eq!(cpu.is_some(), cfg!(feature = "ffmpeg-nvenc"));
        if let Some(factory) = cpu {
            assert_eq!(factory.name(), "libx264");
        }
    }

    /// The real libx264 encoder behind the factory (never NVENC: no GPU use
    /// in tests).
    #[cfg(feature = "ffmpeg-nvenc")]
    #[test]
    fn libx264_factory_encodes_a_keyframe_first() {
        let factory = default_factory(Some(PreviewH264Backend::Cpu)).unwrap();
        let mut enc = factory.open(65, 49).unwrap();
        assert_eq!(enc.size(), (64, 48));
        let mut out = Vec::new();
        enc.encode(&vec![128; 65 * 49 * 3], 65, 49, false, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].key);
        let flags = preview::cv01::annexb_flags(&out[0].data);
        assert_eq!(flags, preview::cv01::FLAG_KEYFRAME | preview::cv01::FLAG_CONFIG);
    }
}
