//! [`EncoderSink`]: the per-lane interface between the engine and the video
//! path. Frozen by WP00.
//!
//! One sink serves one camera lane. The engine's `enc-{serial}` thread
//! (`acquisition-core::lane`) pops lane items and calls the sink; the sink
//! demosaics, converts, encodes and hands compressed packets to its mux stage,
//! which writes `{base_filename}.{serial}.mkv`. A sink is opened at configure
//! through a [`SinkFactory`] with the lane's [`LaneAssignment`] and held until
//! reset, close or the next configure, so encoder sessions live as long as the
//! configuration (plan §6.4 "Session lifetime").
//!
//! # Frame-count contract (plan §6.5, oracle O)
//!
//! * Every frame pushed between [`EncoderSink::begin_trial`] and
//!   [`EncoderSink::end_trial`] is written, in push order, to the file of the
//!   segment it was pushed with (K1 is fixed: no frame is dropped at a segment
//!   start).
//! * A file is opened when the first frame of its segment arrives. A segment
//!   that receives no frame produces no file, and a trial with zero frames
//!   produces no file at all.
//! * A placeholder is a black frame and counts as a frame.
//! * The first frame of every segment is an IDR frame, so each file decodes on
//!   its own.
//!
//! # First pass (plan §14.3)
//!
//! [`LaneHealth`] and [`EncoderSink::quarantine_gpu`] are empty placeholders:
//! wedge detection and GPU quarantine (DV27) are deferred. A sink that fails
//! returns a [`SinkError`]; the lane then stops that camera's video, finalizes
//! its file and keeps the metadata rows flowing.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::capacity::LaneAssignment;

/// The per-host encoder backend setting (`encoder:` in the host config).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EncoderSetting {
    /// Probe NVENC at startup; use it up to the session budget and the CPU
    /// encoder for the remaining lanes.
    #[default]
    Auto,
    /// NVENC is required; no silent spill to the CPU.
    Nvenc,
    /// CPU encoders only; no probe.
    Cpu,
    /// VAAPI (Intel GPU) is required; never chosen by `Auto`, no spill.
    Vaapi,
}

impl EncoderSetting {
    /// The config spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Nvenc => "nvenc",
            Self::Cpu => "cpu",
            Self::Vaapi => "vaapi",
        }
    }

    /// Parse the config spelling (exact, lower case).
    pub fn parse(text: &str) -> Option<Self> {
        [Self::Auto, Self::Nvenc, Self::Cpu, Self::Vaapi].into_iter().find(|s| s.as_str() == text)
    }
}

/// The per-host video codec setting (`codec:` in the host config). The server
/// never switches it by itself, so all files of a rig use one codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Codec {
    /// HEVC Main, 8-bit 4:2:0 (`hevc_nvenc` or `libx265`).
    #[default]
    H265,
    /// H.264 High, 8-bit 4:2:0 (`h264_nvenc` or `libx264`).
    H264,
    /// MPEG-4 Part 2 (libavcodec `mpeg4`), the codec Python writes today. CPU
    /// only: NVENC has no MPEG-4 Part 2 encoder.
    Mp4v,
}

impl Codec {
    /// All codecs, heaviest first (the order of the capacity hint).
    pub const ALL: [Self; 3] = [Self::H265, Self::H264, Self::Mp4v];

    /// The config spelling, also the value of the `MCT_CODEC` MKV tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::H265 => "h265",
            Self::H264 => "h264",
            Self::Mp4v => "mp4v",
        }
    }

    /// Parse the config spelling (exact, lower case).
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.as_str() == text)
    }

    /// Whether NVENC can encode this codec.
    pub const fn nvenc_capable(self) -> bool {
        !matches!(self, Self::Mp4v)
    }
}

/// The sensor pixel formats the recorder accepts (`fra:527-530`). Any other
/// `PixelFormat` is a configure error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RawPixelFormat {
    /// Demosaiced with `cv2.COLOR_BAYER_RG2RGB`.
    BayerRG8,
    /// Demosaiced with `cv2.COLOR_BAYER_BG2RGB`.
    BayerBG8,
    /// One channel, written through the Mono LUT.
    Mono8,
}

impl RawPixelFormat {
    /// The GenICam `PixelFormat` symbol.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BayerRG8 => "BayerRG8",
            Self::BayerBG8 => "BayerBG8",
            Self::Mono8 => "Mono8",
        }
    }

    /// Parse the GenICam `PixelFormat` symbol.
    pub fn parse(symbol: &str) -> Option<Self> {
        [Self::BayerRG8, Self::BayerBG8, Self::Mono8].into_iter().find(|p| p.as_str() == symbol)
    }

    /// `true` for the Bayer formats.
    pub const fn is_bayer(self) -> bool {
        !matches!(self, Self::Mono8)
    }
}

/// Identifies one video segment of one lane within a trial. Tags are assigned
/// by the grab thread, start at 0 and increase by one at every rollover of
/// that camera (K9: rollover is per camera).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct SegTag(pub u32);

impl SegTag {
    /// The tag of the next segment.
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

/// A segment as seen by the sink: its tag and Python's `base_filename` for it.
/// The video file is `{base_filename}.{serial}.mkv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentRef<'a> {
    pub tag: SegTag,
    pub base_filename: &'a Path,
}

/// The fixed properties of one lane, known after `init_camera`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneSpec {
    /// Camera serial; part of the file name.
    pub serial: String,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    pub pixel_format: RawPixelFormat,
    /// The camera's `AcquisitionFrameRate` as read at configure (never
    /// written). Files are CFR at this rate, as a rational computed with
    /// OpenCV's algorithm (`727/25` for 29.08).
    pub fps: f64,
}

impl LaneSpec {
    /// Bytes of one raw frame without row padding (`width * height`, all
    /// supported formats are 8-bit single-plane).
    pub fn frame_len(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// One raw frame handed to the sink. The bytes are only borrowed for the call;
/// the sink must finish reading them (demosaic or upload) before it returns,
/// which is what lets the lane return the slab to its arena right after.
#[derive(Debug, Clone, Copy)]
pub struct RawFrame<'a> {
    /// `stride * height` bytes, rows top to bottom.
    pub data: &'a [u8],
    /// Bytes per row, `>= width`.
    pub stride: u32,
}

/// What travels from the encode stage to the mux stage of one lane, together
/// with the [`SegTag`] of the segment it belongs to. `P` is the backend's
/// compressed packet type (an `AVPacket` wrapper for the libav encoders).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PacketKind<P> {
    /// One encoded access unit.
    Encoded(P),
    /// A run of `count` skipped frames that the mux stage expands into
    /// pre-built all-skip P-frames (skip-run injection, D29). Deferred in the
    /// first pass (§14 X1): no encoder emits it yet.
    SkipRun { count: u32 },
}

/// How a trial ends for a lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrialEnd {
    /// End of stream: drain the encoder, write every packet, finalize every
    /// file (Cues, Duration).
    Eos,
    /// The lane's shutdown bound or the process-level hard abort expired:
    /// finalize what has been encoded so far and tag the file `MCT_TRUNCATED`.
    Truncate,
}

/// What a lane wrote in one trial.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LaneSummary {
    /// Frames pushed to the sink (real frames plus placeholders).
    pub frames_pushed: u64,
    /// Frames written to files. Equals `frames_pushed` after [`TrialEnd::Eos`]
    /// on a healthy lane.
    pub frames_written: u64,
    /// The finalized files, in segment order.
    pub files: Vec<PathBuf>,
    /// `true` if any file was finalized early (`MCT_TRUNCATED`).
    pub truncated: bool,
}

/// The health view of one lane, read by the lane watchdog.
///
/// **First-pass placeholder (plan §14.3):** deliberately empty. The later pass
/// adds `in_ffi_since`, `downstream_blocked_since` and the encoded frame count
/// (DV27 wedge detection). It is `#[non_exhaustive]` so that adding them does
/// not break code that already passes the value around.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct LaneHealth {}

/// An error from a sink. After an error the sink accepts only
/// [`EncoderSink::end_trial`].
#[derive(Debug)]
pub enum SinkError {
    /// The encoder refused a frame, failed to open, or returned an error.
    Encoder { serial: String, message: String },
    /// A file could not be created, written or finalized.
    Io { serial: String, path: PathBuf, source: std::io::Error },
    /// The caller broke the call protocol (for example a frame outside a
    /// trial, a segment tag going backwards, or a frame of the wrong size).
    Protocol { serial: String, message: String },
    /// The requested encoder or codec is not available in this build or on
    /// this host (for example NVENC before EXT-4, or a build without
    /// `ffmpeg-nvenc`).
    Unavailable { message: String },
}

impl fmt::Display for SinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encoder { serial, message } => write!(f, "encoder error on lane {serial}: {message}"),
            Self::Io { serial, path, source } => {
                write!(f, "video I/O error on lane {serial} ({}): {source}", path.display())
            }
            Self::Protocol { serial, message } => {
                write!(f, "encoder sink misuse on lane {serial}: {message}")
            }
            Self::Unavailable { message } => write!(f, "encoder unavailable: {message}"),
        }
    }
}

impl std::error::Error for SinkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// The video path of one camera lane.
///
/// Call protocol per trial: `begin_trial`, then any number of `push_frame` /
/// `push_placeholders` with non-decreasing segment tags, then exactly one
/// `end_trial`. Between trials the sink keeps its encoder session.
pub trait EncoderSink: Send {
    /// The lane this sink was opened for.
    fn lane(&self) -> &LaneSpec;

    /// Start a recorded trial. Resets per-trial counters; opens no file.
    fn begin_trial(&mut self) -> Result<(), SinkError>;

    /// Encode one real frame into `segment`. Returns after the pixels have been
    /// consumed; the compressed output may still be inside the encoder.
    fn push_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError>;

    /// Encode `count` placeholder (black) frames into `segment`. The lane
    /// splits a placeholder run at rollover points, so one call never spans two
    /// segments.
    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError>;

    /// End the trial: drain or truncate, finalize every open file and report.
    /// Must be called even after an error, and leaves the sink ready for the
    /// next `begin_trial` unless it returns an error.
    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError>;

    /// The lane's health view. **First-pass placeholder:** always the empty
    /// [`LaneHealth`].
    fn health(&self) -> LaneHealth {
        LaneHealth::default()
    }

    /// Mark this lane's GPU as unusable after a wedged driver call (DV27).
    /// **First-pass placeholder:** does nothing.
    fn quarantine_gpu(&mut self) {}

    /// Durability work deferred until after the engine published `Idle`
    /// (`fdatasync` of the files finalized in the last trial, plan §6.4
    /// "Durability"). The first pass does no fsync, as Python, so the default
    /// does nothing.
    fn deferred_sync(&mut self) -> Result<(), SinkError> {
        Ok(())
    }
}

/// Opens sinks at configure. The engine holds one factory (real encoders,
/// or `MockEncoder` in tests) and never names a concrete sink type.
pub trait SinkFactory: Send + Sync {
    /// Open the sink of one lane with the encoder the capacity check assigned.
    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<Box<dyn EncoderSink>, SinkError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_parse_their_config_spelling() {
        for s in [EncoderSetting::Auto, EncoderSetting::Nvenc, EncoderSetting::Cpu, EncoderSetting::Vaapi] {
            assert_eq!(EncoderSetting::parse(s.as_str()), Some(s));
        }
        // Round 4 renamed `x265` to `cpu`; the old spelling is not accepted.
        assert_eq!(EncoderSetting::parse("x265"), None);
        assert_eq!(EncoderSetting::default(), EncoderSetting::Auto);
        for c in Codec::ALL {
            assert_eq!(Codec::parse(c.as_str()), Some(c));
        }
        assert_eq!(Codec::parse("H265"), None);
        assert_eq!(Codec::default(), Codec::H265);
    }

    #[test]
    fn mp4v_is_cpu_only() {
        assert!(Codec::H265.nvenc_capable());
        assert!(Codec::H264.nvenc_capable());
        assert!(!Codec::Mp4v.nvenc_capable());
    }

    #[test]
    fn pixel_formats_parse_genicam_symbols() {
        assert_eq!(RawPixelFormat::parse("BayerRG8"), Some(RawPixelFormat::BayerRG8));
        assert_eq!(RawPixelFormat::parse("BayerBG8"), Some(RawPixelFormat::BayerBG8));
        assert_eq!(RawPixelFormat::parse("Mono8"), Some(RawPixelFormat::Mono8));
        assert_eq!(RawPixelFormat::parse("RGB8"), None);
        assert!(RawPixelFormat::BayerRG8.is_bayer());
        assert!(!RawPixelFormat::Mono8.is_bayer());
    }

    /// The trait must stay object-safe: the engine stores `Box<dyn EncoderSink>`.
    #[test]
    fn sink_trait_is_object_safe_with_default_hooks() {
        struct Null(LaneSpec, u64);
        impl EncoderSink for Null {
            fn lane(&self) -> &LaneSpec {
                &self.0
            }
            fn begin_trial(&mut self) -> Result<(), SinkError> {
                self.1 = 0;
                Ok(())
            }
            fn push_frame(&mut self, _: SegmentRef<'_>, f: RawFrame<'_>) -> Result<(), SinkError> {
                assert_eq!(f.data.len(), self.0.frame_len());
                self.1 += 1;
                Ok(())
            }
            fn push_placeholders(&mut self, _: SegmentRef<'_>, n: u32) -> Result<(), SinkError> {
                self.1 += u64::from(n);
                Ok(())
            }
            fn end_trial(&mut self, _: TrialEnd) -> Result<LaneSummary, SinkError> {
                Ok(LaneSummary { frames_pushed: self.1, frames_written: self.1, ..Default::default() })
            }
        }
        let spec = LaneSpec {
            serial: "1".into(),
            width: 4,
            height: 2,
            pixel_format: RawPixelFormat::BayerRG8,
            fps: 29.08,
        };
        let mut sink: Box<dyn EncoderSink> = Box::new(Null(spec, 0));
        let seg = SegmentRef { tag: SegTag(0), base_filename: Path::new("/tmp/x") };
        sink.begin_trial().unwrap();
        sink.push_frame(seg, RawFrame { data: &[0; 8], stride: 4 }).unwrap();
        sink.push_placeholders(seg, 2).unwrap();
        assert_eq!(sink.health(), LaneHealth::default());
        sink.quarantine_gpu();
        sink.deferred_sync().unwrap();
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (3, 3));
        assert_eq!(SegTag(0).next(), SegTag(1));
    }
}
