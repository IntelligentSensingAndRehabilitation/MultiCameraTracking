//! `encoder`: everything between raw sensor bytes and finished video files
//! (plan §6.4). The crate is standalone: `acquisition-core` reaches it only
//! through the [`EncoderSink`] trait in [`sink`].
//!
//! Each camera is written to `{base}.{serial}.mkv`. The encoder backend and the
//! codec are per-host settings (`encoder: auto | nvenc | cpu`,
//! `codec: h265 | h264 | mp4v`); the JSON sidecar does not depend on either.
//!
//! Frozen by WP00:
//!
//! * [`sink`] - [`EncoderSink`], [`SinkFactory`], [`PacketKind`], [`SegTag`],
//!   [`LaneSpec`], the [`EncoderSetting`] and [`Codec`] settings, and the
//!   first-pass placeholders [`LaneHealth`] and `quarantine_gpu()`.
//! * [`capacity`] - the signature of the configure-time capacity check,
//!   `check(rig, host) -> Result<Assignment, CapacityError>`. WP00 ships a stub
//!   that always passes; WP31 implements the rule.
//!
//! Module stubs declared by WP00:
//!
//! | Module | Package | Content |
//! |---|---|---|
//! | [`debayer`], [`csc`], [`mono`] | WP30 | bit-exact cv2 bilinear demosaic, BT.601 limited-range CSC, Mono8 LUT |
//! | [`mkv_nvenc`], [`x265_cpu`], [`gpu`], [`session_pool`], [`ffi`] | WP31 | libav writers (feature `ffmpeg-nvenc`), NVENC probe, GPU assignment |
//! | [`segment`], [`mock`], [`mux_stage`] | WP32 | segment writer (port of O's fixed `write_image_queue`), `MockEncoder`, mux stage |
//! | [`sri`] | deferred (§14 X1) | skip-run injection |
//! | [`preview_h264`] | issue #155, DV29 | low-latency H.264 encoder of the `/video_ws?codec=h264` preview |
//! | [`cuda`] | NVENC paced upload; CUDA demosaic/CSC deferred (WP30b) | paced, chunked host-to-GPU upload of NVENC input frames, libcuda binding |
//!
//! The default build has no FFmpeg and no GPU requirement. The `ffmpeg-nvenc`
//! feature links the system FFmpeg 4.4 through `ffmpeg-next` and needs
//! `source env.sh` (libclang for bindgen). NVENC itself is unavailable in the
//! development container until EXT-4.

pub mod capacity;
pub mod sink;

pub mod csc;
pub mod cuda;
pub mod debayer;
pub mod ffi;
pub mod gpu;
pub mod mkv_nvenc;
pub mod mock;
pub mod mono;
pub mod mux_stage;
pub mod preview_h264;
#[cfg(feature = "ffmpeg-nvenc")]
pub mod recording;
pub mod segment;
pub mod session_pool;
pub mod sri;
pub mod vaapi;
pub mod x265_cpu;

pub use capacity::{Assignment, CapacityError, LaneAssignment, LaneEncoder};
pub use sink::{
    Codec, EncoderSetting, EncoderSink, LaneHealth, LaneSpec, LaneSummary, PacketKind, RawFrame,
    RawPixelFormat, SegTag, SegmentRef, SinkError, SinkFactory, TrialEnd,
};

/// `true` when the crate was built with the `ffmpeg-nvenc` feature, i.e. with
/// the in-process libavcodec/libavformat encoders.
pub const HAS_FFMPEG: bool = cfg!(feature = "ffmpeg-nvenc");

#[cfg(all(test, feature = "ffmpeg-nvenc"))]
mod ffmpeg_link_tests {
    /// WP00 acceptance: the pinned `ffmpeg-next` builds and links against the
    /// system FFmpeg 4.4.2 (libavcodec 58.134.100), or FFmpeg 7.1 (libavcodec
    /// 61) on an Intel VAAPI host. No encoder is opened.
    #[test]
    fn links_against_a_supported_ffmpeg() {
        ffmpeg_next::init().expect("ffmpeg init");
        let v = ffmpeg_next::codec::version();
        assert!(matches!(v >> 16, 58 | 61), "libavcodec major, got {v:#x}");
        assert!(ffmpeg_next::encoder::find_by_name("libx265").is_some(), "libx265 encoder");
    }
}
