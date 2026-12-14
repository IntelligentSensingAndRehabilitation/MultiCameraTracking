//! The libav lane sink: one camera's frames in, `{base}.{serial}.mkv` files
//! out (plan §6.4, WP31).
//!
//! [`LibavSinkFactory`] opens one [`EncoderSink`] per camera lane at
//! configure, with the encoder the capacity check assigned
//! ([`LaneAssignment`]): an NVENC session (`hevc_nvenc` / `h264_nvenc`) or a
//! CPU encoder (`libx265` / `libx264` / `mpeg4`, see
//! [`x265_cpu`](crate::x265_cpu)). Both kinds go through the same sink code
//! and produce the same Matroska contract; only the MKV tag `MCT_ENCODER`
//! says which encoder wrote a file.
//!
//! # What the sink does per frame
//!
//! 1. Demosaic + colour-convert the raw frame straight into the encoder's
//!    input frame ([`FrameConverter`](crate::csc::FrameConverter): I420 for
//!    the CPU encoders, NV12 for NVENC). A placeholder is a pre-built black
//!    frame and is encoded like any other frame (first pass; skip-run
//!    injection is deferred, plan §14.2 X1), except that the first frame of
//!    each placeholder run is intra coded so that the run decodes black
//!    (plan §6.5: max pixel <= 3) with every encoder.
//!
//!    NVENC lanes (unless `upload_chunk_bytes = 0`) convert into pinned
//!    staging memory instead and encode from CUDA device frames: the frame
//!    is uploaded by the lane's paced uploader in small chunks spread over
//!    the frame period ([`cuda::upload`](crate::cuda::upload), which says
//!    why), and submitted at the next push, so it reaches the encoder one
//!    frame later. The encoded output is identical.
//! 2. Submit it, asking for an IDR frame if it is the first frame of its
//!    segment, and count it against that segment.
//! 3. Read every packet the encoder has ready and write each to the file of
//!    the segment its frame was counted against.
//!
//! # Packet routing across segments (normative, plan §6.4)
//!
//! Encoders are asynchronous: a packet comes out several frames after its
//! frame went in (NVENC by design, libx265 through frame threads). With
//! `bf=0` there is no reordering, so packets leave in submission order and a
//! FIFO of segment tags decides where each one goes. Because tags never
//! decrease, the FIFO is stored run-length encoded: each open segment keeps
//! the number of frames `submitted` to it and packets `written` to it, and a
//! packet belongs to the oldest segment with `written < submitted`.
//!
//! * A file is opened when the first frame of its segment is pushed, so a
//!   segment without frames produces no file and an unwritable directory
//!   fails at that push. (If a lane fails or is truncated before the first
//!   packet of a file was written, that file is removed again: FFmpeg cannot
//!   open a Matroska file without a frame.)
//! * A segment's file is finalized as soon as all its packets are written
//!   and a newer segment exists. A rollover therefore needs no drain and no
//!   flush: frames of segment k that are still inside the encoder land in
//!   file k when they come out.
//! * At the end of a trial the encoder is drained to EOF, the remaining
//!   packets are routed, and every file is finalized. For every file the
//!   packet count must equal the frames counted against it; a mismatch is an
//!   encoder-contract violation (an error in release builds, a panic in
//!   debug builds).
//! * Between trials the encoder is reset with `avcodec_flush_buffers` if it
//!   advertises `AV_CODEC_CAP_ENCODER_FLUSH` (NVENC in FFmpeg 4.4.2), and is
//!   freed and reopened otherwise (libx265, libx264, mpeg4). An NVENC lane
//!   keeps its session permit across a reopen.
//!
//! # Timing and tags
//!
//! Files are CFR at the camera's `AcquisitionFrameRate` as OpenCV's rational
//! ([`fps_rational`](crate::x265_cpu::fps_rational), `727/25` for 29.08).
//! Every file starts at timestamp 0. Tags: [`TAG_FPS_RATIONAL`],
//! [`TAG_ENCODER`], [`TAG_CODEC`] on every file; [`TAG_TRUNCATED`] on files
//! finalized by [`TrialEnd::Truncate`]; [`TAG_LANE_FAILED`] and
//! [`TAG_SINK_DROPPED`] on files finalized after the lane's video failed.
//!
//! # Failure (first pass, plan §14.2 X4/X5)
//!
//! An encoder or I/O error stops that lane's video: the failing call returns
//! a [`SinkError`], later pushes are refused, and
//! [`EncoderSink::end_trial`] finalizes what was written and resets the
//! encoder so that the next trial can record again. There is no
//! `encfail{n}.mkv` continuation (DV16) and no GPU quarantine (DV27); both
//! are deferred. I/O faults are injected in tests through [`IoFaults`].
//!
//! # NVENC: pending EXT-4
//!
//! NVENC cannot load in the development container until it gets the `video`
//! driver capability. The NVENC code paths (option set, session permits,
//! flush between trials, spill to the CPU under `encoder: auto`) are written
//! and are exercised as far as possible without a GPU; the tests that need a
//! real session print `pending EXT-4` and return until the probe succeeds.

use std::fmt;
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::capacity::LaneAssignment;
use crate::csc::ChromaLayout;
use crate::session_pool::SessionPool;
use crate::sink::{Codec, EncoderSetting, EncoderSink, LaneSpec, SinkError, SinkFactory};
use crate::vaapi::VaapiSettings;
use crate::x265_cpu::{CpuEncoderSettings, EncoderPlan};

/// MKV tag: the frame rate as `num/den`, for example `727/25`.
pub const TAG_FPS_RATIONAL: &str = "MCT_FPS_RATIONAL";
/// MKV tag: the libavcodec encoder that wrote the file (`libx265`,
/// `hevc_nvenc`, ...).
pub const TAG_ENCODER: &str = "MCT_ENCODER";
/// MKV tag: the `codec:` setting (`h265`, `h264`, `mp4v`).
pub const TAG_CODEC: &str = "MCT_CODEC";
/// MKV tag on a file finalized early: frames pushed to the sink but missing
/// from the lane's files.
pub const TAG_TRUNCATED: &str = "MCT_TRUNCATED";
/// MKV tag on a file of a lane whose video failed: frames the sink accepted
/// but did not write. (The lane adds the frames it no longer pushed in its
/// run log.)
pub const TAG_SINK_DROPPED: &str = "MCT_SINK_DROPPED";
/// MKV tag on a file of a lane whose video failed: `encoder_error`,
/// `io_error` or `protocol_error`.
pub const TAG_LANE_FAILED: &str = "MCT_LANE_FAILED";

/// Per-host quality settings of the NVENC encoders. Fixed by gate G2 (WP33);
/// the defaults are the plan's starting point (preset P4, `vbr` with
/// `cq 23`) and are **provisional** until G2 has run.
///
/// Measured on jc-compute02 (2× RTX 3090, driver 580.178.04, real 2048×1536
/// camera frames, `vbr cq 23`, no B-frames; 2026-12-10): one engine sustains
/// ~255-260 fps at `p4` and ~455-468 fps at `p3`, with SSIM 0.9564 / 0.9562 and
/// 0.061 / 0.064 MB per frame. Both keep 30 fps per session at 8 sessions on
/// one GPU; at 6 sessions `p4` holds the engine at 100 % and `p3` at 46 %.
#[derive(Debug, Clone, PartialEq)]
pub struct NvencSettings {
    /// NVENC `preset` (`p1` fastest to `p7` best).
    pub preset: String,
    /// Constant-quality target of the `vbr` rate control.
    pub cq: u32,
    /// Bytes per host-to-GPU copy of the paced upload (see
    /// [`cuda::upload`](crate::cuda::upload)). `0` turns the paced upload
    /// off: libavcodec then copies each software frame into its NVENC input
    /// buffer and the GPU reads it in one burst (the old behaviour, kept for
    /// A/B runs).
    pub upload_chunk_bytes: usize,
    /// The chunks of a frame are spread over this fraction of the frame
    /// period; `0` issues them back to back.
    pub upload_pace_fraction: f64,
}

impl Default for NvencSettings {
    fn default() -> Self {
        Self {
            preset: "p3".to_owned(),
            cq: 23,
            upload_chunk_bytes: crate::cuda::upload::DEFAULT_CHUNK_BYTES,
            upload_pace_fraction: crate::cuda::upload::DEFAULT_PACE_FRACTION,
        }
    }
}

/// The NVENC presets of the SDK 10+ API, fastest first.
pub const NVENC_PRESETS: [&str; 7] = ["p1", "p2", "p3", "p4", "p5", "p6", "p7"];

/// Pre-SDK-10 preset names, and what to use instead. libavcodec 4.4 still maps
/// them onto the new presets, but NVIDIA has deprecated them and newer drivers
/// (590+) are expected to refuse them, which would fail every NVENC lane at
/// configure on a driver upgrade. They are refused up front.
pub const DEPRECATED_NVENC_PRESETS: [(&str, &str); 11] = [
    ("default", "p4"),
    ("slow", "p7"),
    ("medium", "p4"),
    ("fast", "p1"),
    ("hp", "p1"),
    ("hq", "p4"),
    ("bd", "p4"),
    ("ll", "p3 (low latency is not used)"),
    ("llhq", "p4 (low latency is not used)"),
    ("llhp", "p1 (low latency is not used)"),
    ("lossless", "p7 with a lossless tune (not supported here)"),
];

/// Pre-SDK-10 rate-control names (`-rc`), refused for the same reason. The
/// encoder plan uses `vbr` with `cq`.
pub const DEPRECATED_NVENC_RATE_CONTROLS: [&str; 7] = [
    "vbr_minqp", "vbr_2pass", "vbr_hq", "cbr_hq", "cbr_ld_hq", "ll_2pass_quality", "ll_2pass_size",
];

impl NvencSettings {
    /// Check the preset name and `cq`: only `p1`..`p7` is accepted; a
    /// deprecated name is refused with its replacement.
    ///
    /// # Errors
    ///
    /// A message naming the setting and the accepted values.
    pub fn validate(&self) -> Result<(), String> {
        validate_nvenc_preset(&self.preset)?;
        if !(0..=51).contains(&self.cq) {
            return Err(format!("NVENC cq must be 0..51, got {}", self.cq));
        }
        validate_upload_chunk(self.upload_chunk_bytes)?;
        validate_upload_pace(self.upload_pace_fraction)
    }

    /// The paced-upload settings, or `None` if the paced upload is off
    /// (`upload_chunk_bytes == 0`).
    pub fn upload(&self) -> Option<crate::cuda::upload::UploadSettings> {
        (self.upload_chunk_bytes > 0).then_some(crate::cuda::upload::UploadSettings {
            chunk_bytes: self.upload_chunk_bytes,
            pace_fraction: self.upload_pace_fraction,
        })
    }
}

/// `upload_chunk_bytes`: `0` (off) or at least
/// [`MIN_CHUNK_BYTES`](crate::cuda::upload::MIN_CHUNK_BYTES).
///
/// # Errors
///
/// A message naming the accepted values.
pub fn validate_upload_chunk(bytes: usize) -> Result<(), String> {
    let min = crate::cuda::upload::MIN_CHUNK_BYTES;
    if bytes != 0 && bytes < min {
        return Err(format!("NVENC upload chunk must be 0 (whole frame, unpaced) or at least {min} bytes, got {bytes}"));
    }
    Ok(())
}

/// `upload_pace_fraction`: `0` (unpaced) to `1` (the whole frame period).
///
/// # Errors
///
/// A message naming the accepted range.
pub fn validate_upload_pace(fraction: f64) -> Result<(), String> {
    if !(0.0..=1.0).contains(&fraction) {
        return Err(format!("NVENC upload pace must be a fraction of the frame period, 0..1, got {fraction}"));
    }
    Ok(())
}

/// See [`NvencSettings::validate`].
///
/// # Errors
///
/// A message naming the accepted presets, and the replacement for a
/// deprecated one.
pub fn validate_nvenc_preset(preset: &str) -> Result<(), String> {
    if NVENC_PRESETS.contains(&preset) {
        return Ok(());
    }
    let accepted = NVENC_PRESETS.join(", ");
    match DEPRECATED_NVENC_PRESETS.iter().find(|(old, _)| *old == preset) {
        Some((old, new)) => Err(format!(
            "NVENC preset `{old}` is a deprecated pre-SDK-10 name that newer drivers refuse; \
             use {new} (accepted: {accepted})"
        )),
        None => Err(format!("NVENC preset `{preset}` is not one of {accepted}")),
    }
}

/// The NVENC encoder of `codec` on GPU `gpu` with its contract options;
/// `None` for `mp4v`, which NVENC cannot encode.
pub fn nvenc_encoder_plan(codec: Codec, gpu: u32, settings: &NvencSettings) -> Option<EncoderPlan> {
    let name = crate::capacity::nvenc_encoder_name(codec)?;
    let option = |key: &str, value: String| (key.to_owned(), value);
    Some(EncoderPlan {
        name,
        // CPU demosaic + CSC into NV12: pinned staging memory uploaded into
        // CUDA device frames by the lane's paced uploader, or (upload chunk
        // 0) software frames uploaded by libavcodec.
        layout: ChromaLayout::Nv12,
        qscale: None,
        threads: None,
        options: vec![
            option("gpu", gpu.to_string()),
            option("preset", settings.preset.clone()),
            option("rc", "vbr".to_owned()),
            option("cq", settings.cq.to_string()),
            option("b", "0".to_owned()),
            // No B-frames: frames leave the encoder in capture order, so each
            // file's frame count and order match the sidecar at every flush.
            option("bf", "0".to_owned()),
            option("forced-idr", "1".to_owned()),
        ],
    })
}

/// `{base_filename}.{serial}.mkv`. The base is not a file name with an
/// extension (it may contain dots), so the suffix is appended, as Python does.
pub fn segment_path(base_filename: &Path, serial: &str) -> PathBuf {
    let mut name = base_filename.as_os_str().to_owned();
    name.push(format!(".{serial}.mkv"));
    PathBuf::from(name)
}

/// Hooks on the video file layer for I/O fault injection (DV19). The
/// production implementation is [`NoFaults`]; tests use
/// [`ScriptedIoFaults`]. An `Err` from a hook is treated exactly like the
/// same error from the operating system.
pub trait IoFaults: Send + Sync + fmt::Debug {
    /// Before a segment file is created.
    fn before_open(&self, _path: &Path) -> io::Result<()> {
        Ok(())
    }

    /// Before each write to a segment file. `written` is the number of bytes
    /// written to the file so far.
    fn before_write(&self, _path: &Path, _written: u64, _len: usize) -> io::Result<()> {
        Ok(())
    }

    /// Before a segment file is finalized (trailer, `Cues`).
    fn before_finalize(&self, _path: &Path) -> io::Result<()> {
        Ok(())
    }
}

/// No injected faults.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoFaults;

impl IoFaults for NoFaults {}

/// Where a scripted fault strikes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoFaultPoint {
    /// Creating the file.
    Open,
    /// The first write (the Matroska header).
    FirstWrite,
    /// The first write after at least this many bytes were written
    /// ("mid-segment").
    AfterBytes(u64),
    /// Finalizing the file.
    Finalize,
}

#[derive(Debug, Clone)]
struct FaultRule {
    path_contains: String,
    point: IoFaultPoint,
    errno: i32,
}

/// Scripted I/O faults: each rule fails every file whose path contains a
/// given text, at a given point, with a given `errno` (`ENOENT`, `EACCES`,
/// `ENOSPC`, `ENOTDIR`, ...).
#[derive(Debug, Default)]
pub struct ScriptedIoFaults {
    rules: Mutex<Vec<FaultRule>>,
    fired: Mutex<Vec<(PathBuf, IoFaultPoint)>>,
}

impl ScriptedIoFaults {
    /// No rules yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a rule. An empty `path_contains` matches every file.
    pub fn fail(&self, path_contains: &str, point: IoFaultPoint, errno: i32) {
        self.rules.lock().push(FaultRule { path_contains: path_contains.to_owned(), point, errno });
    }

    /// Remove all rules.
    pub fn clear(&self) {
        self.rules.lock().clear();
    }

    /// The faults injected so far, in order.
    pub fn fired(&self) -> Vec<(PathBuf, IoFaultPoint)> {
        self.fired.lock().clone()
    }

    fn strike(&self, path: &Path, matches: impl Fn(IoFaultPoint) -> bool) -> io::Result<()> {
        let text = path.to_string_lossy();
        let hit = self
            .rules
            .lock()
            .iter()
            .find(|rule| text.contains(&rule.path_contains) && matches(rule.point))
            .cloned();
        match hit {
            Some(rule) => {
                self.fired.lock().push((path.to_owned(), rule.point));
                Err(io::Error::from_raw_os_error(rule.errno))
            }
            None => Ok(()),
        }
    }
}

impl IoFaults for ScriptedIoFaults {
    fn before_open(&self, path: &Path) -> io::Result<()> {
        self.strike(path, |point| point == IoFaultPoint::Open)
    }

    fn before_write(&self, path: &Path, written: u64, _len: usize) -> io::Result<()> {
        self.strike(path, |point| match point {
            IoFaultPoint::FirstWrite => written == 0,
            IoFaultPoint::AfterBytes(threshold) => written >= threshold,
            IoFaultPoint::Open | IoFaultPoint::Finalize => false,
        })
    }

    fn before_finalize(&self, path: &Path) -> io::Result<()> {
        self.strike(path, |point| point == IoFaultPoint::Finalize)
    }
}

/// A segment file: a plain [`File`] whose writes pass the [`IoFaults`] hooks.
/// Nothing is fsynced (as Python); dropping it starts write-back of the
/// file's pages (`sync_file_range(WRITE)`, which does not wait) and closes it.
#[derive(Debug)]
pub struct SegmentFile {
    file: File,
    path: PathBuf,
    faults: Arc<dyn IoFaults>,
    written: u64,
}

impl SegmentFile {
    /// Create (or truncate) `path`.
    pub fn create(path: &Path, faults: Arc<dyn IoFaults>) -> io::Result<Self> {
        faults.before_open(path)?;
        let file = File::create(path)?;
        Ok(Self { file, path: path.to_owned(), faults, written: 0 })
    }

    /// Bytes written so far (rewrites of earlier offsets included).
    pub fn written(&self) -> u64 {
        self.written
    }
}

impl Write for SegmentFile {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.faults.before_write(&self.path, self.written, buf.len())?;
        let n = self.file.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for SegmentFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

impl Drop for SegmentFile {
    fn drop(&mut self) {
        // SAFETY: the descriptor is open until `self.file` is dropped. The
        // call only schedules write-back; its result does not matter.
        unsafe {
            libc::sync_file_range(self.file.as_raw_fd(), 0, 0, libc::SYNC_FILE_RANGE_WRITE);
        }
    }
}

/// Settings of the [`LibavSinkFactory`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LibavSinkConfig {
    /// The host's `encoder:` setting. It decides what happens when an NVENC
    /// lane cannot get its session at configure: `auto` moves the lane to the
    /// CPU encoder, `nvenc` fails the configure.
    pub setting: EncoderSetting,
    /// CPU encoder quality and scheduling.
    pub cpu: CpuEncoderSettings,
    /// NVENC quality.
    pub nvenc: NvencSettings,
    /// VAAPI device and quality.
    pub vaapi: VaapiSettings,
}

/// Opens libav lane sinks (plan §6.4 "Session lifetime"): one encoder
/// context per camera, opened at configure and held until the sink is
/// dropped at reset, close or the next configure.
///
/// NVENC lanes take a permit from the shared [`SessionPool`], so the process
/// never holds more than `encoder.nvenc_session_budget` sessions. Under
/// `encoder: auto` a lane whose permit or session cannot be obtained is
/// opened on the CPU encoder instead and listed in
/// [`LibavSinkFactory::spilled`]; configure must then re-run the capacity
/// check with that lane as a CPU lane
/// ([`capacity::verify`](crate::capacity::verify)).
///
/// Without the `ffmpeg-nvenc` cargo feature every
/// [`open_lane`](SinkFactory::open_lane) fails with
/// [`SinkError::Unavailable`].
#[derive(Debug)]
pub struct LibavSinkFactory {
    config: LibavSinkConfig,
    pool: SessionPool,
    faults: Arc<dyn IoFaults>,
    spilled: Mutex<Vec<String>>,
}

impl LibavSinkFactory {
    /// A factory for one configuration. `pool` is the process-wide NVENC
    /// session budget.
    pub fn new(config: LibavSinkConfig, pool: SessionPool) -> Self {
        Self { config, pool, faults: Arc::new(NoFaults), spilled: Mutex::new(Vec::new()) }
    }

    /// Inject I/O faults into the segment files of the sinks opened from now on.
    pub fn with_io_faults(mut self, faults: Arc<dyn IoFaults>) -> Self {
        self.faults = faults;
        self
    }

    /// The settings this factory was created with.
    pub fn config(&self) -> &LibavSinkConfig {
        &self.config
    }

    /// The session pool.
    pub fn pool(&self) -> &SessionPool {
        &self.pool
    }

    /// Serials of the lanes that were assigned NVENC but were opened on the
    /// CPU encoder (`encoder: auto` only), in the order they were opened.
    pub fn spilled(&self) -> Vec<String> {
        self.spilled.lock().clone()
    }
}

impl SinkFactory for LibavSinkFactory {
    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<Box<dyn EncoderSink>, SinkError> {
        if spec.serial != assignment.serial {
            return Err(SinkError::Protocol {
                serial: spec.serial.clone(),
                message: format!("the assignment is for camera {}", assignment.serial),
            });
        }
        self.open_lane_impl(spec, assignment)
    }
}

#[cfg(not(feature = "ffmpeg-nvenc"))]
impl LibavSinkFactory {
    fn open_lane_impl(
        &self,
        _spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<Box<dyn EncoderSink>, SinkError> {
        Err(SinkError::Unavailable {
            message: format!(
                "codec {} needs the in-process FFmpeg encoders, and this build has none (cargo \
                 feature ffmpeg-nvenc is off)",
                assignment.codec.as_str()
            ),
        })
    }
}

#[cfg(feature = "ffmpeg-nvenc")]
pub use libav::{probe_session, probe_vaapi, LibavSink, RoutingStats};

#[cfg(feature = "ffmpeg-nvenc")]
mod libav {
    use std::collections::VecDeque;

    use super::*;
    use std::time::Duration;

    use crate::capacity::LaneEncoder;
    use crate::csc::FrameConverter;
    use crate::cuda::upload::{PacedUploader, UploadSettings, UploadStats};
    use crate::ffi::enc::{Encoder, EncoderParams, Received, VideoFrame};
    use crate::ffi::hw::{CudaFrames, DeviceFrame, HwFrames, StagingLayout, VaapiFrames};
    use crate::ffi::mux::{MkvMuxer, MuxError};
    use crate::ffi::AvError;
    use crate::session_pool::SessionPermit;
    use crate::sink::{LaneSummary, RawFrame, SegTag, SegmentRef, TrialEnd};
    use crate::vaapi::vaapi_encoder_plan;
    use crate::x265_cpu::{at_nice, cpu_encoder_plan, encoder_params, fps_rational};

    /// Open and close one NVENC context of `codec` on GPU `gpu` (the startup
    /// probe, plan §6.4).
    pub fn probe_session(codec: Codec, gpu: u32, width: u32, height: u32) -> Result<(), String> {
        let plan = nvenc_encoder_plan(codec, gpu, &NvencSettings::default())
            .ok_or_else(|| format!("codec {} has no NVENC encoder", codec.as_str()))?;
        let spec = LaneSpec {
            serial: "probe".to_owned(),
            width,
            height,
            pixel_format: crate::sink::RawPixelFormat::BayerRG8,
            fps: 30.0,
        };
        let params = encoder_params(&plan, &spec, (30, 1), crate::csc::COLOR_RANGE);
        // The probe expects failures (the index after the last GPU, a host
        // without NVENC); its result is logged by the caller, so libav's own
        // error lines are suppressed while it runs.
        crate::ffi::with_quiet_log(|| Encoder::open(&params).map(drop).map_err(|e| e.to_string()))
    }

    /// Encode one black frame with the VAAPI encoder of `codec` (the startup
    /// probe). Opening is not enough: FFmpeg 4.4's `hevc_vaapi` opens on an
    /// Arrow Lake GPU and fails at the first frame (see [`crate::vaapi`]).
    ///
    /// `hevc_vaapi` before libavcodec 60 (FFmpeg 6.0) is refused outright: on
    /// an Alder Lake UHD 770, FFmpeg 4.4 encodes without any error but every
    /// frame decodes green apart from its first CTU, so no probe frame would
    /// catch it. `MCT_VAAPI_ALLOW_OLD_FFMPEG=1` skips the check on a GPU that
    /// was verified by decoding.
    pub fn probe_vaapi(codec: Codec, settings: &VaapiSettings) -> Result<(), String> {
        settings.validate()?;
        // SAFETY: a version query with no arguments and no state.
        let major = unsafe { crate::ffi::sys::avcodec_version() } >> 16;
        if codec == Codec::H265 && major < 60 && std::env::var_os("MCT_VAAPI_ALLOW_OLD_FFMPEG").is_none() {
            return Err(format!(
                "hevc_vaapi needs libavcodec 60 (FFmpeg 6.0) or newer, this build has {major}: \
                 FFmpeg 4.4 writes undecodable (green) HEVC on Gen12 GPUs; build against FFmpeg 7.1 \
                 (MCT_FFMPEG_PREFIX, see the README)"
            ));
        }
        let plan = vaapi_encoder_plan(codec, settings)
            .ok_or_else(|| format!("codec {} has no VAAPI encoder", codec.as_str()))?;
        let (width, height) = (640, 480);
        let pixel_format = crate::sink::RawPixelFormat::BayerRG8;
        let spec = LaneSpec { serial: "probe".to_owned(), width, height, pixel_format, fps: 30.0 };
        let params = encoder_params(&plan, &spec, (30, 1), crate::csc::COLOR_RANGE);
        let encode = || -> Result<(), AvError> {
            let mut frame = VideoFrame::new(width, height, plan.layout)?;
            let converter = FrameConverter::new(pixel_format, width as usize, height as usize);
            if let Ok(converter) = converter {
                // Cannot fail for a frame of the converter's own geometry.
                let _ = converter.fill_black(&mut frame.planes_mut()?);
            }
            let frames = VaapiFrames::new(&settings.device, width, height)?;
            let mut encoder = Encoder::open_with(&params, Some(HwFrames::Vaapi(&frames)))?;
            encoder.send_device(&mut frames.upload(&frame)?, 0, true)?;
            encoder.send_eof()?;
            while encoder.receive()? != Received::Eof {}
            Ok(())
        };
        crate::ffi::with_quiet_log(encode).map_err(|e| format!("{} on {}: {e}", plan.name, settings.device))
    }

    impl LibavSinkFactory {
        pub(super) fn open_lane_impl(
            &self,
            spec: &LaneSpec,
            assignment: &LaneAssignment,
        ) -> Result<Box<dyn EncoderSink>, SinkError> {
            let codec = assignment.codec;
            let cpu = || {
                LibavSink::open(
                    spec,
                    codec,
                    cpu_encoder_plan(codec, &self.config.cpu),
                    Some(self.config.cpu.worker_nice),
                    None,
                    Arc::clone(&self.faults),
                )
            };
            let sink = match assignment.encoder {
                LaneEncoder::Cpu => cpu()?,
                LaneEncoder::Vaapi => self.open_vaapi(spec, codec)?,
                // A bad preset is a configuration error on every lane: it
                // fails the configure instead of moving all lanes to the CPU
                // under `encoder: auto`.
                LaneEncoder::Nvenc { .. } if self.config.nvenc.validate().is_err() => {
                    let message = self.config.nvenc.validate().unwrap_err();
                    return Err(SinkError::Protocol { serial: spec.serial.clone(), message });
                }
                LaneEncoder::Nvenc { gpu } => match self.open_nvenc(spec, codec, gpu) {
                    Ok(sink) => sink,
                    Err(error) if self.config.setting == EncoderSetting::Auto => {
                        tracing::warn!(
                            "lane {}: no NVENC session on GPU {gpu} ({error}); using the CPU \
                             encoder (encoder=auto)",
                            spec.serial
                        );
                        let sink = cpu()?;
                        self.spilled.lock().push(spec.serial.clone());
                        sink
                    }
                    Err(error) => return Err(error),
                },
            };
            Ok(Box::new(sink))
        }

        fn open_vaapi(&self, spec: &LaneSpec, codec: Codec) -> Result<LibavSink, SinkError> {
            let settings = &self.config.vaapi;
            settings
                .validate()
                .map_err(|message| SinkError::Protocol { serial: spec.serial.clone(), message })?;
            let plan = vaapi_encoder_plan(codec, settings).ok_or_else(|| SinkError::Unavailable {
                message: format!("codec {} has no VAAPI encoder", codec.as_str()),
            })?;
            let hw = Some(HwInput::Vaapi(&settings.device));
            LibavSink::open_with_hw(spec, codec, plan, None, None, Arc::clone(&self.faults), hw)
        }

        fn open_nvenc(&self, spec: &LaneSpec, codec: Codec, gpu: u32) -> Result<LibavSink, SinkError> {
            let unavailable = |message: String| SinkError::Unavailable { message };
            let plan = nvenc_encoder_plan(codec, gpu, &self.config.nvenc)
                .ok_or_else(|| unavailable(format!("codec {} has no NVENC encoder", codec.as_str())))?;
            // The permit comes first: the process never opens a session
            // beyond its budget, even if the driver would allow it.
            let permit = self.pool.acquire(gpu).map_err(|e| unavailable(e.to_string()))?;
            let upload = self.config.nvenc.upload().map(|settings| HwInput::Cuda(gpu, settings));
            LibavSink::open_with_hw(spec, codec, plan, None, Some(permit), Arc::clone(&self.faults), upload).map_err(
                |error| match error {
                    SinkError::Encoder { message, .. } => unavailable(message),
                    other => other,
                },
            )
        }
    }

    /// Why a lane's video stopped; the value of [`TAG_LANE_FAILED`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Failure {
        Encoder,
        Io,
        Protocol,
    }

    impl Failure {
        fn of(error: &SinkError) -> Self {
            match error {
                SinkError::Io { .. } => Self::Io,
                SinkError::Protocol { .. } => Self::Protocol,
                SinkError::Encoder { .. } | SinkError::Unavailable { .. } => Self::Encoder,
            }
        }

        const fn as_str(self) -> &'static str {
            match self {
                Self::Encoder => "encoder_error",
                Self::Io => "io_error",
                Self::Protocol => "protocol_error",
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Phase {
        /// Between trials.
        Idle,
        /// Inside a trial, healthy.
        Recording,
        /// Inside a trial, after an error: only `end_trial` is accepted.
        Failed(Failure),
    }

    /// Counters over the life of a sink that show how the packet routing was
    /// exercised (diagnostics and tests).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct RoutingStats {
        /// Largest number of frames inside the encoder at once.
        pub max_in_flight: u64,
        /// Frames that were still inside the encoder when a newer segment
        /// started, summed over all rollovers. Each of them was routed to its
        /// own segment's file.
        pub in_flight_at_rollover: u64,
        /// Times the encoder was reset with `avcodec_flush_buffers`.
        pub flushes: u64,
        /// Times the encoder context was freed and reopened.
        pub reopens: u64,
    }

    /// One video file being written.
    struct Segment {
        tag: SegTag,
        path: PathBuf,
        muxer: MkvMuxer,
        /// Frames submitted to the encoder for this segment.
        submitted: u64,
        /// Packets written to the file.
        written: u64,
    }

    /// Where the encoder's input frames come from.
    enum Input {
        /// Software frames that libavcodec hands to the encoder (CPU
        /// encoders; NVENC with `upload_chunk_bytes = 0`, where libavcodec
        /// copies the frame into an NVENC input buffer in system memory).
        Software {
            frame: VideoFrame,
            /// The pre-built placeholder frame; never written after `open`.
            black: VideoFrame,
        },
        /// CUDA device frames filled by the lane's paced uploader (NVENC).
        Cuda(Box<CudaInput>),
        /// VAAPI surfaces: each frame is converted into `frame` and copied to
        /// a new surface.
        Vaapi {
            frame: VideoFrame,
            /// The uploaded frame, until the encoder took it.
            surface: Option<DeviceFrame>,
            /// The placeholder frame, uploaded once at open.
            black: DeviceFrame,
            frames: VaapiFrames,
        },
    }

    /// The device frames [`LibavSink::open_with_hw`] feeds the encoder.
    #[derive(Clone, Copy)]
    pub(super) enum HwInput<'a> {
        /// NVENC on this GPU through the paced uploader.
        Cuda(u32, UploadSettings),
        /// VAAPI on this render node.
        Vaapi(&'a str),
    }

    /// The paced-upload input of an NVENC lane: frame N is converted into a
    /// pinned staging slot and its upload started in `push_frame(N)`; it is
    /// sent to the encoder in the next push (after that push converted frame
    /// N+1 into the other slot), placeholder run or end of trial, once
    /// `finish` made sure the upload is complete. See
    /// [`cuda::upload`](crate::cuda::upload) for why and how.
    struct CudaInput {
        // Field order is drop order: the uploader completes a copy in flight
        // and joins its thread before any device frame is freed.
        uploader: PacedUploader,
        layout: StagingLayout,
        /// The frame whose upload is in flight (or done but not yet sent).
        pending: Option<Pending>,
        /// The placeholder frame, uploaded once at open.
        black: DeviceFrame,
        /// One frame period of the lane.
        period: Duration,
        frames: CudaFrames,
    }

    struct Pending {
        frame: DeviceFrame,
        force_idr: bool,
    }

    impl CudaInput {
        fn new(
            gpu: u32,
            spec: &LaneSpec,
            converter: &FrameConverter,
            settings: UploadSettings,
        ) -> Result<Self, String> {
            let frames = CudaFrames::new(gpu, spec.width, spec.height).map_err(|e| e.to_string())?;
            let (engine, layout) = frames.copy_engine()?;
            let mut uploader = PacedUploader::new(format!("upl-{}", spec.serial), Arc::new(engine), settings)
                .map_err(|e| format!("cannot start the upload thread: {e}"))?;
            let black = frames.get().map_err(|e| e.to_string())?;
            converter.fill_black(&mut layout.planes(uploader.staging_mut())).map_err(|e| e.to_string())?;
            // SAFETY: the regions are computed for this staging layout and the
            // device frame is held until `finish` returned.
            unsafe { uploader.start(black.regions(&layout), Duration::ZERO) };
            uploader.finish()?;
            let period = Duration::from_secs_f64(1.0 / spec.fps);
            Ok(Self { uploader, layout, pending: None, black, period, frames })
        }
    }

    /// What [`LibavSink::submit`] sends.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Source {
        /// The converted software frame.
        Frame,
        /// The placeholder frame.
        Black,
        /// The device frame of the finished upload (already counted as
        /// pushed when it was accepted).
        Pending,
    }

    /// The libav implementation of [`EncoderSink`] for one camera lane; see
    /// the module documentation.
    pub struct LibavSink {
        spec: LaneSpec,
        codec: Codec,
        params: EncoderParams,
        /// Nice value of the encoder's worker threads (CPU encoders).
        worker_nice: Option<i32>,
        fps: (u32, u32),
        tags: Vec<(String, String)>,
        faults: Arc<dyn IoFaults>,
        converter: FrameConverter,
        /// `None` only after a failed reopen; `begin_trial` retries.
        encoder: Option<Encoder>,
        /// Held as long as the sink exists (NVENC lanes); declared after the
        /// encoder so that the session is closed before it is returned.
        permit: Option<SessionPermit>,
        /// Declared after the encoder: the encoder holds references to device
        /// frames of this input's pool (its own references, so any order is
        /// safe, but the pool should outlive its users).
        input: Input,
        phase: Phase,
        /// Open files, oldest first. The newest is the current segment.
        segments: VecDeque<Segment>,
        next_pts: i64,
        summary: LaneSummary,
        stats: RoutingStats,
    }

    impl LibavSink {
        /// Open the lane's encoder and allocate its frames (software input).
        pub(super) fn open(
            spec: &LaneSpec,
            codec: Codec,
            plan: EncoderPlan,
            worker_nice: Option<i32>,
            permit: Option<SessionPermit>,
            faults: Arc<dyn IoFaults>,
        ) -> Result<Self, SinkError> {
            Self::open_with_hw(spec, codec, plan, worker_nice, permit, faults, None)
        }

        /// [`LibavSink::open`]; with `hw` the encoder is fed device frames.
        /// If the CUDA input cannot be set up, the lane falls back
        /// to software frames with a warning; VAAPI encoders accept nothing but
        /// surfaces, so there the open fails.
        pub(super) fn open_with_hw(
            spec: &LaneSpec,
            codec: Codec,
            plan: EncoderPlan,
            worker_nice: Option<i32>,
            permit: Option<SessionPermit>,
            faults: Arc<dyn IoFaults>,
            hw: Option<HwInput<'_>>,
        ) -> Result<Self, SinkError> {
            let serial = spec.serial.clone();
            let protocol = |message: String| SinkError::Protocol { serial: serial.clone(), message };
            let encoder_error =
                |e: AvError| SinkError::Encoder { serial: serial.clone(), message: e.to_string() };
            let fps = fps_rational(spec.fps)
                .ok_or_else(|| protocol(format!("invalid frame rate {}", spec.fps)))?;
            let converter =
                FrameConverter::new(spec.pixel_format, spec.width as usize, spec.height as usize)
                    .map_err(|e| protocol(e.to_string()))?;
            let params = encoder_params(&plan, spec, fps, converter.color_range());
            let cuda = match hw {
                Some(HwInput::Cuda(gpu, settings)) if plan.layout == ChromaLayout::Nv12 => {
                    match CudaInput::new(gpu, spec, &converter, settings) {
                        Ok(input) => Some(Box::new(input)),
                        Err(error) => {
                            tracing::warn!(
                                "lane {serial}: CUDA input on GPU {gpu} unavailable ({error}); NVENC is fed \
                                 software frames (unpaced whole-frame upload)"
                            );
                            None
                        }
                    }
                }
                _ => None,
            };
            let input = match cuda {
                Some(cuda) => Input::Cuda(cuda),
                None => {
                    let frame = VideoFrame::new(spec.width, spec.height, plan.layout).map_err(encoder_error)?;
                    let mut black =
                        VideoFrame::new(spec.width, spec.height, plan.layout).map_err(encoder_error)?;
                    converter
                        .fill_black(&mut black.planes_mut().map_err(encoder_error)?)
                        .map_err(|e| protocol(e.to_string()))?;
                    match hw {
                        Some(HwInput::Vaapi(device)) => {
                            let frames =
                                VaapiFrames::new(device, spec.width, spec.height).map_err(encoder_error)?;
                            let black = frames.upload(&black).map_err(encoder_error)?;
                            Input::Vaapi { frame, surface: None, black, frames }
                        }
                        _ => Input::Software { frame, black },
                    }
                }
            };
            let tags = vec![
                (TAG_FPS_RATIONAL.to_owned(), format!("{}/{}", fps.0, fps.1)),
                (TAG_ENCODER.to_owned(), plan.name.to_owned()),
                (TAG_CODEC.to_owned(), codec.as_str().to_owned()),
            ];
            let mut sink = Self {
                spec: spec.clone(),
                codec,
                params,
                worker_nice,
                fps,
                tags,
                faults,
                converter,
                encoder: None,
                permit,
                input,
                phase: Phase::Idle,
                segments: VecDeque::new(),
                next_pts: 0,
                summary: LaneSummary::default(),
                stats: RoutingStats::default(),
            };
            sink.encoder = Some(sink.open_encoder().map_err(encoder_error)?);
            let upload = match &sink.input {
                Input::Cuda(cuda) => {
                    let s = cuda.uploader.settings();
                    format!(", paced upload {} B chunks over {:.0} % of the frame period", s.chunk_bytes, s.pace_fraction * 100.0)
                }
                Input::Software { .. } | Input::Vaapi { .. } => String::new(),
            };
            tracing::info!(
                "lane {}: {} {}x{} at {}/{} fps{}{upload}",
                sink.spec.serial,
                sink.params.name,
                sink.spec.width,
                sink.spec.height,
                fps.0,
                fps.1,
                sink.permit.as_ref().map(|p| format!(" on GPU {}", p.gpu())).unwrap_or_default()
            );
            Ok(sink)
        }

        /// `true` if the encoder is fed CUDA device frames by the paced
        /// uploader; `false` for software frames.
        pub fn uses_paced_upload(&self) -> bool {
            matches!(self.input, Input::Cuda(_))
        }

        /// Counters of the paced uploader (`None` for other inputs).
        pub fn upload_stats(&self) -> Option<UploadStats> {
            match &self.input {
                Input::Cuda(cuda) => Some(cuda.uploader.stats()),
                Input::Software { .. } | Input::Vaapi { .. } => None,
            }
        }

        /// The libavcodec encoder this lane uses (the `MCT_ENCODER` tag).
        pub fn encoder_name(&self) -> &str {
            &self.params.name
        }

        /// The codec setting this lane was opened with.
        pub fn codec(&self) -> Codec {
            self.codec
        }

        /// How the packet routing was exercised so far.
        pub fn routing_stats(&self) -> RoutingStats {
            self.stats
        }

        fn in_flight(&self) -> u64 {
            self.summary.frames_pushed - self.summary.frames_written
        }

        fn open_encoder(&self) -> Result<Encoder, AvError> {
            let params = &self.params;
            let frames = match &self.input {
                Input::Cuda(cuda) => Some(HwFrames::Cuda(&cuda.frames)),
                Input::Vaapi { frames, .. } => Some(HwFrames::Vaapi(frames)),
                Input::Software { .. } => None,
            };
            match self.worker_nice {
                Some(nice) => at_nice(nice, || Encoder::open_with(params, frames)),
                None => Encoder::open_with(params, frames),
            }
        }

        fn encoder_error(&self, error: AvError) -> SinkError {
            SinkError::Encoder { serial: self.spec.serial.clone(), message: error.to_string() }
        }

        fn contract_error(&self, message: String) -> SinkError {
            SinkError::Encoder { serial: self.spec.serial.clone(), message }
        }

        fn protocol_error(&self, message: impl Into<String>) -> SinkError {
            SinkError::Protocol { serial: self.spec.serial.clone(), message: message.into() }
        }

        fn mux_error(&self, path: &Path, error: MuxError) -> SinkError {
            match error {
                MuxError::Io(source) => {
                    SinkError::Io { serial: self.spec.serial.clone(), path: path.to_owned(), source }
                }
                other => self.contract_error(format!("{}: {other}", path.display())),
            }
        }

        /// Record a failure: the lane's video stops here.
        fn fail(&mut self, error: SinkError) -> SinkError {
            if self.phase == Phase::Recording {
                self.phase = Phase::Failed(Failure::of(&error));
                tracing::error!("lane {}: video stopped: {error}", self.spec.serial);
            }
            error
        }

        fn require_recording(&self) -> Result<(), SinkError> {
            match self.phase {
                Phase::Recording => Ok(()),
                Phase::Idle => Err(self.protocol_error("frame pushed outside a trial")),
                Phase::Failed(_) => {
                    Err(self.protocol_error("frame pushed after the lane's video failed"))
                }
            }
        }

        /// Make `segment` the current segment, opening its file if it is new.
        /// Returns `true` if the next frame is the segment's first.
        fn enter_segment(&mut self, segment: SegmentRef<'_>) -> Result<bool, SinkError> {
            if let Some(current) = self.segments.back() {
                if current.tag == segment.tag {
                    return Ok(false);
                }
                if segment.tag < current.tag {
                    return Err(self.protocol_error(format!(
                        "segment tag went backwards: {} after {}",
                        segment.tag.0, current.tag.0
                    )));
                }
            }
            let path = segment_path(segment.base_filename, &self.spec.serial);
            let file = SegmentFile::create(&path, Arc::clone(&self.faults)).map_err(|source| {
                SinkError::Io { serial: self.spec.serial.clone(), path: path.clone(), source }
            })?;
            let encoder = self
                .encoder
                .as_ref()
                .ok_or_else(|| self.contract_error("the encoder is not open".to_owned()))?;
            let muxer = match MkvMuxer::create(Box::new(file), encoder, self.fps, &self.tags) {
                Ok(muxer) => muxer,
                Err(error) => {
                    // Do not leave a file behind that has no usable header.
                    let _ = std::fs::remove_file(&path);
                    return Err(self.mux_error(&path, error));
                }
            };
            if !self.segments.is_empty() {
                self.stats.in_flight_at_rollover += self.in_flight();
            }
            self.segments.push_back(Segment { tag: segment.tag, path, muxer, submitted: 0, written: 0 });
            // Older segments whose packets are all written can be closed now.
            self.close_completed()?;
            Ok(true)
        }

        /// Finalize every segment that has all its packets and a successor.
        fn close_completed(&mut self) -> Result<(), SinkError> {
            while self.segments.len() > 1
                && self.segments.front().is_some_and(|s| s.written == s.submitted)
            {
                self.finalize_front(&[])?;
            }
            Ok(())
        }

        /// Finalize the oldest open segment with the given late tags.
        fn finalize_front(&mut self, late_tags: &[(&str, &str)]) -> Result<(), SinkError> {
            let Some(mut segment) = self.segments.pop_front() else {
                return Ok(());
            };
            if let Err(source) = self.faults.before_finalize(&segment.path) {
                segment.muxer.abandon();
                return Err(SinkError::Io {
                    serial: self.spec.serial.clone(),
                    path: segment.path,
                    source,
                });
            }
            if segment.written == 0 {
                // Only possible on a failed or truncated lane. A Matroska
                // file without a single frame cannot be opened by FFmpeg, so
                // it is not left behind.
                segment.muxer.abandon();
                drop(segment.muxer);
                tracing::warn!(
                    "lane {}: {} received no frame before the lane stopped; file removed",
                    self.spec.serial,
                    segment.path.display()
                );
                return std::fs::remove_file(&segment.path).map_err(|source| SinkError::Io {
                    serial: self.spec.serial.clone(),
                    path: segment.path.clone(),
                    source,
                });
            }
            let late: &[(&str, &str)] =
                if segment.muxer.late_tags_supported() { late_tags } else { &[] };
            segment.muxer.finish(late).map_err(|e| self.mux_error(&segment.path, e))?;
            drop(segment.muxer);
            self.summary.files.push(segment.path);
            Ok(())
        }

        fn encode_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
            let Input::Cuda(cuda) = &mut self.input else {
                return self.encode_software_frame(segment, frame);
            };
            // Convert into the free staging slot while the previous frame's
            // upload may still be running from the other one ...
            let converted = {
                let mut planes = cuda.layout.planes(cuda.uploader.staging_mut());
                self.converter.convert(frame.data, frame.stride as usize, &mut planes).map_err(|e| e.to_string())
            };
            // ... then send the previous frame to the encoder, into the
            // segment it was pushed to, and enter this frame's segment (in
            // that order, and before a conversion error is reported, as for
            // software input).
            self.complete_pending()?;
            let first = self.enter_segment(segment)?;
            converted.map_err(|message| self.protocol_error(message))?;
            let Input::Cuda(cuda) = &mut self.input else { unreachable!("the input kind is fixed at open") };
            let device = match cuda.frames.get() {
                Ok(device) => device,
                Err(error) => return Err(self.encoder_error(error)),
            };
            let Input::Cuda(cuda) = &mut self.input else { unreachable!("the input kind is fixed at open") };
            // SAFETY: the regions are computed for this staging layout and the
            // device frame is held (in `pending`) until the upload is finished.
            unsafe { cuda.uploader.start(device.regions(&cuda.layout), cuda.period) };
            cuda.pending = Some(Pending { frame: device, force_idr: first });
            // The pixels are consumed: the frame counts as pushed now.
            self.summary.frames_pushed += 1;
            self.stats.max_in_flight = self.stats.max_in_flight.max(self.in_flight());
            Ok(())
        }

        fn encode_software_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
            let first = self.enter_segment(segment)?;
            {
                let (Input::Software { frame: out, .. } | Input::Vaapi { frame: out, .. }) = &mut self.input else {
                    return Err(self.contract_error("the lane has no software input frame".to_owned()));
                };
                let serial = &self.spec.serial;
                let mut planes = out.planes_mut().map_err(|e| SinkError::Encoder {
                    serial: serial.clone(),
                    message: e.to_string(),
                })?;
                self.converter.convert(frame.data, frame.stride as usize, &mut planes).map_err(|e| {
                    SinkError::Protocol { serial: serial.clone(), message: e.to_string() }
                })?;
            }
            let uploaded = match &mut self.input {
                Input::Vaapi { frame, surface, frames, .. } => {
                    frames.upload(frame).map(|uploaded| *surface = Some(uploaded))
                }
                _ => Ok(()),
            };
            uploaded.map_err(|error| self.encoder_error(error))?;
            self.submit(Source::Frame, first)
        }

        /// Send the frame whose upload is in flight to the encoder, after
        /// waiting for (and if need be rushing) the upload. Nothing to do for
        /// software input or without a pending frame.
        fn complete_pending(&mut self) -> Result<(), SinkError> {
            let Input::Cuda(cuda) = &mut self.input else { return Ok(()) };
            let Some(force_idr) = cuda.pending.as_ref().map(|p| p.force_idr) else { return Ok(()) };
            if let Err(error) = cuda.uploader.finish() {
                cuda.pending = None;
                return Err(self.contract_error(format!("host-to-GPU upload failed: {error}")));
            }
            self.submit(Source::Pending, force_idr)
        }

        /// Drop a pending frame without encoding it (a failed lane, the end
        /// of a trial after an error). The upload is still waited for, so its
        /// device frame is not freed under a copy.
        fn discard_pending(&mut self) {
            if let Input::Cuda(cuda) = &mut self.input {
                let _ = cuda.uploader.finish();
                cuda.pending = None;
            }
        }

        fn encode_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
            self.complete_pending()?;
            self.enter_segment(segment)?;
            // The first frame of a run is intra coded: predicted from the
            // preceding picture, a black frame keeps visible residue of it at
            // the fast presets (libx264 `ultrafast`: luma up to 23), while an
            // intra-coded one decodes black. The rest of the run predicts
            // from it and costs almost nothing.
            for index in 0..count {
                self.submit(Source::Black, index == 0)?;
            }
            Ok(())
        }

        /// Submit `source` to the current segment and write every packet that
        /// is ready.
        fn submit(&mut self, source: Source, force_idr: bool) -> Result<(), SinkError> {
            let mut attempts = 0;
            loop {
                let encoder = match self.encoder.as_mut() {
                    Some(encoder) => encoder,
                    None => return Err(self.contract_error("the encoder is not open".to_owned())),
                };
                let pts = self.next_pts;
                let sent = match (&mut self.input, source) {
                    (Input::Software { frame, .. }, Source::Frame) => encoder.send(frame, pts, force_idr),
                    (Input::Software { black, .. }, Source::Black) => encoder.send(black, pts, force_idr),
                    (Input::Vaapi { surface: Some(surface), .. }, Source::Frame) => {
                        encoder.send_device(surface, pts, force_idr)
                    }
                    (Input::Vaapi { black, .. }, Source::Black) => encoder.send_device(black, pts, force_idr),
                    (Input::Cuda(cuda), Source::Black) => encoder.send_device(&mut cuda.black, pts, force_idr),
                    (Input::Cuda(cuda), Source::Pending) => match cuda.pending.as_mut() {
                        Some(pending) => encoder.send_device(&mut pending.frame, pts, force_idr),
                        None => return Err(self.contract_error("no pending frame to submit".to_owned())),
                    },
                    (_, source) => {
                        return Err(self.contract_error(format!("{source:?} does not match the lane's input")))
                    }
                };
                match sent {
                    Ok(true) => break,
                    // The encoder wants its output read first.
                    Ok(false) if attempts == 0 => {
                        attempts += 1;
                        self.drain(false)?;
                    }
                    Ok(false) => {
                        return Err(self.contract_error(
                            "the encoder refuses input although its output was read".to_owned(),
                        ))
                    }
                    Err(error) => return Err(self.encoder_error(error)),
                }
            }
            self.next_pts += 1;
            if source == Source::Pending {
                // The encoder holds its own reference to the device frame.
                if let Input::Cuda(cuda) = &mut self.input {
                    cuda.pending = None;
                }
            } else {
                self.summary.frames_pushed += 1;
            }
            if let Some(current) = self.segments.back_mut() {
                current.submitted += 1;
            }
            self.stats.max_in_flight = self.stats.max_in_flight.max(self.in_flight());
            self.drain(false)
        }

        /// Read packets from the encoder and route them. With `to_eof` the
        /// encoder was sent EOF and is read until it reports the end.
        fn drain(&mut self, to_eof: bool) -> Result<(), SinkError> {
            loop {
                let received = match self.encoder.as_mut() {
                    Some(encoder) => encoder.receive(),
                    None => return Err(self.contract_error("the encoder is not open".to_owned())),
                };
                match received {
                    Ok(Received::Packet { key, .. }) => self.route_packet(key)?,
                    Ok(Received::Again) if !to_eof => return Ok(()),
                    Ok(Received::Again) => {
                        return Err(self.contract_error(
                            "the encoder asks for input while draining".to_owned(),
                        ))
                    }
                    Ok(Received::Eof) => return Ok(()),
                    Err(error) => return Err(self.encoder_error(error)),
                }
            }
        }

        /// Write the encoder's current packet to the oldest segment that
        /// still waits for packets.
        fn route_packet(&mut self, key: bool) -> Result<(), SinkError> {
            self.close_completed()?;
            let serial = &self.spec.serial;
            let contract = |message: String| SinkError::Encoder { serial: serial.clone(), message };
            let (Some(segment), Some(encoder)) = (self.segments.front_mut(), self.encoder.as_mut())
            else {
                return Err(contract("the encoder produced a packet without a frame".to_owned()));
            };
            if segment.written >= segment.submitted {
                return Err(contract(format!(
                    "the encoder produced more packets than frames ({} for segment {})",
                    segment.written + 1,
                    segment.tag.0
                )));
            }
            if segment.written == 0 && !key {
                return Err(contract(format!(
                    "segment {} does not start with a keyframe (forced IDR not honoured)",
                    segment.tag.0
                )));
            }
            if let Err(error) = segment.muxer.write_packet(encoder) {
                let path = segment.path.clone();
                return Err(self.mux_error(&path, error));
            }
            segment.written += 1;
            self.summary.frames_written += 1;
            self.close_completed()
        }

        /// Reset the encoder for the next trial: flush if it can be flushed
        /// and is healthy, otherwise free and reopen (plan §6.4 step 4).
        fn reset_encoder(&mut self, healthy: bool) {
            match self.encoder.as_mut() {
                Some(encoder) if healthy && encoder.supports_flush() => {
                    encoder.flush();
                    self.stats.flushes += 1;
                }
                _ => {
                    // Close the old context first: an NVENC lane must not
                    // hold two sessions on one permit.
                    self.encoder = None;
                    self.next_pts = 0;
                    self.stats.reopens += 1;
                    match self.open_encoder() {
                        Ok(encoder) => self.encoder = Some(encoder),
                        Err(error) => tracing::error!(
                            "lane {}: reopening {} between trials failed: {error}",
                            self.spec.serial,
                            self.params.name
                        ),
                    }
                }
            }
        }

        /// Finalize every open file with the given late tags; the first error
        /// is returned after all files were attempted.
        fn finalize_all(&mut self, late_tags: &[(&str, &str)]) -> Result<(), SinkError> {
            let mut first_error = None;
            while !self.segments.is_empty() {
                if let Err(error) = self.finalize_front(late_tags) {
                    first_error.get_or_insert(error);
                }
            }
            first_error.map_or(Ok(()), Err)
        }

        fn finish_trial(&mut self, end: TrialEnd) -> Result<(), SinkError> {
            match (self.phase, end) {
                (Phase::Idle, _) => Err(self.protocol_error("end_trial without begin_trial")),
                (Phase::Recording, TrialEnd::Eos) => {
                    let drained = self.complete_pending().and_then(|()| {
                        match self.encoder.as_mut().map(Encoder::send_eof) {
                            Some(Ok(())) => self.drain(true),
                            Some(Err(error)) => Err(self.encoder_error(error)),
                            None => Ok(()),
                        }
                    });
                    let complete = drained.and_then(|()| self.check_packet_counts());
                    match complete {
                        Ok(()) => self.finalize_all(&[]),
                        Err(error) => {
                            let error = self.fail(error);
                            self.finalize_failed();
                            Err(error)
                        }
                    }
                }
                (Phase::Recording, TrialEnd::Truncate) => {
                    // Take what the encoder has ready, without the EOF drain
                    // (a frame still uploading is handed over first).
                    let ready = self.complete_pending().and_then(|()| self.drain(false));
                    let missing = self.in_flight().to_string();
                    self.summary.truncated = !self.segments.is_empty();
                    let finalized = self.finalize_all(&[(TAG_TRUNCATED, &missing)]);
                    ready.and(finalized)
                }
                (Phase::Failed(_), _) => {
                    self.finalize_failed();
                    Ok(())
                }
            }
        }

        /// After the EOF drain every file must have received exactly the
        /// frames counted against it. A difference is a bug in the routing or
        /// an encoder that broke the one-packet-per-frame contract.
        fn check_packet_counts(&self) -> Result<(), SinkError> {
            match self.segments.iter().find(|s| s.written != s.submitted) {
                Some(s) => {
                    let message = format!(
                        "segment {}: {} packets for {} frames after the drain",
                        s.tag.0, s.written, s.submitted
                    );
                    debug_assert!(false, "lane {}: {message}", self.spec.serial);
                    Err(self.contract_error(message))
                }
                None => Ok(()),
            }
        }

        /// Close the files of a failed lane on a best-effort basis.
        fn finalize_failed(&mut self) {
            let reason = match self.phase {
                Phase::Failed(failure) => failure.as_str(),
                Phase::Idle | Phase::Recording => Failure::Encoder.as_str(),
            };
            let dropped = self.in_flight().to_string();
            let tags = [(TAG_LANE_FAILED, reason), (TAG_SINK_DROPPED, dropped.as_str())];
            if let Err(error) = self.finalize_all(&tags) {
                tracing::warn!(
                    "lane {}: a file of the failed lane could not be finalized: {error}",
                    self.spec.serial
                );
            }
        }
    }

    impl EncoderSink for LibavSink {
        fn lane(&self) -> &LaneSpec {
            &self.spec
        }

        fn begin_trial(&mut self) -> Result<(), SinkError> {
            if self.phase != Phase::Idle {
                return Err(self.protocol_error("begin_trial inside a trial"));
            }
            if self.encoder.is_none() {
                // The reopen after the last trial failed; try once more.
                match self.open_encoder() {
                    Ok(encoder) => self.encoder = Some(encoder),
                    Err(error) => return Err(self.encoder_error(error)),
                }
            }
            self.summary = LaneSummary::default();
            self.phase = Phase::Recording;
            Ok(())
        }

        fn push_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
            self.require_recording()?;
            self.encode_frame(segment, frame).map_err(|error| self.fail(error))
        }

        fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
            self.require_recording()?;
            if count == 0 {
                return Ok(());
            }
            self.encode_placeholders(segment, count).map_err(|error| self.fail(error))
        }

        fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
            let result = self.finish_trial(end);
            // Only left after an error; it was counted and is reported in
            // the frames not written.
            self.discard_pending();
            if self.phase == Phase::Idle {
                // Nothing was started, so there is nothing to reset.
                return result.map(|()| LaneSummary::default());
            }
            // Whatever is still open after an error is closed without tags.
            if let Err(error) = self.finalize_all(&[]) {
                tracing::warn!("lane {}: {error}", self.spec.serial);
            }
            let healthy = self.phase == Phase::Recording && result.is_ok() && end == TrialEnd::Eos;
            self.reset_encoder(healthy);
            self.phase = Phase::Idle;
            let summary = std::mem::take(&mut self.summary);
            if summary.frames_written != summary.frames_pushed {
                tracing::warn!(
                    "lane {}: {} of {} frames written",
                    self.spec.serial,
                    summary.frames_written,
                    summary.frames_pushed
                );
            }
            result.map(|()| summary)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::LaneEncoder;

    #[test]
    fn segment_path_appends_serial_and_extension() {
        assert_eq!(
            segment_path(Path::new("/data/p1/t1_20261209_120000"), "21210001"),
            PathBuf::from("/data/p1/t1_20261209_120000.21210001.mkv")
        );
        // A dot in the base is not an extension.
        assert_eq!(
            segment_path(Path::new("rel/v1.2_trial"), "7"),
            PathBuf::from("rel/v1.2_trial.7.mkv")
        );
    }

    #[test]
    fn only_sdk10_presets_are_accepted() {
        for preset in NVENC_PRESETS {
            let settings = NvencSettings { preset: preset.to_owned(), ..NvencSettings::default() };
            assert_eq!(settings.validate(), Ok(()), "{preset}");
        }
        assert_eq!(NvencSettings::default().validate(), Ok(()));
        for (old, new) in DEPRECATED_NVENC_PRESETS {
            let error = validate_nvenc_preset(old).unwrap_err();
            assert!(error.contains("deprecated") && error.contains(new), "{old}: {error}");
        }
        for bad in ["P4", "p0", "p8", "", "slowest"] {
            assert!(validate_nvenc_preset(bad).unwrap_err().contains("is not one of p1"), "{bad}");
        }
        let bad_cq = NvencSettings { cq: 52, ..NvencSettings::default() };
        assert!(bad_cq.validate().unwrap_err().contains("cq"));
    }

    #[test]
    fn upload_settings_default_validate_and_switch_off() {
        let settings = NvencSettings::default();
        assert_eq!((settings.upload_chunk_bytes, settings.upload_pace_fraction), (65_536, 0.8));
        let upload = settings.upload().expect("paced upload on by default");
        assert_eq!((upload.chunk_bytes, upload.pace_fraction), (65_536, 0.8));
        // 0 = the old path (libavcodec's own whole-frame upload).
        let off = NvencSettings { upload_chunk_bytes: 0, ..NvencSettings::default() };
        assert_eq!((off.validate(), off.upload()), (Ok(()), None));
        let unpaced = NvencSettings { upload_pace_fraction: 0.0, ..NvencSettings::default() };
        assert_eq!(unpaced.validate(), Ok(()));
        assert_eq!(unpaced.upload().unwrap().pace_fraction, 0.0);
        for bad in [1usize, 4095] {
            let s = NvencSettings { upload_chunk_bytes: bad, ..NvencSettings::default() };
            assert!(s.validate().unwrap_err().contains("upload chunk"), "{bad}");
        }
        for bad in [-0.1f64, 1.01, f64::NAN] {
            let s = NvencSettings { upload_pace_fraction: bad, ..NvencSettings::default() };
            assert!(s.validate().unwrap_err().contains("upload pace"), "{bad}");
        }
    }

    #[test]
    fn nvenc_plan_follows_the_contract() {
        let settings = NvencSettings::default();
        let plan = nvenc_encoder_plan(Codec::H265, 1, &settings).unwrap();
        assert_eq!((plan.name, plan.layout), ("hevc_nvenc", ChromaLayout::Nv12));
        let get = |key: &str| plan.options.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        assert_eq!(get("gpu"), Some("1"));
        assert_eq!(get("preset"), Some("p3"));
        assert_eq!(get("rc"), Some("vbr"));
        assert_eq!(get("cq"), Some("23"));
        assert_eq!(get("b"), Some("0"));
        assert_eq!(get("forced-idr"), Some("1"));
        assert_eq!(get("bf"), Some("0"));
        assert!(!DEPRECATED_NVENC_RATE_CONTROLS.contains(&get("rc").unwrap()));
        assert_eq!(nvenc_encoder_plan(Codec::H264, 0, &settings).unwrap().name, "h264_nvenc");
        assert_eq!(nvenc_encoder_plan(Codec::Mp4v, 0, &settings), None);
    }

    #[test]
    fn scripted_faults_strike_at_their_point() {
        let dir = tempfile::tempdir().unwrap();
        let faults = Arc::new(ScriptedIoFaults::new());
        let path = dir.path().join("a.111.mkv");
        let other = dir.path().join("a.222.mkv");

        // Open.
        faults.fail(".111.", IoFaultPoint::Open, libc::EACCES);
        let err = SegmentFile::create(&path, faults.clone()).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EACCES));
        assert!(!path.exists(), "the fault strikes before the file is created");
        assert!(SegmentFile::create(&other, faults.clone()).is_ok(), "other serials are unaffected");

        // First write.
        faults.clear();
        faults.fail("", IoFaultPoint::FirstWrite, libc::ENOSPC);
        let mut file = SegmentFile::create(&path, faults.clone()).unwrap();
        assert_eq!(file.write_all(b"abc").unwrap_err().raw_os_error(), Some(libc::ENOSPC));
        assert_eq!(file.written(), 0);

        // Mid-segment.
        faults.clear();
        faults.fail("", IoFaultPoint::AfterBytes(4), libc::ENOSPC);
        let mut file = SegmentFile::create(&path, faults.clone()).unwrap();
        file.write_all(b"abc").unwrap();
        file.write_all(b"de").unwrap();
        assert_eq!(file.write_all(b"f").unwrap_err().raw_os_error(), Some(libc::ENOSPC));
        assert_eq!(file.written(), 5);
        file.seek(SeekFrom::Start(0)).unwrap();
        drop(file);
        assert_eq!(std::fs::read(&path).unwrap(), b"abcde");

        // Finalize.
        faults.clear();
        faults.fail("", IoFaultPoint::Finalize, libc::EIO);
        assert!(faults.before_open(&path).is_ok());
        assert!(faults.before_write(&path, 0, 1).is_ok());
        assert_eq!(faults.before_finalize(&path).unwrap_err().raw_os_error(), Some(libc::EIO));

        let fired: Vec<IoFaultPoint> = faults.fired().into_iter().map(|(_, point)| point).collect();
        assert_eq!(
            fired,
            [
                IoFaultPoint::Open,
                IoFaultPoint::FirstWrite,
                IoFaultPoint::AfterBytes(4),
                IoFaultPoint::Finalize
            ]
        );
        assert!(NoFaults.before_open(&path).is_ok());
    }

    #[test]
    fn factory_rejects_a_mismatched_assignment() {
        let factory = LibavSinkFactory::new(LibavSinkConfig::default(), SessionPool::new(0));
        let spec = LaneSpec {
            serial: "1".into(),
            width: 64,
            height: 48,
            pixel_format: crate::sink::RawPixelFormat::BayerRG8,
            fps: 30.0,
        };
        let assignment =
            LaneAssignment { serial: "2".into(), encoder: LaneEncoder::Cpu, codec: Codec::H265 };
        let error = factory.open_lane(&spec, &assignment).err().expect("serials differ");
        assert!(matches!(error, SinkError::Protocol { .. }), "{error}");
        assert!(factory.spilled().is_empty());
        assert_eq!(factory.pool().budget(), 0);
    }

    /// The default build has no encoders: opening a lane says so.
    #[cfg(not(feature = "ffmpeg-nvenc"))]
    #[test]
    fn default_build_has_no_libav_sinks() {
        let factory = LibavSinkFactory::new(LibavSinkConfig::default(), SessionPool::new(0));
        let spec = LaneSpec {
            serial: "1".into(),
            width: 64,
            height: 48,
            pixel_format: crate::sink::RawPixelFormat::BayerRG8,
            fps: 30.0,
        };
        let assignment =
            LaneAssignment { serial: "1".into(), encoder: LaneEncoder::Cpu, codec: Codec::H265 };
        let error = factory.open_lane(&spec, &assignment).err().expect("no encoders");
        assert!(matches!(error, SinkError::Unavailable { .. }), "{error}");
        assert!(error.to_string().contains("ffmpeg-nvenc"));
    }
}

/// Tests of the real writers. They need the `ffmpeg-nvenc` feature and the
/// `ffprobe` / `ffmpeg` tools, which read the files back independently of the
/// code under test. Files go to temporary directories and are small.
///
/// The NVENC tests need a usable NVENC (EXT-4). Without one they print
/// `pending EXT-4` and return; set `MCT_REQUIRE_NVENC=1` to make them fail
/// instead.
#[cfg(all(test, feature = "ffmpeg-nvenc"))]
mod libav_tests {
    use std::time::{Duration, Instant};

    use serde_json::Value;
    use tempfile::TempDir;

    use super::libav::{HwInput, LibavSink};
    use super::*;
    use crate::capacity::LaneEncoder;
    use crate::ffi::mux::tags_crc_is_valid;
    use crate::ffi::testkit::*;
    use crate::gpu::{self, NvencProbe};
    use crate::sink::{LaneSummary, RawFrame, RawPixelFormat, SegTag, SegmentRef, TrialEnd};
    use crate::x265_cpu::cpu_encoder_plan;

    const W: u32 = 320;
    const H: u32 = 240;
    const FPS: f64 = 29.08;

    fn spec(serial: &str, width: u32, height: u32, pixel_format: RawPixelFormat, fps: f64) -> LaneSpec {
        LaneSpec { serial: serial.to_owned(), width, height, pixel_format, fps }
    }

    fn small(serial: &str) -> LaneSpec {
        spec(serial, W, H, RawPixelFormat::BayerRG8, FPS)
    }

    fn cpu_sink_with(spec: &LaneSpec, codec: Codec, faults: Arc<dyn IoFaults>) -> LibavSink {
        let settings = CpuEncoderSettings::default();
        let plan = cpu_encoder_plan(codec, &settings);
        LibavSink::open(spec, codec, plan, Some(settings.worker_nice), None, faults)
            .expect("the CPU encoder opens")
    }

    fn cpu_sink(spec: &LaneSpec, codec: Codec) -> LibavSink {
        cpu_sink_with(spec, codec, Arc::new(NoFaults))
    }

    /// The usable NVENC GPUs, or `None` (with a note) while NVENC is pending.
    fn nvenc_gpus() -> Option<Vec<u32>> {
        match gpu::probe(EncoderSetting::Auto, Codec::H265) {
            NvencProbe::Usable { gpus } => Some(gpus),
            other => {
                let reason = match other {
                    NvencProbe::Unavailable { reason } => reason,
                    _ => "not probed".to_owned(),
                };
                assert!(
                    std::env::var_os("MCT_REQUIRE_NVENC").is_none(),
                    "MCT_REQUIRE_NVENC is set but NVENC is unavailable: {reason}"
                );
                println!("NVENC test not run, pending EXT-4: {reason}");
                None
            }
        }
    }

    /// An NVENC sink with the default settings: CUDA input, paced upload.
    fn nvenc_sink(spec: &LaneSpec, codec: Codec, gpu: u32, pool: &SessionPool) -> LibavSink {
        let sink = nvenc_sink_with(spec, codec, gpu, pool, &NvencSettings::default());
        assert!(sink.uses_paced_upload(), "the default NVENC lane is fed CUDA frames");
        sink
    }

    fn nvenc_sink_with(
        spec: &LaneSpec,
        codec: Codec,
        gpu: u32,
        pool: &SessionPool,
        settings: &NvencSettings,
    ) -> LibavSink {
        let plan = nvenc_encoder_plan(codec, gpu, settings).unwrap();
        let permit = pool.acquire(gpu).expect("a session permit");
        let upload = settings.upload().map(|upload| HwInput::Cuda(gpu, upload));
        LibavSink::open_with_hw(spec, codec, plan, None, Some(permit), Arc::new(NoFaults), upload)
            .expect("the NVENC encoder opens")
    }

    /// Push the frames `ids` into segment `tag` (base `{dir}/trial_{tag}`).
    fn push_ids(sink: &mut dyn EncoderSink, dir: &Path, tag: u32, ids: std::ops::Range<u16>) {
        let lane = sink.lane().clone();
        let base = dir.join(format!("trial_{tag}"));
        let segment = SegmentRef { tag: SegTag(tag), base_filename: &base };
        for id in ids {
            let raw = synth_frame(&lane, id);
            sink.push_frame(segment, RawFrame { data: &raw, stride: lane.width }).expect("push_frame");
        }
    }

    /// Record `total` numbered frames in segments of `segment_len` frames.
    fn record_rollover(sink: &mut dyn EncoderSink, dir: &Path, segment_len: u16, total: u16) -> LaneSummary {
        sink.begin_trial().unwrap();
        let mut id = 0;
        while id < total {
            let end = (id + segment_len).min(total);
            push_ids(sink, dir, u32::from(id / segment_len), id..end);
            id = end;
        }
        sink.end_trial(TrialEnd::Eos).unwrap()
    }

    /// What the stream contract (plan §6.4) says about one file.
    struct Contract<'a> {
        spec: &'a LaneSpec,
        codec: Codec,
        encoder: &'a str,
        frames: usize,
    }

    fn text<'a>(value: &'a Value, key: &str) -> &'a str {
        value[key].as_str().unwrap_or_else(|| panic!("ffprobe field {key} missing in {value}"))
    }

    /// Check one file against the contract with ffprobe and the raw EBML:
    /// container, codec, profile, pixel format, geometry, `bf=0`, CFR rate,
    /// exact `DefaultDuration`, VUI tags, `MCT_*` tags, `Cues`, `Duration`,
    /// frame count, keyframe first, timestamps from 0.
    fn assert_contract(path: &Path, contract: &Contract<'_>) -> Value {
        let probe = ffprobe(path);
        let stream = &probe["streams"][0];
        let format = &probe["format"];
        let (num, den) = crate::x265_cpu::fps_rational(contract.spec.fps).unwrap();
        let rate = format!("{num}/{den}");
        let where_ = path.display();
        let (codec_name, profile) = match contract.codec {
            Codec::H265 => ("hevc", "Main"),
            // libx264 `ultrafast` signals Constrained Baseline (gates/RESULTS.md).
            Codec::H264 if contract.encoder == "libx264" => ("h264", "Constrained Baseline"),
            Codec::H264 => ("h264", "High"),
            Codec::Mp4v => ("mpeg4", "Simple Profile"),
        };

        assert!(text(format, "format_name").contains("matroska"), "{where_}");
        assert_eq!(probe["streams"].as_array().map(Vec::len), Some(1), "{where_}: one track");
        assert_eq!(text(stream, "codec_name"), codec_name, "{where_}");
        assert_eq!(text(stream, "profile"), profile, "{where_}");
        assert_eq!(text(stream, "pix_fmt"), "yuv420p", "{where_}");
        assert_eq!(stream["width"], contract.spec.width, "{where_}");
        assert_eq!(stream["height"], contract.spec.height, "{where_}");
        assert_eq!(stream["has_b_frames"], 0, "{where_}");
        assert_eq!(text(stream, "r_frame_rate"), rate, "{where_}");
        assert_eq!(text(stream, "avg_frame_rate"), rate, "{where_}");
        assert_eq!(text(stream, "color_range"), "tv", "{where_}");
        assert_eq!(text(stream, "color_space"), "smpte170m", "{where_}");
        assert_eq!(text(stream, "color_transfer"), "smpte170m", "{where_}");
        assert_eq!(text(stream, "color_primaries"), "smpte170m", "{where_}");
        assert_eq!(text(stream, "nb_read_frames"), contract.frames.to_string(), "{where_}");

        // Exact CFR timing: DefaultDuration = floor(1e9 * den / num) ns.
        let expected_duration_ns = 1_000_000_000 * u64::from(den) / u64::from(num);
        assert_eq!(default_duration_ns(path), Some(expected_duration_ns), "{where_}");
        assert!(has_cues(path), "{where_}: Cues written at finalize");
        assert!(tags_crc_is_valid(&std::fs::read(path).unwrap()), "{where_}: CRC-32 of Tags");
        let seconds: f64 = text(format, "duration").parse().unwrap();
        let expected_seconds = contract.frames as f64 * f64::from(den) / f64::from(num);
        assert!((seconds - expected_seconds).abs() < 0.0021, "{where_}: Duration {seconds}");

        // Tags: the three MCT tags and nothing else from us (the late-tag
        // slots are gone from a normally finalized file).
        assert_eq!(
            mct_tags(&probe),
            [
                (TAG_CODEC.to_owned(), contract.codec.as_str().to_owned()),
                (TAG_ENCODER.to_owned(), contract.encoder.to_owned()),
                (TAG_FPS_RATIONAL.to_owned(), rate.clone()),
            ],
            "{where_}"
        );

        // Frames: a keyframe first, only I and P pictures, CFR from 0.
        // Intel encoders without P slices code them as B slices that reference
        // only earlier frames (FFmpeg's "GPB"); nothing is reordered, which
        // `has_b_frames` and the timestamps below check.
        let frames = probe["frames"].as_array().expect("frames");
        assert_eq!(frames.len(), contract.frames, "{where_}");
        for (index, frame) in frames.iter().enumerate() {
            let kind = text(frame, "pict_type");
            let low_delay_b = kind == "B" && contract.encoder == "hevc_vaapi";
            assert!(kind == "I" || kind == "P" || low_delay_b, "{where_}: frame {index} is {kind}");
            if index == 0 {
                assert_eq!(frame["key_frame"], 1, "{where_}: the file starts with a keyframe");
                assert_eq!(kind, "I", "{where_}");
            }
            let pts: f64 = text(frame, "pkt_pts_time").parse().unwrap();
            let expected = index as f64 * f64::from(den) / f64::from(num);
            assert!((pts - expected).abs() < 0.00051, "{where_}: frame {index} at {pts}");
        }
        probe
    }

    fn file_names(summary: &LaneSummary) -> Vec<String> {
        summary
            .files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect()
    }

    /// One file, 29.08 fps: the whole contract, and every frame present in
    /// push order.
    #[test]
    fn x265_single_file_meets_the_contract() {
        let dir = TempDir::new().unwrap();
        let lane = small("21210001");
        let mut sink = cpu_sink(&lane, Codec::H265);
        assert_eq!((sink.encoder_name(), sink.codec()), ("libx265", Codec::H265));
        let summary = record_rollover(&mut sink, dir.path(), 60, 60);
        assert_eq!((summary.frames_pushed, summary.frames_written, summary.truncated), (60, 60, false));
        assert_eq!(file_names(&summary), ["trial_0.21210001.mkv"]);
        let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: 60 };
        let probe = assert_contract(&summary.files[0], &contract);
        // g = round(29.08) = 29: keyframes at 0, 29 and 58, closed GOP.
        let keys: Vec<usize> = probe["frames"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, f)| f["pict_type"] == "I")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(keys, [0, 29, 58]);
        assert_eq!(decode_ids(&summary.files[0], &lane), (0..60).collect::<Vec<u16>>());
    }

    /// G3 exactness on the writer's own output: rollover at segment lengths
    /// 2, 3 and 150 with one encoder context. Per-file decoded counts, frame
    /// identity across files, every file a complete contract file.
    #[test]
    fn x265_rollover_at_segment_lengths_2_3_150() {
        for (segment_len, total, expected) in [
            (2u16, 7u16, vec![2usize, 2, 2, 1]),
            (3, 10, vec![3, 3, 3, 1]),
            (150, 310, vec![150, 150, 10]),
        ] {
            let dir = TempDir::new().unwrap();
            let lane = small("21210002");
            let mut sink = cpu_sink(&lane, Codec::H265);
            let summary = record_rollover(&mut sink, dir.path(), segment_len, total);
            assert_eq!(summary.frames_pushed, u64::from(total));
            assert_eq!(summary.frames_written, u64::from(total));
            assert_eq!(summary.files.len(), expected.len(), "segment length {segment_len}");
            let mut next_id = 0u16;
            for (index, (path, frames)) in summary.files.iter().zip(&expected).enumerate() {
                assert_eq!(
                    path.file_name().unwrap().to_string_lossy(),
                    format!("trial_{index}.21210002.mkv")
                );
                let contract =
                    Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: *frames };
                assert_contract(path, &contract);
                let ids = decode_ids(path, &lane);
                let want: Vec<u16> = (next_id..next_id + *frames as u16).collect();
                assert_eq!(ids, want, "segment length {segment_len}, file {index}");
                next_id += *frames as u16;
            }
            assert_eq!(next_id, total);
            let stats = sink.routing_stats();
            println!("segment length {segment_len}: {stats:?}");
            if segment_len == 2 {
                // libx265 holds frames back (lookahead, frame threads), so
                // short segments roll over while their frames are still
                // inside the encoder: the routing FIFO is what puts them in
                // the right file.
                assert!(stats.max_in_flight > 2, "{stats:?}");
                assert!(stats.in_flight_at_rollover > 0, "{stats:?}");
            }
        }
    }

    /// Placeholders are black frames, count as frames, and may open a file,
    /// with every CPU encoder.
    #[test]
    fn placeholders_are_black_frames() {
        for codec in Codec::ALL {
            assert_placeholders_are_black(cpu_sink(&small("21210003"), codec));
        }
    }

    fn assert_placeholders_are_black(mut sink: LibavSink) {
        let dir = TempDir::new().unwrap();
        let lane = sink.lane().clone();
        let codec = sink.codec();
        let encoder = sink.encoder_name().to_owned();
        let (base0, base1) = (dir.path().join("trial_0"), dir.path().join("trial_1"));
        let seg0 = SegmentRef { tag: SegTag(0), base_filename: &base0 };
        let seg1 = SegmentRef { tag: SegTag(1), base_filename: &base1 };
        sink.begin_trial().unwrap();
        push_ids(&mut sink, dir.path(), 0, 0..3);
        sink.push_placeholders(seg0, 4).unwrap();
        sink.push_placeholders(seg0, 0).unwrap();
        push_ids(&mut sink, dir.path(), 0, 7..9);
        // The lane splits a run at a rollover: the rest opens the next file.
        sink.push_placeholders(seg1, 2).unwrap();
        push_ids(&mut sink, dir.path(), 1, 11..12);
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (12, 12), "{encoder}");
        assert_eq!(summary.files.len(), 2);

        let contract = |frames| Contract { spec: &lane, codec, encoder: &encoder, frames };
        assert_contract(&summary.files[0], &contract(9));
        assert_contract(&summary.files[1], &contract(3));
        let first = decode_luma(&summary.files[0], W as usize, H as usize);
        let second = decode_luma(&summary.files[1], W as usize, H as usize);
        // Plan §6.5: placeholders decode with max pixel <= 3.
        let black = |luma: &Vec<u8>| luma.iter().all(|&y| y <= crate::csc::BLACK_Y + 3);
        // Real frames carry (serial, frame id); placeholders carry no code.
        let ids = |frames: &[Vec<u8>]| {
            frames.iter().map(|l| read_code(l, W as usize).map(|(_, id)| id)).collect::<Vec<_>>()
        };
        assert_eq!(ids(&first[..3]), [Some(0), Some(1), Some(2)], "{encoder}");
        assert!(first[3..7].iter().all(black), "{encoder}: placeholders decode black");
        assert_eq!(ids(&first[3..7]), [None; 4]);
        assert_eq!(ids(&first[7..]), [Some(7), Some(8)], "{encoder}");
        assert!(second[..2].iter().all(black), "{encoder}: placeholders decode black");
        assert_eq!(ids(&second[2..]), [Some(11)], "{encoder}");
        assert!(!black(&first[0]));
    }

    /// The frame-count model at its edges (plan §6.5): no frame, no file; one
    /// frame, a one-frame file; an empty segment, no file for it.
    #[test]
    fn zero_and_one_frame_trials() {
        let dir = TempDir::new().unwrap();
        let lane = small("21210004");
        let mut sink = cpu_sink(&lane, Codec::H265);
        sink.begin_trial().unwrap();
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!(summary, LaneSummary::default());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "no frame, no file");

        sink.begin_trial().unwrap();
        push_ids(&mut sink, dir.path(), 0, 5..6);
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (1, 1));
        let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: 1 };
        assert_contract(&summary.files[0], &contract);
        assert_eq!(decode_ids(&summary.files[0], &lane), [5]);

        // Segment 1 receives nothing: files for segments 0 and 2 only.
        let other = TempDir::new().unwrap();
        sink.begin_trial().unwrap();
        push_ids(&mut sink, other.path(), 0, 0..2);
        push_ids(&mut sink, other.path(), 2, 2..4);
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!(file_names(&summary), ["trial_0.21210004.mkv", "trial_2.21210004.mkv"]);
        assert_eq!(std::fs::read_dir(other.path()).unwrap().count(), 2);
    }

    /// The encoder context is held across trials. libx265 has no
    /// `ENCODER_FLUSH`, so it is freed and reopened between trials; every
    /// trial's files start at timestamp 0 with a keyframe.
    #[test]
    fn sink_is_reused_across_trials() {
        let lane = small("21210005");
        let mut sink = cpu_sink(&lane, Codec::H265);
        for trial in 0..3u16 {
            let dir = TempDir::new().unwrap();
            let frames = 5 + trial * 20;
            let summary = record_rollover(&mut sink, dir.path(), 30, frames);
            assert_eq!(summary.frames_written, u64::from(frames), "trial {trial}");
            let mut seen = Vec::new();
            for (index, path) in summary.files.iter().enumerate() {
                let in_file = usize::from(frames).saturating_sub(index * 30).min(30);
                let contract =
                    Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: in_file };
                assert_contract(path, &contract);
                seen.extend(decode_ids(path, &lane));
            }
            assert_eq!(seen, (0..frames).collect::<Vec<u16>>(), "trial {trial}");
        }
        let stats = sink.routing_stats();
        assert_eq!((stats.reopens, stats.flushes), (3, 0), "libx265 is reopened, never flushed");
    }

    /// Round 4: `codec: h265 | h264 | mp4v` on the CPU. Each encoder meets
    /// the contract on the same sequence, with the same frame counts and
    /// frame order, and the lane summary does not depend on the encoder.
    #[test]
    fn every_cpu_codec_meets_the_contract_on_the_same_sequence() {
        let lane = small("21210006");
        let mut summaries = Vec::new();
        for codec in Codec::ALL {
            let dir = TempDir::new().unwrap();
            let mut sink = cpu_sink(&lane, codec);
            let encoder = sink.encoder_name().to_owned();
            assert_eq!(encoder, crate::capacity::cpu_encoder_name(codec));
            let summary = record_rollover(&mut sink, dir.path(), 40, 100);
            let mut ids = Vec::new();
            for (path, frames) in summary.files.iter().zip([40usize, 40, 20]) {
                assert_contract(path, &Contract { spec: &lane, codec, encoder: &encoder, frames });
                ids.extend(decode_ids(path, &lane));
            }
            assert_eq!(ids, (0..100).collect::<Vec<u16>>(), "{encoder}");
            summaries.push((summary.frames_pushed, summary.frames_written, file_names(&summary), summary.truncated));
        }
        assert!(summaries.windows(2).all(|pair| pair[0] == pair[1]), "{summaries:?}");
    }

    /// The mp4v fixed quantiser reaches the encoder: libavcodec's MPEG-4 Part 2
    /// encoder reads it from each frame, so without `frame.quality` every
    /// qscale encoded at qmin (2) and the setting had no effect.
    #[test]
    fn mp4v_qscale_sets_the_quantiser() {
        let lane = small("21210007");
        let mut sizes = Vec::new();
        for q in [2, 12] {
            let dir = TempDir::new().unwrap();
            let settings = CpuEncoderSettings { mpeg4_qscale: q, ..CpuEncoderSettings::default() };
            let plan = cpu_encoder_plan(Codec::Mp4v, &settings);
            let mut sink = LibavSink::open(&lane, Codec::Mp4v, plan, Some(settings.worker_nice), None, Arc::new(NoFaults))
                .expect("the CPU encoder opens");
            let summary = record_rollover(&mut sink, dir.path(), 60, 60);
            sizes.push(summary.files.iter().map(|p| std::fs::metadata(p).unwrap().len()).sum::<u64>());
        }
        assert!(sizes[0] > 2 * sizes[1], "qscale 2 vs 12 bytes: {sizes:?}");
    }

    /// Mono8 goes through the Mono LUT; 30 fps gives `30/1`.
    #[test]
    fn mono8_lane_at_30_fps() {
        let dir = TempDir::new().unwrap();
        let lane = spec("21210007", 256, 192, RawPixelFormat::Mono8, 30.0);
        let mut sink = cpu_sink(&lane, Codec::H265);
        let summary = record_rollover(&mut sink, dir.path(), 20, 20);
        let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: 20 };
        let probe = assert_contract(&summary.files[0], &contract);
        assert_eq!(text(&probe["streams"][0], "r_frame_rate"), "30/1");
        assert_eq!(default_duration_ns(&summary.files[0]), Some(33_333_333));
        assert_eq!(decode_ids(&summary.files[0], &lane), (0..20).collect::<Vec<u16>>());
    }

    /// The probe geometry (2048x1536) with a padded row stride, and the cost
    /// of holding and reopening a libx265 context at that size.
    #[test]
    fn full_resolution_lane_with_padded_stride() {
        let dir = TempDir::new().unwrap();
        let lane = spec("21210008", 2048, 1536, RawPixelFormat::BayerRG8, FPS);
        let opened = Instant::now();
        let mut sink = cpu_sink(&lane, Codec::H265);
        let open_ms = opened.elapsed().as_millis();
        let base = dir.path().join("trial_0");
        let segment = SegmentRef { tag: SegTag(0), base_filename: &base };
        let stride = 2048 + 64;
        sink.begin_trial().unwrap();
        for id in 0..8u16 {
            let raw = synth_frame(&lane, id);
            let mut padded = vec![0xAAu8; stride * 1536];
            for (row, source) in padded.chunks_mut(stride).zip(raw.chunks(2048)) {
                row[..2048].copy_from_slice(source);
            }
            sink.push_frame(segment, RawFrame { data: &padded, stride: stride as u32 }).unwrap();
        }
        let ended = Instant::now();
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        println!(
            "libx265 2048x1536: open {open_ms} ms, end_trial (drain + finalize + reopen) {} ms",
            ended.elapsed().as_millis()
        );
        let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: 8 };
        assert_contract(&summary.files[0], &contract);
        assert_eq!(decode_ids(&summary.files[0], &lane), (0..8).collect::<Vec<u16>>());
    }

    /// `TrialEnd::Truncate`: no EOF drain; what was written is a valid file
    /// tagged `MCT_TRUNCATED` with the number of frames that are missing.
    #[test]
    fn truncate_finalizes_what_was_encoded() {
        let dir = TempDir::new().unwrap();
        let lane = small("21210009");
        let mut sink = cpu_sink(&lane, Codec::H265);
        sink.begin_trial().unwrap();
        push_ids(&mut sink, dir.path(), 0, 0..40);
        let summary = sink.end_trial(TrialEnd::Truncate).unwrap();
        assert_eq!(summary.frames_pushed, 40);
        assert!(summary.truncated);
        let missing = summary.frames_pushed - summary.frames_written;
        assert!(missing > 0, "libx265 holds frames back, so a truncation loses some");
        let path = &summary.files[0];
        let probe = ffprobe(path);
        assert_eq!(
            text(&probe["streams"][0], "nb_read_frames"),
            summary.frames_written.to_string()
        );
        assert!(has_cues(path));
        let tags = mct_tags(&probe);
        assert!(tags.contains(&(TAG_TRUNCATED.to_owned(), missing.to_string())), "{tags:?}");
        assert_eq!(tags.len(), 4, "the three contract tags and MCT_TRUNCATED: {tags:?}");
        assert!(tags_crc_is_valid(&std::fs::read(path).unwrap()), "CRC-32 of the rewritten Tags");
        let ids = decode_ids(path, &lane);
        assert_eq!(ids, (0..summary.frames_written as u16).collect::<Vec<u16>>());

        // The sink records normally afterwards.
        let summary = record_rollover(&mut sink, dir.path(), 10, 10);
        assert_eq!((summary.frames_written, summary.truncated), (10, false));
    }

    #[test]
    fn protocol_errors_stop_the_lane_until_end_trial() {
        let dir = TempDir::new().unwrap();
        let lane = small("21210010");
        let mut sink = cpu_sink(&lane, Codec::H265);
        let base = dir.path().join("trial_0");
        let seg0 = SegmentRef { tag: SegTag(0), base_filename: &base };
        let seg1 = SegmentRef { tag: SegTag(1), base_filename: &base };
        let raw = synth_frame(&lane, 0);
        let frame = RawFrame { data: &raw, stride: W };
        let is_protocol = |r: Result<(), SinkError>| matches!(r, Err(SinkError::Protocol { .. }));

        // Outside a trial.
        assert!(is_protocol(sink.push_frame(seg0, frame)));
        assert!(matches!(sink.end_trial(TrialEnd::Eos), Err(SinkError::Protocol { .. })));
        sink.begin_trial().unwrap();
        assert!(matches!(sink.begin_trial(), Err(SinkError::Protocol { .. })));

        // A segment tag going backwards.
        push_ids(&mut sink, dir.path(), 1, 0..40);
        assert!(is_protocol(sink.push_frame(seg0, frame)));
        // After an error only end_trial is accepted.
        assert!(is_protocol(sink.push_frame(seg1, frame)));
        assert!(is_protocol(sink.push_placeholders(seg1, 1)));
        // The file is finalized with what was written and says what happened.
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!(summary.frames_pushed, 40);
        let dropped = summary.frames_pushed - summary.frames_written;
        assert!(summary.frames_written > 0 && dropped > 0, "{summary:?}");
        let probe = ffprobe(&summary.files[0]);
        assert_eq!(text(&probe["streams"][0], "nb_read_frames"), summary.frames_written.to_string());
        let tags = mct_tags(&probe);
        assert!(tags.contains(&(TAG_LANE_FAILED.to_owned(), "protocol_error".to_owned())), "{tags:?}");
        assert!(tags.contains(&(TAG_SINK_DROPPED.to_owned(), dropped.to_string())), "{tags:?}");
        assert_eq!(tags.len(), 5, "{tags:?}");
        assert!(tags_crc_is_valid(&std::fs::read(&summary.files[0]).unwrap()));

        // A lane that fails before any packet was written leaves no file.
        let early = TempDir::new().unwrap();
        let early_base = early.path().join("trial_0");
        let early_seg1 = SegmentRef { tag: SegTag(1), base_filename: &early_base };
        sink.begin_trial().unwrap();
        sink.push_frame(early_seg1, frame).unwrap();
        assert!(is_protocol(sink.push_frame(seg0, frame)));
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written, summary.files.len()), (1, 0, 0));
        assert_eq!(std::fs::read_dir(early.path()).unwrap().count(), 0);

        // A frame that is too short.
        sink.begin_trial().unwrap();
        let short = RawFrame { data: &raw[..raw.len() - 1], stride: W };
        assert!(is_protocol(sink.push_frame(seg0, short)));
        sink.end_trial(TrialEnd::Eos).unwrap();

        // And the sink still records.
        let summary = record_rollover(&mut sink, dir.path(), 5, 5);
        assert_eq!(summary.frames_written, 5);
    }

    /// DV19: a video I/O failure stops that lane's video with the operating
    /// system's error, never blocks, and the next trial records again.
    #[test]
    fn io_faults_stop_the_lane_and_the_next_trial_recovers() {
        let lane = small("21210011");
        let io_error = |result: Result<(), SinkError>| match result {
            Err(SinkError::Io { source, path, .. }) => (source.raw_os_error(), path),
            other => panic!("expected an I/O error, got {other:?}"),
        };

        // A real missing directory (what the Python oracle can reproduce): ENOENT at open.
        let dir = TempDir::new().unwrap();
        let mut sink = cpu_sink(&lane, Codec::H265);
        let missing = dir.path().join("no_such_dir").join("trial_0");
        let raw = synth_frame(&lane, 0);
        let frame = RawFrame { data: &raw, stride: W };
        sink.begin_trial().unwrap();
        let (errno, path) =
            io_error(sink.push_frame(SegmentRef { tag: SegTag(0), base_filename: &missing }, frame));
        assert_eq!(errno, Some(libc::ENOENT));
        assert_eq!(path, segment_path(&missing, "21210011"));
        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written, summary.files.len()), (0, 0, 0));
        let summary = record_rollover(&mut sink, dir.path(), 10, 10);
        assert_eq!(summary.frames_written, 10, "the lane records again in the next trial");

        // Scripted faults at each point of a file's life.
        let cases = [
            (IoFaultPoint::Open, libc::EACCES),
            (IoFaultPoint::Open, libc::ENOTDIR),
            (IoFaultPoint::FirstWrite, libc::ENOSPC),
            (IoFaultPoint::AfterBytes(4096), libc::ENOSPC),
            (IoFaultPoint::Finalize, libc::ENOSPC),
        ];
        for (point, errno) in cases {
            let dir = TempDir::new().unwrap();
            let faults = Arc::new(ScriptedIoFaults::new());
            faults.fail("trial_0.", point, errno);
            let mut sink = cpu_sink_with(&lane, Codec::H265, faults.clone());
            let base = dir.path().join("trial_0");
            let segment = SegmentRef { tag: SegTag(0), base_filename: &base };
            sink.begin_trial().unwrap();
            let mut failed_at = None;
            for id in 0..60u16 {
                let raw = synth_frame(&lane, id);
                match sink.push_frame(segment, RawFrame { data: &raw, stride: W }) {
                    Ok(()) => {}
                    Err(error) => {
                        failed_at = Some((id, error));
                        break;
                    }
                }
            }
            let end = sink.end_trial(TrialEnd::Eos);
            match point {
                IoFaultPoint::Open | IoFaultPoint::FirstWrite => {
                    let (id, error) = failed_at.expect("the first push fails");
                    assert_eq!(id, 0, "{point:?}");
                    assert_eq!(io_error(Err(error)).0, Some(errno), "{point:?}");
                    let summary = end.expect("end_trial reports the stopped lane");
                    assert_eq!(summary.frames_written, 0);
                }
                IoFaultPoint::AfterBytes(_) => {
                    // The write that fails is the one that flushes a cluster:
                    // during a push, or at the latest at the end of the trial.
                    match (failed_at, end) {
                        (Some((_, error)), Ok(summary)) => {
                            assert_eq!(io_error(Err(error)).0, Some(errno));
                            assert!(summary.frames_written < summary.frames_pushed);
                        }
                        (None, Err(error)) => assert_eq!(io_error(Err(error)).0, Some(errno)),
                        other => panic!("mid-segment fault: unexpected outcome {other:?}"),
                    }
                }
                IoFaultPoint::Finalize => {
                    assert!(failed_at.is_none(), "pushes succeed until the file is finalized");
                    assert_eq!(io_error(end.map(drop)).0, Some(errno));
                }
            }
            assert!(faults.fired().iter().any(|(_, fired)| *fired == point), "{point:?} fired");

            // The same sink records the next trial once the fault is gone.
            faults.clear();
            let next = TempDir::new().unwrap();
            let summary = record_rollover(&mut sink, next.path(), 10, 12);
            assert_eq!((summary.frames_written, summary.files.len()), (12, 2), "{point:?}");
            let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: 10 };
            assert_contract(&summary.files[0], &contract);
        }
    }

    /// A sink dropped in the middle of a trial (a panic unwinding through the
    /// lane, a teardown that failed) still leaves readable files with the
    /// frames written so far.
    #[test]
    fn dropping_a_sink_mid_trial_closes_its_files() {
        let dir = TempDir::new().unwrap();
        let lane = small("21210015");
        let mut sink = cpu_sink(&lane, Codec::H265);
        sink.begin_trial().unwrap();
        push_ids(&mut sink, dir.path(), 0, 0..30);
        push_ids(&mut sink, dir.path(), 1, 30..70);
        drop(sink);
        let first = segment_path(&dir.path().join("trial_0"), "21210015");
        let second = segment_path(&dir.path().join("trial_1"), "21210015");
        // Segment 0 was complete and finalized at the rollover or by the drop.
        assert_eq!(decode_ids(&first, &lane), (0..30).collect::<Vec<u16>>());
        assert!(has_cues(&first));
        // Segment 1 holds the packets that had left the encoder.
        let ids = decode_ids(&second, &lane);
        assert!(!ids.is_empty() && ids.len() < 40, "{} frames", ids.len());
        assert_eq!(ids, (30..30 + ids.len() as u16).collect::<Vec<u16>>());
        assert!(has_cues(&second));
    }

    /// The nice value of every thread of this process.
    fn thread_nice_values() -> Vec<i32> {
        std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|entry| {
                let stat = std::fs::read_to_string(entry.ok()?.path().join("stat")).ok()?;
                // Fields after the parenthesised command name; nice is field 19.
                let rest = stat.rsplit_once(") ")?.1;
                rest.split(' ').nth(16)?.parse().ok()
            })
            .collect()
    }

    /// The CPU encoders' worker threads run at nice +5 while the thread that
    /// uses the encoder keeps its own priority (queue design §4.2).
    #[test]
    fn cpu_encoder_workers_run_at_nice_5() {
        // SAFETY: getpriority on the calling thread.
        let own = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        let lane = small("21210016");
        let sink = cpu_sink(&lane, Codec::H265);
        let workers = thread_nice_values().into_iter().filter(|&nice| nice == own + 5).count();
        println!("{workers} thread(s) at nice {} while a libx265 context is open", own + 5);
        assert!(workers >= 2, "libx265 worker threads inherit the raised nice value");
        // SAFETY: as above.
        assert_eq!(unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }, own);
        drop(sink);
    }

    /// One CPU lane at full resolution, as fast as it goes: demosaic + CSC +
    /// encode + mux through the sink. Run in release mode:
    /// `cargo test --release -p encoder --features ffmpeg-nvenc -- --ignored throughput --nocapture`.
    #[test]
    #[ignore = "benchmark; run in release mode with --nocapture"]
    fn throughput_one_cpu_lane_full_resolution() {
        let lane = spec("21210017", 2048, 1536, RawPixelFormat::BayerRG8, FPS);
        let frames: Vec<Vec<u8>> = (0..30u16).map(|id| synth_frame(&lane, id)).collect();
        for codec in Codec::ALL {
            let dir = TempDir::new().unwrap();
            let mut sink = cpu_sink(&lane, codec);
            let base = dir.path().join("trial_0");
            let segment = SegmentRef { tag: SegTag(0), base_filename: &base };
            let total = 300usize;
            sink.begin_trial().unwrap();
            let started = Instant::now();
            for index in 0..total {
                let raw = &frames[index % frames.len()];
                sink.push_frame(segment, RawFrame { data: raw, stride: 2048 }).unwrap();
            }
            let pushed = started.elapsed();
            let summary = sink.end_trial(TrialEnd::Eos).unwrap();
            let size = std::fs::metadata(&summary.files[0]).unwrap().len();
            println!(
                "{}: {total} frames 2048x1536 in {:.2} s = {:.1} fps (1 lane, whole CPU), \
                 end_trial {:.0} ms, {:.1} kB/frame, max in flight {}",
                sink.encoder_name(),
                pushed.as_secs_f64(),
                total as f64 / pushed.as_secs_f64(),
                (started.elapsed() - pushed).as_secs_f64() * 1e3,
                size as f64 / total as f64 / 1e3,
                sink.routing_stats().max_in_flight
            );
            assert_eq!(summary.frames_written, total as u64);
        }
    }

    /// The factory with the capacity check's assignment: CPU lanes open, and
    /// an NVENC lane that cannot get a session is a CPU lane under `auto`
    /// and an error under `nvenc`.
    #[test]
    fn factory_opens_assigned_lanes_and_spills_under_auto() {
        let dir = TempDir::new().unwrap();
        let lane = small("21210012");
        let assignment = |encoder| LaneAssignment { serial: lane.serial.clone(), encoder, codec: Codec::H265 };

        // A CPU lane through the trait object, as the engine uses it.
        let factory = LibavSinkFactory::new(LibavSinkConfig::default(), SessionPool::new(0));
        let mut sink = factory.open_lane(&lane, &assignment(LaneEncoder::Cpu)).unwrap();
        let summary = record_rollover(sink.as_mut(), dir.path(), 10, 10);
        let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames: 10 };
        assert_contract(&summary.files[0], &contract);
        assert_eq!(sink.health(), crate::sink::LaneHealth::default());

        // An NVENC lane with the budget used up: `auto` spills to the CPU ...
        let nvenc = assignment(LaneEncoder::Nvenc { gpu: 0 });
        let factory = LibavSinkFactory::new(LibavSinkConfig::default(), SessionPool::new(0));
        assert_eq!(factory.config().setting, EncoderSetting::Auto);
        let mut sink = factory.open_lane(&lane, &nvenc).expect("auto spills to the CPU encoder");
        assert_eq!(factory.spilled(), ["21210012"]);
        let other = TempDir::new().unwrap();
        let summary = record_rollover(sink.as_mut(), other.path(), 10, 10);
        assert_contract(&summary.files[0], &contract);
        // ... and `nvenc` refuses: no silent spill.
        let strict = LibavSinkConfig { setting: EncoderSetting::Nvenc, ..LibavSinkConfig::default() };
        let factory = LibavSinkFactory::new(strict.clone(), SessionPool::new(0));
        let error = factory.open_lane(&lane, &nvenc).err().expect("no session, no lane");
        assert!(matches!(error, SinkError::Unavailable { .. }), "{error}");
        assert!(error.to_string().contains("NVENC session budget exhausted"), "{error}");
        assert!(factory.spilled().is_empty());

        // With budget but without a usable NVENC (this container before
        // EXT-4): the session fails to open, the permit is returned, and the
        // outcome is the same per setting.
        if !gpu::probe(EncoderSetting::Auto, Codec::H265).is_usable() {
            let factory = LibavSinkFactory::new(strict, SessionPool::new(8));
            let error = factory.open_lane(&lane, &nvenc).err().expect("NVENC cannot open");
            assert!(matches!(error, SinkError::Unavailable { .. }), "{error}");
            assert_eq!(factory.pool().held(), 0, "the permit of the failed open is returned");
            let factory = LibavSinkFactory::new(LibavSinkConfig::default(), SessionPool::new(8));
            assert!(factory.open_lane(&lane, &nvenc).is_ok());
            assert_eq!((factory.spilled().len(), factory.pool().held()), (1, 0));
            // mp4v never has an NVENC lane.
            let mp4v = LaneAssignment { codec: Codec::Mp4v, ..nvenc.clone() };
            assert!(factory.open_lane(&lane, &mp4v).is_ok(), "auto: mp4v is a CPU lane");
        }
    }

    /// Writes one two-camera trial per CPU codec, with rollover and
    /// placeholders, into `$MCT_ENCODER_TEST_KEEP`, together with minimal
    /// sidecars and the expected frame-id sequences, so that the independent
    /// §6.5 checker can be run on the writer's output:
    ///
    /// ```text
    /// python3 tools/equiv/video_equiv.py check DIR/h265/trial_{0,1,2}.json \
    ///     --codec h265 --fps 29.08 --size 640x480 --pixel-codes \
    ///     --expect-seq DIR/h265/expect_seq.json
    /// ```
    #[test]
    #[ignore = "writes files for tools/equiv/video_equiv.py; set MCT_ENCODER_TEST_KEEP=<dir>"]
    fn write_trials_for_video_equiv() {
        let root = PathBuf::from(
            std::env::var_os("MCT_ENCODER_TEST_KEEP").expect("MCT_ENCODER_TEST_KEEP=<dir> is required"),
        );
        let serials = ["21210001", "21210002"];
        for codec in Codec::ALL {
            let dir = root.join(codec.as_str());
            std::fs::create_dir_all(&dir).unwrap();
            let mut expect_seq = serde_json::Map::new();
            // Frames 0..100 in segments of 40; frames 50..53 were never
            // delivered and are placeholders (K3-style gaps).
            for serial in serials {
                let lane = spec(serial, 640, 480, RawPixelFormat::BayerRG8, FPS);
                let mut sink = cpu_sink(&lane, codec);
                sink.begin_trial().unwrap();
                push_ids(&mut sink, &dir, 0, 0..40);
                push_ids(&mut sink, &dir, 1, 40..50);
                let base = dir.join("trial_1");
                sink.push_placeholders(SegmentRef { tag: SegTag(1), base_filename: &base }, 3).unwrap();
                push_ids(&mut sink, &dir, 1, 53..80);
                push_ids(&mut sink, &dir, 2, 80..100);
                let summary = sink.end_trial(TrialEnd::Eos).unwrap();
                assert_eq!((summary.frames_written, summary.files.len()), (100, 3));
                let sequence: Vec<Value> = (0..100u32)
                    .map(|id| if (50..53).contains(&id) { Value::Null } else { Value::from(id) })
                    .collect();
                expect_seq.insert(serial.to_owned(), Value::from(sequence));
            }
            // The sidecar fields the checker reads: the serials and the
            // cumulative `total_acquired` (K8) of each file of the trial.
            for (segment, total) in [(0, 40), (1, 80), (2, 100)] {
                let summary: serde_json::Map<String, Value> = serials
                    .iter()
                    .map(|s| ((*s).to_owned(), serde_json::json!({ "total_acquired": total })))
                    .collect();
                let sidecar = serde_json::json!({ "serials": serials, "camera_error_summary": summary });
                std::fs::write(dir.join(format!("trial_{segment}.json")), sidecar.to_string()).unwrap();
            }
            std::fs::write(dir.join("expect_seq.json"), Value::from(expect_seq).to_string()).unwrap();
        }
        println!("wrote {}", root.display());
    }

    /// The stream and container fields that may differ between two encoders
    /// of the same codec (plan §6.4 "One contract for both"): bit rate and
    /// size, the level and reference count the encoder chose, and libav's own
    /// tags. Everything else ffprobe reports must be identical.
    ///
    /// hevc_nvenc also pads the coded size to its 32-pixel alignment behind a
    /// conformance window (320×240 is coded as 320×256; the displayed size is
    /// unchanged, and 2048×1536 needs no padding) and writes a VUI aspect ratio
    /// of 1:1 that libx265 leaves out (square pixels either way).
    const ENCODER_SPECIFIC_FIELDS: [&str; 13] = [
        "bit_rate", "size", "filename", "level", "refs", "tags", "extradata_size",
        "probe_score", "start_time", "coded_width", "coded_height", "sample_aspect_ratio",
        "display_aspect_ratio",
    ];

    fn comparable_fields(probe: &Value) -> Vec<(String, Value)> {
        let mut fields = Vec::new();
        for (section, value) in [("format", &probe["format"]), ("stream", &probe["streams"][0])] {
            for (key, value) in value.as_object().expect("ffprobe section") {
                if !ENCODER_SPECIFIC_FIELDS.contains(&key.as_str()) {
                    fields.push((format!("{section}.{key}"), value.clone()));
                }
            }
        }
        fields
    }

    /// The encoder-equivalence test (plan §11 WP31): the same sequence through
    /// libx265 and hevc_nvenc gives the same container and stream fields
    /// except the listed encoder-specific ones, the same decoded frame counts
    /// and order, the same lane summary, and `MCT_ENCODER` says which encoder
    /// wrote each file. **The NVENC half is pending EXT-4.**
    #[test]
    fn nvenc_and_x265_are_equivalent() {
        let Some(gpus) = nvenc_gpus() else { return };
        let lane = small("21210013");
        let pool = SessionPool::new(1);
        let (x265_dir, nvenc_dir) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        let mut x265 = cpu_sink(&lane, Codec::H265);
        let mut nvenc = nvenc_sink(&lane, Codec::H265, gpus[0], &pool);
        assert_eq!(nvenc.encoder_name(), "hevc_nvenc");
        let a = record_rollover(&mut x265, x265_dir.path(), 40, 100);
        let b = record_rollover(&mut nvenc, nvenc_dir.path(), 40, 100);
        assert_eq!((a.frames_pushed, a.frames_written), (b.frames_pushed, b.frames_written));
        assert_eq!(file_names(&a), file_names(&b));
        for ((x265_file, nvenc_file), frames) in a.files.iter().zip(&b.files).zip([40usize, 40, 20]) {
            let x = assert_contract(
                x265_file,
                &Contract { spec: &lane, codec: Codec::H265, encoder: "libx265", frames },
            );
            let n = assert_contract(
                nvenc_file,
                &Contract { spec: &lane, codec: Codec::H265, encoder: "hevc_nvenc", frames },
            );
            assert_eq!(comparable_fields(&x), comparable_fields(&n));
            assert_eq!(
                decode_ids(x265_file, &lane),
                decode_ids(nvenc_file, &lane)
            );
        }
    }

    /// NVENC on its own output: rollover at segment lengths 2, 3 and 150,
    /// sessions held across trials and reset with `avcodec_flush_buffers`,
    /// never more sessions than the budget. **Pending EXT-4.**
    #[test]
    fn nvenc_rollover_sessions_and_flush() {
        let Some(gpus) = nvenc_gpus() else { return };
        let lane = small("21210014");
        let pool = SessionPool::new(2);
        let mut sink = nvenc_sink(&lane, Codec::H265, gpus[0], &pool);
        assert_eq!((pool.held(), pool.held_on(gpus[0])), (1, 1));
        for (segment_len, total, expected) in [
            (2u16, 7u16, vec![2usize, 2, 2, 1]),
            (3, 10, vec![3, 3, 3, 1]),
            (150, 310, vec![150, 150, 10]),
        ] {
            let dir = TempDir::new().unwrap();
            let summary = record_rollover(&mut sink, dir.path(), segment_len, total);
            assert_eq!(summary.frames_written, u64::from(total));
            let mut ids = Vec::new();
            for (path, frames) in summary.files.iter().zip(&expected) {
                let contract =
                    Contract { spec: &lane, codec: Codec::H265, encoder: "hevc_nvenc", frames: *frames };
                assert_contract(path, &contract);
                ids.extend(decode_ids(path, &lane));
            }
            assert_eq!(ids, (0..total).collect::<Vec<u16>>(), "segment length {segment_len}");
        }
        let stats = sink.routing_stats();
        println!("hevc_nvenc routing: {stats:?}");
        // hevc_nvenc advertises ENCODER_FLUSH in FFmpeg 4.4.2 (gate G1).
        assert_eq!((stats.flushes, stats.reopens), (3, 0));
        // The budget is never exceeded, and a dropped sink returns its session.
        let second = nvenc_sink(&lane, Codec::H264, gpus[gpus.len() - 1], &pool);
        assert_eq!(second.encoder_name(), "h264_nvenc");
        assert!(pool.acquire(gpus[0]).is_err(), "budget 2 is used up");
        drop((sink, second));
        assert_eq!(pool.held(), 0);
    }

    /// The default VAAPI settings, or `None` (with a note) on a host whose
    /// GPU or FFmpeg cannot encode `codec`. `MCT_REQUIRE_VAAPI=1` makes that a
    /// failure.
    fn vaapi_settings(codec: Codec) -> Option<VaapiSettings> {
        let settings = VaapiSettings::default();
        match super::probe_vaapi(codec, &settings) {
            Ok(()) => Some(settings),
            Err(reason) => {
                assert!(
                    std::env::var_os("MCT_REQUIRE_VAAPI").is_none(),
                    "MCT_REQUIRE_VAAPI is set but VAAPI is unavailable: {reason}"
                );
                println!("VAAPI test not run: {reason}");
                None
            }
        }
    }

    /// VAAPI lanes opened through the factory: the stream contract and every
    /// frame in its own segment file, over rollovers and several trials.
    #[test]
    fn vaapi_rollover_meets_the_contract() {
        for (codec, encoder) in [(Codec::H265, "hevc_vaapi"), (Codec::H264, "h264_vaapi")] {
            let Some(vaapi) = vaapi_settings(codec) else { continue };
            let lane = small("21210021");
            let config = LibavSinkConfig { setting: EncoderSetting::Vaapi, vaapi, ..LibavSinkConfig::default() };
            let factory = LibavSinkFactory::new(config, SessionPool::new(0));
            let assignment = LaneAssignment { serial: lane.serial.clone(), encoder: LaneEncoder::Vaapi, codec };
            let mut sink = factory.open_lane(&lane, &assignment).expect("the VAAPI encoder opens");
            for (segment_len, total, expected) in
                [(2u16, 7u16, vec![2usize, 2, 2, 1]), (40, 100, vec![40, 40, 20])]
            {
                let dir = TempDir::new().unwrap();
                let summary = record_rollover(sink.as_mut(), dir.path(), segment_len, total);
                assert_eq!(summary.frames_written, u64::from(total));
                let mut ids = Vec::new();
                for (path, frames) in summary.files.iter().zip(&expected) {
                    assert_contract(path, &Contract { spec: &lane, codec, encoder, frames: *frames });
                    ids.extend(decode_ids(path, &lane));
                }
                assert_eq!(ids, (0..total).collect::<Vec<u16>>(), "{encoder}, segment length {segment_len}");
            }
        }
    }

    #[test]
    fn vaapi_placeholders_are_black_frames() {
        for codec in [Codec::H265, Codec::H264] {
            let Some(vaapi) = vaapi_settings(codec) else { continue };
            let plan = crate::vaapi::vaapi_encoder_plan(codec, &vaapi).unwrap();
            let hw = Some(HwInput::Vaapi(&vaapi.device));
            let faults = Arc::new(NoFaults);
            let sink = LibavSink::open_with_hw(&small("21210022"), codec, plan, None, None, faults, hw);
            assert_placeholders_are_black(sink.expect("the VAAPI encoder opens"));
        }
    }

    #[test]
    fn vaapi_without_a_device_is_an_error() {
        let vaapi = VaapiSettings { device: "/dev/dri/none".to_owned(), ..VaapiSettings::default() };
        // H.264: on FFmpeg < 6 the HEVC probe stops at the version check first.
        let error = super::probe_vaapi(Codec::H264, &vaapi).unwrap_err();
        assert!(error.contains("/dev/dri/none"), "{error}");
        assert!(super::probe_vaapi(Codec::H265, &vaapi).is_err());
        assert!(super::probe_vaapi(Codec::Mp4v, &vaapi).unwrap_err().contains("no VAAPI encoder"));
    }

    /// One trial of 60 frame slots: frames 0..20 and 23..40 in segment 0 with
    /// a 3-frame placeholder run between them, frames 40..60 in segment 1.
    /// With `realtime` every push waits for its slot at the lane's frame
    /// rate, so the paced upload runs on its schedule instead of being rushed
    /// by the next push.
    fn record_mixed(sink: &mut LibavSink, dir: &Path, realtime: bool) -> LaneSummary {
        let lane = sink.lane().clone();
        let period = Duration::from_secs_f64(1.0 / lane.fps);
        let started = Instant::now();
        let wait_slot = |slot: u32| {
            if realtime {
                let target = started + period * slot;
                std::thread::sleep(target.saturating_duration_since(Instant::now()));
            }
        };
        sink.begin_trial().unwrap();
        for id in (0..20).chain(23..60) {
            wait_slot(u32::from(id));
            push_ids(sink, dir, u32::from(id >= 40), id..id + 1);
            if id == 19 {
                wait_slot(20);
                let base = dir.join("trial_0");
                sink.push_placeholders(SegmentRef { tag: SegTag(0), base_filename: &base }, 3).unwrap();
            }
        }
        sink.end_trial(TrialEnd::Eos).unwrap()
    }

    /// The same frames through four upload variants give bit-identical
    /// decoded video: paced 64 KiB chunks (pushed at the frame rate, so the
    /// pacing really runs), 64 KiB chunks back to back, the whole frame in one
    /// copy, and `upload_chunk_bytes = 0`, libavcodec's own upload of
    /// software frames (the old path).
    #[test]
    fn nvenc_chunked_upload_is_bit_identical_to_whole_frame_and_old_path() {
        let Some(gpus) = nvenc_gpus() else { return };
        let lane = small("21210015");
        let pool = SessionPool::new(1);
        let defaults = NvencSettings::default();
        let variants = [
            ("paced 64 KiB chunks", defaults.clone(), true),
            ("64 KiB chunks back to back", NvencSettings { upload_pace_fraction: 0.0, ..defaults.clone() }, false),
            (
                "whole frame, one copy",
                NvencSettings { upload_chunk_bytes: 64 << 20, upload_pace_fraction: 0.0, ..defaults.clone() },
                false,
            ),
            ("old path (chunk 0)", NvencSettings { upload_chunk_bytes: 0, ..defaults.clone() }, false),
        ];
        let mut reference: Option<Vec<u8>> = None;
        for (name, settings, realtime) in variants {
            let dir = TempDir::new().unwrap();
            let mut sink = nvenc_sink_with(&lane, Codec::H265, gpus[0], &pool, &settings);
            assert_eq!(sink.uses_paced_upload(), settings.upload_chunk_bytes > 0, "{name}");
            let summary = record_mixed(&mut sink, dir.path(), realtime);
            assert_eq!((summary.frames_pushed, summary.frames_written), (60, 60), "{name}");
            let mut decoded = Vec::new();
            for (path, frames) in summary.files.iter().zip([40usize, 20]) {
                let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "hevc_nvenc", frames };
                assert_contract(path, &contract);
                decoded.extend(decode_yuv(path));
            }
            let ids = |path: &Path| decode_luma(path, W as usize, H as usize)
                .iter()
                .map(|l| read_code(l, W as usize).map(|(_, id)| id))
                .collect::<Vec<_>>();
            let expected: Vec<Option<u32>> =
                (0..40).map(|id| (!(20..23).contains(&id)).then_some(id)).collect();
            assert_eq!(ids(&summary.files[0]), expected, "{name}");
            match sink.upload_stats() {
                Some(stats) => {
                    println!("{name}: {stats:?}");
                    assert_eq!(stats.uploads, 57 + 1, "{name}: 57 frames and the black frame");
                    if settings.upload_chunk_bytes == 64 << 20 {
                        assert!(stats.chunks <= 2 * stats.uploads, "{name}: {stats:?}");
                    } else {
                        assert!(stats.chunks >= 2 * stats.uploads, "{name}: chunked: {stats:?}");
                    }
                    if realtime {
                        // Paced: an upload takes most of 80 % of the period, and
                        // only the uploads the end of the trial (and scheduling
                        // hiccups) cut short are rushed.
                        let period = Duration::from_secs_f64(1.0 / lane.fps);
                        assert!(stats.max_upload >= period / 2, "{name}: {stats:?}");
                        assert!(stats.rushed <= 5, "{name}: {stats:?}");
                    }
                }
                None => assert_eq!(settings.upload_chunk_bytes, 0, "{name}"),
            }
            match &reference {
                None => reference = Some(decoded),
                Some(reference) => {
                    assert_eq!(decoded.len(), reference.len(), "{name}");
                    assert!(decoded == *reference, "{name}: decoded frames differ from the paced upload");
                }
            }
            drop(sink);
            assert_eq!(pool.held(), 0);
        }
    }

    /// `upload_chunk_bytes = 0` is the old path: software frames, no CUDA
    /// input and no uploader thread, the same contract and frame order, the
    /// encoder flushed between trials.
    #[test]
    fn nvenc_upload_chunk_zero_is_the_old_path() {
        let Some(gpus) = nvenc_gpus() else { return };
        let lane = small("21210016");
        let pool = SessionPool::new(1);
        let settings = NvencSettings { upload_chunk_bytes: 0, ..NvencSettings::default() };
        let threads_before = upload_threads();
        let mut sink = nvenc_sink_with(&lane, Codec::H265, gpus[0], &pool, &settings);
        assert!(!sink.uses_paced_upload());
        assert_eq!(sink.upload_stats(), None);
        assert_eq!(upload_threads(), threads_before, "no uploader thread on the old path");
        for _ in 0..2 {
            let dir = TempDir::new().unwrap();
            let summary = record_rollover(&mut sink, dir.path(), 25, 60);
            let mut ids = Vec::new();
            for (path, frames) in summary.files.iter().zip([25usize, 25, 10]) {
                let contract = Contract { spec: &lane, codec: Codec::H265, encoder: "hevc_nvenc", frames };
                assert_contract(path, &contract);
                ids.extend(decode_ids(path, &lane));
            }
            assert_eq!(ids, (0..60).collect::<Vec<u16>>());
        }
        assert_eq!((sink.routing_stats().flushes, sink.routing_stats().reopens), (2, 0));
    }

    /// Threads of this process named `upl-*` (the paced uploaders).
    fn upload_threads() -> usize {
        thread_cpu("upl-").0
    }

    /// Number of threads whose name starts with `prefix`, and their summed
    /// CPU time (user + system).
    fn thread_cpu(prefix: &str) -> (usize, Duration) {
        // SAFETY: sysconf has no preconditions.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;
        let mut count = 0;
        let mut cpu = 0.0;
        for entry in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
            let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else { continue };
            let (Some(open), Some(close)) = (stat.find('('), stat.rfind(')')) else { continue };
            if !stat[open + 1..close].starts_with(prefix) {
                continue;
            }
            let fields: Vec<&str> = stat[close + 1..].split_whitespace().collect();
            // Fields 14 and 15 of stat(5); `fields[0]` is field 3.
            let time: f64 = fields[11].parse::<f64>().unwrap() + fields[12].parse::<f64>().unwrap();
            count += 1;
            cpu += time / ticks;
        }
        (count, Duration::from_secs_f64(cpu))
    }

    /// CPU time of the whole process (user + system).
    fn process_cpu() -> Duration {
        // SAFETY: getrusage writes into the zeroed struct.
        let usage = unsafe {
            let mut usage: libc::rusage = std::mem::zeroed();
            libc::getrusage(libc::RUSAGE_SELF, &mut usage);
            usage
        };
        let tv = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
        tv(usage.ru_utime) + tv(usage.ru_stime)
    }

    /// Eight NVENC lanes (four per GPU, the driver's system-wide limit of
    /// eight sessions) at 2048×1536, 30 fps, each lane on its own thread as
    /// in the engine. Two runs: *saturated* (frames pushed back to back: the
    /// lane's maximum rate, every upload rushed) must reach >= 30 fps per
    /// lane; *real time* (frames pushed at 30 fps: the paced upload as in a
    /// recording) must keep up with the feeder with uploads paced, not
    /// rushed. Prints per-lane fps and the CPU cost of the lanes and of the
    /// uploader threads.
    ///
    /// Needs both GPUs and no other NVENC user. Run alone, in release mode:
    ///
    /// ```text
    /// cargo test --release -p encoder --features ffmpeg-nvenc -- --ignored \
    ///     throughput_nvenc_8_lanes --nocapture --test-threads=1
    /// ```
    ///
    /// `MCT_BENCH_FRAMES` (default 300), `MCT_BENCH_CHUNK` and
    /// `MCT_BENCH_PACE` (default: the [`NvencSettings`] defaults; chunk 0 is
    /// the old path) select the run.
    #[test]
    #[ignore = "benchmark: 8 NVENC sessions on 2 GPUs; run alone in release mode with --nocapture"]
    fn throughput_nvenc_8_lanes_full_resolution() {
        let Some(gpus) = nvenc_gpus() else { return };
        let env = |name: &str| std::env::var(name).ok();
        let frames_per_lane: u32 = env("MCT_BENCH_FRAMES").map_or(300, |v| v.parse().unwrap());
        let mut settings = NvencSettings::default();
        if let Some(chunk) = env("MCT_BENCH_CHUNK") {
            settings.upload_chunk_bytes = chunk.parse().unwrap();
        }
        if let Some(pace) = env("MCT_BENCH_PACE") {
            settings.upload_pace_fraction = pace.parse().unwrap();
        }
        settings.validate().unwrap();
        let fps = 30.0;
        let period = Duration::from_secs_f64(1.0 / fps);
        let template = spec("21210020", 2048, 1536, RawPixelFormat::BayerRG8, fps);
        let raw: Arc<Vec<Vec<u8>>> = Arc::new((0..8u16).map(|id| synth_frame(&template, id)).collect());
        println!(
            "settings: chunk {} B, pace {}, preset {}; {} frames per lane",
            settings.upload_chunk_bytes, settings.upload_pace_fraction, settings.preset, frames_per_lane
        );
        let pool = SessionPool::new(8);
        for realtime in [false, true] {
            let dir = TempDir::new().unwrap();
            let sinks: Vec<LibavSink> = (0..8u32)
                .map(|i| {
                    let lane = spec(&format!("2121002{i}"), 2048, 1536, RawPixelFormat::BayerRG8, fps);
                    nvenc_sink_with(&lane, Codec::H265, gpus[i as usize % gpus.len()], &pool, &settings)
                })
                .collect();
            let (cpu_before, upload_before) = (process_cpu(), thread_cpu("upl-").1);
            let wall = Instant::now();
            let handles: Vec<_> = sinks
                .into_iter()
                .map(|mut sink| {
                    let (raw, base) = (Arc::clone(&raw), dir.path().join(format!("t_{}", sink.lane().serial)));
                    std::thread::spawn(move || {
                        let segment = SegmentRef { tag: SegTag(0), base_filename: &base };
                        sink.begin_trial().unwrap();
                        let started = Instant::now();
                        let (mut max_push, mut max_late) = (Duration::ZERO, Duration::ZERO);
                        for i in 0..frames_per_lane {
                            if realtime {
                                let target = started + period * i;
                                let now = Instant::now();
                                match target.checked_duration_since(now) {
                                    Some(wait) => std::thread::sleep(wait),
                                    None => max_late = max_late.max(now - target),
                                }
                            }
                            let pushed = Instant::now();
                            let frame = &raw[i as usize % raw.len()];
                            sink.push_frame(segment, RawFrame { data: frame, stride: 2048 }).unwrap();
                            max_push = max_push.max(pushed.elapsed());
                        }
                        let elapsed = started.elapsed();
                        let summary = sink.end_trial(TrialEnd::Eos).unwrap();
                        (sink, elapsed, max_push, max_late, summary)
                    })
                })
                .collect();
            let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            let wall = wall.elapsed();
            let cpu = process_cpu() - cpu_before;
            let upload_cpu = thread_cpu("upl-").1.saturating_sub(upload_before);
            let mode = if realtime { "real time (30 fps feeder)" } else { "saturated" };
            println!(
                "{mode}: wall {:.2} s, process CPU {:.2} cores, uploader threads {:.3} cores",
                wall.as_secs_f64(),
                cpu.as_secs_f64() / wall.as_secs_f64(),
                upload_cpu.as_secs_f64() / wall.as_secs_f64()
            );
            for (sink, elapsed, max_push, max_late, summary) in &results {
                let lane_fps = f64::from(frames_per_lane) / elapsed.as_secs_f64();
                println!(
                    "  lane {}: {lane_fps:.1} fps, max push {:.1} ms, max late {:.1} ms, upload {:?}",
                    sink.lane().serial,
                    max_push.as_secs_f64() * 1e3,
                    max_late.as_secs_f64() * 1e3,
                    sink.upload_stats()
                );
                assert_eq!(summary.frames_written, u64::from(frames_per_lane));
                if realtime {
                    // The feeder never fell behind by a frame.
                    assert!(*max_late < period, "lane {} fell behind: {max_late:?}", sink.lane().serial);
                    assert!(lane_fps >= fps * 0.98, "lane {}: {lane_fps:.1} fps", sink.lane().serial);
                    if let Some(stats) = sink.upload_stats() {
                        assert!(stats.rushed * 10 <= stats.uploads, "mostly paced: {stats:?}");
                    }
                } else {
                    assert!(lane_fps >= fps, "lane {}: {lane_fps:.1} fps saturated", sink.lane().serial);
                }
            }
            drop(results);
            assert_eq!(pool.held(), 0);
        }
    }
}
