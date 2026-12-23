//! The CPU encoders: libx265 (`codec: h265`), libx264 (`codec: h264`) and
//! libavcodec `mpeg4` (`codec: mp4v`), plan §6.4.
//!
//! This module holds what is specific to the CPU lanes: the option set of
//! each encoder under the one stream contract, and the scheduling priority of
//! the encoders' worker threads. The lane sink that drives them is shared
//! with NVENC and lives in [`mkv_nvenc`](crate::mkv_nvenc).
//!
//! # The contract per encoder (normative, plan §6.4)
//!
//! All three: 8-bit 4:2:0 (`yuv420p`), `bf=0`, closed GOP, `g = round(fps)`,
//! an IDR frame wherever the sink asks for one (the first frame of every
//! segment), BT.601 limited-range VUI (`smpte170m` / `tv`), parameter sets in
//! the track header.
//!
//! | codec | encoder | quality (provisional until G2, WP33) | profile |
//! |---|---|---|---|
//! | `h265` | `libx265` | `preset=ultrafast`, `crf=24` | Main |
//! | `h264` | `libx264` | `preset=ultrafast`, `crf=28` | Constrained Baseline |
//! | `mp4v` | `mpeg4` | fixed quantiser `q:v=5` | Simple |
//!
//! libx264 signals Constrained Baseline, not High, at `ultrafast`: that
//! preset turns CABAC and the 8x8 transform off (gate G1x, `gates/RESULTS.md`
//! item 8). The measured `cpu_capacity_fps.h264` is for exactly this setting,
//! so it is kept; a slower preset raises the profile to High and needs a new
//! capacity measurement.
//!
//! None of the three advertises `AV_CODEC_CAP_ENCODER_FLUSH` in FFmpeg 4.4.2
//! (gate G1), so a CPU encoder context is freed and reopened between trials.
//!
//! # Worker threads (queue design §4.2; first pass: nice levels only)
//!
//! libx265 and libx264 create their worker threads when the context is
//! opened, and a new Linux thread inherits the nice value of its creator.
//! [`at_nice`] therefore opens the context on a short-lived helper thread
//! that first raises its own nice value to [`CpuEncoderSettings::worker_nice`]
//! (+5; never `SCHED_IDLE`, the encoders are deadline consumers). The lanes
//! are not given disjoint CPU subsets: every CPU lane's workers share the
//! same cores, which is the "one shared pool on the enc set" of the queue
//! design. cpusets and affinity are deferred (plan §14.2, X8).

use crate::csc::ChromaLayout;
#[cfg(feature = "ffmpeg-nvenc")]
use crate::csc::ColorRange;
use crate::sink::Codec;
#[cfg(feature = "ffmpeg-nvenc")]
use crate::sink::LaneSpec;

/// Per-host quality and scheduling settings of the CPU encoders. The quality
/// values are fixed by gate G2 (WP33); the defaults are the plan's starting
/// points and are **provisional** until then.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuEncoderSettings {
    /// libx265 `preset`.
    pub x265_preset: String,
    /// libx265 `crf`.
    pub x265_crf: f32,
    /// Extra `x265-params` entries (`key=value:key=value`), appended to the
    /// contract's own (`log-level=error:open-gop=0`), for example `pools=6`.
    pub x265_params: Option<String>,
    /// libx264 `preset`.
    pub x264_preset: String,
    /// libx264 `crf`.
    pub x264_crf: f32,
    /// mpeg4 fixed quantiser (`q:v`), 1 (best) to 31.
    pub mpeg4_qscale: u32,
    /// Nice value of the encoders' worker threads.
    pub worker_nice: i32,
}

impl Default for CpuEncoderSettings {
    fn default() -> Self {
        Self {
            x265_preset: "ultrafast".to_owned(),
            x265_crf: 24.0,
            x265_params: None,
            x264_preset: "ultrafast".to_owned(),
            x264_crf: 28.0,
            mpeg4_qscale: 5,
            worker_nice: 5,
        }
    }
}

/// The part of an encoder's parameters that does not depend on the lane:
/// what [`cpu_encoder_plan`] and
/// [`nvenc_encoder_plan`](crate::mkv_nvenc::nvenc_encoder_plan) decide.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderPlan {
    /// The libavcodec encoder name, also the `MCT_ENCODER` MKV tag.
    pub name: &'static str,
    /// The input layout the encoder is fed.
    pub layout: ChromaLayout,
    /// Fixed quantiser, for mpeg4.
    pub qscale: Option<u32>,
    /// `threads`; `Some(0)` lets the encoder choose.
    pub threads: Option<u32>,
    /// Encoder options for `avcodec_open2`.
    pub options: Vec<(String, String)>,
}

fn option(key: &str, value: impl ToString) -> (String, String) {
    (key.to_owned(), value.to_string())
}

/// The CPU encoder of `codec` with its contract options.
pub fn cpu_encoder_plan(codec: Codec, settings: &CpuEncoderSettings) -> EncoderPlan {
    let name = crate::capacity::cpu_encoder_name(codec);
    // `threads=0` (auto) is what the ffmpeg command line passes and what the
    // capacity figures were measured with; libavcodec's own default is 1.
    let threads = Some(0);
    match codec {
        Codec::H265 => {
            let mut params = "log-level=error:open-gop=0".to_owned();
            if let Some(extra) = settings.x265_params.as_deref().filter(|e| !e.is_empty()) {
                params.push(':');
                params.push_str(extra);
            }
            EncoderPlan {
                name,
                layout: ChromaLayout::Planar,
                qscale: None,
                threads,
                options: vec![
                    option("preset", &settings.x265_preset),
                    option("crf", settings.x265_crf),
                    option("forced-idr", 1),
                    option("x265-params", params),
                ],
            }
        }
        Codec::H264 => EncoderPlan {
            name,
            layout: ChromaLayout::Planar,
            qscale: None,
            threads,
            options: vec![
                option("preset", &settings.x264_preset),
                option("crf", settings.x264_crf),
                option("forced-idr", 1),
            ],
        },
        Codec::Mp4v => EncoderPlan {
            name,
            layout: ChromaLayout::Planar,
            qscale: Some(settings.mpeg4_qscale.clamp(1, 31)),
            threads,
            options: Vec::new(),
        },
    }
}

/// `g = round(fps)`: one keyframe per second of video.
pub fn gop_size(fps: (u32, u32)) -> u32 {
    let (num, den) = (u64::from(fps.0), u64::from(fps.1.max(1)));
    // Round half up; the rates in use (727/25, 30/1, 60/1) are not ties.
    u32::try_from((2 * num + den) / (2 * den)).unwrap_or(u32::MAX).max(1)
}

/// The rational OpenCV's FFmpeg `VideoWriter` uses for a float frame rate
/// (plan §6.4 "Timing"), reduced: `727/25` for 29.08.
///
/// Port of `cap_ffmpeg_impl.hpp`: start from `round(fps)/1` and multiply the
/// base by 10 until the quotient is within 0.001 of `fps`. `None` for a rate
/// that is not finite and positive, or too large for a 32-bit numerator.
pub fn fps_rational(fps: f64) -> Option<(u32, u32)> {
    if !fps.is_finite() || fps <= 0.0 || fps > 100_000.0 {
        return None;
    }
    let mut base: u64 = 1;
    let mut rate = (fps + 0.5).floor() as u64;
    while (rate as f64 / base as f64 - fps).abs() > 0.001 {
        base *= 10;
        rate = (fps * base as f64 + 0.5).floor() as u64;
    }
    if rate == 0 {
        return None;
    }
    let divisor = gcd(rate, base);
    Some((u32::try_from(rate / divisor).ok()?, u32::try_from(base / divisor).ok()?))
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The complete parameters of one lane's encoder: the plan plus the lane's
/// geometry, rate and sample range.
#[cfg(feature = "ffmpeg-nvenc")]
pub fn encoder_params(
    plan: &EncoderPlan,
    spec: &LaneSpec,
    fps: (u32, u32),
    color_range: ColorRange,
) -> crate::ffi::enc::EncoderParams {
    crate::ffi::enc::EncoderParams {
        name: plan.name.to_owned(),
        width: spec.width,
        height: spec.height,
        layout: plan.layout,
        fps,
        gop: gop_size(fps),
        color_range,
        qscale: plan.qscale,
        threads: plan.threads,
        options: plan.options.clone(),
    }
}

/// Run `work` on a helper thread whose nice value was first raised to `nice`,
/// and return its result. Threads that `work` creates (encoder workers)
/// inherit that nice value; the calling thread's priority is untouched.
///
/// Raising a nice value needs no privilege. If it fails anyway the work still
/// runs, at the caller's priority.
pub fn at_nice<T: Send>(nice: i32, work: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|scope| {
        let helper = std::thread::Builder::new().name("enc-open".to_owned()).spawn_scoped(scope, || {
            // SAFETY: setpriority on the calling thread (`who = 0` names the
            // caller on Linux, where nice values are per thread).
            let ret = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
            if ret != 0 {
                tracing::debug!(
                    "setpriority({nice}) failed: {}; encoder workers keep the default priority",
                    std::io::Error::last_os_error()
                );
            }
            work()
        });
        match helper {
            Ok(handle) => match handle.join() {
                Ok(value) => value,
                Err(panic) => std::panic::resume_unwind(panic),
            },
            Err(error) => panic!("cannot spawn the encoder-open helper thread: {error}"),
        }
    })
}

/// Open the CPU encoder of `codec` for a lane, with its worker threads at
/// [`CpuEncoderSettings::worker_nice`].
#[cfg(feature = "ffmpeg-nvenc")]
pub fn open_cpu_encoder(
    codec: Codec,
    settings: &CpuEncoderSettings,
    spec: &LaneSpec,
    fps: (u32, u32),
    color_range: ColorRange,
) -> Result<crate::ffi::enc::Encoder, crate::ffi::AvError> {
    let params = encoder_params(&cpu_encoder_plan(codec, settings), spec, fps, color_range);
    at_nice(settings.worker_nice, || crate::ffi::enc::Encoder::open(&params))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expectations are those of `tools/equiv/selftest/test_video.py`,
    /// which checks the same model against a file written by the oracle's
    /// `cv2.VideoWriter` (727/25 for 29.08).
    #[test]
    fn fps_rational_follows_opencv() {
        assert_eq!(fps_rational(29.08), Some((727, 25)));
        assert_eq!(fps_rational(30.0), Some((30, 1)));
        assert_eq!(fps_rational(60.0), Some((60, 1)));
        assert_eq!(fps_rational(29.97), Some((2997, 100)));
        // The float32 a camera node may report for 29.08.
        assert_eq!(fps_rational(29.079999923706055), Some((727, 25)));
        assert_eq!(fps_rational(0.5), Some((1, 2)));
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e9, 0.0001] {
            assert_eq!(fps_rational(bad), None, "{bad}");
        }
    }

    #[test]
    fn gop_is_the_rounded_frame_rate() {
        assert_eq!(gop_size((727, 25)), 29);
        assert_eq!(gop_size((30, 1)), 30);
        assert_eq!(gop_size((60, 1)), 60);
        assert_eq!(gop_size((2997, 100)), 30);
        assert_eq!(gop_size((1, 4)), 1);
    }

    #[test]
    fn contract_options_per_codec() {
        let settings = CpuEncoderSettings::default();
        let get = |plan: &EncoderPlan, key: &str| {
            plan.options.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };
        let x265 = cpu_encoder_plan(Codec::H265, &settings);
        assert_eq!((x265.name, x265.layout, x265.qscale), ("libx265", ChromaLayout::Planar, None));
        assert_eq!(get(&x265, "preset").as_deref(), Some("ultrafast"));
        assert_eq!(get(&x265, "crf").as_deref(), Some("24"));
        assert_eq!(get(&x265, "forced-idr").as_deref(), Some("1"));
        assert_eq!(get(&x265, "x265-params").as_deref(), Some("log-level=error:open-gop=0"));

        let pooled = CpuEncoderSettings { x265_params: Some("pools=6".into()), ..settings.clone() };
        let x265 = cpu_encoder_plan(Codec::H265, &pooled);
        assert_eq!(
            get(&x265, "x265-params").as_deref(),
            Some("log-level=error:open-gop=0:pools=6")
        );

        let x264 = cpu_encoder_plan(Codec::H264, &settings);
        assert_eq!(x264.name, "libx264");
        assert_eq!(get(&x264, "crf").as_deref(), Some("28"));
        assert_eq!(get(&x264, "forced-idr").as_deref(), Some("1"));

        let mpeg4 = cpu_encoder_plan(Codec::Mp4v, &settings);
        assert_eq!((mpeg4.name, mpeg4.qscale), ("mpeg4", Some(5)));
        assert!(mpeg4.options.is_empty());
        for codec in Codec::ALL {
            assert_eq!(cpu_encoder_plan(codec, &settings).threads, Some(0));
        }
    }

    #[test]
    fn at_nice_raises_only_the_helper_and_its_children() {
        fn nice_of_this_thread() -> i32 {
            // SAFETY: getpriority on the calling thread.
            unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
        }
        let before = nice_of_this_thread();
        let target = (before + 5).min(19);
        let (helper, child) = at_nice(target, || {
            let child = std::thread::spawn(nice_of_this_thread).join().unwrap();
            (nice_of_this_thread(), child)
        });
        assert_eq!(helper, target);
        assert_eq!(child, target, "threads created by the helper inherit its nice value");
        assert_eq!(nice_of_this_thread(), before, "the caller's priority is untouched");
    }
}
