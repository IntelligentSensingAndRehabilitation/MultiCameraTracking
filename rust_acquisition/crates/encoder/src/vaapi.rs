//! Intel VAAPI encoding (`encoder: vaapi`): `hevc_vaapi` / `h264_vaapi` on an
//! integrated or discrete GPU's render node.
//!
//! The lane sink is the shared one ([`mkv_nvenc`](crate::mkv_nvenc)); this
//! module holds the settings and the option set. The setting is explicit:
//! `encoder: auto` never selects VAAPI, and a VAAPI lane never moves to the
//! CPU.
//!
//! # FFmpeg version
//!
//! `h264_vaapi` works with the system FFmpeg 4.4. `hevc_vaapi` on Meteor Lake
//! and Arrow Lake GPUs does not: 4.4 hard-codes 32x32 CTUs and P slices, which
//! their encoder refuses at the first frame ("internal encoding error"), while
//! newer releases ask the driver. [`probe_vaapi`](crate::mkv_nvenc::probe_vaapi)
//! therefore encodes a frame instead of only opening the encoder. The README
//! ("Intel VAAPI hosts") has the build against FFmpeg 7.1.
//!
//! On those GPUs the predicted HEVC frames are B slices that reference only
//! earlier frames. There is still no reordering, so packets leave in capture
//! order as the sink requires.

use crate::csc::ChromaLayout;
use crate::sink::Codec;
use crate::x265_cpu::EncoderPlan;

/// Per-host settings of the VAAPI encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaapiSettings {
    /// The DRM render node.
    pub device: String,
    /// Constant quantiser (`rc_mode=CQP`), 1 (best) to 51. Default 24: Python
    /// `mp4v` quality on live raw Bayer frames (SSIM 0.967), measured on an
    /// Alder Lake UHD 770 for both paths (2026-12-13, docs/codecs.md).
    pub qp: u32,
    /// `low_power=1`: the fixed-function VDEnc path (`VAEntrypointEncSliceLP`)
    /// instead of the shader-assisted one. On an Alder Lake UHD 770 it encodes
    /// HEVC 3.5x faster (608 vs 175 fps of 2048x1536 over 12 streams). Its
    /// quantiser scale differs: calibrate the qp for each path separately.
    pub low_power: bool,
}

impl Default for VaapiSettings {
    fn default() -> Self {
        Self { device: "/dev/dri/renderD128".to_owned(), qp: 24, low_power: false }
    }
}

impl VaapiSettings {
    /// Check the quantiser range. (libavcodec reads `qp=0` as "not set".)
    ///
    /// # Errors
    ///
    /// A message naming the accepted values.
    pub fn validate(&self) -> Result<(), String> {
        if (1..=51).contains(&self.qp) {
            Ok(())
        } else {
            Err(format!("VAAPI qp must be 1..51, got {}", self.qp))
        }
    }
}

/// The libavcodec name of the VAAPI encoder of a codec; `None` for `mp4v`.
pub const fn vaapi_encoder_name(codec: Codec) -> Option<&'static str> {
    match codec {
        Codec::H265 => Some("hevc_vaapi"),
        Codec::H264 => Some("h264_vaapi"),
        Codec::Mp4v => None,
    }
}

/// The VAAPI encoder of `codec` with its contract options; `None` for `mp4v`.
/// No B-frames and the GOP are set on the context for every encoder; a frame
/// submitted as intra is always an IDR frame.
pub fn vaapi_encoder_plan(codec: Codec, settings: &VaapiSettings) -> Option<EncoderPlan> {
    Some(EncoderPlan {
        name: vaapi_encoder_name(codec)?,
        layout: ChromaLayout::Nv12,
        qscale: None,
        threads: None,
        options: [
            ("rc_mode".to_owned(), "CQP".to_owned()),
            ("qp".to_owned(), settings.qp.to_string()),
        ]
        .into_iter()
        .chain(settings.low_power.then(|| ("low_power".to_owned(), "1".to_owned())))
        .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_follows_the_contract() {
        let settings = VaapiSettings { qp: 26, ..VaapiSettings::default() };
        let plan = vaapi_encoder_plan(Codec::H265, &settings).unwrap();
        assert_eq!((plan.name, plan.layout), ("hevc_vaapi", ChromaLayout::Nv12));
        assert_eq!((plan.qscale, plan.threads), (None, None));
        let options: Vec<_> = plan.options.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(options, [("rc_mode", "CQP"), ("qp", "26")]);
        assert_eq!(vaapi_encoder_plan(Codec::H264, &settings).unwrap().name, "h264_vaapi");
        assert_eq!(vaapi_encoder_plan(Codec::Mp4v, &settings), None);
    }

    #[test]
    fn qp_range_is_checked() {
        assert_eq!(VaapiSettings::default().validate(), Ok(()));
        for qp in [0, 52] {
            let bad = VaapiSettings { qp, ..VaapiSettings::default() };
            assert!(bad.validate().unwrap_err().contains("1..51"), "{qp}");
        }
    }

    #[test]
    fn low_power_adds_the_option() {
        let settings = VaapiSettings { qp: 24, low_power: true, ..VaapiSettings::default() };
        let plan = vaapi_encoder_plan(Codec::H265, &settings).unwrap();
        assert!(plan.options.contains(&("low_power".to_owned(), "1".to_owned())));
        let plan = vaapi_encoder_plan(Codec::H265, &VaapiSettings::default()).unwrap();
        assert!(!plan.options.iter().any(|(k, _)| k == "low_power"));
    }
}
