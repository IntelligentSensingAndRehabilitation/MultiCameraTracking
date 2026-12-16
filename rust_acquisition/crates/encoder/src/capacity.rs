//! Configure-time encoder capacity check, per-lane encoder assignment and the
//! per-host encoder policy (plan §6.4 "Encoder selection" and "Configure-time
//! capacity check").
//!
//! Two things happen here, both pure (no FFmpeg, no GPU, default build):
//!
//! 1. **At startup** [`resolve_host`] combines the per-host [`EncoderConfig`]
//!    with the result of the NVENC probe ([`crate::gpu::NvencProbe`]) into a
//!    [`Host`]. `encoder: nvenc` on a host without usable NVENC is an error
//!    whose text is `encoder=nvenc but NVENC is unavailable: {reason}`; the
//!    server prints it and exits. `encoder: auto` on such a host becomes a
//!    CPU-only host with a warning, never a startup failure.
//! 2. **At configure**, right after `init_camera` and before the PTP step,
//!    [`check`] decides which encoder every camera uses and refuses a rig whose
//!    demand exceeds the host's measured capacity at the configured headroom,
//!    instead of dropping frames during a trial.
//!
//! # The rule (normative, plan §6.4)
//!
//! * **Demand** of camera *i*, in 2048x1536-equivalent frames per second:
//!   `d_i = fps_i * (W_i * H_i) / (2048 * 1536)`, with `fps_i` the YAML
//!   `frame_rate`. Placeholders are charged as full frames, so there is no
//!   extra term for them.
//! * **Assignment.** NVENC lanes are the first
//!   `min(n, nvenc_session_budget - leaked_sessions)` cameras in sorted-serial
//!   order, alternating over the usable GPUs (sorted index modulo the number
//!   of usable GPUs). With `encoder: nvenc` every lane must be an NVENC lane
//!   (no silent spill to the CPU); with `encoder: cpu`, with `codec: mp4v`
//!   under `auto`, or without usable NVENC, every lane is a CPU lane.
//! * **Check.** The rig passes iff, for every GPU *g*,
//!   `headroom * sum(d_i on g) <= nvenc_fps_per_gpu`, and
//!   `headroom * sum(d_i on the CPU) <= cpu_capacity_fps[codec]`.
//! * **Refusal** is [`CapacityError::Exceeded`] with the Rust-only text
//!   `Encoder capacity exceeded: ...`, which also names the lighter codecs that
//!   would fit on this host. The codec is never switched automatically.
//!
//! [`verify`] re-checks an assignment that was changed after [`check`], for
//! example when an NVENC session failed to open at configure and the lane was
//! moved to the CPU encoder (`auto` only).
//!
//! Not built in the first pass (plan §14.3): GPU quarantine. Its extension
//! point is [`NvencCapacity::usable_gpus`] (a quarantined GPU is simply not
//! listed) together with [`NvencCapacity::leaked_sessions`].

use std::collections::BTreeMap;
use std::fmt;

use crate::gpu::NvencProbe;
use crate::sink::{Codec, EncoderSetting};
use crate::vaapi::vaapi_encoder_name;

/// The resolution all capacities are expressed in (BFS-PGE-31S4C-C).
pub const REFERENCE_PIXELS: f64 = 2048.0 * 1536.0;

/// The default safety margin between demand and capacity.
pub const DEFAULT_HEADROOM: f64 = 1.3;

/// One camera's encode demand.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraDemand {
    pub serial: String,
    /// The YAML `frame_rate`: an upper bound of the camera's
    /// `AcquisitionFrameRate`.
    pub fps: f64,
    /// Frame geometry after binning, as configure already reads it.
    pub width: u32,
    pub height: u32,
}

impl CameraDemand {
    /// Demand in 2048×1536-equivalent frames per second:
    /// `fps × (W × H) / (2048 × 1536)`. Placeholders are charged as full
    /// frames, so no extra term exists for them.
    pub fn demand_fps(&self) -> f64 {
        self.fps * (f64::from(self.width) * f64::from(self.height)) / REFERENCE_PIXELS
    }
}

/// The rig that is being configured.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Rig {
    pub cameras: Vec<CameraDemand>,
}

impl Rig {
    /// Total demand of the rig in 2048×1536-equivalent frames per second.
    pub fn demand_fps(&self) -> f64 {
        self.cameras.iter().map(CameraDemand::demand_fps).sum()
    }
}

/// What the NVENC probe and the per-host config say about the GPUs.
#[derive(Debug, Clone, PartialEq)]
pub struct NvencCapacity {
    /// GPU indices on which the startup probe opened a session.
    pub usable_gpus: Vec<u32>,
    /// `encoder.nvenc_session_budget`: sessions this process may hold.
    pub session_budget: u32,
    /// Sessions lost to an earlier failure and not yet reclaimed.
    pub leaked_sessions: u32,
    /// `encoder.nvenc_fps_per_gpu`: 2048×1536-equivalent fps one NVENC engine
    /// sustains with all its sessions concurrent.
    pub fps_per_gpu: f64,
}

/// `encoder.cpu_capacity_fps.*`: aggregate sustained CPU encode rate per codec,
/// in 2048×1536-equivalent frames per second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuCapacity {
    pub h265: f64,
    pub h264: f64,
    pub mp4v: f64,
}

impl CpuCapacity {
    /// The capacity for one codec.
    pub fn for_codec(&self, codec: Codec) -> f64 {
        match codec {
            Codec::H265 => self.h265,
            Codec::H264 => self.h264,
            Codec::Mp4v => self.mp4v,
        }
    }
}

/// The host's encoder settings and measured capacity.
#[derive(Debug, Clone, PartialEq)]
pub struct Host {
    pub encoder: EncoderSetting,
    pub codec: Codec,
    /// `None` when NVENC is unavailable (probe failed, `encoder: cpu`, or a
    /// build without it).
    pub nvenc: Option<NvencCapacity>,
    pub cpu: CpuCapacity,
    /// Aggregate 2048×1536-equivalent fps of the VAAPI GPU; `Some` only with
    /// `encoder: vaapi`.
    pub vaapi_fps: Option<f64>,
    /// `encoder.headroom`, default [`DEFAULT_HEADROOM`].
    pub headroom: f64,
}

/// The encoder a lane uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaneEncoder {
    /// An NVENC session on the given GPU.
    Nvenc { gpu: u32 },
    /// The CPU encoder of the selected codec.
    Cpu,
    /// The host's VAAPI GPU.
    Vaapi,
}

/// The encoder chosen for one camera.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneAssignment {
    pub serial: String,
    pub encoder: LaneEncoder,
    pub codec: Codec,
}

/// The result of a passed check: one entry per camera, in sorted-serial order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Assignment {
    pub lanes: Vec<LaneAssignment>,
}

impl Assignment {
    /// The assignment of one camera.
    pub fn lane(&self, serial: &str) -> Option<&LaneAssignment> {
        self.lanes.iter().find(|l| l.serial == serial)
    }
}

/// Why configure refuses a rig. `Display` is the operator-facing text.
#[derive(Debug, Clone, PartialEq)]
pub enum CapacityError {
    /// Demand exceeds capacity. `message` is the full Rust-only error text of
    /// plan §6.4 (`Encoder capacity exceeded: ...`), including the hint that
    /// names lighter codecs that would fit.
    Exceeded { message: String },
    /// `encoder: nvenc` on a host without usable NVENC, or with `codec: mp4v`.
    NvencUnavailable { reason: String },
    /// `encoder: vaapi` that this host or codec cannot serve.
    VaapiUnavailable { reason: String },
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exceeded { message } => f.write_str(message),
            Self::NvencUnavailable { reason } => {
                write!(f, "encoder=nvenc but NVENC is unavailable: {reason}")
            }
            Self::VaapiUnavailable { reason } => {
                write!(f, "encoder=vaapi but VAAPI is unavailable: {reason}")
            }
        }
    }
}

impl std::error::Error for CapacityError {}


/// 2048x1536-equivalent fps one NVENC engine is assumed to sustain until gate
/// G1 has measured it on the host (pending EXT-4). From the queue design
/// (QA §3.3): four lanes need 116 fps, estimated at 35-45 % of an engine at
/// preset P4. **Provisional.**
pub const PROVISIONAL_NVENC_FPS_PER_GPU: f64 = 250.0;

/// NVENC sessions this process may hold until gate G1 has measured the cap on
/// the host: the consumer-driver cap of 8 with one session left for other
/// users of the node. **Provisional.**
pub const PROVISIONAL_NVENC_SESSION_BUDGET: u32 = 7;

/// 2048x1536-equivalent fps the Arrow Lake iGPU of a Core Ultra 9 285 sustains
/// over 8 or 12 lanes, H.265 and H.264 alike: measured 803-807 through the lane
/// sinks (jc-tower04, 2026-12-12, iHD 25.2.4, FFmpeg 7.1.6, qp 23).
pub const MEASURED_VAAPI_FPS: f64 = 800.0;

/// Relative tolerance of the capacity comparison, so that binary rounding of
/// `headroom * demand` never decides a case that is equal on paper.
const REL_TOLERANCE: f64 = 1e-9;

/// The per-host encoder policy keys (plan §6.4 "Per-host encoder policy"):
/// `encoder`, `codec`, `encoder.nvenc_session_budget`,
/// `encoder.nvenc_fps_per_gpu`, `encoder.cpu_capacity_fps.*` and
/// `encoder.headroom`. The capacities come from the gates run on that host
/// (G1, G1x) and are confirmed by the S12 soak (WP33).
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    /// `encoder: auto | nvenc | cpu`.
    pub encoder: EncoderSetting,
    /// `codec: h265 | h264 | mp4v`.
    pub codec: Codec,
    /// NVENC sessions this process may hold; `0` means "never use NVENC".
    pub nvenc_session_budget: u32,
    /// 2048x1536-equivalent fps one NVENC engine sustains with all its
    /// sessions concurrent.
    pub nvenc_fps_per_gpu: f64,
    /// Aggregate sustained CPU encode rate per codec.
    pub cpu_capacity_fps: CpuCapacity,
    /// 2048x1536-equivalent fps the VAAPI GPU sustains over all its lanes.
    pub vaapi_fps: f64,
    /// Safety margin between demand and capacity, at least 1.
    pub headroom: f64,
}

impl EncoderConfig {
    /// The values measured on the development host (i9-12900K, 24 logical
    /// CPUs; plan §6.4 "Numbers on this host"): 238 / 472 / 1014 fps aggregate
    /// for libx265 / libx264 / mpeg4, `auto`, H.265, headroom 1.3. The NVENC
    /// figures are the provisional ones (G1 pending EXT-4). Every production
    /// host sets its own values (D18).
    pub fn provisional_dev_host() -> Self {
        Self {
            encoder: EncoderSetting::Auto,
            codec: Codec::H265,
            nvenc_session_budget: PROVISIONAL_NVENC_SESSION_BUDGET,
            nvenc_fps_per_gpu: PROVISIONAL_NVENC_FPS_PER_GPU,
            cpu_capacity_fps: CpuCapacity { h265: 238.0, h264: 472.0, mp4v: 1014.0 },
            vaapi_fps: MEASURED_VAAPI_FPS,
            headroom: DEFAULT_HEADROOM,
        }
    }

    /// Check the values themselves: capacities finite and not negative,
    /// headroom finite and at least 1. The message names the offending key.
    pub fn validate(&self) -> Result<(), String> {
        let capacities = [
            ("encoder.nvenc_fps_per_gpu", self.nvenc_fps_per_gpu),
            ("encoder.cpu_capacity_fps.h265", self.cpu_capacity_fps.h265),
            ("encoder.cpu_capacity_fps.h264", self.cpu_capacity_fps.h264),
            ("encoder.cpu_capacity_fps.mp4v", self.cpu_capacity_fps.mp4v),
            ("encoder.vaapi_fps", self.vaapi_fps),
        ];
        for (key, value) in capacities {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{key} must be a finite number >= 0, got {value}"));
            }
        }
        if !self.headroom.is_finite() || self.headroom < 1.0 {
            return Err(format!(
                "encoder.headroom must be a finite number >= 1, got {}",
                self.headroom
            ));
        }
        Ok(())
    }
}

/// The libavcodec name of the CPU encoder of a codec (also the value of the
/// `MCT_ENCODER` MKV tag of a CPU lane).
pub const fn cpu_encoder_name(codec: Codec) -> &'static str {
    match codec {
        Codec::H265 => "libx265",
        Codec::H264 => "libx264",
        Codec::Mp4v => "mpeg4",
    }
}

/// The libavcodec name of the NVENC encoder of a codec (also the value of the
/// `MCT_ENCODER` MKV tag of an NVENC lane); `None` for `mp4v`.
pub const fn nvenc_encoder_name(codec: Codec) -> Option<&'static str> {
    match codec {
        Codec::H265 => Some("hevc_nvenc"),
        Codec::H264 => Some("h264_nvenc"),
        Codec::Mp4v => None,
    }
}

/// Combine the host config with the startup probe (plan §6.4 "Encoder
/// selection"). Call it once at startup, before the server binds its port.
///
/// * `encoder: cpu`: the probe is ignored (and should not have been run);
///   [`Host::nvenc`] is `None`.
/// * `encoder: auto`: usable NVENC becomes `Some`; an unavailable NVENC, a
///   budget of 0 or `codec: mp4v` makes the host CPU-only. An unavailable
///   NVENC is logged as a warning, never an error.
/// * `encoder: nvenc`: NVENC must be usable and the codec NVENC-capable,
///   otherwise [`CapacityError::NvencUnavailable`]; the server exits with its
///   text, `encoder=nvenc but NVENC is unavailable: {reason}`.
pub fn resolve_host(config: &EncoderConfig, probe: &NvencProbe) -> Result<Host, CapacityError> {
    let unavailable = |reason: String| Err(CapacityError::NvencUnavailable { reason });
    let base = |nvenc| Host {
        encoder: config.encoder,
        codec: config.codec,
        nvenc,
        cpu: config.cpu_capacity_fps,
        vaapi_fps: (config.encoder == EncoderSetting::Vaapi).then_some(config.vaapi_fps),
        headroom: config.headroom,
    };
    let nvenc_capacity = |gpus: &[u32]| NvencCapacity {
        usable_gpus: gpus.to_vec(),
        session_budget: config.nvenc_session_budget,
        leaked_sessions: 0,
        fps_per_gpu: config.nvenc_fps_per_gpu,
    };
    match config.encoder {
        EncoderSetting::Cpu => Ok(base(None)),
        // Probed by the caller, which knows the render node (`probe_vaapi`).
        EncoderSetting::Vaapi => match vaapi_encoder_name(config.codec) {
            Some(_) => Ok(base(None)),
            None => Err(vaapi_codec_error(config.codec)),
        },
        EncoderSetting::Nvenc => {
            if !config.codec.nvenc_capable() {
                return unavailable(format!(
                    "codec {} has no NVENC encoder (MPEG-4 Part 2 is CPU only)",
                    config.codec.as_str()
                ));
            }
            match probe {
                NvencProbe::Usable { gpus } if !gpus.is_empty() => {
                    if config.nvenc_session_budget == 0 {
                        return unavailable("encoder.nvenc_session_budget is 0".to_owned());
                    }
                    Ok(base(Some(nvenc_capacity(gpus))))
                }
                NvencProbe::Usable { .. } => unavailable("no usable GPU".to_owned()),
                NvencProbe::Unavailable { reason } => unavailable(reason.clone()),
                NvencProbe::NotProbed => unavailable("the NVENC probe was not run".to_owned()),
            }
        }
        EncoderSetting::Auto => match probe {
            NvencProbe::Usable { gpus }
                if !gpus.is_empty()
                    && config.codec.nvenc_capable()
                    && config.nvenc_session_budget > 0 =>
            {
                Ok(base(Some(nvenc_capacity(gpus))))
            }
            NvencProbe::Unavailable { reason } => {
                tracing::warn!(
                    "encoder=auto: NVENC is unavailable ({reason}); every lane uses the CPU \
                     encoder {}",
                    cpu_encoder_name(config.codec)
                );
                Ok(base(None))
            }
            _ => Ok(base(None)),
        },
    }
}

fn vaapi_codec_error(codec: Codec) -> CapacityError {
    CapacityError::VaapiUnavailable { reason: format!("codec {} has no VAAPI encoder", codec.as_str()) }
}

/// NVENC sessions the process may still open: the budget minus the sessions
/// lost to an earlier failure; 0 without NVENC.
fn usable_sessions(host: &Host) -> u32 {
    host.nvenc
        .as_ref()
        .filter(|n| !n.usable_gpus.is_empty())
        .map_or(0, |n| n.session_budget.saturating_sub(n.leaked_sessions))
}

/// Why `encoder: nvenc` cannot be served by this host, if it cannot.
fn nvenc_unavailable_reason(host: &Host) -> Option<String> {
    if !host.codec.nvenc_capable() {
        return Some(format!(
            "codec {} has no NVENC encoder (MPEG-4 Part 2 is CPU only)",
            host.codec.as_str()
        ));
    }
    match &host.nvenc {
        None => Some("the startup probe found no usable NVENC".to_owned()),
        Some(n) if n.usable_gpus.is_empty() => Some("no usable GPU".to_owned()),
        Some(_) => None,
    }
}

/// Decide which encoder each camera uses, or refuse the rig.
///
/// The result lists every camera once, in sorted-serial order. See the module
/// documentation for the rule. An empty rig always passes.
pub fn check(rig: &Rig, host: &Host) -> Result<Assignment, CapacityError> {
    let assignment = assign(rig, host)?;
    verify(rig, host, &assignment)?;
    Ok(assignment)
}

/// The assignment rule alone, without the throughput check.
fn assign(rig: &Rig, host: &Host) -> Result<Assignment, CapacityError> {
    let mut serials: Vec<&str> = rig.cameras.iter().map(|c| c.serial.as_str()).collect();
    serials.sort_unstable();
    if host.encoder == EncoderSetting::Vaapi && vaapi_encoder_name(host.codec).is_none() {
        return Err(vaapi_codec_error(host.codec));
    }
    let nvenc_lanes = match host.encoder {
        EncoderSetting::Cpu | EncoderSetting::Vaapi => 0,
        EncoderSetting::Auto if !host.codec.nvenc_capable() => 0,
        EncoderSetting::Auto => serials.len().min(usable_sessions(host) as usize),
        EncoderSetting::Nvenc => {
            if let Some(reason) = nvenc_unavailable_reason(host) {
                return Err(CapacityError::NvencUnavailable { reason });
            }
            // Every lane; `verify` refuses the rig if the budget is too small.
            serials.len()
        }
    };
    let gpus: &[u32] = host.nvenc.as_ref().map_or(&[], |n| &n.usable_gpus);
    let lanes = serials
        .into_iter()
        .enumerate()
        .map(|(index, serial)| LaneAssignment {
            serial: serial.to_owned(),
            encoder: if index < nvenc_lanes {
                LaneEncoder::Nvenc { gpu: gpus[index % gpus.len()] }
            } else if host.encoder == EncoderSetting::Vaapi {
                LaneEncoder::Vaapi
            } else {
                LaneEncoder::Cpu
            },
            codec: host.codec,
        })
        .collect();
    Ok(Assignment { lanes })
}

/// Check an assignment against the host's capacity.
///
/// [`check`] calls it on the assignment it made. Configure calls it again when
/// it had to change that assignment, for example after an NVENC session failed
/// to open and the lane was moved to the CPU encoder (`encoder: auto` only).
/// A camera of the rig that the assignment does not list counts as a CPU lane.
pub fn verify(rig: &Rig, host: &Host, assignment: &Assignment) -> Result<(), CapacityError> {
    if within_capacity(rig, host, assignment) {
        Ok(())
    } else {
        Err(CapacityError::Exceeded { message: exceeded_message(rig, host) })
    }
}

/// The capacity rule as a predicate.
fn within_capacity(rig: &Rig, host: &Host, assignment: &Assignment) -> bool {
    let mut per_gpu: BTreeMap<u32, f64> = BTreeMap::new();
    let mut cpu_demand = 0.0;
    let mut cpu_lanes = 0usize;
    let mut vaapi_demand = 0.0;
    let mut nvenc_lanes = 0usize;
    for camera in &rig.cameras {
        match assignment.lane(&camera.serial).map(|l| l.encoder) {
            Some(LaneEncoder::Nvenc { gpu }) => {
                *per_gpu.entry(gpu).or_insert(0.0) += camera.demand_fps();
                nvenc_lanes += 1;
            }
            Some(LaneEncoder::Vaapi) => vaapi_demand += camera.demand_fps(),
            Some(LaneEncoder::Cpu) | None => {
                cpu_demand += camera.demand_fps();
                cpu_lanes += 1;
            }
        }
    }

    let fits = |demand: f64, capacity: f64| {
        demand == 0.0 || host.headroom * demand <= capacity * (1.0 + REL_TOLERANCE)
    };
    let usable_gpu = |gpu: &u32| host.nvenc.as_ref().is_some_and(|n| n.usable_gpus.contains(gpu));
    let fps_per_gpu = host.nvenc.as_ref().map_or(0.0, |n| n.fps_per_gpu);

    let sessions_ok = nvenc_lanes <= usable_sessions(host) as usize;
    let gpus_ok = per_gpu.iter().all(|(gpu, demand)| usable_gpu(gpu) && fits(*demand, fps_per_gpu));
    let cpu_ok = match host.encoder {
        // No silent spill to the CPU.
        EncoderSetting::Nvenc | EncoderSetting::Vaapi => cpu_lanes == 0,
        EncoderSetting::Auto | EncoderSetting::Cpu => {
            fits(cpu_demand, host.cpu.for_codec(host.codec))
        }
    };
    let vaapi_ok = fits(vaapi_demand, host.vaapi_fps.unwrap_or(0.0));
    sessions_ok && gpus_ok && cpu_ok && vaapi_ok
}

/// The operator-facing refusal text (plan §6.4).
fn exceeded_message(rig: &Rig, host: &Host) -> String {
    if host.encoder == EncoderSetting::Vaapi {
        return format!(
            "Encoder capacity exceeded: {} cameras need {:.0} fps of 2048x1536-equivalent encoding at \
             {}x headroom; this host's VAAPI GPU provides {:.0}. Use fewer cameras.",
            rig.cameras.len(),
            rig.demand_fps(),
            host.headroom,
            host.vaapi_fps.unwrap_or(0.0)
        );
    }
    let sessions = usable_sessions(host);
    let nvenc_fps = host
        .nvenc
        .as_ref()
        .filter(|_| sessions > 0 && host.codec.nvenc_capable() && host.encoder != EncoderSetting::Cpu)
        .map_or(0.0, |n| n.fps_per_gpu * n.usable_gpus.len() as f64);
    let (cpu_fps, cpu_label) = match host.encoder {
        EncoderSetting::Nvenc => (
            0.0,
            format!("{}, not used with encoder: nvenc", cpu_encoder_name(host.codec)),
        ),
        _ => (host.cpu.for_codec(host.codec), cpu_encoder_name(host.codec).to_owned()),
    };
    let mut message = format!(
        "Encoder capacity exceeded: {n} cameras need {demand:.0} fps of 2048x1536-equivalent \
         encoding at {headroom}x headroom; this host provides {nvenc_fps:.0} (NVENC, {sessions} \
         sessions) + {cpu_fps:.0} ({cpu_label}). Use fewer cameras or a host with NVENC.",
        n = rig.cameras.len(),
        demand = rig.demand_fps(),
        headroom = host.headroom,
    );
    // Name the lighter codecs that would fit on this host. The server never
    // switches the codec by itself (plan §6.4).
    let lighter = Codec::ALL.into_iter().skip_while(|c| *c != host.codec).skip(1);
    for codec in lighter {
        let other = Host { codec, ..host.clone() };
        let would_fit = assign(rig, &other).is_ok_and(|a| within_capacity(rig, &other, &a));
        if would_fit {
            message.push_str(&format!(
                " Setting codec: {} would fit ({:.0} fps).",
                codec.as_str(),
                host.cpu.for_codec(codec)
            ));
        }
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig_of(n: u32, fps: f64, width: u32, height: u32) -> Rig {
        Rig {
            cameras: (0..n)
                .rev()
                .map(|i| CameraDemand { serial: format!("2121{i:04}"), fps, width, height })
                .collect(),
        }
    }

    fn rig(n: u32) -> Rig {
        rig_of(n, 30.0, 2048, 1536)
    }

    /// A CPU-only host with the given libx265 capacity and the development
    /// host's measured H.264 and mp4v capacities.
    fn cpu_host(codec: Codec, h265: f64) -> Host {
        Host {
            encoder: EncoderSetting::Auto,
            codec,
            nvenc: None,
            vaapi_fps: None,
            cpu: CpuCapacity { h265, h264: 472.0, mp4v: 1014.0 },
            headroom: DEFAULT_HEADROOM,
        }
    }

    fn nvenc_host(encoder: EncoderSetting, budget: u32, gpus: &[u32]) -> Host {
        Host {
            encoder,
            codec: Codec::H265,
            nvenc: Some(NvencCapacity {
                usable_gpus: gpus.to_vec(),
                session_budget: budget,
                leaked_sessions: 0,
                fps_per_gpu: 250.0,
            }),
            vaapi_fps: None,
            cpu: CpuCapacity { h265: 250.0, h264: 472.0, mp4v: 1014.0 },
            headroom: DEFAULT_HEADROOM,
        }
    }

    fn encoders(a: &Assignment) -> Vec<LaneEncoder> {
        a.lanes.iter().map(|l| l.encoder).collect()
    }

    fn refusal(result: Result<Assignment, CapacityError>) -> String {
        match result {
            Err(CapacityError::Exceeded { message }) => message,
            other => panic!("expected a capacity refusal, got {other:?}"),
        }
    }

    #[test]
    fn demand_is_in_reference_resolution_fps() {
        assert_eq!(rig(12).demand_fps(), 360.0);
        let half = CameraDemand { serial: "1".into(), fps: 60.0, width: 1024, height: 768 };
        assert_eq!(half.demand_fps(), 15.0);
        assert_eq!(cpu_host(Codec::H265, 238.0).cpu.for_codec(Codec::H264), 472.0);
    }

    /// Plan §11 WP31, round 3: CPU-only 6/8/12 cameras x 2048x1536 x 30 fps
    /// with `x265_capacity_fps` = 250 at 1.3x accepts 6 and refuses 8 and 12.
    #[test]
    fn unit_table_cpu_only_x265_capacity_250() {
        let host = cpu_host(Codec::H265, 250.0);
        let six = check(&rig(6), &host).expect("6 cameras fit: 1.3 * 180 = 234 <= 250");
        assert_eq!(six.lanes.len(), 6);
        assert!(six.lanes.windows(2).all(|w| w[0].serial < w[1].serial), "sorted by serial");
        assert!(six.lanes.iter().all(|l| l.encoder == LaneEncoder::Cpu && l.codec == Codec::H265));
        assert_eq!(six.lane("21210003").map(|l| l.encoder), Some(LaneEncoder::Cpu));
        assert!(six.lane("nope").is_none());

        let eight = refusal(check(&rig(8), &host));
        assert_eq!(
            eight,
            "Encoder capacity exceeded: 8 cameras need 240 fps of 2048x1536-equivalent encoding \
             at 1.3x headroom; this host provides 0 (NVENC, 0 sessions) + 250 (libx265). Use \
             fewer cameras or a host with NVENC. Setting codec: h264 would fit (472 fps). \
             Setting codec: mp4v would fit (1014 fps)."
        );
        let twelve = refusal(check(&rig(12), &host));
        assert!(twelve.starts_with("Encoder capacity exceeded: 12 cameras need 360 fps"), "{twelve}");
        // The same host with `encoder: cpu` behaves identically.
        let cpu_only = Host { encoder: EncoderSetting::Cpu, ..host };
        assert!(check(&rig(6), &cpu_only).is_ok());
        assert_eq!(refusal(check(&rig(8), &cpu_only)), eight);
        assert!(check(&Rig::default(), &cpu_only).unwrap().lanes.is_empty());
    }

    /// Plan §11 WP31, round 4: CPU-only 6/8/12 cameras x h265/h264/mp4v with
    /// the development host's measured 238 / 472 / 1014 fps aggregate.
    #[test]
    fn unit_table_cpu_only_per_codec() {
        // (codec, cameras, fits)
        let table = [
            (Codec::H265, 6, true),   // 1.3 * 180 = 234 <= 238
            (Codec::H265, 8, false),  // 312 > 238
            (Codec::H265, 12, false), // 468 > 238
            (Codec::H264, 6, true),
            (Codec::H264, 8, true),  // 312 <= 472
            (Codec::H264, 12, true), // 468 <= 472: only at the 1.3x margin
            (Codec::Mp4v, 6, true),
            (Codec::Mp4v, 8, true),
            (Codec::Mp4v, 12, true), // 468 <= 1014
        ];
        for (codec, n, fits) in table {
            let result = check(&rig(n), &cpu_host(codec, 238.0));
            assert_eq!(result.is_ok(), fits, "{} x {n}: {result:?}", codec.as_str());
            if let Ok(a) = result {
                assert!(a.lanes.iter().all(|l| l.encoder == LaneEncoder::Cpu && l.codec == codec));
            }
        }
        // 13 H.264 cameras are over the margin, and the hint names mp4v only.
        let message = refusal(check(&rig(13), &cpu_host(Codec::H264, 238.0)));
        assert!(message.contains("+ 472 (libx264)."), "{message}");
        assert!(message.ends_with("NVENC. Setting codec: mp4v would fit (1014 fps)."), "{message}");
        // Nothing lighter than mp4v exists, so its refusal has no hint.
        let message = refusal(check(&rig(27), &cpu_host(Codec::Mp4v, 238.0)));
        assert!(
            message.ends_with("+ 1014 (mpeg4). Use fewer cameras or a host with NVENC."),
            "{message}"
        );
        // H.265 at 12 cameras: both lighter codecs fit.
        let message = refusal(check(&rig(12), &cpu_host(Codec::H265, 238.0)));
        assert!(
            message.ends_with(
                "Setting codec: h264 would fit (472 fps). Setting codec: mp4v would fit (1014 fps)."
            ),
            "{message}"
        );
    }

    /// Plan §11 WP31: NVENC budget 0 / 7 / 8 on a 12-camera rig, two GPUs.
    #[test]
    fn unit_table_nvenc_budget_0_7_8() {
        use LaneEncoder::{Cpu, Nvenc};
        // Budget 0: every lane on the CPU, 1.3 * 360 = 468 > 250.
        let message = refusal(check(&rig(12), &nvenc_host(EncoderSetting::Auto, 0, &[0, 1])));
        assert!(message.contains("provides 0 (NVENC, 0 sessions) + 250 (libx265)"), "{message}");

        // Budget 7: lanes 0..7 alternate over the GPUs, 5 CPU lanes (195 <= 250).
        let a = check(&rig(12), &nvenc_host(EncoderSetting::Auto, 7, &[0, 1])).expect("7 + 5 fits");
        let g = |gpu| Nvenc { gpu };
        assert_eq!(
            encoders(&a),
            [g(0), g(1), g(0), g(1), g(0), g(1), g(0), Cpu, Cpu, Cpu, Cpu, Cpu]
        );
        assert_eq!(a.lanes[0].serial, "21210000");
        assert_eq!(a.lanes[11].serial, "21210011");

        // Budget 8: the hybrid 8 + 4.
        let a = check(&rig(12), &nvenc_host(EncoderSetting::Auto, 8, &[0, 1])).expect("8 + 4 fits");
        assert_eq!(a.lanes.iter().filter(|l| l.encoder != Cpu).count(), 8);
        assert_eq!(a.lanes.iter().filter(|l| l.encoder == g(0)).count(), 4);
        assert!(a.lanes[8..].iter().all(|l| l.encoder == Cpu));

        // A budget above the camera count never opens more sessions than cameras.
        let a = check(&rig(3), &nvenc_host(EncoderSetting::Auto, 8, &[0, 1])).unwrap();
        assert_eq!(encoders(&a), [g(0), g(1), g(0)]);

        // Leaked sessions shrink the budget: 8 - 3 = 5 NVENC lanes, and 7 CPU
        // lanes (1.3 * 210 = 273 > 250) are refused.
        let mut host = nvenc_host(EncoderSetting::Auto, 8, &[0, 1]);
        host.nvenc.as_mut().unwrap().leaked_sessions = 3;
        let message = refusal(check(&rig(12), &host));
        assert!(message.contains("500 (NVENC, 5 sessions) + 250 (libx265)"), "{message}");
        // ... while an 11-camera rig (5 + 6: 234 <= 250) still fits.
        let a = check(&rig(11), &host).unwrap();
        assert_eq!(a.lanes.iter().filter(|l| l.encoder != Cpu).count(), 5);

        // One usable GPU: all NVENC lanes on it; 7 lanes need 1.3 * 210 = 273 > 250.
        let message = refusal(check(&rig(12), &nvenc_host(EncoderSetting::Auto, 7, &[1])));
        assert!(message.contains("250 (NVENC, 7 sessions)"), "{message}");
        let a = check(&rig(6), &nvenc_host(EncoderSetting::Auto, 7, &[1])).unwrap();
        assert!(a.lanes.iter().all(|l| l.encoder == g(1)));
    }

    #[test]
    fn vaapi_takes_every_lane_or_refuses() {
        let config = EncoderConfig {
            encoder: EncoderSetting::Vaapi,
            vaapi_fps: 500.0,
            ..EncoderConfig::provisional_dev_host()
        };
        let host = resolve_host(&config, &NvencProbe::NotProbed).unwrap();
        let a = check(&rig(12), &host).expect("12 cameras need 468 of 500 fps");
        assert!(a.lanes.iter().all(|l| l.encoder == LaneEncoder::Vaapi));
        let message = refusal(check(&rig(13), &host));
        assert!(message.contains("VAAPI GPU provides 500"), "{message}");
        // A lane that is not on the GPU is refused: no spill to the CPU.
        let mut spilled = a.clone();
        spilled.lanes[0].encoder = LaneEncoder::Cpu;
        assert!(verify(&rig(12), &host, &spilled).is_err());
        // MPEG-4 Part 2 has no VAAPI encoder; other settings never use VAAPI.
        let mp4v = EncoderConfig { codec: Codec::Mp4v, ..config.clone() };
        let error = resolve_host(&mp4v, &NvencProbe::NotProbed).unwrap_err();
        assert!(error.to_string().starts_with("encoder=vaapi but VAAPI is unavailable: "), "{error}");
        let auto = EncoderConfig { encoder: EncoderSetting::Auto, ..config };
        assert_eq!(resolve_host(&auto, &NvencProbe::NotProbed).unwrap().vaapi_fps, None);
    }

    #[test]
    fn nvenc_setting_never_spills_to_the_cpu() {
        let host = nvenc_host(EncoderSetting::Nvenc, 8, &[0, 1]);
        let a = check(&rig(8), &host).expect("8 sessions for 8 cameras");
        assert!(a.lanes.iter().all(|l| matches!(l.encoder, LaneEncoder::Nvenc { .. })));
        let message = refusal(check(&rig(12), &host));
        assert_eq!(
            message,
            "Encoder capacity exceeded: 12 cameras need 360 fps of 2048x1536-equivalent encoding \
             at 1.3x headroom; this host provides 500 (NVENC, 8 sessions) + 0 (libx265, not used \
             with encoder: nvenc). Use fewer cameras or a host with NVENC."
        );
        // Throughput per GPU is checked too: 8 cameras at 60 fps are 240 fps
        // per GPU, 1.3 * 240 = 312 > 250.
        assert!(check(&rig_of(8, 60.0, 2048, 1536), &host).is_err());
        // ... and the same cameras binned 2x2 need a quarter of that.
        assert!(check(&rig_of(8, 60.0, 1024, 768), &host).is_ok());
    }

    #[test]
    fn nvenc_setting_on_a_cpu_only_host_is_an_error() {
        let host = Host { encoder: EncoderSetting::Nvenc, ..cpu_host(Codec::H265, 250.0) };
        let err = check(&rig(1), &host).unwrap_err();
        assert!(matches!(err, CapacityError::NvencUnavailable { .. }), "{err:?}");
        assert!(err.to_string().starts_with("encoder=nvenc but NVENC is unavailable: "));
        // mp4v has no NVENC encoder.
        let mut host = nvenc_host(EncoderSetting::Nvenc, 8, &[0]);
        host.codec = Codec::Mp4v;
        let err = check(&rig(1), &host).unwrap_err();
        assert_eq!(
            err.to_string(),
            "encoder=nvenc but NVENC is unavailable: codec mp4v has no NVENC encoder (MPEG-4 \
             Part 2 is CPU only)"
        );
        // Under `auto`, mp4v lanes are CPU lanes even on an NVENC host.
        host.encoder = EncoderSetting::Auto;
        let a = check(&rig(12), &host).unwrap();
        assert!(a.lanes.iter().all(|l| l.encoder == LaneEncoder::Cpu && l.codec == Codec::Mp4v));
    }

    #[test]
    fn verify_rechecks_a_changed_assignment() {
        let host = nvenc_host(EncoderSetting::Auto, 8, &[0, 1]);
        let rig = rig(12);
        let mut a = check(&rig, &host).unwrap();
        // One NVENC session failed to open: 5 CPU lanes, 1.3 * 150 = 195 <= 250.
        a.lanes[0].encoder = LaneEncoder::Cpu;
        assert!(verify(&rig, &host, &a).is_ok());
        // Three failed: 7 CPU lanes, 273 > 250.
        a.lanes[1].encoder = LaneEncoder::Cpu;
        a.lanes[2].encoder = LaneEncoder::Cpu;
        assert!(matches!(verify(&rig, &host, &a), Err(CapacityError::Exceeded { .. })));
        // A lane on a GPU the host does not list is refused.
        let mut a = check(&rig, &host).unwrap();
        a.lanes[0].encoder = LaneEncoder::Nvenc { gpu: 5 };
        assert!(verify(&rig, &host, &a).is_err());
        // More NVENC lanes than the budget are refused.
        let mut a = check(&rig, &host).unwrap();
        a.lanes[8].encoder = LaneEncoder::Nvenc { gpu: 0 };
        assert!(verify(&rig, &host, &a).is_err());
    }

    #[test]
    fn exact_equality_passes_despite_binary_rounding() {
        // 1.3 * 180 is 234.00000000000003 in binary floating point.
        assert!(check(&rig(6), &cpu_host(Codec::H265, 234.0)).is_ok());
        assert!(check(&rig(6), &cpu_host(Codec::H265, 233.9)).is_err());
        // A NaN capacity refuses instead of passing.
        assert!(check(&rig(1), &cpu_host(Codec::H265, f64::NAN)).is_err());
    }

    #[test]
    fn resolve_host_applies_the_encoder_setting() {
        let mut config = EncoderConfig::provisional_dev_host();
        config.validate().unwrap();
        let missing = NvencProbe::Unavailable { reason: "Cannot load libnvidia-encode.so.1".into() };
        let two_gpus = NvencProbe::Usable { gpus: vec![0, 1] };

        // auto: the missing library means budget 0, never a startup failure.
        let host = resolve_host(&config, &missing).unwrap();
        assert_eq!((host.encoder, host.nvenc.clone()), (EncoderSetting::Auto, None));
        assert!(check(&rig(6), &host).unwrap().lanes.iter().all(|l| l.encoder == LaneEncoder::Cpu));
        assert!(check(&rig(12), &host).is_err());
        // auto with NVENC.
        let host = resolve_host(&config, &two_gpus).unwrap();
        let nvenc = host.nvenc.clone().unwrap();
        assert_eq!(
            (nvenc.usable_gpus, nvenc.session_budget, nvenc.leaked_sessions),
            (vec![0, 1], 7, 0)
        );
        assert!(check(&rig(12), &host).is_ok(), "7 NVENC + 5 CPU lanes");
        // auto with a zero budget or with mp4v is CPU-only.
        config.nvenc_session_budget = 0;
        assert_eq!(resolve_host(&config, &two_gpus).unwrap().nvenc, None);
        config.nvenc_session_budget = 7;
        config.codec = Codec::Mp4v;
        assert_eq!(resolve_host(&config, &two_gpus).unwrap().nvenc, None);
        config.codec = Codec::H265;

        // nvenc: the stated startup error.
        config.encoder = EncoderSetting::Nvenc;
        let err = resolve_host(&config, &missing).unwrap_err();
        assert_eq!(
            err.to_string(),
            "encoder=nvenc but NVENC is unavailable: Cannot load libnvidia-encode.so.1"
        );
        assert!(resolve_host(&config, &NvencProbe::NotProbed).is_err());
        assert!(resolve_host(&config, &NvencProbe::Usable { gpus: vec![] }).is_err());
        assert!(resolve_host(&config, &two_gpus).unwrap().nvenc.is_some());
        config.codec = Codec::Mp4v;
        assert!(resolve_host(&config, &two_gpus).unwrap_err().to_string().contains("mp4v"));
        config.codec = Codec::H264;
        config.nvenc_session_budget = 0;
        assert!(resolve_host(&config, &two_gpus).is_err());

        // cpu: no NVENC whatever the probe says.
        config.encoder = EncoderSetting::Cpu;
        assert_eq!(resolve_host(&config, &two_gpus).unwrap().nvenc, None);
    }

    #[test]
    fn config_validation_names_the_key() {
        let mut config = EncoderConfig::provisional_dev_host();
        config.headroom = 0.9;
        assert!(config.validate().unwrap_err().starts_with("encoder.headroom"));
        config.headroom = 1.3;
        config.cpu_capacity_fps.h264 = f64::NAN;
        assert!(config.validate().unwrap_err().starts_with("encoder.cpu_capacity_fps.h264"));
    }

    #[test]
    fn encoder_names() {
        assert_eq!(Codec::ALL.map(cpu_encoder_name), ["libx265", "libx264", "mpeg4"]);
        assert_eq!(
            Codec::ALL.map(nvenc_encoder_name),
            [Some("hevc_nvenc"), Some("h264_nvenc"), None]
        );
    }

    #[test]
    fn error_texts() {
        let e = CapacityError::NvencUnavailable { reason: "Cannot load libnvidia-encode.so.1".into() };
        assert_eq!(
            e.to_string(),
            "encoder=nvenc but NVENC is unavailable: Cannot load libnvidia-encode.so.1"
        );
        let e = CapacityError::Exceeded { message: "Encoder capacity exceeded: ...".into() };
        assert_eq!(e.to_string(), "Encoder capacity exceeded: ...");
    }
}
