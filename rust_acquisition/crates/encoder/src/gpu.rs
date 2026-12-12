//! The NVENC startup probe (plan §6.4 "Encoder selection").
//!
//! With `encoder: auto` or `encoder: nvenc` the server probes NVENC once at
//! startup: it loads `libnvidia-encode.so.1`, then opens and closes one
//! encoder context of the selected codec at 2048x1536 on each visible GPU, and
//! logs the result. The GPUs on which that worked are the *usable* GPUs; NVENC
//! lanes are spread over them by [`capacity::check`](crate::capacity::check)
//! (sorted-serial index modulo the number of usable GPUs).
//!
//! * `auto`: a failed probe makes the host CPU-only with a warning. A missing
//!   `libnvidia-encode` is therefore "budget 0", never a startup failure.
//! * `nvenc`: a failed probe is the startup error
//!   `encoder=nvenc but NVENC is unavailable: {reason}`.
//! * `cpu`: no probe.
//!
//! [`startup`] is the one call the server makes: probe, combine with the host
//! config ([`capacity::resolve_host`](crate::capacity::resolve_host)), log.
//!
//! The probe touches the NVIDIA driver only. It never opens a camera, a
//! Spinnaker system or a network interface.
//!
//! **Pending EXT-4:** in the development container the library cannot be
//! loaded (`NVIDIA_DRIVER_CAPABILITIES` lacks `video`), so the probe reports
//! `Cannot load libnvidia-encode.so.1` and every NVENC path downstream of it
//! is exercised only through [`ProbeBackend`] fakes until the container
//! changes.
//!
//! Not built in the first pass (plan §14.3, X4): the GPU quarantine registry.
//! A quarantined GPU would be removed from [`NvencProbe::Usable`] here.

use crate::capacity::{self, CapacityError, EncoderConfig, Host};
use crate::sink::{Codec, EncoderSetting};

/// The library FFmpeg's NVENC encoders load at open.
pub const NVENC_LIBRARY: &str = "libnvidia-encode.so.1";

/// Geometry of the probe context (BFS-PGE-31S4C-C full frame).
pub const PROBE_WIDTH: u32 = 2048;
/// See [`PROBE_WIDTH`].
pub const PROBE_HEIGHT: u32 = 1536;

/// GPU indices the probe tries at most. It stops at the first index that
/// fails, so this only bounds the loop.
pub const MAX_PROBED_GPUS: u32 = 16;

/// What the startup probe found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NvencProbe {
    /// A session opened on each of these GPU indices (ascending, not empty).
    Usable {
        /// NVENC `gpu` indices, as the encoder option counts them.
        gpus: Vec<u32>,
    },
    /// NVENC cannot be used; `reason` is operator-facing.
    Unavailable {
        /// For example `Cannot load libnvidia-encode.so.1`.
        reason: String,
    },
    /// No probe ran (`encoder: cpu`, or a codec without an NVENC encoder).
    NotProbed,
}

impl NvencProbe {
    /// `true` if at least one GPU is usable.
    pub fn is_usable(&self) -> bool {
        matches!(self, Self::Usable { gpus } if !gpus.is_empty())
    }

    /// The usable GPU indices; empty unless [`NvencProbe::Usable`].
    pub fn gpus(&self) -> &[u32] {
        match self {
            Self::Usable { gpus } => gpus,
            Self::Unavailable { .. } | Self::NotProbed => &[],
        }
    }
}

/// What the probe needs from the system. The real implementation is
/// [`SystemProbe`]; tests script it.
pub trait ProbeBackend {
    /// Load the NVENC library, or say why it cannot be loaded.
    fn load_library(&self) -> Result<(), String>;

    /// Open and close one encoder context of `codec` at
    /// [`PROBE_WIDTH`] x [`PROBE_HEIGHT`] on GPU `gpu`.
    fn open_session(&self, codec: Codec, gpu: u32) -> Result<(), String>;
}

/// The probe against the real driver and libavcodec.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemProbe;

impl ProbeBackend for SystemProbe {
    fn load_library(&self) -> Result<(), String> {
        // SAFETY: the name is a valid NUL-terminated string. Loading and
        // unloading the library runs its initialisers and finalisers, as
        // FFmpeg's own dynamic loader does at every NVENC open.
        let loaded = unsafe {
            let handle = libc::dlopen(c"libnvidia-encode.so.1".as_ptr(), libc::RTLD_LAZY);
            if !handle.is_null() {
                libc::dlclose(handle);
            }
            !handle.is_null()
        };
        if loaded {
            Ok(())
        } else {
            Err(format!("Cannot load {NVENC_LIBRARY}"))
        }
    }

    #[cfg(feature = "ffmpeg-nvenc")]
    fn open_session(&self, codec: Codec, gpu: u32) -> Result<(), String> {
        crate::mkv_nvenc::probe_session(codec, gpu, PROBE_WIDTH, PROBE_HEIGHT)
    }

    #[cfg(not(feature = "ffmpeg-nvenc"))]
    fn open_session(&self, _codec: Codec, _gpu: u32) -> Result<(), String> {
        Err("this build has no NVENC support (cargo feature ffmpeg-nvenc is off)".to_owned())
    }
}

/// Run the startup probe for the given settings against the real system.
pub fn probe(setting: EncoderSetting, codec: Codec) -> NvencProbe {
    probe_with(setting, codec, &SystemProbe)
}

/// [`probe`] against any backend.
pub fn probe_with(setting: EncoderSetting, codec: Codec, backend: &dyn ProbeBackend) -> NvencProbe {
    if matches!(setting, EncoderSetting::Cpu | EncoderSetting::Vaapi) || !codec.nvenc_capable() {
        return NvencProbe::NotProbed;
    }
    if let Err(reason) = backend.load_library() {
        return NvencProbe::Unavailable { reason };
    }
    let mut gpus = Vec::new();
    let mut first_error = None;
    for gpu in 0..MAX_PROBED_GPUS {
        match backend.open_session(codec, gpu) {
            Ok(()) => gpus.push(gpu),
            Err(reason) => {
                // GPU indices are dense: the first failure ends the list.
                first_error = Some(reason);
                break;
            }
        }
    }
    if gpus.is_empty() {
        let reason = first_error.unwrap_or_else(|| "no GPU was probed".to_owned());
        return NvencProbe::Unavailable { reason: format!("no usable GPU (GPU 0: {reason})") };
    }
    NvencProbe::Usable { gpus }
}

/// The startup sequence of the server: probe NVENC as the host config asks,
/// then build the [`Host`] the configure-time capacity check uses.
///
/// An `Err` is fatal: the server prints it and exits before binding its port
/// (`encoder=nvenc but NVENC is unavailable: {reason}`).
pub fn startup(config: &EncoderConfig) -> Result<Host, CapacityError> {
    startup_with(config, &SystemProbe)
}

/// [`startup`] against any probe backend.
pub fn startup_with(config: &EncoderConfig, backend: &dyn ProbeBackend) -> Result<Host, CapacityError> {
    let result = probe_with(config.encoder, config.codec, backend);
    match &result {
        NvencProbe::Usable { gpus } => tracing::info!(
            "NVENC probe: {} usable GPU(s) {gpus:?}, session budget {}",
            gpus.len(),
            config.nvenc_session_budget
        ),
        NvencProbe::Unavailable { reason } => tracing::info!("NVENC probe: unavailable ({reason})"),
        NvencProbe::NotProbed => tracing::info!(
            "NVENC probe skipped (encoder: {}, codec: {})",
            config.encoder.as_str(),
            config.codec.as_str()
        ),
    }
    capacity::resolve_host(config, &result)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::capacity::LaneEncoder;

    /// A scripted system: whether the library loads and how many GPUs open.
    struct Fake {
        library: Result<(), String>,
        usable_gpus: u32,
        calls: RefCell<Vec<String>>,
    }

    impl Fake {
        fn new(library_loads: bool, usable_gpus: u32) -> Self {
            let library = if library_loads {
                Ok(())
            } else {
                Err(format!("Cannot load {NVENC_LIBRARY}"))
            };
            Self { library, usable_gpus, calls: RefCell::new(Vec::new()) }
        }
    }

    impl ProbeBackend for Fake {
        fn load_library(&self) -> Result<(), String> {
            self.calls.borrow_mut().push("load".into());
            self.library.clone()
        }

        fn open_session(&self, codec: Codec, gpu: u32) -> Result<(), String> {
            self.calls.borrow_mut().push(format!("open {} gpu {gpu}", codec.as_str()));
            if gpu < self.usable_gpus {
                Ok(())
            } else {
                Err(format!("OpenEncodeSessionEx failed on gpu {gpu}"))
            }
        }
    }

    #[test]
    fn probes_every_gpu_until_the_first_failure() {
        let fake = Fake::new(true, 2);
        let result = probe_with(EncoderSetting::Auto, Codec::H265, &fake);
        assert_eq!(result, NvencProbe::Usable { gpus: vec![0, 1] });
        assert!(result.is_usable());
        assert_eq!(result.gpus(), [0, 1]);
        assert_eq!(
            *fake.calls.borrow(),
            ["load", "open h265 gpu 0", "open h265 gpu 1", "open h265 gpu 2"]
        );
    }

    #[test]
    fn missing_library_is_unavailable_without_opening_anything() {
        let fake = Fake::new(false, 2);
        let result = probe_with(EncoderSetting::Nvenc, Codec::H264, &fake);
        assert_eq!(
            result,
            NvencProbe::Unavailable { reason: "Cannot load libnvidia-encode.so.1".into() }
        );
        assert!(!result.is_usable());
        assert!(result.gpus().is_empty());
        assert_eq!(*fake.calls.borrow(), ["load"]);
    }

    #[test]
    fn no_gpu_opens() {
        let fake = Fake::new(true, 0);
        assert_eq!(
            probe_with(EncoderSetting::Auto, Codec::H265, &fake),
            NvencProbe::Unavailable {
                reason: "no usable GPU (GPU 0: OpenEncodeSessionEx failed on gpu 0)".into()
            }
        );
    }

    #[test]
    fn cpu_setting_and_mp4v_do_not_probe() {
        let fake = Fake::new(true, 2);
        assert_eq!(probe_with(EncoderSetting::Cpu, Codec::H265, &fake), NvencProbe::NotProbed);
        assert_eq!(probe_with(EncoderSetting::Auto, Codec::Mp4v, &fake), NvencProbe::NotProbed);
        assert_eq!(probe_with(EncoderSetting::Nvenc, Codec::Mp4v, &fake), NvencProbe::NotProbed);
        assert!(fake.calls.borrow().is_empty());
    }

    #[test]
    fn startup_auto_falls_back_and_nvenc_fails_with_the_stated_message() {
        let mut config = EncoderConfig::provisional_dev_host();
        let cpu_only_host = Fake::new(false, 0);
        // auto: CPU-only, never a startup failure.
        let host = startup_with(&config, &cpu_only_host).expect("auto never fails at startup");
        assert_eq!(host.nvenc, None);
        // nvenc: the server exits with this text.
        config.encoder = EncoderSetting::Nvenc;
        let err = startup_with(&config, &cpu_only_host).unwrap_err();
        assert_eq!(
            err.to_string(),
            "encoder=nvenc but NVENC is unavailable: Cannot load libnvidia-encode.so.1"
        );
        // nvenc on an NVENC host.
        let host = startup_with(&config, &Fake::new(true, 2)).unwrap();
        assert_eq!(host.nvenc.unwrap().usable_gpus, [0, 1]);
        // cpu: no probe at all.
        config.encoder = EncoderSetting::Cpu;
        let fake = Fake::new(true, 2);
        assert_eq!(startup_with(&config, &fake).unwrap().nvenc, None);
        assert!(fake.calls.borrow().is_empty());
    }

    /// The real probe on this machine. Where NVENC cannot load (the
    /// development container before EXT-4, or any CPU-only host), `auto` must
    /// fall back to the CPU encoder and `nvenc` must fail with the stated
    /// message. Where it loads, both settings must yield NVENC lanes.
    #[test]
    fn real_probe_is_consistent_with_this_host() {
        let mut config = EncoderConfig::provisional_dev_host();
        let result = probe(EncoderSetting::Auto, Codec::H265);
        let auto_host = startup(&config).expect("auto never fails at startup");
        config.encoder = EncoderSetting::Nvenc;
        let forced = startup(&config);
        let rig = capacity::Rig {
            cameras: vec![capacity::CameraDemand {
                serial: "1".into(),
                fps: 30.0,
                width: PROBE_WIDTH,
                height: PROBE_HEIGHT,
            }],
        };
        let lane = capacity::check(&rig, &auto_host).unwrap().lanes[0].encoder;
        match result {
            NvencProbe::Usable { gpus } => {
                println!("NVENC probe: usable GPUs {gpus:?}");
                assert_eq!(lane, LaneEncoder::Nvenc { gpu: gpus[0] });
                assert!(forced.is_ok());
            }
            NvencProbe::Unavailable { reason } => {
                println!("NVENC probe: unavailable ({reason}); NVENC tests are pending EXT-4");
                assert_eq!(lane, LaneEncoder::Cpu);
                assert_eq!(
                    forced.unwrap_err().to_string(),
                    format!("encoder=nvenc but NVENC is unavailable: {reason}")
                );
            }
            NvencProbe::NotProbed => panic!("auto with h265 must probe"),
        }
    }
}
