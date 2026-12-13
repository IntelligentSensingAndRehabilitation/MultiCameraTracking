//! Opening the recording encoders of a host: probe, capacity, lane factory.
//! Shared by `mct-acq` and `rs_engine`, so that both choose encoders alike.

use crate::capacity::{resolve_host, EncoderConfig, Host};
use crate::gpu::NvencProbe;
use crate::mkv_nvenc::{probe_session, probe_vaapi, LibavSinkConfig, LibavSinkFactory};
use crate::session_pool::SessionPool;
use crate::sink::EncoderSetting;

/// The opened encoders of a host.
pub struct Recording {
    /// Opens one lane per camera at configure.
    pub sinks: LibavSinkFactory,
    /// What configure's capacity check compares the rig with.
    pub host: Host,
    /// The NVENC sessions of `sinks`.
    pub pool: SessionPool,
}

/// Probe the encoder `config` asks for and build its lane factory.
/// `settings.setting` is set from `config`.
///
/// # Errors
///
/// `nvenc` or `vaapi` was asked for and cannot be used, or cannot encode the
/// codec. `auto` falls back to the CPU instead.
pub fn open(config: &EncoderConfig, mut settings: LibavSinkConfig) -> Result<Recording, String> {
    let probe = if matches!(config.encoder, EncoderSetting::Cpu | EncoderSetting::Vaapi)
        || !config.codec.nvenc_capable()
    {
        NvencProbe::NotProbed
    } else {
        let mut reasons = Vec::new();
        let gpus: Vec<u32> = (0..2)
            .filter(|gpu| match probe_session(config.codec, *gpu, 2048, 1536) {
                Ok(()) => true,
                Err(reason) => {
                    reasons.push(reason);
                    false
                }
            })
            .collect();
        if gpus.is_empty() {
            NvencProbe::Unavailable { reason: reasons.join("; ") }
        } else {
            NvencProbe::Usable { gpus }
        }
    };
    let host = resolve_host(config, &probe).map_err(|e| e.to_string())?;
    if config.encoder == EncoderSetting::Vaapi {
        probe_vaapi(config.codec, &settings.vaapi)
            .map_err(|e| format!("encoder=vaapi but VAAPI is unavailable: {e}"))?;
    }
    settings.setting = config.encoder;
    let pool = SessionPool::new(config.nvenc_session_budget);
    Ok(Recording { sinks: LibavSinkFactory::new(settings, pool.clone()), host, pool })
}
