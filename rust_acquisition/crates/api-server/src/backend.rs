//! The acquisition backend of the `mct-acq` binary: which one this build and
//! environment select, and its attachment to the server.
//!
//! | Build | Backend |
//! |---|---|
//! | `link-spinnaker` | the cameras, through [`crate::backend_hw`] |
//! | `test-control` | the scripted rig of `MCT_SCRIPTED_RIG` (a scenario file), or none: `/__test/recorder` installs a mock. Never the cameras. |
//! | neither | none, so the server refuses to start |
//!
//! Every backend goes through [`install`], so the integration test on the
//! scripted rig (`tests/server_boot.rs`) runs the wiring the cameras use.
//!
//! # Settings
//!
//! An invalid value ends the start-up: a recorder must not run with another
//! encoder than the one that was asked for.
//!
//! | Variable | Values | Default |
//! |---|---|---|
//! | `MCT_RECORDING_ENCODER` | `auto` (NVENC, else CPU), `nvenc`, `vaapi`, `cpu` | `auto` |
//! | `MCT_RECORDING_CODEC` | `h265`, `h264`, `mp4v` | `h265` |
//! | `MCT_NVENC_SESSION_BUDGET` | NVENC sessions of this process | 7 |
//! | `MCT_JUMBO_PACKETS` | `0`: 1500-byte stream packets, for a camera link of MTU 1500 | `1` |
//!
//! The `/video_ws` encoder has its own setting, `MCT_PREVIEW_H264_ENCODER`.

use encoder::capacity::EncoderConfig;
use encoder::sink::{Codec, EncoderSetting};

use crate::state::AppState;

/// The settings of the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendSettings {
    /// The recording encoder and codec.
    pub encoder: EncoderConfig,
    /// 9000-byte stream packets.
    pub jumbo_packet: bool,
}

impl BackendSettings {
    /// The settings in `var` (the process environment).
    ///
    /// # Errors
    ///
    /// The variable whose value is invalid, and what it may be.
    pub fn from_vars(var: &dyn Fn(&str) -> Option<String>) -> Result<Self, String> {
        fn parsed<T>(
            var: &dyn Fn(&str) -> Option<String>,
            name: &str,
            default: T,
            parse: impl Fn(&str) -> Option<T>,
            expected: &str,
        ) -> Result<T, String> {
            match var(name).as_deref().map(str::trim) {
                None | Some("") => Ok(default),
                Some(text) => parse(text).ok_or_else(|| format!("{name}={text:?} is not {expected}")),
            }
        }
        let defaults = EncoderConfig::provisional_dev_host();
        Ok(Self {
            encoder: EncoderConfig {
                encoder: parsed(
                    var,
                    "MCT_RECORDING_ENCODER",
                    defaults.encoder,
                    EncoderSetting::parse,
                    "auto, nvenc, vaapi or cpu",
                )?,
                codec: parsed(
                    var,
                    "MCT_RECORDING_CODEC",
                    defaults.codec,
                    Codec::parse,
                    "h265, h264 or mp4v",
                )?,
                nvenc_session_budget: parsed(
                    var,
                    "MCT_NVENC_SESSION_BUDGET",
                    defaults.nvenc_session_budget,
                    |text| text.parse().ok(),
                    "a number of sessions",
                )?,
                ..defaults
            },
            jumbo_packet: parsed(
                var,
                "MCT_JUMBO_PACKETS",
                true,
                |text| match text {
                    "1" => Some(true),
                    "0" => Some(false),
                    _ => None,
                },
                "0 or 1",
            )?,
        })
    }
}

/// Attach the backend of this build. Blocking: it probes the encoder and
/// enumerates the cameras.
///
/// # Errors
///
/// Why there is no backend. The server must not start then: it would accept
/// requests and fail every one that needs a camera.
pub fn attach_from_env(
    state: &AppState,
    var: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    let settings = BackendSettings::from_vars(var)?;
    #[cfg(feature = "test-control")]
    match var("MCT_SCRIPTED_RIG") {
        Some(scenario) => attach_scripted(state, &settings, std::path::Path::new(&scenario))?,
        None => {
            tracing::warn!("test-control build without MCT_SCRIPTED_RIG: no acquisition backend");
            return Ok(());
        }
    }
    #[cfg(all(feature = "link-spinnaker", not(feature = "test-control")))]
    crate::backend_hw::attach_cameras(state, &settings, var)?;
    if !state.recorder().is_attached() {
        return Err(format!(
            "no acquisition backend is attached to this server ({settings:?}). This build has no \
             camera support: rebuild with `cargo build --release -p api-server --features \
             link-spinnaker,ffmpeg-nvenc`"
        ));
    }
    Ok(())
}

/// Build the engine on `spin` with the host's clock, scheduler, memory,
/// network and monitors and the recording encoder of `settings`, and install
/// it as the recorder of `state`.
#[cfg(all(feature = "ffmpeg-nvenc", any(feature = "link-spinnaker", feature = "test-control")))]
pub(crate) fn install<S: spin_api::SpinApi + 'static>(
    state: &AppState,
    settings: &BackendSettings,
    spin: acquisition_core::engine::SpinFactory<S>,
    policy: std::sync::Arc<spin_api::policy::SafetyPolicy>,
) -> Result<(), String> {
    use std::sync::Arc;

    use acquisition_core::engine::{EngineOptions, LiveSchedSource, SysmonMonitors};

    let recording = encoder::recording::open(&settings.encoder, Default::default())?;
    let clock: Arc<dyn acquisition_core::Clock> = Arc::new(acquisition_core::SystemClock);
    crate::engine_bridge::attach(
        state,
        crate::engine_bridge::EngineParts {
            spin,
            console: Arc::new(acquisition_core::console::StdoutConsole),
            sched: Arc::new(LiveSchedSource::new(Arc::clone(&clock))),
            monitors: Arc::new(SysmonMonitors::new(Arc::clone(&clock))),
            clock,
            sinks: Arc::new(recording.sinks),
            encoder_host: recording.host,
            memory: Arc::new(acquisition_core::buffers::ProcMemory::new()),
            net: Arc::new(acquisition_core::maintenance::HostNet),
            policy: Some(policy),
            options: EngineOptions {
                jumbo_packet: settings.jumbo_packet,
                ..EngineOptions::default()
            },
        },
    )
    .map_err(|error| format!("cannot start the engine: {}: {error}", error.exception_type))?;
    tracing::info!(
        "recording encoder: {} {}; stream packets: {}",
        settings.encoder.encoder.as_str(),
        settings.encoder.codec.as_str(),
        if settings.jumbo_packet { "9000 bytes" } else { "1500 bytes" },
    );
    Ok(())
}

/// Without FFmpeg there is no recording encoder.
#[cfg(all(not(feature = "ffmpeg-nvenc"), any(feature = "link-spinnaker", feature = "test-control")))]
pub(crate) fn install<S: spin_api::SpinApi + 'static>(
    _state: &AppState,
    _settings: &BackendSettings,
    _spin: acquisition_core::engine::SpinFactory<S>,
    _policy: std::sync::Arc<spin_api::policy::SafetyPolicy>,
) -> Result<(), String> {
    Err("this build cannot encode video: rebuild with the ffmpeg-nvenc feature".to_owned())
}

#[cfg(feature = "test-control")]
fn attach_scripted(
    state: &AppState,
    settings: &BackendSettings,
    scenario: &std::path::Path,
) -> Result<(), String> {
    use std::sync::Arc;

    use acquisition_core::scripted::{Scenario, ScriptedRig};

    let scenario = Scenario::from_yaml_file(scenario)
        .map_err(|error| format!("MCT_SCRIPTED_RIG={}: {error}", scenario.display()))?;
    let rig = ScriptedRig::new(&scenario.rig).map_err(|error| format!("MCT_SCRIPTED_RIG: {error}"))?;
    let policy = Arc::clone(rig.policy());
    install(state, settings, Arc::new(move || Ok(rig.system())), policy)?;
    state.insert_service(Arc::new(crate::routes::cameras::DestructiveGrant::Simulation));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(vars: &[(&str, &str)]) -> Result<BackendSettings, String> {
        BackendSettings::from_vars(&|name| {
            vars.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned())
        })
    }

    #[test]
    fn settings_come_from_the_environment_and_invalid_ones_are_refused() {
        let defaults = settings(&[]).unwrap();
        assert_eq!(defaults.encoder.encoder, EncoderSetting::Auto);
        assert_eq!(defaults.encoder.codec, Codec::H265);
        assert!(defaults.jumbo_packet);

        let set = settings(&[
            ("MCT_RECORDING_ENCODER", "vaapi"),
            ("MCT_RECORDING_CODEC", "h264"),
            ("MCT_NVENC_SESSION_BUDGET", "12"),
            ("MCT_JUMBO_PACKETS", "0"),
        ])
        .unwrap();
        assert_eq!(set.encoder.encoder, EncoderSetting::Vaapi);
        assert_eq!(set.encoder.codec, Codec::H264);
        assert_eq!(set.encoder.nvenc_session_budget, 12);
        assert!(!set.jumbo_packet);

        for name in [
            "MCT_RECORDING_ENCODER",
            "MCT_RECORDING_CODEC",
            "MCT_NVENC_SESSION_BUDGET",
            "MCT_JUMBO_PACKETS",
        ] {
            let error = settings(&[(name, "libx264")]).unwrap_err();
            assert!(error.contains(name), "{error}");
        }
    }
}
