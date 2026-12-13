//! The Spinnaker backend of `mct-acq` (feature `link-spinnaker`).
//!
//! * `MCT_PRODUCTION=1`: the cameras of the loaded config, as the Python
//!   recorder drives them.
//! * Otherwise (a hardware test): only the cameras of `MCT_HW_ALLOWLIST`
//!   (comma-separated serials), behind the pre-Init gate of `rs_engine`. A
//!   camera another host holds is refused, and so is one found with PTP off
//!   or a packet size other than 9000, because using it would change state
//!   the gate does not put back. Every other setting is restored at release.

use std::sync::Arc;

use acquisition_core::configure::{JUMBO_PACKET_SIZE, STANDARD_PACKET_SIZE};
use acquisition_hw::spin_real::{GateConfig, GatedSpin, InitGate, NoHostEvidence, System};
use health::config::HealthConfig;
use health::host_network::HostRoots;
use health::run::HealthSources;
use spin_api::policy::{PolicyMode, SafetyPolicy, ENV_ALLOWLIST};

use crate::backend::{install, BackendSettings};
use crate::routes::health::HealthService;
use crate::state::AppState;

/// Open the SDK and attach the engine and the health checks to it.
///
/// # Errors
///
/// An invalid or missing allowlist, no usable encoder, or the SDK's error.
pub fn attach_cameras(
    state: &AppState,
    settings: &BackendSettings,
    var: &dyn Fn(&str) -> Option<String>,
) -> Result<(), String> {
    let policy = Arc::new(SafetyPolicy::from_env_with(var).map_err(|error| error.to_string())?);
    let allowlist = policy.grants().allowlist.clone();
    let production = policy.mode() == PolicyMode::Production;
    if !production && allowlist.is_empty() {
        return Err(format!(
            "{ENV_ALLOWLIST} is empty, so no camera may be used. Set it to the serials of this \
             hardware test, or MCT_PRODUCTION=1 on a production host"
        ));
    }
    warn_if_packets_do_not_fit(settings, var("NETWORK_INTERFACE").as_deref());
    let open = {
        let policy = Arc::clone(&policy);
        move || System::open(Arc::clone(&policy))
    };
    if production {
        install(state, settings, Arc::new(open.clone()), policy)?;
    } else {
        tracing::warn!("hardware test: only cameras {allowlist:?} may be used");
        let gate = InitGate::new(GateConfig::hardware(allowlist), Arc::new(NoHostEvidence), None);
        gate.close_ptp_window_of(Arc::clone(&policy));
        let open = open.clone();
        let gated = move || Ok(GatedSpin::new(open()?, Arc::clone(&gate)));
        install(state, settings, Arc::new(gated), policy)?;
    }
    state.insert_service(Arc::new(HealthService::new(
        state,
        HealthConfig::from_process_env(),
        HealthSources::host(HostRoots::default()).with_spin(open),
    )));
    Ok(())
}

/// Stream packets larger than the MTU are lost without an error: the trial
/// starts and no frame arrives.
fn warn_if_packets_do_not_fit(settings: &BackendSettings, interface: Option<&str>) {
    let Some(interface) = interface else { return };
    let mtu = std::fs::read_to_string(format!("/sys/class/net/{interface}/mtu"))
        .ok()
        .and_then(|text| text.trim().parse::<i64>().ok());
    let packets = if settings.jumbo_packet { JUMBO_PACKET_SIZE } else { STANDARD_PACKET_SIZE };
    if mtu.is_some_and(|mtu| mtu < packets) {
        tracing::warn!(
            "{interface} has MTU {mtu:?} but the cameras will send {packets}-byte packets: no \
             frame will arrive. Raise the MTU, or set MCT_JUMBO_PACKETS=0"
        );
    }
}
