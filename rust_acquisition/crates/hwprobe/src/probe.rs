//! The real SDK path of `hwprobe probe` (feature `link-spinnaker`).
//!
//! What this module does to the camera network, in full:
//!
//! 1. one `spinSystemGetCamerasEx(h, 1, 1, list)` (the PySpin
//!    `GetCameras()` defaults: a GigE discovery broadcast);
//! 2. reads of information nodes of each camera's **TL-device** nodemap;
//! 3. `spinSystemGetInterfaces`, reads of information nodes of each
//!    interface's TL nodemap, and one **non-updating**
//!    `spinInterfaceGetCamerasEx(h, 0, list)` per interface to learn which
//!    interface holds which serial.
//!
//! It never calls `Init`, never obtains the camera or TL-stream nodemap, and
//! never writes a node or executes a command in any nodemap. The policy is
//! the test policy with an **empty allowlist**, whatever the environment
//! says, so the wrapper would refuse `Init` on every camera even if this code
//! asked for it; every wrapper event is recorded in the report.
//!
//! **What the SDK does underneath (H0 capture, 2026-12-09).** "No node write"
//! is a statement about this process's API calls, not about the wire. During
//! the updating enumeration `libSpinnaker` itself, for every GigE camera whose
//! CCP register reads 0, sends GVCP `WRITEREG`: CCP (0x0a00) = 2, stream
//! destination address/port (0x0d18, 0x0d00) = this host, three packet-size
//! writes with the fire-test-packet bit (0x0d04; the last one restores the
//! value read before), CCP = 0. PySpin's `GetCameras(True, True)` produces the
//! identical sequence. Nothing in this crate or in the wrapper can suppress
//! it; see `/data/rust_acq_tests/probe/H0_REPORT.md`.

use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use spin_api::policy::{SafetyPolicy, TestGrants};
use spin_api::{Discover, InterfaceOps, NodeMapKind, RawCamera};
use spinnaker::system::sdk::Sdk;
use spinnaker::system::{EventSink, System, WrapperEvent, ENV_NO_HW};

use crate::nodes::{read_nodes, IFACE_TL_NODES, TL_DEVICE_NODES};
use crate::report::{
    assign_interfaces, utc_iso, CameraRecord, EventSummary, InterfaceRecord, LoggedEvent,
    PolicyInfo, ProbeReport, SCHEMA,
};

/// Refuse to run in a context that must not open the Spinnaker system.
fn check_environment() -> Result<(), String> {
    let var = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_owned());
    if var(ENV_NO_HW).as_deref() == Some("1") {
        return Err(format!(
            "{ENV_NO_HW}=1: this context must not touch hardware. The sanctioned H0 run sets \
             {ENV_NO_HW}=0 explicitly."
        ));
    }
    if var("MCT_PRODUCTION").as_deref() == Some("1") {
        return Err("MCT_PRODUCTION=1: hwprobe runs under the test policy only".to_owned());
    }
    Ok(())
}

/// Cameras, interfaces and non-fatal errors of one enumeration.
type Enumerated = (Vec<CameraRecord>, Vec<InterfaceRecord>, Vec<String>);

fn enumerate(system: &System) -> Result<Enumerated, String> {
    let mut errors = Vec::new();

    let mut cameras = Vec::new();
    {
        let list = system
            .camera_list(Discover::PYSPIN_SYSTEM)
            .map_err(|e| format!("spinSystemGetCamerasEx(1, 1) failed: {e}"))?;
        let count = list.len().map_err(|e| format!("camera list size: {e}"))?;
        for index in 0..count {
            let camera = match list.get(index) {
                Ok(camera) => camera,
                Err(e) => {
                    errors.push(format!("camera {index}: {e}"));
                    continue;
                }
            };
            let initialized = camera.is_initialized().ok();
            match camera.node_map(NodeMapKind::TlDevice) {
                Ok(map) => {
                    let reads = read_nodes(&map, TL_DEVICE_NODES);
                    cameras.push(CameraRecord::from_tl_device(reads, initialized));
                }
                Err(e) => errors.push(format!("camera {index}: TL-device nodemap: {e}")),
            }
        }
    }

    let mut interfaces = Vec::new();
    {
        let list =
            system.interface_list().map_err(|e| format!("spinSystemGetInterfaces failed: {e}"))?;
        let count = list.len().map_err(|e| format!("interface list size: {e}"))?;
        for index in 0..count {
            let interface = match list.get(index) {
                Ok(interface) => interface,
                Err(e) => {
                    errors.push(format!("interface {index}: {e}"));
                    continue;
                }
            };
            let reads = match interface.tl_node_map() {
                Ok(map) => read_nodes(&map, IFACE_TL_NODES),
                Err(e) => {
                    errors.push(format!("interface {index}: TL nodemap: {e}"));
                    Default::default()
                }
            };
            // Non-updating: lists what the system discovery above found.
            let serials = match interface.camera_list(Discover::interface(false)) {
                Ok(cams) => match cams.to_vec() {
                    Ok(cams) => {
                        cams.iter().filter_map(|c| c.serial().map(str::to_owned)).collect()
                    }
                    Err(e) => {
                        errors.push(format!("interface {index}: camera list: {e}"));
                        Vec::new()
                    }
                },
                Err(e) => {
                    errors.push(format!("interface {index}: spinInterfaceGetCamerasEx(0): {e}"));
                    Vec::new()
                }
            };
            interfaces.push(InterfaceRecord::new(index, reads, serials));
        }
    }

    assign_interfaces(&mut cameras, &interfaces);
    Ok((cameras, interfaces, errors))
}

/// Run one probe.
pub fn run() -> Result<ProbeReport, String> {
    check_environment()?;

    let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let clock = Instant::now();

    // Empty allowlist, on purpose and independent of MCT_HW_ALLOWLIST.
    let policy = SafetyPolicy::test(TestGrants::default()).map_err(|e| e.to_string())?;
    let policy_info = PolicyInfo {
        mode: policy.mode().as_str().to_owned(),
        allowlist: policy.grants().allowlist.iter().cloned().collect(),
    };

    let log: Arc<Mutex<Vec<WrapperEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let sink: EventSink = {
        let log = Arc::clone(&log);
        Arc::new(move |event: &WrapperEvent| {
            log.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(event.clone());
        })
    };

    let system = System::open_with(Sdk::real(), Arc::new(policy), Some(sink))
        .map_err(|e| format!("spinSystemGetInstance failed: {e}"))?;
    let library_version = system.library_version().ok().map(|v| v.to_string());

    // Every list, interface and camera handle is dropped inside `enumerate`.
    let enumerated = enumerate(&system);
    let release_instance = match system.release_instance() {
        Ok(()) => "ok".to_owned(),
        Err(e) => e.to_string(),
    };
    drop(system);
    let (cameras, interfaces, errors) = enumerated?;

    let events: Vec<LoggedEvent> = log
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .iter()
        .enumerate()
        .map(|(seq, event)| LoggedEvent::new(seq, event))
        .collect();

    Ok(ProbeReport {
        schema: SCHEMA,
        stack: "rust",
        tool: format!("hwprobe {}", env!("CARGO_PKG_VERSION")),
        started_utc: utc_iso(started),
        duration_ms: u64::try_from(clock.elapsed().as_millis()).unwrap_or(u64::MAX),
        library_version,
        policy: policy_info,
        enumeration: spin_api::discovery::event_text(Discover::PYSPIN_SYSTEM),
        camera_count: cameras.len(),
        cameras,
        interfaces,
        summary: EventSummary::from_events(&events),
        events,
        release_instance,
        errors,
    })
}
