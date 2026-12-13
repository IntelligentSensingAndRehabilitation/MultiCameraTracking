//! `spin_real::GatedSpin` and the `rs_engine` commands on `ScriptedSpin`
//! (no SDK, no hardware): the pre-Init gate, the found-state check, the
//! snapshot before first writes, the restore before `DeInit`, and the real
//! engine driven through `session`.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::console::CaptureConsole;
use acquisition_core::engine::{EngineOptions, NoMonitors, SpinFactory};
use acquisition_core::scripted::{RigSpec, ScriptedRig, ScriptedSpin};
use acquisition_hw::session::{self, EngineSetup, NullSinks, Session, StopWatch};
use acquisition_hw::spin_real::{
    h2_safe_errors, read_named, AccessRule, GateConfig, GatedSpin, HostEvidence, InitGate,
    PacketSizeChange,
};
use acquisition_hw::write_log::WriteLog;
use serde_json::{json, Value};
use spin_api::{
    Discover, Node, NodeMap, NodeMapKind, NodeValue, PolicyOp, RawCamera, SpinApi, SpinError,
};

const A: &str = "24000001";
const B: &str = "24000002";

/// The nodes whose values are compared before and after a run.
const WATCHED: [&str; 12] = [
    "ExposureAuto", "ExposureTime", "GainAuto", "GevSCPD", "ReverseX", "ReverseY",
    "BinningHorizontal", "BinningVertical", "TriggerSelector", "TriggerMode", "ChunkModeActive",
    "LineSelector",
];

fn rig() -> ScriptedRig {
    let camera = |serial: &str, offset: i64| {
        json!({"serial": serial, "sensor": {"width": 128, "height": 96},
               "timestamp_offset_ns": offset, "ptp_offsets_ns": [10, 20],
               "temperatures_c": [40.0, 41.5]})
    };
    let spec = RigSpec::from_json(&json!({
        "pacing": {"mode": "realtime", "rate_hz": 100.0},
        "cameras": [camera(B, 1000), camera(A, 0)],
    }))
    .expect("the rig spec parses");
    ScriptedRig::new(&spec).expect("the rig builds")
}

#[derive(Default)]
struct CountingHost {
    calls: AtomicUsize,
    fail: AtomicBool,
}

impl HostEvidence for CountingHost {
    fn check(&self) -> Result<(), String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail.load(Ordering::SeqCst) {
            Err("the camera NIC enp6s0 receives 2000000 B/s".to_owned())
        } else {
            Ok(())
        }
    }
}

fn permissive(allowlist: &[&str]) -> GateConfig {
    GateConfig {
        access: AccessRule::IfPresent,
        packet_size_change: PacketSizeChange::Serials(allowlist.iter().map(|s| (*s).to_owned()).collect()),
        ptp_gate_open: true,
        settings_dump: true,
        evidence_ttl: Duration::from_secs(60),
        ..GateConfig::hardware(allowlist.iter().copied())
    }
}

/// The watched camera nodes of `serial`, read through an ungated handle.
fn watched(rig: &ScriptedRig, serial: &str) -> Vec<(String, Option<NodeValue>)> {
    let spin = rig.system();
    let mut camera = spin
        .camera_by_serial(Discover::PYSPIN_SYSTEM, serial)
        .unwrap()
        .expect("the camera is visible");
    camera.init().unwrap();
    let values = {
        let map = camera.node_map(NodeMapKind::Camera).unwrap();
        WATCHED.iter().map(|name| ((*name).to_owned(), read_named(&map, name))).collect()
    };
    camera.deinit().unwrap();
    drop(camera);
    spin.release_instance().unwrap();
    values
}

fn found_state(rig: &ScriptedRig, serial: &str) -> (Option<i64>, Option<bool>) {
    let spin = rig.system();
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, serial).unwrap().unwrap();
    camera.init().unwrap();
    let found = {
        let map = camera.node_map(NodeMapKind::Camera).unwrap();
        (
            read_named(&map, "GevSCPSPacketSize").and_then(|v| v.as_int()),
            read_named(&map, "GevIEEE1588").and_then(|v| v.as_bool()),
        )
    };
    camera.deinit().unwrap();
    found
}

fn init_refusal(result: Result<(), SpinError>) -> String {
    match result {
        Err(SpinError::PolicyDenied { op: PolicyOp::Init, reason, .. }) => reason,
        other => panic!("expected a refused Init, got {other:?}"),
    }
}

#[test]
fn the_pre_init_gate_refuses_before_the_sdk_is_touched() {
    let rig = rig();
    let host = Arc::new(CountingHost::default());
    let gate = InitGate::new(permissive(&[A]), host.clone(), None);
    let spin = GatedSpin::new(rig.system(), Arc::clone(&gate));

    // Not allowlisted: refused without asking the host, and never initialised.
    let mut other = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, B).unwrap().unwrap();
    let reason = init_refusal(other.init());
    assert!(reason.contains("not in the allowlist"), "{reason}");
    assert!(!other.is_initialized().unwrap());
    assert_eq!(host.calls.load(Ordering::SeqCst), 0);

    // Allowlisted, but the host evidence fails.
    host.fail.store(true, Ordering::SeqCst);
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
    let reason = init_refusal(camera.init());
    assert!(reason.contains("2000000 B/s"), "{reason}");
    assert!(!camera.is_initialized().unwrap());
    assert!(gate.inits().is_empty());

    // Evidence passes: Init goes through, and a positive result is reused
    // within its validity.
    host.fail.store(false, Ordering::SeqCst);
    camera.init().unwrap();
    assert!(camera.is_initialized().unwrap());
    let calls = host.calls.load(Ordering::SeqCst);
    camera.deinit().unwrap();
    camera.init().unwrap();
    assert_eq!(host.calls.load(Ordering::SeqCst), calls, "evidence is cached for its TTL");
    camera.deinit().unwrap();
    assert_eq!(gate.inits(), [A, A]);
    assert_eq!(gate.released(), BTreeSet::from([A.to_owned()]));
    // Cameras handed out by an interface are gated as well.
    let interfaces = spin.interfaces().unwrap();
    let mut through_interface = interfaces
        .iter()
        .flat_map(|i| spin_api::InterfaceOps::cameras(i, Discover::PYSPIN_INTERFACE).unwrap())
        .collect::<Vec<_>>();
    assert!(!through_interface.is_empty());
    let refused = through_interface.iter_mut().filter_map(|c| c.init().err()).count();
    assert!(refused >= 1, "the camera outside the allowlist is refused through the interface too");
    for camera in &mut through_interface {
        if camera.is_initialized().unwrap() {
            camera.deinit().unwrap();
        }
    }
}

#[test]
fn the_found_state_check_releases_the_camera_without_a_write() {
    let rig = rig();
    let (packet_size, ptp) = found_state(&rig, A);
    let strict = GateConfig {
        access: AccessRule::IfPresent,
        restore: false,
        ..GateConfig::hardware([A])
    };
    let gate = InitGate::new(strict, Arc::new(CountingHost::default()), None);
    let spin = GatedSpin::new(rig.system(), Arc::clone(&gate));
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
    let result = camera.init();
    let acceptable = packet_size == Some(9000) && ptp == Some(true);
    assert_eq!(result.is_ok(), acceptable, "found {packet_size:?} / {ptp:?}: {result:?}");
    let report = gate.report();
    assert_eq!(report["found_state"][A]["accepted"], acceptable);
    assert_eq!(report["found_state"][A]["GevSCPSPacketSize"], json!(packet_size));
    if acceptable {
        camera.deinit().unwrap();
    } else {
        let reason = init_refusal(result);
        assert!(reason.starts_with("found-state check:"), "{reason}");
        assert!(!camera.is_initialized().unwrap(), "the control channel was given back");
    }

    // The allocation may accept what was found.
    let gate = InitGate::new(permissive(&[A]), Arc::new(CountingHost::default()), None);
    let spin = GatedSpin::new(rig.system(), gate);
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
    camera.init().unwrap();
    camera.deinit().unwrap();
}

#[test]
fn a_required_access_status_that_cannot_be_read_refuses() {
    let rig = rig();
    let has_node = {
        let spin = rig.system();
        let camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
        let map = camera.node_map(NodeMapKind::TlDevice).unwrap();
        read_named(&map, "DeviceAccessStatus")
    };
    let config = GateConfig { access: AccessRule::Required, ..permissive(&[A]) };
    let spin = GatedSpin::new(rig.system(), InitGate::new(config, Arc::new(CountingHost::default()), None));
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
    let result = camera.init();
    if has_node == Some(NodeValue::from("ReadWrite")) {
        result.unwrap();
        camera.deinit().unwrap();
    } else {
        assert!(init_refusal(result).contains("DeviceAccessStatus"));
        assert!(!camera.is_initialized().unwrap());
    }
}

#[test]
fn h2_samples_need_no_init() {
    let rig = rig();
    let spin = rig.system();
    let samples = h2_safe_errors(&spin, A).unwrap();
    let cases: Vec<&str> = samples.iter().map(|s| s.case).collect();
    assert_eq!(
        cases,
        [
            "camera_nodemap_before_init", "begin_acquisition_before_init",
            "end_acquisition_before_init", "get_next_image_before_init",
            "unknown_tl_device_node", "unknown_serial",
        ]
    );
    let by_case = |case: &str| samples.iter().find(|s| s.case == case).unwrap();
    assert!(by_case("unknown_tl_device_node").python_type.is_none(), "GetNode returns None");
    assert!(by_case("unknown_serial").python_type.is_none());
    for sample in &samples {
        if sample.python_type == Some("SpinnakerException") {
            let (code, text) = (sample.code.unwrap(), sample.text.as_deref().unwrap());
            assert!(text.starts_with("Spinnaker: ") && text.ends_with(&format!(" [{code}]")), "{text}");
        }
    }
    let camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
    assert!(!camera.is_initialized().unwrap());
    assert!(matches!(h2_safe_errors(&spin, "999"), Err(SpinError::Camera(_))));
}

/// Configure, `validate-sync`, a recorded trial and `close` on the real
/// engine over the gated backend; then every found value is back.
#[test]
fn the_engine_runs_on_the_gated_backend_and_leaves_the_cameras_as_found() {
    let rig = rig();
    let before: Vec<_> = [A, B].iter().map(|s| watched(&rig, s)).collect();
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("two_cam.yaml");
    std::fs::write(
        &config,
        "meta-info: {setup: synthetic, note: wp60}\n\
         acquisition-type: max_frames\n\
         acquisition-settings: {exposure_time: 15000, frame_rate: 30, chunk_data: [], video_segment_len: 0}\n\
         gpio-settings: {line0: 'Off', line2: 'Off', line3: 'Off'}\n\
         camera-info:\n  24000001: {lens_info: synthetic}\n  24000002: {lens_info: synthetic}\n",
    )
    .unwrap();

    let log = WriteLog::in_memory();
    let host = Arc::new(CountingHost::default());
    let gate = InitGate::new(permissive(&[A, B]), host.clone(), Some(Arc::clone(&log)));
    let factory: SpinFactory<GatedSpin<ScriptedSpin>> = {
        let (rig, gate) = (rig.clone(), Arc::clone(&gate));
        Arc::new(move || Ok(GatedSpin::new(rig.system(), Arc::clone(&gate))))
    };
    let console = Arc::new(CaptureConsole::new());
    let setup = EngineSetup {
        sinks: Arc::new(NullSinks),
        encoder_host: session::null_host(),
        console: console.clone(),
        monitors: Some(Arc::new(NoMonitors)),
        clock: None,
        options: EngineOptions::default(),
        row_stop: None,
        meter: None,
    };
    let Session { engine, bus } =
        session::build_engine(factory, Some(Arc::clone(rig.policy())), setup).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let watch = {
        let stop = Arc::clone(&stop);
        StopWatch::spawn(&engine, move || stop.load(Ordering::Acquire))
    };

    let mut out = Vec::new();
    let status = session::configure(&engine, &config, Some(&log), &mut out).unwrap();
    assert_eq!(status.iter().map(|s| s.serial_number.as_str()).collect::<Vec<_>>(), [A, B]);
    assert!(host.calls.load(Ordering::SeqCst) >= 1, "the pre-Init gate asked for host evidence");
    assert_eq!(gate.inits().iter().collect::<BTreeSet<_>>().len(), 2);

    let validation = session::validate_sync(&engine, 12, 5.0, Some(&log), &mut out).unwrap();
    assert_eq!(validation.n_frames, 12);

    let base = dir.path().join("rec");
    let outcome = session::record(&engine, &base, 12, None, Some(&log)).unwrap();
    assert!(outcome.failure.is_none(), "{:?}", outcome.failure);
    assert_eq!(outcome.records.len(), 1);
    assert_eq!(outcome.cam_serials.len(), 2);
    let sidecars: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .collect();
    assert_eq!(sidecars.len(), 1, "one sidecar JSON for the trial");

    drop(watch);
    session::close(&engine, Some(&log)).unwrap();
    assert!(engine.needs_restart_reason().is_none());
    drop(engine);

    // What the scripts print.
    let text = String::from_utf8(out).unwrap();
    assert!(text.starts_with(&format!("Configuring cameras from {}\n", config.display())), "{text}");
    assert!(text.contains("Running sync validation (12 frames)...\n\n{\n  \"passed\": "), "{text}");
    assert!(text.contains("\"n_frames\": 12,"), "{text}");
    assert!(text.contains("PASSED: Sync quality is good") || text.contains("FAILED: "), "{text}");
    assert!(bus.statuses().iter().any(|s| s == "Recording"));
    assert_eq!(bus.statuses().last().map(String::as_str), Some("Idle"));

    // The gate's report: found state, restore, release, dumps.
    let report = gate.report();
    assert_eq!(report["released"], true, "{report:#}");
    assert!(gate.unrestored().is_empty());
    for serial in [A, B] {
        let restore = &report["restore"][serial];
        assert_eq!(restore["ok"], true, "{restore:#}");
        let steps = restore["steps"].as_array().unwrap();
        let actions: Vec<&str> = steps.iter().map(|s| s["action"].as_str().unwrap()).collect();
        assert_eq!(actions.last(), Some(&"release"));
        let position = |action: &str, node: &str| {
            steps.iter().position(|s| s["action"] == action && s["node"] == node)
        };
        let trigger_off = position("trigger_off", "TriggerMode").expect("TriggerMode = Off first");
        let exposure = position("restore", "ExposureTime").expect("ExposureTime is restored");
        let trigger_back = position("restore", "TriggerMode").expect("the found TriggerMode last");
        let selector = position("restore_selector", "TriggerSelector").expect("the selector's found value");
        assert!(trigger_off < exposure && exposure < trigger_back && trigger_back < selector, "{actions:?}");
        for step in steps.iter().filter(|s| s["action"] == "restore" || s["action"] == "restore_selector") {
            assert!(step.get("read_back").is_some(), "{step}");
        }
        for excluded in ["GevSCPSPacketSize", "GevIEEE1588"] {
            assert!(steps.iter().all(|s| s["node"] != excluded), "{excluded} is never restored");
        }
        for label in ["after_configure", "after_run"] {
            let dump = &report["settings_dump"]["dumps"][label][serial];
            assert_eq!(dump["camera"]["GevSCPSPacketSize"], 9000, "{label}");
            assert!(dump["tl_stream"].is_object() && dump["tl_device"].is_object());
        }
        assert_eq!(report["settings_dump"]["dumps"]["after_configure"][serial]["camera"]["TriggerMode"], "On");
    }
    for (serial, was) in [A, B].iter().zip(&before) {
        assert_eq!(&watched(&rig, serial), was, "camera {serial} is as it was found");
    }

    // The write log: stream markers, and the restore under its own phase.
    let entries: Vec<Value> = log.entries().iter().map(|e| e.to_json()).collect();
    let markers = |op: &str| entries.iter().filter(|e| e["op"] == op && e["serial"] == A).count();
    assert_eq!(markers("begin_acquisition"), 2, "validate-sync and the recorded trial");
    assert_eq!(markers("end_acquisition"), 2);
    assert!(rig.handle_balance().is_zero(), "{:?}", rig.handle_balance());
}

/// `jumbo_packet: false` (a camera link of MTU 1500) writes 1500, and the
/// release puts the found 9000 back, so the rig's next user sees no change.
#[test]
fn standard_packets_are_used_for_the_run_and_the_found_size_is_restored() {
    let rig = rig();
    {
        let spin = rig.system();
        let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
        camera.init().unwrap();
        {
            let map = camera.node_map(NodeMapKind::Camera).unwrap();
            for (node, value) in
                [("GevSCPSPacketSize", NodeValue::Int(9000)), ("GevIEEE1588", NodeValue::Bool(true))]
            {
                map.node(node).unwrap().unwrap().set_value(&value, true).unwrap();
            }
        }
        camera.deinit().unwrap();
    }
    let before = watched(&rig, A);
    let gate = InitGate::new(
        GateConfig { access: AccessRule::IfPresent, ..GateConfig::hardware([A]) },
        Arc::new(CountingHost::default()),
        None,
    );
    let spin = {
        let (rig, gate) = (rig.clone(), Arc::clone(&gate));
        Arc::new(move || Ok(GatedSpin::new(rig.system(), Arc::clone(&gate)))) as SpinFactory<_>
    };
    let setup = EngineSetup {
        sinks: Arc::new(NullSinks),
        encoder_host: session::null_host(),
        console: Arc::new(CaptureConsole::new()),
        monitors: Some(Arc::new(NoMonitors)),
        clock: None,
        options: EngineOptions { jumbo_packet: false, ..EngineOptions::default() },
        row_stop: None,
        meter: None,
    };
    let Session { engine, .. } = session::build_engine(spin, None, setup).unwrap();
    let config = tempfile::tempdir().unwrap();
    let path = config.path().join("one.yaml");
    std::fs::write(
        &path,
        format!(
            "camera-info:\n  {A}:\n    lens_info: x\nacquisition-type: max_frames\n\
             acquisition-settings:\n  exposure_time: 15000\n  frame_rate: 30\n  chunk_data: []\n  \
             video_segment_len: 0\ngpio-settings:\n  line0: 'Off'\n  line2: 'Off'\n  line3: 'Off'\n"
        ),
    )
    .unwrap();
    session::configure(&engine, &path, None, &mut std::io::sink()).unwrap();
    session::close(&engine, None).unwrap();
    // A restore step exists only for a value the run changed.
    let report = gate.report();
    let steps = report["restore"][A]["steps"].as_array().unwrap();
    let restored = steps.iter().find(|s| s["node"] == "GevSCPSPacketSize").expect("a restore step");
    assert_eq!((&restored["value"], &restored["read_back"]), (&json!(9000), &json!(9000)));
    assert_eq!(report["restore"][A]["ok"], json!(true), "{report}");
    assert_eq!(found_state(&rig, A).0, Some(9000));
    assert_eq!(watched(&rig, A), before);
}
