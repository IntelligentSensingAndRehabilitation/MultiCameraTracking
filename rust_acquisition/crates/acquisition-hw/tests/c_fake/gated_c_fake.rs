//! `spin_real` on the counting C-level fake of `crates/spinnaker` (no SDK, no
//! hardware): the real wrapper `System`, every write through the
//! `SafetyPolicy`, the write log fed by the wrapper's event sink, the
//! pre-Init gate and the leave-as-found restore.
//!
//! A test target of this crate (`[[test]] gated_c_fake` in the manifest, with
//! `spinnaker-sys` as a dev-dependency for the fake's function table).

#[allow(dead_code, unused_imports, clippy::all, clippy::pedantic)]
#[path = "../../../spinnaker/tests/common/mod.rs"]
mod common;

use std::sync::Arc;
use std::time::Duration;

use acquisition_hw::spin_real::{
    self, h2_safe_errors, AccessRule, GateConfig, GatedSpin, InitGate, NoHostEvidence,
    PacketSizeChange,
};
use acquisition_hw::write_log::WriteLog;
use common::fake_sdk::{self, FakeNode, World, RW};
use common::{map_for, one_camera_world, test_policy, SERIAL};
use serde_json::{json, Value};
use spin_api::policy::{SafetyPolicy, TestGrants};
use spin_api::{Discover, Node, NodeMap, NodeMapKind, NodeValue, PolicyOp, RawCamera, SpinApi, SpinError};

/// The one-camera world plus the trigger nodes the restore orders around.
fn world() -> World {
    let mut world = one_camera_world();
    map_for(&mut world, NodeMapKind::Camera, SERIAL)
        .push(FakeNode::enumeration("TriggerSelector", RW, &[("FrameStart", 0), ("AcquisitionStart", 1)], "AcquisitionStart"))
        .push(FakeNode::enumeration("TriggerMode", RW, &[("Off", 0), ("On", 1)], "Off"));
    world
}

fn config(packet_size: bool) -> GateConfig {
    GateConfig {
        access: AccessRule::IfPresent,
        packet_size_change: if packet_size {
            PacketSizeChange::Serials([SERIAL.to_owned()].into())
        } else {
            PacketSizeChange::Never
        },
        ptp_gate_open: true,
        evidence_ttl: Duration::from_secs(60),
        ..GateConfig::hardware([SERIAL])
    }
}

fn policy_with_packet_size() -> Arc<SafetyPolicy> {
    Arc::new(SafetyPolicy::test(TestGrants::allowlist([SERIAL])).unwrap())
}

fn set<M: NodeMap>(map: &M, name: &str, value: NodeValue) -> Result<(), SpinError> {
    map.node(name)?.unwrap_or_else(|| panic!("{name} exists")).set_value(&value, true)
}

#[test]
fn writes_are_logged_snapshotted_and_restored_before_deinit() {
    let session = fake_sdk::session(world());
    let log = WriteLog::in_memory();
    let gate = InitGate::new(config(true), Arc::new(NoHostEvidence), Some(Arc::clone(&log)));
    let system = spin_real::open_with(&fake_sdk::FAKE, policy_with_packet_size(), &log).unwrap();
    let spin = GatedSpin::new(system, Arc::clone(&gate));
    log.set_phase("configure");
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL).unwrap().unwrap();
    camera.init().unwrap();
    {
        let map = camera.node_map(NodeMapKind::Camera).unwrap();
        set(&map, "ExposureTime", NodeValue::Float(8000.0)).unwrap();
        set(&map, "ExposureTime", NodeValue::Float(9000.0)).unwrap();
        set(&map, "ReverseX", NodeValue::Bool(true)).unwrap();
        map.node("TriggerSelector").unwrap().unwrap().from_string("FrameStart").unwrap();
        map.node("TriggerMode").unwrap().unwrap().from_string("On").unwrap();
    }
    let before_restore = session.with(|w| w.writes.len());
    assert_eq!(before_restore, 5, "every engine write reached the C API once");
    camera.deinit().unwrap();
    drop(camera);
    spin.release_instance().unwrap();

    // What the C API saw after the engine's writes: the restore.
    let restored: Vec<(String, String)> = session.with(|w| {
        w.writes[before_restore..].iter().map(|r| (r.node.clone(), r.value.clone())).collect()
    });
    let position = |node: &str| restored.iter().position(|(n, _)| n == node);
    let last = |node: &str| restored.iter().rev().find(|(n, _)| n == node).map(|(_, v)| v.as_str());
    assert_eq!(restored.first().map(|(n, v)| (n.as_str(), v.as_str())), Some(("TriggerMode", "Off")));
    assert!(position("ReverseX") < position("ExposureTime"), "reverse order of first writes: {restored:?}");
    assert_eq!(last("ReverseX"), Some("0"));
    assert!(last("ExposureTime").is_some_and(|v| v.parse::<f64>() == Ok(15000.0)), "{restored:?}");
    assert_eq!(last("TriggerMode"), Some("Off"));
    assert_eq!(last("TriggerSelector"), Some("AcquisitionStart"), "the selector's found value last");
    assert!(restored.iter().all(|(n, _)| n != "GevSCPSPacketSize" && n != "GevIEEE1588"));

    // The report and the write log.
    let report = gate.report();
    assert_eq!(report["restore"][SERIAL]["ok"], true, "{report:#}");
    assert_eq!(report["released"], true);
    assert_eq!(report["found_state"][SERIAL]["GevSCPSPacketSize"], 1400);
    let entries: Vec<Value> = log.entries().iter().map(|e| e.to_json()).collect();
    let phases = |phase: &str| entries.iter().filter(|e| e["phase"] == phase && e["op"] == "write").count();
    assert_eq!(phases("configure"), 5);
    assert_eq!(phases("restore"), restored.len());
    assert_eq!(entries.iter().filter(|e| e["op"] == "init").count(), 1);
    assert!(entries.iter().any(|e| e["op"] == "discover"));
    assert_eq!(
        entries.iter().find(|e| e["op"] == "write").map(|e| (e["target"].clone(), e["value"].clone())),
        Some((json!("ExposureTime"), json!(8000.0)))
    );
    session.assert_clean();
}

#[test]
fn a_camera_found_at_another_packet_size_is_released_without_a_write() {
    let session = fake_sdk::session(world());
    let log = WriteLog::in_memory();
    let gate = InitGate::new(config(false), Arc::new(NoHostEvidence), Some(Arc::clone(&log)));
    let system = spin_real::open_with(&fake_sdk::FAKE, test_policy(&[SERIAL]), &log).unwrap();
    let spin = GatedSpin::new(system, Arc::clone(&gate));
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL).unwrap().unwrap();
    match camera.init() {
        Err(SpinError::PolicyDenied { op: PolicyOp::Init, reason, .. }) => {
            assert!(reason.contains("GevSCPSPacketSize") && reason.contains("1400"), "{reason}");
        }
        other => panic!("expected the found-state refusal, got {other:?}"),
    }
    assert!(!camera.is_initialized().unwrap());
    drop(camera);
    spin.release_instance().unwrap();
    session.with(|w| {
        assert!(w.writes.is_empty() && w.executes.is_empty(), "{:?}", w.writes);
        assert_eq!(w.calls.get("spinCameraInit"), Some(&1));
        assert_eq!(w.calls.get("spinCameraDeInit"), Some(&1));
    });
    assert_eq!(gate.report()["found_state"][SERIAL]["accepted"], false);
    session.assert_clean();
}

#[test]
fn a_camera_outside_the_allowlist_never_reaches_spin_camera_init() {
    let session = fake_sdk::session(world());
    let log = WriteLog::in_memory();
    let gate = InitGate::new(
        GateConfig { access: AccessRule::IfPresent, ..GateConfig::hardware(["1"]) },
        Arc::new(NoHostEvidence),
        Some(Arc::clone(&log)),
    );
    // The policy would allow it; the gate is the stricter layer here.
    let system = spin_real::open_with(&fake_sdk::FAKE, test_policy(&[SERIAL]), &log).unwrap();
    let spin = GatedSpin::new(system, gate);
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL).unwrap().unwrap();
    assert!(matches!(camera.init(), Err(SpinError::PolicyDenied { op: PolicyOp::Init, .. })));
    drop(camera);
    spin.release_instance().unwrap();
    session.with(|w| assert_eq!(w.calls.get("spinCameraInit"), None));
    session.assert_clean();
}

#[test]
fn h2_samples_carry_the_c_error_codes_and_never_init() {
    let session = fake_sdk::session(world());
    let log = WriteLog::in_memory();
    let system = spin_real::open_with(&fake_sdk::FAKE, test_policy(&[SERIAL]), &log).unwrap();
    let samples = h2_safe_errors(&system, SERIAL).unwrap();
    assert_eq!(samples.len(), 6);
    for sample in &samples {
        if let (Some(code), Some(text)) = (sample.code, sample.text.as_deref()) {
            assert!(code < 0, "{sample:?}");
            assert!(text.starts_with("Spinnaker: ") && text.ends_with(&format!(" [{code}]")), "{text}");
        }
    }
    system.release_instance().unwrap();
    session.with(|w| {
        assert_eq!(w.calls.get("spinCameraInit"), None);
        assert!(w.writes.is_empty() && w.executes.is_empty());
    });
    assert_eq!(log.count("write") + log.count("execute") + log.count("init"), 0);
    session.assert_clean();
}

/// The world of [`world`] plus the PTP nodes of the between-run sample.
fn ptp_world(status: &str) -> World {
    let mut world = world();
    map_for(&mut world, NodeMapKind::Camera, SERIAL)
        .push(FakeNode::enumeration("GevIEEE1588Status", fake_sdk::RO, &[("Slave", 0), ("Master", 1)], status))
        .push(FakeNode::command("GevIEEE1588DataSetLatch", fake_sdk::WO))
        .push(FakeNode::int("GevIEEE1588OffsetFromMasterLatched", fake_sdk::RO, -321));
    world
}

/// Hardware 2026-12-09 (BFS-PGE-31S4C 21182016), on the real wrapper:
///
/// * `ActionDeviceKey` is write-only: its write is allowed, recorded under
///   `write_only` and not restored (as `restore.py`);
/// * a camera found with the production keys (`ActionGroupKey` 1,
///   `ActionGroupMask` 1) gets them back: the restore writes them as found,
///   not remapped to the test keys again (`pyspin_guard.restore_scope`).
#[test]
fn action_keys_are_restored_as_found_and_the_write_only_key_is_recorded() {
    let mut world = world();
    map_for(&mut world, NodeMapKind::Camera, SERIAL)
        .push(FakeNode::int("ActionDeviceKey", fake_sdk::WO, 0))
        .push(FakeNode::int("ActionGroupKey", RW, 1))
        .push(FakeNode::int("ActionGroupMask", RW, 1));
    let session = fake_sdk::session(world);
    let log = WriteLog::in_memory();
    let gate = InitGate::new(config(true), Arc::new(NoHostEvidence), Some(Arc::clone(&log)));
    let policy = policy_with_packet_size();
    gate.close_ptp_window_of(Arc::clone(&policy));
    let system = spin_real::open_with(&fake_sdk::FAKE, Arc::clone(&policy), &log).unwrap();
    let spin = GatedSpin::new(system, Arc::clone(&gate));
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL).unwrap().unwrap();
    camera.init().unwrap();
    log.set_phase("configure");
    {
        let map = camera.node_map(NodeMapKind::Camera).unwrap();
        // What configure writes; the test policy remaps all three.
        set(&map, "ActionDeviceKey", NodeValue::Int(0)).unwrap();
        set(&map, "ActionGroupKey", NodeValue::Int(1)).unwrap();
        set(&map, "ActionGroupMask", NodeValue::Int(1)).unwrap();
    }
    let value = |session: &fake_sdk::Session, name: &str| {
        session.with(|w| w.camera_map(SERIAL, NodeMapKind::Camera).get(name).value.clone())
    };
    assert_eq!(value(&session, "ActionDeviceKey"), fake_sdk::Val::Int(0x4D43_5452));
    assert_eq!(value(&session, "ActionGroupKey"), fake_sdk::Val::Int(0x5254));
    assert_eq!(value(&session, "ActionGroupMask"), fake_sdk::Val::Int(0x8000_0000));

    camera.deinit().unwrap();
    assert_eq!(value(&session, "ActionGroupKey"), fake_sdk::Val::Int(1), "the found key is back");
    assert_eq!(value(&session, "ActionGroupMask"), fake_sdk::Val::Int(1), "the found mask is back");
    assert_eq!(value(&session, "ActionDeviceKey"), fake_sdk::Val::Int(0x4D43_5452), "write-only: not restored");
    let report = gate.report();
    let restore = &report["restore"][SERIAL];
    assert_eq!(restore["ok"], true, "{restore}");
    assert_eq!(restore["write_only"], json!(["ActionDeviceKey"]));
    // Outside the restore the remap applies again.
    assert_eq!(
        policy.check_write(
            spin_api::policy::PolicyTarget { kind: NodeMapKind::Camera, serial: Some(SERIAL) },
            "ActionGroupKey",
            &NodeValue::Int(1)
        ),
        Ok(NodeValue::Int(0x5254))
    );
    drop(camera);
    spin.release_instance().unwrap();
    session.assert_clean();
}

/// Plan §9.3 Watchdog (a) on the real wrapper: the PTP status is read behind
/// a latch only inside a sample, the latch is logged under the `watchdog`
/// phase, and a `Master` closes the PTP gate in the gate and in the policy.
#[test]
fn the_ptp_sample_reads_behind_the_latch_and_only_inside_a_sample() {
    let session = fake_sdk::session(ptp_world("Slave"));
    let log = WriteLog::in_memory();
    let gate = InitGate::new(config(true), Arc::new(NoHostEvidence), Some(Arc::clone(&log)));
    let policy = policy_with_packet_size();
    policy.set_ptp_window(true);
    gate.close_ptp_window_of(Arc::clone(&policy));
    let system = spin_real::open_with(&fake_sdk::FAKE, Arc::clone(&policy), &log).unwrap();
    let spin = GatedSpin::new(system, Arc::clone(&gate));
    let mut camera = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL).unwrap().unwrap();
    camera.init().unwrap();
    let latch = |camera: &<GatedSpin<spin_real::System> as SpinApi>::Camera| {
        let map = camera.node_map(NodeMapKind::Camera).unwrap();
        map.node("GevIEEE1588DataSetLatch").unwrap().unwrap().execute().unwrap();
    };

    // Outside a sample (the engine's level-1 latch inside a trial): nothing is added.
    log.set_phase("run");
    latch(&camera);
    assert!(gate.end_ptp_sample().is_empty());

    log.set_phase("watchdog");
    gate.begin_ptp_sample();
    latch(&camera);
    let readings = gate.end_ptp_sample();
    assert_eq!(readings[SERIAL].status.as_deref(), Some("Slave"));
    assert_eq!(readings[SERIAL].offset_ns, Some(-321));
    assert!(gate.ptp_gate_open() && !gate.master_seen());

    // The camera becomes Master: the next sample closes the gate everywhere.
    session.with(|w| {
        let node = w.camera_map(SERIAL, NodeMapKind::Camera).get_mut("GevIEEE1588Status");
        *node = FakeNode::enumeration("GevIEEE1588Status", fake_sdk::RO, &[("Slave", 0), ("Master", 1)], "Master");
    });
    gate.begin_ptp_sample();
    latch(&camera);
    assert_eq!(gate.end_ptp_sample()[SERIAL].status.as_deref(), Some("Master"));
    assert!(gate.master_seen() && !gate.ptp_gate_open());
    assert!(!policy.facts(Some(SERIAL)).ptp_window, "the policy's PTP window was closed");
    assert_eq!(gate.report()["ptp_master_seen"], true);

    camera.deinit().unwrap();
    drop(camera);
    spin.release_instance().unwrap();
    // The write log: three latches, one per phase they ran in; no node write.
    let entries: Vec<Value> = log.entries().iter().map(|e| e.to_json()).collect();
    let latches: Vec<&str> = entries
        .iter()
        .filter(|e| e["target"] == "GevIEEE1588DataSetLatch")
        .map(|e| e["phase"].as_str().unwrap())
        .collect();
    assert_eq!(latches, ["run", "watchdog", "watchdog"], "{entries:?}");
    assert_eq!(entries.iter().filter(|e| e["op"] == "write").count(), 0, "{entries:?}");
    session.assert_clean();
}

/// `rs_engine status` on the real wrapper: Init, status, latch, offset,
/// DeInit per allowlisted camera; a camera that is not there has no reading.
#[test]
fn ptp_status_inits_reads_and_releases() {
    let session = fake_sdk::session(ptp_world("Slave"));
    let log = WriteLog::in_memory();
    let gate = InitGate::new(config(true), Arc::new(NoHostEvidence), Some(Arc::clone(&log)));
    let system = spin_real::open_with(&fake_sdk::FAKE, policy_with_packet_size(), &log).unwrap();
    let spin = GatedSpin::new(system, Arc::clone(&gate));
    let serials = [SERIAL.to_owned(), "99999999".to_owned()].into();
    let (readings, errors) = acquisition_hw::session::ptp_status(&spin, &serials).unwrap();
    spin.release_instance().unwrap();
    assert_eq!(readings[SERIAL].status.as_deref(), Some("Slave"));
    assert_eq!(readings[SERIAL].offset_ns, Some(-321));
    assert_eq!((readings["99999999"].status.clone(), readings["99999999"].offset_ns), (None, None));
    assert!(errors["99999999"].contains("not enumerated"), "{errors:?}");
    assert!(!errors.contains_key(SERIAL), "{errors:?}");
    assert_eq!(session.with(|w| w.writes.len()), 0, "no node was written");
    assert_eq!(session.with(|w| w.count("spinCameraInit")), 1);
    assert_eq!(session.with(|w| w.count("spinCameraDeInit")), 1);
    assert_eq!(gate.report()["released"], true);
    session.assert_clean();
}
