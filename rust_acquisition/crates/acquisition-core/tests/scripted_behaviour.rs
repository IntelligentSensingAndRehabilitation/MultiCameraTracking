//! Behaviour of `ScriptedSpin` that the WP20 acceptance row names: discovery
//! with update flags, dead cameras, handle counting, the parity policy, and
//! the pieces of the stream model the engine relies on.
//!
//! The comparison with the Python oracle is `scripted_oracle_replay.rs`; the
//! tests here state the contract directly, through the `spin-api` traits and
//! the real `SimpleCam`.

use std::time::Duration;

use serde_json::{json, Value};

use acquisition_core::scripted::{OpEntry, RigOptions, RigSpec, ScriptedCamera, ScriptedRig, ScriptedSpin};
use spin_api::policy::{Activity, PolicyMode};
use spin_api::simple_cam::SimpleCam;
use spin_api::{
    AccessMode, Discover, GrabTimeout, ImageOps, InterfaceOps, Node, NodeMap, NodeMapKind, NodeValue,
    RawCamera, SimpleCamOps, SpinApi, SpinError, StreamOps,
};

const A: &str = "24000001";
const B: &str = "24000002";
const DEAD: &str = "Spinnaker: Camera is no longer valid. [-1002]";
const SHORT: GrabTimeout = GrabTimeout::After(Duration::from_millis(30));
const LONG: GrabTimeout = GrabTimeout::After(Duration::from_secs(20));

fn camera(serial: &str, extra: Value) -> Value {
    let mut spec = json!({"serial": serial, "sensor": {"width": 128, "height": 96}});
    for (key, value) in extra.as_object().expect("object") {
        spec[key] = value.clone();
    }
    spec
}

fn rig_of(cameras: Vec<Value>) -> ScriptedRig {
    let spec = RigSpec::from_json(&json!({"cameras": cameras})).expect("rig spec");
    let rig = ScriptedRig::with_options(&spec, &RigOptions::unpaced()).expect("rig");
    rig.oplog().set_phase("test#0");
    rig
}

fn two_cameras() -> ScriptedRig {
    rig_of(vec![camera(B, json!({})), camera(A, json!({}))])
}

fn open(system: &ScriptedSpin, serial: &str) -> SimpleCam<ScriptedCamera> {
    let raw = system.camera_by_serial(Discover::PYSPIN_SYSTEM, serial).expect("discovery").expect("present");
    let mut cam = SimpleCam::new(raw);
    cam.init().expect("init");
    cam
}

fn serials(cameras: &[ScriptedCamera]) -> Vec<&str> {
    cameras.iter().map(ScriptedCamera::serial).collect()
}

fn ops(entries: &[OpEntry]) -> Vec<String> {
    entries
        .iter()
        .map(|e| match &e.node {
            Some(node) => format!("{} {} {}", e.scope, e.op, node),
            None => format!("{} {}", e.scope, e.op),
        })
        .collect()
}

fn text(result: SpinResult<impl std::fmt::Debug>) -> String {
    result.expect_err("the call must fail").to_string()
}

type SpinResult<T> = Result<T, SpinError>;

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

#[test]
fn discovery_honours_the_update_flags_and_logs_them() {
    let rig = two_cameras();
    let system = rig.system();
    let log = rig.oplog();

    let all = system.cameras(Discover::PYSPIN_SYSTEM).expect("discovery");
    assert_eq!(serials(&all), [B, A], "rig order");
    drop(all);

    rig.camera(B).unwrap().remove();
    // A non-updating enumeration still lists the removed camera ...
    let mark = log.len();
    let stale = system.cameras(Discover::system(false, false)).expect("discovery");
    assert_eq!(serials(&stale), [B, A]);
    let entry = &log.since(mark)[0];
    assert_eq!(
        entry.to_json(),
        json!({
            "seq": entry.seq, "thread": 0, "scope": "system", "op": "discover",
            "args": {"kind": "system", "update_ifaces": 0, "update_cams": 0},
            "phase": "test#0", "part": "setup",
        })
    );
    // ... also when only the interface list is refreshed ...
    assert_eq!(serials(&system.cameras(Discover::system(true, false)).unwrap()), [B, A]);
    // ... and an updating one does not.
    let mark = log.len();
    let fresh = system.cameras(Discover::system(false, true)).expect("discovery");
    assert_eq!(serials(&fresh), [A]);
    assert_eq!(log.since(mark)[0].to_json()["args"], json!({"kind": "system", "update_ifaces": 0, "update_cams": 1}));
    // Once refreshed, a non-updating enumeration no longer has it either.
    assert_eq!(serials(&system.cameras(Discover::system(false, false)).unwrap()), [A]);

    // By serial: absent is `None`, logged on the system scope.
    let mark = log.len();
    assert!(system.camera_by_serial(Discover::system(false, false), B).unwrap().is_none());
    let logged = log.since(mark);
    assert_eq!(ops(&logged), ["system discover", "system GetBySerial"]);
    assert_eq!(logged[1].to_json()["value"], json!(false));
    assert_eq!(logged[1].to_json()["args"], json!({"serial": B}));
    // By index: in range and out of range.
    assert_eq!(system.camera_by_index(Discover::system(false, false), 0).unwrap().unwrap().serial(), A);
    assert!(system.camera_by_index(Discover::system(false, false), 1).unwrap().is_none());

    // The camera comes back only for an updating enumeration.
    rig.camera(B).unwrap().restore();
    assert_eq!(serials(&system.cameras(Discover::system(false, false)).unwrap()), [A]);
    assert_eq!(serials(&system.cameras(Discover::PYSPIN_SYSTEM).unwrap()), [B, A]);

    drop((stale, fresh));
    system.release_instance().unwrap();
    assert!(rig.handle_balance().is_zero(), "{:?}", rig.handle_balance());
}

#[test]
fn interface_discovery_honours_its_update_flag() {
    let rig = two_cameras();
    let system = rig.system();
    let log = rig.oplog();
    let mut interfaces = system.interfaces().expect("interfaces");
    assert_eq!(interfaces.len(), 1);
    let iface = &mut interfaces[0];
    assert_eq!(serials(&iface.cameras(Discover::PYSPIN_INTERFACE).unwrap()), [B, A]);
    assert!(!iface.update_cameras().unwrap(), "nothing changed");

    rig.camera(A).unwrap().remove();
    let mark = log.len();
    let stale = iface.cameras(Discover::interface(false)).unwrap();
    assert_eq!(serials(&stale), [B, A]);
    let logged = log.since(mark);
    let scope = format!("iface:{}", iface.id());
    assert_eq!(
        ops(&logged),
        [format!("{scope} discover"), format!("cam:{B} GetByIndex"), format!("cam:{A} GetByIndex")],
        "one discover event, then one GetByIndex per handle"
    );
    assert_eq!(logged[0].to_json()["args"], json!({"kind": "iface", "update_ifaces": 0, "update_cams": 0}));
    drop(stale);

    assert!(iface.update_cameras().unwrap(), "the list changed");
    assert_eq!(serials(&iface.cameras(Discover::interface(false)).unwrap()), [B]);
    // The system's list is the interfaces' lists.
    assert_eq!(serials(&system.cameras(Discover::system(false, false)).unwrap()), [B]);

    // A descriptor of the wrong scope is refused, and nothing is logged.
    let mark = log.len();
    assert!(iface.cameras(Discover::PYSPIN_SYSTEM).is_err());
    assert!(system.cameras(Discover::PYSPIN_INTERFACE).is_err());
    assert_eq!(log.len(), mark);
}

// ---------------------------------------------------------------------------
// Dead cameras
// ---------------------------------------------------------------------------

/// Every access to a dead camera fails, in both dead modes.
#[test]
fn a_dead_camera_fails_on_every_access() {
    for dead_mode in ["unreadable", "raise"] {
        let rig = rig_of(vec![camera(A, json!({"dead_mode": dead_mode})), camera(B, json!({}))]);
        let system = rig.system();
        let mut cam = open(&system, A);
        cam.start().expect("start");
        let mut stream = cam.raw().unwrap().stream().unwrap();
        stream.next_image(LONG).expect("a frame while alive").release().unwrap();
        assert_eq!(cam.get("DeviceSerialNumber"), Ok(NodeValue::Str(A.to_owned())));

        rig.camera(A).unwrap().kill();
        let stats = &rig.stats()[A];
        assert!(stats.dead && stats.present);
        let log = rig.oplog();
        let mark = log.len();

        // simple_pyspin's attribute access.
        for node in ["ExposureTime", "DeviceSerialNumber", "PixelFormat", "GevIEEE1588", "DeviceTemperature"] {
            let message = text(cam.get(node));
            if dead_mode == "unreadable" {
                assert_eq!(message, format!("Camera property '{node}' is not readable"));
            } else {
                assert_eq!(message, DEAD, "cam.{node}");
            }
        }
        let message = text(cam.set("ExposureTime", NodeValue::Float(1000.0)));
        if dead_mode == "unreadable" {
            assert_eq!(message, "Property 'ExposureTime' is not currently writable!");
        } else {
            assert_eq!(message, DEAD);
        }
        // Commands, in both modes (simple_pyspin executes without an access check).
        assert_eq!(text(cam.call("TimestampLatch")), DEAD);
        assert_eq!(text(cam.call("GevIEEE1588DataSetLatch")), DEAD);

        // The grab loop.
        assert_eq!(text(stream.next_image(SHORT).map(|_| ())), DEAD);

        // Node level, every nodemap of the camera.
        let raw = cam.raw_mut().unwrap();
        assert_eq!(text(raw.node_map(NodeMapKind::Camera).map(|_| ())), DEAD);
        for (kind, name) in [(NodeMapKind::TlDevice, "DeviceSerialNumber"), (NodeMapKind::TlStream, "StreamBufferCountManual")] {
            let map = raw.node_map(kind).expect("TL nodemap handles need no device access");
            let node = map.node(name);
            match node {
                Err(error) => assert_eq!(error.to_string(), DEAD),
                Ok(None) => panic!("{name} is in the fixture"),
                Ok(Some(node)) => {
                    assert_eq!(text(node.get_value()), DEAD, "{kind:?}.{name} read");
                    match node.access_mode() {
                        Ok(mode) => {
                            assert_eq!(dead_mode, "unreadable");
                            assert_eq!(mode, AccessMode::NA, "{kind:?}.{name}");
                        }
                        Err(error) => {
                            assert_eq!(dead_mode, "raise");
                            assert_eq!(error.to_string(), DEAD);
                        }
                    }
                }
            }
        }
        // The handle calls of the teardown.
        assert_eq!(text(raw.end_acquisition()), DEAD);
        assert_eq!(text(raw.begin_acquisition()), DEAD);
        assert_eq!(text(raw.deinit()), DEAD);

        // Every failure is in the log with its error text; nothing succeeded.
        let logged = log.since(mark);
        assert!(logged.len() >= 14, "{}", logged.len());
        for entry in &logged {
            let unreadable_check = dead_mode == "unreadable" && entry.op == "access";
            if unreadable_check {
                assert_eq!(entry.to_json()["value"], json!("NA"), "{:?}", entry.to_json());
            } else {
                assert_eq!(entry.error.as_deref(), Some(DEAD), "{}", entry.to_json());
            }
        }

        // The other camera is unaffected.
        let other = open(&system, B);
        assert_eq!(other.get("DeviceSerialNumber"), Ok(NodeValue::Str(B.to_owned())));

        // The camera is still enumerated (dead, not removed), and Init revives it
        // with power-on defaults.
        assert_eq!(serials(&system.cameras(Discover::PYSPIN_SYSTEM).unwrap()), [A, B]);
        raw.init().expect("Init on a present camera revives it");
        let stats = &rig.stats()[A];
        assert!(!stats.dead && stats.initialized && !stats.streaming);
        assert_eq!(cam.get("DeviceSerialNumber"), Ok(NodeValue::Str(A.to_owned())));
    }
}

#[test]
fn a_removed_camera_cannot_be_revived_until_it_is_restored() {
    let rig = two_cameras();
    let system = rig.system();
    let mut cam = open(&system, A);
    rig.camera(A).unwrap().remove();
    let stats = &rig.stats()[A];
    assert!(stats.dead && !stats.present);
    assert_eq!(text(cam.get("ExposureTime")), "Camera property 'ExposureTime' is not readable");
    assert_eq!(text(cam.raw_mut().unwrap().init()), DEAD);
    rig.camera(A).unwrap().restore();
    cam.raw_mut().unwrap().init().expect("Init after the camera came back");
    assert!(cam.get("ExposureTime").is_ok());
}

#[test]
fn a_scripted_disconnect_kills_the_camera_mid_stream() {
    let events = json!({"events": [{"frame": 3, "kind": "disconnect"}]});
    let rig = rig_of(vec![camera(A, events)]);
    let system = rig.system();
    let mut cam = open(&system, A);
    cam.start().unwrap();
    let mut stream = cam.raw().unwrap().stream().unwrap();
    for expected in [1, 2] {
        let image = stream.next_image(LONG).expect("frame");
        assert_eq!(image.frame_id().unwrap(), expected);
        image.release().unwrap();
    }
    assert_eq!(text(stream.next_image(LONG).map(|_| ())), DEAD);
    assert!(rig.stats()[A].dead);
    assert_eq!(text(stream.next_image(LONG).map(|_| ())), DEAD, "and it stays dead");
    assert_eq!(text(cam.get("ExposureTime")), "Camera property 'ExposureTime' is not readable");
    assert_eq!(text(cam.stop()), DEAD, "EndAcquisition on a dead camera raises (plan 7.7)");
}

// ---------------------------------------------------------------------------
// Handle counting
// ---------------------------------------------------------------------------

#[test]
fn handles_streams_images_and_system_references_are_counted() {
    let rig = two_cameras();
    assert!(rig.handle_balance().is_zero());
    let system = rig.system();
    let second = rig.system();
    assert_eq!(rig.system_refs(), 2);
    second.release_instance().unwrap();
    assert_eq!(rig.system_refs(), 1);

    let list = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    let again = system.camera_by_serial(Discover::PYSPIN_SYSTEM, A).unwrap().unwrap();
    let stats = rig.stats();
    assert_eq!((stats[A].handles, stats[B].handles), (2, 1));
    assert_eq!(rig.handle_balance().camera_handles, 3);
    drop(list);
    assert_eq!(rig.handle_balance().camera_handles, 1);
    assert_eq!(rig.stats()[A].handles_created, 2, "created handles are counted for ever");

    let mut cam = SimpleCam::new(again);
    cam.init().unwrap();
    cam.start().unwrap();
    let mut stream = cam.raw().unwrap().stream().unwrap();
    assert_eq!(rig.handle_balance().stream_handles, 1);
    {
        let image = stream.next_image(LONG).unwrap();
        assert_eq!(rig.handle_balance().images_in_use, 1);
        // Dropping an image releases it (and logs the Release, once).
        let mark = rig.oplog().len();
        drop(image);
        assert_eq!(ops(&rig.oplog().since(mark)), [format!("cam:{A} Release")]);
    }
    let image = stream.next_image(LONG).unwrap();
    let mark = rig.oplog().len();
    image.release().unwrap();
    assert_eq!(rig.oplog().since(mark).len(), 1, "release() logs one Release, the drop none");
    assert_eq!(rig.handle_balance().images_in_use, 0);
    assert_eq!(rig.stats()[A].grabbed, 2);

    drop(stream);
    cam.stop().unwrap();
    // close() gives the handle back.
    cam.close().unwrap();
    assert_eq!(rig.handle_balance().camera_handles, 0);
    let balance = rig.handle_balance();
    assert!(!balance.is_zero(), "the system reference is still held: {balance:?}");
    system.release_instance().unwrap();
    assert!(rig.handle_balance().is_zero());

    // A released system fails every call.
    let error = text(system.cameras(Discover::PYSPIN_SYSTEM).map(|_| ()));
    assert!(error.ends_with("[-1002]"), "{error}");
}

// ---------------------------------------------------------------------------
// SafetyPolicy::Parity
// ---------------------------------------------------------------------------

#[test]
fn the_policy_is_parity_and_action_keys_are_not_remapped() {
    let rig = two_cameras();
    let policy = rig.policy();
    assert_eq!(policy.mode(), PolicyMode::Parity);
    assert!(!policy.usable_on_hardware(), "the parity policy is for the fake only");

    let system = rig.system();
    let interfaces = system.interfaces().unwrap();
    let map = interfaces[0].tl_node_map().unwrap();
    let log = rig.oplog();
    for (node, value) in [("GevActionDeviceKey", 0), ("GevActionGroupKey", 1), ("GevActionGroupMask", 1)] {
        let mark = log.len();
        let found = map.node(node).unwrap().expect("in the fixture");
        found.set_value(&NodeValue::Int(value), true).expect("allowed");
        let write = log.since(mark).into_iter().find(|e| e.op == "write").expect("a write entry");
        assert_eq!(write.to_json()["value"], json!(value), "{node} is written as given");
        assert_eq!(found.get_value(), Ok(NodeValue::Int(value)));
    }
    let mut cam = open(&system, A);
    for (node, value) in [("ActionDeviceKey", 0), ("ActionGroupKey", 1), ("ActionGroupMask", 1)] {
        cam.set(node, NodeValue::Int(value)).expect("allowed");
        assert_eq!(cam.get(node), Ok(NodeValue::Int(value)), "{node}");
    }
}

#[test]
fn a_denied_operation_fails_before_the_fake_and_leaves_no_log_entry() {
    let rig = two_cameras();
    let system = rig.system();
    let mut cam = open(&system, A);
    let log = rig.oplog();
    let denied = |result: SpinResult<()>, what: &str| {
        assert!(matches!(result, Err(SpinError::PolicyDenied { .. })), "{what}: {result:?}");
    };

    // Destructive commands are allowed only inside their maintenance flow.
    let before = cam.get("ExposureTime").unwrap();
    cam.set("ExposureTime", NodeValue::Float(1234.0)).unwrap();
    let mark = log.len();
    {
        let raw = cam.raw().unwrap();
        let map = raw.node_map(NodeMapKind::Camera).unwrap();
        let entries = log.len();
        denied(map.node("DeviceReset").unwrap().unwrap().execute(), "DeviceReset outside reset_cameras");
        denied(map.node("UserSetLoad").unwrap().unwrap().execute(), "UserSetLoad outside restore_defaults");
        // Never written in any mode.
        denied(map.node("PixelFormat").unwrap().unwrap().from_string("Mono8"), "PixelFormat");
        // Only the lookups were logged.
        assert!(log.since(entries).iter().all(OpEntry::is_successful_lookup));
    }
    denied(cam.call("DeviceReset"), "cam.DeviceReset()");
    let logged = log.since(mark);
    assert!(
        logged.iter().all(|e| !matches!(e.op, "exec" | "write" | "write_int")),
        "a denied operation must not reach the fake: {:?}",
        ops(&logged)
    );
    assert_eq!(cam.get("ExposureTime"), Ok(NodeValue::Float(1234.0)), "nothing was reset");
    assert_eq!(cam.get("PixelFormat"), Ok(NodeValue::Str("BayerRG8".to_owned())));

    // Inside the activity the same call goes through, and is logged.
    {
        let _guard = rig.policy().enter(Activity::RestoreDefaults);
        denied(cam.call("DeviceReset"), "the wrong activity");
        let mark = log.len();
        cam.call("UserSetLoad").expect("allowed in restore_defaults");
        assert_eq!(ops(&log.since(mark)), [format!("cam:{A} exec UserSetLoad")]);
        assert_eq!(cam.get("ExposureTime"), Ok(before), "UserSetLoad restored the default");
    }
    denied(cam.call("UserSetLoad"), "after the guard is dropped");
    {
        let _guard = rig.policy().enter(Activity::ResetCameras);
        cam.call("DeviceReset").expect("allowed in reset_cameras");
    }

    // ForceIP is a TL-device command of force_camera_ip only.
    let raw = cam.raw().unwrap();
    let map = raw.node_map(NodeMapKind::TlDevice).unwrap();
    let force = map.node("GevDeviceForceIP").unwrap().expect("in the fixture");
    let mark = log.len();
    denied(force.execute(), "GevDeviceForceIP outside force_ip");
    assert_eq!(log.len(), mark);
    let address = map.node("GevDeviceForceIPAddress").unwrap().expect("in the fixture");
    let mark = log.len();
    denied(address.set_value(&NodeValue::Int(0x0a00_0001), true), "GevDeviceForceIPAddress outside force_ip");
    assert_eq!(log.len(), mark);
    let _guard = rig.policy().enter(Activity::ForceIp);
    force.execute().expect("allowed in force_ip");
}

// ---------------------------------------------------------------------------
// SimpleCam on the fake
// ---------------------------------------------------------------------------

#[test]
fn simple_cam_attribute_access_logs_what_simple_pyspin_does() {
    let rig = two_cameras();
    let system = rig.system();
    let log = rig.oplog();
    let mark = log.len();
    let mut cam = open(&system, A);
    assert_eq!(
        ops(&log.since(mark)),
        [
            "system discover".to_owned(),
            format!("cam:{A} GetBySerial"),
            format!("cam:{A} Init"),
            format!("cam:{A} GetNodeMap"),
            format!("cam:{A} GetNodes"),
        ]
    );
    // Attribute access goes through the pointers cached at init(): no lookups.
    let mark = log.len();
    assert_eq!(cam.get("Width"), Ok(NodeValue::Int(128)));
    cam.set("ExposureTime", NodeValue::Float(15000.0)).unwrap();
    cam.call("TimestampLatch").unwrap();
    assert_eq!(
        ops(&log.since(mark)),
        [
            format!("cam:{A} access Width"),
            format!("cam:{A} read Width"),
            format!("cam:{A} access ExposureTime"),
            format!("cam:{A} write ExposureTime"),
            format!("cam:{A} exec TimestampLatch"),
        ]
    );
    // The per-camera sub-log holds this camera's entries only, in order.
    let mine = log.per_camera(A);
    assert!(mine.iter().all(|e| e.scope.as_ref() == format!("cam:{A}")));
    assert!(mine.windows(2).all(|w| w[0].seq < w[1].seq));
    assert_eq!(mine.len(), log.snapshot().iter().filter(|e| e.scope.starts_with("cam:")).count());
    assert!(log.per_camera(B).is_empty());

    // A direct lookup is an SDK call and is logged.
    let mark = log.len();
    let raw = cam.raw().unwrap();
    let map = raw.node_map(NodeMapKind::Camera).unwrap();
    assert!(map.node("NoSuchNode").unwrap().is_none());
    assert_eq!(ops(&log.since(mark)), [format!("cam:{A} GetNodeMap"), format!("cam:{A} GetNode NoSuchNode")]);
}

// ---------------------------------------------------------------------------
// The stream model
// ---------------------------------------------------------------------------

#[test]
fn frame_ids_and_timestamps_follow_the_script_not_the_clock() {
    let script = json!({
        "first_frame_id": 10,
        "timestamp_offset_ns": 500,
        "chunk_frame_id_offset": 3,
        "events": [
            {"frame": 2, "kind": "drop", "count": 2},
            {"frame": 5, "kind": "incomplete", "status": 9},
            {"frame": 6, "kind": "error", "code": -1001, "message": "scripted"},
            {"frame": 7, "kind": "bad_array"},
        ],
    });
    let run = || {
        let rig = rig_of(vec![camera(A, script.clone())]);
        let system = rig.system();
        let mut cam = open(&system, A);
        cam.start().unwrap();
        let mut stream = cam.raw().unwrap().stream().unwrap();
        let mut seen = Vec::new();
        for _ in 0..6 {
            match stream.next_image(LONG) {
                Ok(image) => {
                    seen.push(format!(
                        "id={} chunk={} ts={} incomplete={} data={}",
                        image.frame_id().unwrap(),
                        image.chunk_frame_id().unwrap(),
                        image.timestamp().unwrap(),
                        image.is_incomplete().unwrap(),
                        image.data().is_ok(),
                    ));
                    if image.is_incomplete().unwrap() {
                        assert_eq!(image.status().unwrap().0, 9);
                        assert!(!image.status_description(image.status().unwrap()).is_empty());
                    }
                }
                Err(error) => seen.push(error.to_string()),
            }
        }
        seen
    };
    let first = run();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(first, run(), "two runs of one script give identical frames");

    let field = |line: &str, key: &str| -> i64 {
        let start = line.find(key).unwrap_or_else(|| panic!("{key} in {line}")) + key.len();
        line[start..].split(' ').next().unwrap().parse().unwrap()
    };
    // Sensor frames 1, (2 and 3 dropped), 4, 5 (incomplete), 6 (after its error,
    // which does not consume the frame, as in fake_pyspin), 7 (bad array).
    let ids: Vec<i64> = first.iter().filter(|l| l.starts_with("id=")).map(|l| field(l, "id=")).collect();
    assert_eq!(ids, [10, 13, 14, 15, 16], "frame ids count sensor frames: {first:?}");
    assert_eq!(first[3], "Spinnaker: scripted [-1001]");
    assert!(first[2].contains("incomplete=true"), "{first:?}");
    assert!(first[5].contains("data=false"), "{first:?}");
    for line in first.iter().filter(|l| l.starts_with("id=")) {
        assert_eq!(field(line, "chunk="), field(line, "id=") + 3, "{line}");
    }
    // Timestamps advance by a whole number of frame periods per sensor frame.
    let stamps: Vec<i64> = first.iter().filter(|l| l.starts_with("id=")).map(|l| field(l, "ts=")).collect();
    let period = (stamps[1] - stamps[0]) / 3;
    assert!(period > 0);
    assert_eq!(stamps[2] - stamps[1], period);
    assert_eq!(stamps[3] - stamps[2], period);
    assert_eq!(stamps[4] - stamps[3], period);
    assert_eq!(stamps[0] % 1000, 500, "timestamp_offset_ns is added");
}

#[test]
fn a_silent_camera_times_out_and_end_acquisition_aborts_a_blocked_grab() {
    let rig = rig_of(vec![camera(A, json!({"events": [{"frame": 2, "kind": "silent"}]}))]);
    let system = rig.system();
    let mut cam = open(&system, A);
    cam.start().unwrap();
    let mut stream = cam.raw().unwrap().stream().unwrap();
    stream.next_image(LONG).expect("frame 1").release().unwrap();
    let started = std::time::Instant::now();
    assert_eq!(
        text(stream.next_image(SHORT).map(|_| ())),
        "Spinnaker: Failed waiting for EventData on NEW_BUFFER_DATA event. [-1011]"
    );
    assert!(started.elapsed() >= Duration::from_millis(30), "the timeout is honoured");
    assert!(!rig.stats()[A].dead, "silent is not dead");
    assert!(cam.get("ExposureTime").is_ok());

    // A grab that waits for ever ends when the stream is stopped.
    let grabber = std::thread::spawn(move || {
        let result = stream.next_image(GrabTimeout::Infinite).map(|_| ()).map_err(|e| e.to_string());
        result
    });
    let give_up = std::time::Instant::now() + Duration::from_secs(20);
    while rig.stats()[A].grab_waiters == 0 {
        assert!(std::time::Instant::now() < give_up, "the grab never blocked");
        std::thread::sleep(Duration::from_millis(1));
    }
    cam.stop().expect("EndAcquisition");
    assert_eq!(grabber.join().unwrap(), Err("Spinnaker: Stream has been aborted. [-1012]".to_owned()));
    assert_eq!(rig.stats()[A].grab_waiters, 0);
    assert_eq!(rig.handle_balance().stream_handles, 0, "the stream handle went with its thread");
}

#[test]
fn triggered_cameras_start_on_the_action_command() {
    let rig = two_cameras();
    let system = rig.system();
    let mut cams = [open(&system, B), open(&system, A)];
    for cam in &mut cams {
        cam.set("TriggerMode", NodeValue::Str("Off".into())).unwrap();
        cam.set("TriggerSelector", NodeValue::Str("AcquisitionStart".into())).unwrap();
        cam.set("TriggerSource", NodeValue::Str("Action0".into())).unwrap();
        cam.set("TriggerMode", NodeValue::Str("On".into())).unwrap();
        cam.set("ActionDeviceKey", NodeValue::Int(0)).unwrap();
        cam.set("ActionGroupKey", NodeValue::Int(1)).unwrap();
        cam.set("ActionGroupMask", NodeValue::Int(1)).unwrap();
        cam.start().unwrap();
    }
    let mut streams: Vec<_> = cams.iter().map(|c| c.raw().unwrap().stream().unwrap()).collect();
    // Armed, not started: no frame arrives.
    for stream in &mut streams {
        let error = text(stream.next_image(SHORT).map(|_| ()));
        assert!(error.ends_with("[-1011]"), "{error}");
    }
    let interfaces = system.interfaces().unwrap();
    let map = interfaces[0].tl_node_map().unwrap();
    let write = |node: &str, value: i64| {
        map.node(node).unwrap().unwrap_or_else(|| panic!("{node}")).set_value(&NodeValue::Int(value), true).unwrap();
    };
    let action_time = 2_000_000_000_000;
    write("GevActionDeviceKey", 0);
    write("GevActionGroupKey", 1);
    write("GevActionGroupMask", 1);
    write("GevActionTime", action_time);
    map.node("ActionCommand").unwrap().expect("ActionCommand").execute().unwrap();
    // Both cameras start their frame clocks at the action time.
    let mut first = Vec::new();
    for stream in &mut streams {
        let image = stream.next_image(LONG).expect("a frame after the action command");
        assert_eq!(image.frame_id().unwrap(), 1);
        first.push(image.timestamp().unwrap());
    }
    assert_eq!(first[0], first[1], "one trigger, one start time");
    assert!(first[0] >= action_time as u64, "{first:?}");
}
