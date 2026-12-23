//! `spin_api::SimpleCam` runs unchanged on the FFI implementation of the
//! `NodeMap`/`Node`/`RawCamera` traits (plan §7.2): the facade proven against
//! `simple_pyspin` goldens in `spin-api` is driven here over the C-level fake,
//! and the fake's own records show which C calls it turned into.

mod common;

use common::fake_sdk::{self, Val};
use common::{one_camera_world, open, production_policy, SERIAL};
use spin_api::simple_cam::SimpleCam;
use spin_api::{
    Discover, InterfaceType, NodeMapKind, NodeValue, PolicyOp, RawCamera, SimpleCamOps, SpinApi,
    SpinError, SpinErrorCode,
};
use spinnaker::camera::RawCam;
use spinnaker::system::{System, WrapperEvent};

/// `simple_pyspin.Camera(serial)`: one discovery, then `GetBySerial`.
fn construct(system: &System) -> SimpleCam<RawCam> {
    let raw = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .expect("the camera is found");
    SimpleCam::new(raw)
}

#[test]
fn init_walks_the_camera_nodemap_only() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);
    assert!(!cam.is_initialized());
    // Before init there is no attribute index: AttributeError(name).
    assert_eq!(
        cam.get("Width").unwrap_err(),
        SpinError::unknown_attribute("Width")
    );

    let before = session.with(|w| w.calls.clone());
    cam.init().unwrap();
    assert!(cam.is_initialized());
    session.with(|w| {
        let nodes = w.camera_map(SERIAL, NodeMapKind::Camera).nodes.len() as u64;
        let made = |f: &str| w.count(f) - before.get(f).copied().unwrap_or(0);
        assert_eq!(made("spinCameraInit"), 1);
        assert_eq!(made("spinCameraGetNodeMap"), 1);
        assert_eq!(
            made("spinCameraGetTLDeviceNodeMap"),
            0,
            "K14: camera nodemap only"
        );
        assert_eq!(
            made("spinCameraGetTLStreamNodeMap"),
            0,
            "K14: camera nodemap only"
        );
        assert_eq!(made("spinNodeMapGetNumNodes"), 1);
        assert_eq!(made("spinNodeMapGetNodeByIndex"), nodes);
        assert_eq!(
            made("spinNodeGetName"),
            2 * nodes,
            "size query + read per name"
        );
        assert_eq!(made("spinNodeGetType"), nodes);
    });
    assert!(events.snapshot().contains(&WrapperEvent::Init {
        serial: Some(SERIAL.to_owned())
    }));

    // The walk is in SDK order with the SDK's principal interface types.
    let walk = cam.node_types();
    assert_eq!(walk[0], ("Root".to_owned(), InterfaceType::Category));
    assert_eq!(walk[3], ("Width".to_owned(), InterfaceType::Integer));
    assert_eq!(cam.node_type("GainAuto"), Some(InterfaceType::Enumeration));
    assert_eq!(
        cam.node_type("TimestampLatch"),
        Some(InterfaceType::Command)
    );
    assert!(cam.has_attribute("ExposureTime") && !cam.has_method("ExposureTime"));
    assert!(cam.has_method("TimestampLatch") && !cam.has_attribute("TimestampLatch"));
    assert!(!cam.has_attribute("Root"), "categories are hidden");
    // TL-stream nodes are not attributes: this is how K14 drops the counter.
    assert_eq!(
        cam.get("StreamDroppedFrameCount").unwrap_err(),
        SpinError::unknown_attribute("StreamDroppedFrameCount")
    );
    drop((cam, system));
    session.assert_clean();
}

/// Regression (hardware, 2026-12-09, BFS-PGE-31S4C 21182016): the camera
/// nodemap holds `IPort` nodes (`Device`, `ImagePort`, the chunk and event
/// ports) for which `spinNodeMapGetNodeByIndex` returns -1001 with a NULL
/// handle. The `init()` walk aborted on the first of them with
/// `Spinnaker: Unknown error. [-1001]`; PySpin's `GetNodes()` lists them as
/// `intfIPort`, which simple_pyspin files under nothing.
#[test]
fn init_walk_leaves_out_port_nodes_the_c_api_cannot_wrap() {
    let mut world = one_camera_world();
    let total = {
        let map = world.camera_map(SERIAL, NodeMapKind::Camera);
        map.nodes.insert(1, fake_sdk::FakeNode::port("Device"));
        map.nodes.insert(5, fake_sdk::FakeNode::port("ImagePort"));
        map.push(fake_sdk::FakeNode::port("EventTestPort"));
        map.nodes.len() as u64
    };
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);

    let before = session.with(|w| w.calls.clone());
    cam.init().unwrap();
    assert!(cam.is_initialized());
    session.with(|w| {
        let made = |f: &str| w.count(f) - before.get(f).copied().unwrap_or(0);
        assert_eq!(made("spinNodeMapGetNodeByIndex"), total, "every index is asked");
        assert_eq!(made("spinNodeGetType"), total - 3, "ports have no handle");
    });
    let walk = cam.node_types();
    assert_eq!(walk.len() as u64, total - 3);
    assert!(walk.iter().all(|(name, ty)| !name.ends_with("Port")
        && name != "Device"
        && *ty != InterfaceType::Port));
    // Nodes on both sides of a port are indexed and usable.
    assert_eq!(walk[0], ("Root".to_owned(), InterfaceType::Category));
    assert_eq!(cam.get("Width").unwrap(), NodeValue::Int(2048));
    assert!(cam.has_method("DeviceReset"));
    assert_eq!(
        cam.get("Device").unwrap_err(),
        SpinError::unknown_attribute("Device")
    );
    drop((cam, system));
    session.assert_clean();
}

/// A nodemap whose every index is refused is still an error: the skip is for
/// port nodes among real ones, not for a broken nodemap.
#[test]
fn init_walk_fails_when_no_node_can_be_wrapped() {
    let mut world = one_camera_world();
    {
        let map = world.camera_map(SERIAL, NodeMapKind::Camera);
        map.nodes.clear();
        map.push(fake_sdk::FakeNode::port("Device"))
            .push(fake_sdk::FakeNode::port("ImagePort"));
    }
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);
    let error = cam.init().unwrap_err();
    assert!(error.is_code(SpinErrorCode::ERROR), "{error:?}");
    drop((cam, system));
    session.assert_clean();
}

#[test]
fn reads_follow_simple_pyspin() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);
    cam.init().unwrap();

    assert_eq!(cam.get("Width").unwrap(), NodeValue::Int(2048));
    assert_eq!(cam.get("ExposureTime").unwrap(), NodeValue::Float(15000.0));
    assert_eq!(
        cam.get("DeviceTemperature").unwrap(),
        NodeValue::Float(41.5)
    );
    assert_eq!(cam.get("ReverseX").unwrap(), NodeValue::Bool(false));
    assert_eq!(cam.get("GevIEEE1588").unwrap(), NodeValue::Bool(true));
    assert_eq!(
        cam.get("DeviceModelName").unwrap(),
        NodeValue::Str("Blackfly S BFS-PGE-31S4C".to_owned())
    );
    // Enumerations are read with ToString(): the symbol, not a number.
    let before = session.with(|w| w.count("spinNodeToString"));
    assert_eq!(
        cam.get("GainAuto").unwrap(),
        NodeValue::Str("Continuous".to_owned())
    );
    assert_eq!(
        cam.get("PixelFormat").unwrap(),
        NodeValue::Str("BayerRG8".to_owned())
    );
    // Two reads, each a size query plus the read itself.
    session.with(|w| {
        assert_eq!(w.count("spinNodeToString") - before, 4);
        assert_eq!(w.count("spinEnumerationGetCurrentEntry"), 0);
    });

    // Not readable (access NA): simple_pyspin's text, raised before any getter.
    let before = session.with(|w| w.count("spinFloatGetValue"));
    let error = cam.get("Gain").unwrap_err();
    assert_eq!(error.to_string(), "Camera property 'Gain' is not readable");
    assert_eq!(error.python_type_name(), "CameraError");
    session.with(|w| assert_eq!(w.count("spinFloatGetValue"), before));

    // Unknown name: AttributeError whose text is the bare name.
    let error = cam.get("NoSuchNode").unwrap_err();
    assert_eq!(error.to_string(), "NoSuchNode");
    assert_eq!(error.python_type_name(), "AttributeError");

    // An SDK failure during a read surfaces as SpinnakerException text.
    session.with(|w| {
        w.fail(
            "spinIntegerGetValue",
            "TimestampLatchValue",
            -1002,
            "Camera is no longer valid.",
        );
    });
    let error = cam.get("TimestampLatchValue").unwrap_err();
    assert_eq!(
        error.to_string(),
        "Spinnaker: Camera is no longer valid. [-1002]"
    );
    assert_eq!(error.python_type_name(), "SpinnakerException");
    assert!(error.is_code(SpinErrorCode::NOT_INITIALIZED));
    drop((cam, system));
    session.assert_clean();
}

#[test]
fn writes_follow_simple_pyspin() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);
    cam.init().unwrap();
    events.take();

    cam.set("Width", NodeValue::Int(1024)).unwrap();
    // An int written to a float node is converted, as SWIG does.
    cam.set("ExposureTime", NodeValue::Int(8000)).unwrap();
    cam.set("ReverseX", NodeValue::Bool(true)).unwrap();
    // Enumerations are written with FromString().
    cam.set("GainAuto", "Off".into()).unwrap();
    cam.set("GevSCPSPacketSize", NodeValue::Int(9000)).unwrap();

    session.with(|w| {
        let log: Vec<_> = w
            .writes
            .iter()
            .map(|r| (r.node.as_str(), r.via, r.value.as_str(), r.verify))
            .collect();
        assert_eq!(
            log,
            [
                // SetValue(value) verifies by default.
                ("Width", "spinIntegerSetValueEx", "1024", Some(true)),
                ("ExposureTime", "spinFloatSetValueEx", "8000", Some(true)),
                ("ReverseX", "spinBooleanSetValue", "1", None),
                ("GainAuto", "spinNodeFromString", "Off", None),
                (
                    "GevSCPSPacketSize",
                    "spinIntegerSetValueEx",
                    "9000",
                    Some(true)
                ),
            ]
        );
        assert!(w
            .writes
            .iter()
            .all(|r| r.kind == NodeMapKind::Camera && r.serial.as_deref() == Some(SERIAL)));
        let map = w.camera_map(SERIAL, NodeMapKind::Camera);
        assert_eq!(map.get("ExposureTime").value, Val::Float(8000.0));
        assert_eq!(map.get("GainAuto").value, Val::Enum(0));
    });
    // The wrapper's write log has the same five writes, in order.
    let written: Vec<(String, NodeValue)> = events
        .take()
        .into_iter()
        .map(|e| match e {
            WrapperEvent::Write {
                kind: NodeMapKind::Camera,
                serial,
                node,
                value,
            } => {
                assert_eq!(serial.as_deref(), Some(SERIAL));
                (node, value)
            }
            other => panic!("unexpected event {other:?}"),
        })
        .collect();
    assert_eq!(
        written,
        [
            ("Width".to_owned(), NodeValue::Int(1024)),
            ("ExposureTime".to_owned(), NodeValue::Float(8000.0)),
            ("ReverseX".to_owned(), NodeValue::Bool(true)),
            ("GainAuto".to_owned(), NodeValue::Str("Off".to_owned())),
            ("GevSCPSPacketSize".to_owned(), NodeValue::Int(9000)),
        ]
    );
    assert_eq!(cam.get("Width").unwrap(), NodeValue::Int(1024));
    assert_eq!(
        cam.get("GainAuto").unwrap(),
        NodeValue::Str("Off".to_owned())
    );

    let writes = session.with(|w| w.writes.len());
    // Not writable: simple_pyspin's text, before any setter.
    let error = cam.set("PixelFormat", "Mono8".into()).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Property 'PixelFormat' is not currently writable!"
    );
    // Unknown name after init (lock=True).
    let error = cam.set("Gian", NodeValue::Float(1.0)).unwrap_err();
    assert_eq!(error.to_string(), "Unknown property 'Gian'.");
    // Assigning to a command.
    let error = cam.set("TimestampLatch", NodeValue::Int(1)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Camera method 'TimestampLatch' is a function -- you can't assign it a value!"
    );
    // A value SWIG cannot convert.
    assert!(cam.set("Width", "wide".into()).is_err());
    // The SDK's own refusals keep its message and code.
    let error = cam.set("Width", NodeValue::Int(4096)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Spinnaker: Value 4096 must be between 0 and 2048. : OutOfRangeException thrown in node \
         'Width'. [-2002]"
    );
    let error = cam.set("GainAuto", "Sometimes".into()).unwrap_err();
    assert!(
        error.is_code(SpinErrorCode::GENICAM_INVALID_ARGUMENT),
        "{error}"
    );
    session.with(|w| assert_eq!(w.writes.len(), writes, "no refused write reached a node"));

    // A write the policy does not allow never reaches the SDK, and is not a
    // Python camera error (it must not be swallowed by the engine's readers).
    let error = cam.set("DeviceUserID", "rig-a".into()).unwrap_err();
    assert!(
        matches!(
            error,
            SpinError::PolicyDenied {
                op: PolicyOp::Write,
                ..
            }
        ),
        "{error}"
    );
    assert!(!error.is_python_camera_error());
    session.with(|w| {
        assert_eq!(w.writes.len(), writes);
        assert_eq!(w.count("spinStringSetValueEx"), 0);
    });
    drop((cam, system));
    session.assert_clean();
}

#[test]
fn commands_execute_without_waiting() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);
    cam.init().unwrap();
    events.take();

    cam.call("TimestampLatch").unwrap();
    session.with(|w| {
        assert_eq!(
            w.executes,
            [(
                NodeMapKind::Camera,
                Some(SERIAL.to_owned()),
                "TimestampLatch".to_owned()
            )]
        );
        assert_eq!(w.count("spinCommandExecute"), 1);
    });
    assert_eq!(
        events.take(),
        [WrapperEvent::Execute {
            kind: NodeMapKind::Camera,
            serial: Some(SERIAL.to_owned()),
            node: "TimestampLatch".to_owned()
        }]
    );
    // spinCommandIsDone is not even in the function table (no IsDone wait).
    assert!(!spinnaker::system::sdk::SDK_SYMBOLS.contains(&"spinCommandIsDone"));

    // DeviceReset outside reset_cameras is denied; nothing is executed.
    let error = cam.call("DeviceReset").unwrap_err();
    assert!(
        matches!(
            error,
            SpinError::PolicyDenied {
                op: PolicyOp::Execute,
                ..
            }
        ),
        "{error}"
    );
    session.with(|w| assert_eq!(w.count("spinCommandExecute"), 1));
    drop((cam, system));
    session.assert_clean();
}

#[test]
fn start_stop_close_are_simple_pyspin_shaped() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut cam = construct(&system);
    cam.init().unwrap();

    cam.start().unwrap();
    cam.start().unwrap();
    assert!(cam.is_running());
    assert!(cam.raw().unwrap().is_streaming().unwrap());
    cam.stop().unwrap();
    cam.stop().unwrap();
    assert!(!cam.is_running());
    session.with(|w| {
        assert_eq!(
            w.count("spinCameraBeginAcquisition"),
            1,
            "start() is idempotent"
        );
        assert_eq!(
            w.count("spinCameraEndAcquisition"),
            1,
            "stop() is idempotent"
        );
    });

    // close() = stop() + release, without DeInit.
    cam.start().unwrap();
    cam.close().unwrap();
    assert!(cam.raw().is_none());
    session.with(|w| {
        assert_eq!(w.count("spinCameraEndAcquisition"), 2);
        assert_eq!(w.count("spinCameraDeInit"), 0);
        assert_eq!(w.count("spinCameraRelease"), 1);
        assert!(
            w.camera(SERIAL).initialized,
            "left initialised, as Python leaves it"
        );
    });
    drop((cam, system));
    session.assert_clean();
}
