//! The FFI implementation of `spin_api::{NodeMap, Node}` against the C-level
//! fake: type dispatch, access modes, the string size protocol, enumeration
//! helpers and the `bool8_t` mapping (Appendix E rules 4 and 5).

mod common;

use common::fake_sdk::{self, FakeNode, NA, NI, RO, RW, WO};
use common::{one_camera_world, open, production_policy, SERIAL};
use spin_api::{
    AccessMode, Discover, InterfaceOps, InterfaceType, Node, NodeMap, NodeMapKind, NodeValue,
    RawCamera, SpinApi, SpinError, SpinErrorCode,
};
use spinnaker::camera::RawCam;
use spinnaker::system::System;

fn initialised(system: &System) -> RawCam {
    let mut camera = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .unwrap();
    camera.init().unwrap();
    camera
}

#[test]
fn all_five_nodemap_kinds_are_reachable() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let interface = system.interfaces().unwrap().remove(0);
    let camera = initialised(&system);

    for kind in [
        NodeMapKind::Camera,
        NodeMapKind::TlDevice,
        NodeMapKind::TlStream,
    ] {
        let map = camera.node_map(kind).unwrap();
        assert_eq!(map.kind(), kind);
        assert_eq!(map.serial(), Some(SERIAL));
    }
    for kind in [NodeMapKind::IfaceTl, NodeMapKind::SystemTl] {
        assert!(
            camera.node_map(kind).is_err(),
            "a camera has no {kind} nodemap"
        );
    }
    let iface_map = interface.tl_node_map().unwrap();
    assert_eq!(
        (iface_map.kind(), iface_map.serial()),
        (NodeMapKind::IfaceTl, None)
    );
    let id = iface_map.node("InterfaceID").unwrap().unwrap();
    assert_eq!(
        id.get_value().unwrap(),
        NodeValue::Str("fake-eth0".to_owned())
    );
    let system_map = SpinApi::tl_node_map(&system).unwrap();
    assert_eq!(
        (system_map.kind(), system_map.serial()),
        (NodeMapKind::SystemTl, None)
    );
    let vendor = system_map.node("TLVendorName").unwrap().unwrap();
    assert_eq!(vendor.to_string_value().unwrap(), "FLIR");
    let serial = camera.node_map(NodeMapKind::TlDevice).unwrap();
    let serial = serial.node("DeviceSerialNumber").unwrap().unwrap();
    assert_eq!(
        serial.get_value().unwrap(),
        NodeValue::Str(SERIAL.to_owned())
    );

    drop((camera, interface, system));
    session.assert_clean();
}

#[test]
fn the_camera_nodemap_needs_init_but_the_tl_device_nodemap_does_not() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut camera = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .unwrap();
    assert!(camera.node_map(NodeMapKind::TlDevice).is_ok());
    let error = camera
        .node_map(NodeMapKind::Camera)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Spinnaker: Camera is not initialized. [-1002]"
    );
    camera.init().unwrap();
    assert!(camera.node_map(NodeMapKind::Camera).is_ok());
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn node_lookup_index_and_types() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let camera = initialised(&system);
    let map = camera.node_map(NodeMapKind::Camera).unwrap();

    assert!(
        map.node("NoSuchNode").unwrap().is_none(),
        "a NULL node handle is None"
    );
    assert!(map.node("bad\0name").unwrap().is_none());

    let index = map.node_index().unwrap();
    let expected: Vec<(String, i32)> = session.with(|w| {
        w.camera_map(SERIAL, NodeMapKind::Camera)
            .nodes
            .iter()
            .map(|n| (n.name.clone(), n.ty))
            .collect()
    });
    assert_eq!(index.len(), expected.len());
    for ((name, ty), (fake_name, fake_ty)) in index.iter().zip(&expected) {
        assert_eq!(name, fake_name, "SDK iteration order is kept");
        assert_eq!(*ty as i32, *fake_ty);
    }

    for (name, ty) in [
        ("Width", InterfaceType::Integer),
        ("ExposureTime", InterfaceType::Float),
        ("ReverseX", InterfaceType::Boolean),
        ("DeviceModelName", InterfaceType::String),
        ("GainAuto", InterfaceType::Enumeration),
        ("TimestampLatch", InterfaceType::Command),
        ("Root", InterfaceType::Category),
    ] {
        let node = map.node(name).unwrap().unwrap();
        assert_eq!((node.name(), node.interface_type()), (name, ty));
    }
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn access_modes_map_one_to_one() {
    let mut world = one_camera_world();
    for (name, access) in [
        ("A_NI", NI),
        ("A_NA", NA),
        ("A_WO", WO),
        ("A_RO", RO),
        ("A_RW", RW),
        ("A_UNDEF", 5),
        ("A_CYCLE", 6),
    ] {
        world
            .camera_map(SERIAL, NodeMapKind::Camera)
            .push(FakeNode::int(name, access, 0));
    }
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL]));
    let camera = initialised(&system);
    let map = camera.node_map(NodeMapKind::Camera).unwrap();
    for (name, mode) in [
        ("A_NI", AccessMode::NI),
        ("A_NA", AccessMode::NA),
        ("A_WO", AccessMode::WO),
        ("A_RO", AccessMode::RO),
        ("A_RW", AccessMode::RW),
        // GenApi's internal markers are neither readable nor writable.
        ("A_UNDEF", AccessMode::NI),
        ("A_CYCLE", AccessMode::NI),
    ] {
        assert_eq!(
            map.node(name).unwrap().unwrap().access_mode().unwrap(),
            mode,
            "{name}"
        );
    }
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn typed_methods_follow_the_pyspin_pointer_classes() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let camera = initialised(&system);
    let map = camera.node_map(NodeMapKind::Camera).unwrap();
    let calls = session.with(|w| w.calls.values().sum::<u64>());
    let lookups = |n: u64| n * 2; // GetNode + GetType per `map.node()`

    let attribute = |error: SpinError| match error {
        SpinError::Attribute(text) => text,
        other => panic!("expected an AttributeError, got {other}"),
    };
    // CEnumerationPtr has no GetValue / SetValue / Execute.
    let gain_auto = map.node("GainAuto").unwrap().unwrap();
    assert_eq!(
        attribute(gain_auto.get_value().unwrap_err()),
        "'CEnumerationPtr' object has no attribute 'GetValue'"
    );
    assert_eq!(
        attribute(gain_auto.set_value(&NodeValue::Int(0), true).unwrap_err()),
        "'CEnumerationPtr' object has no attribute 'SetValue'"
    );
    assert_eq!(
        attribute(gain_auto.execute().unwrap_err()),
        "'CEnumerationPtr' object has no attribute 'Execute'"
    );
    // CIntegerPtr has no SetIntValue / GetEntryByName / Execute.
    let width = map.node("Width").unwrap().unwrap();
    assert_eq!(
        attribute(width.enum_set_int_value(1).unwrap_err()),
        "'CIntegerPtr' object has no attribute 'SetIntValue'"
    );
    assert!(width.enum_entry_int_value("Off").is_err());
    assert!(width.execute().is_err());
    // Only integers have GetMax.
    let exposure = map.node("ExposureTime").unwrap().unwrap();
    assert_eq!(
        attribute(exposure.int_max().unwrap_err()),
        "'CFloatPtr' object has no attribute 'GetMax'"
    );
    // CCommandPtr has no GetValue; a category has neither value nor string.
    let latch = map.node("TimestampLatch").unwrap().unwrap();
    assert!(latch.get_value().is_err());
    let root = map.node("Root").unwrap().unwrap();
    assert!(root.get_value().is_err());
    assert!(root.to_string_value().is_err());
    assert!(root.from_string("x").is_err());

    // None of the misuses made an SDK call.
    session.with(|w| assert_eq!(w.calls.values().sum::<u64>() - calls, lookups(5)));
    assert_eq!(width.int_max().unwrap(), 2048);
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn values_round_trip_through_the_typed_c_functions() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let camera = initialised(&system);
    let map = camera.node_map(NodeMapKind::Camera).unwrap();

    let width = map.node("Width").unwrap().unwrap();
    width.set_value(&NodeValue::Int(640), false).unwrap();
    assert_eq!(width.get_value().unwrap(), NodeValue::Int(640));
    assert_eq!(width.to_string_value().unwrap(), "640");
    // FromString works on scalar nodes too.
    width.from_string("800").unwrap();
    assert_eq!(width.get_value().unwrap(), NodeValue::Int(800));
    // A bool is accepted for an integer node (True is 1), as SWIG does.
    width.set_value(&NodeValue::Bool(true), true).unwrap();
    assert_eq!(width.get_value().unwrap(), NodeValue::Int(1));

    let exposure = map.node("ExposureTime").unwrap().unwrap();
    exposure.set_value(&NodeValue::Float(1234.5), true).unwrap();
    assert_eq!(exposure.get_value().unwrap(), NodeValue::Float(1234.5));

    // The fake returns 0xFF for true: any non-zero bool8_t is true.
    let reverse = map.node("ReverseX").unwrap().unwrap();
    reverse.set_value(&NodeValue::Bool(true), true).unwrap();
    assert_eq!(reverse.get_value().unwrap(), NodeValue::Bool(true));
    reverse.set_value(&NodeValue::Int(0), true).unwrap();
    assert_eq!(reverse.get_value().unwrap(), NodeValue::Bool(false));

    session.with(|w| {
        let verify: Vec<_> = w.writes.iter().map(|r| (r.via, r.verify)).collect();
        assert_eq!(
            verify,
            [
                ("spinIntegerSetValueEx", Some(false)),
                ("spinNodeFromString", None),
                ("spinIntegerSetValueEx", Some(true)),
                ("spinFloatSetValueEx", Some(true)),
                ("spinBooleanSetValue", None),
                ("spinBooleanSetValue", None),
            ]
        );
    });
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn enumeration_entries_and_set_int_value() {
    let mut world = one_camera_world();
    world
        .camera_map(SERIAL, NodeMapKind::Camera)
        .get_mut("UserSetSelector")
        .entries[1]
        .available = false;
    let session = fake_sdk::session(world);
    let policy = production_policy(&[SERIAL]);
    let (system, _events) = open(policy.clone());
    let camera = initialised(&system);
    let map = camera.node_map(NodeMapKind::Camera).unwrap();
    let selector = map.node("UserSetSelector").unwrap().unwrap();

    // restore_camera_defaults (B-60): GetEntryByName("Default").GetValue().
    assert_eq!(selector.enum_entry_int_value("Default").unwrap(), Some(0));
    assert_eq!(selector.enum_entry_int_value("NoSuchEntry").unwrap(), None);
    assert_eq!(
        selector.enum_entry_int_value("UserSet0").unwrap(),
        None,
        "not available"
    );
    assert_eq!(selector.to_string_value().unwrap(), "UserSet0");

    // SetIntValue is a write: denied outside restore_defaults, allowed inside.
    assert!(matches!(
        selector.enum_set_int_value(0).unwrap_err(),
        SpinError::PolicyDenied { .. }
    ));
    session.with(|w| assert_eq!(w.count("spinEnumerationSetIntValue"), 0));
    {
        let _restoring = policy.enter(spin_api::policy::Activity::RestoreDefaults);
        selector.enum_set_int_value(0).unwrap();
        map.node("UserSetLoad").unwrap().unwrap().execute().unwrap();
    }
    assert_eq!(selector.to_string_value().unwrap(), "Default");
    session.with(|w| {
        assert_eq!(w.writes.last().unwrap().via, "spinEnumerationSetIntValue");
        assert_eq!(w.executes.last().unwrap().2, "UserSetLoad");
    });
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn long_strings_use_the_size_protocol() {
    let long = "x".repeat(5000);
    let mut world = one_camera_world();
    world
        .camera_map(SERIAL, NodeMapKind::Camera)
        .push(FakeNode::string("DeviceManifestXML", RO, &long))
        .push(FakeNode::string(&"N".repeat(300), RO, "long name"))
        .push(FakeNode::string("Exactly255", RO, &"y".repeat(255)))
        .push(FakeNode::string("Exactly256", RO, &"z".repeat(256)));
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL]));
    let camera = initialised(&system);
    let map = camera.node_map(NodeMapKind::Camera).unwrap();

    let before = session.with(|w| w.count("spinStringGetValue"));
    let node = map.node("DeviceManifestXML").unwrap().unwrap();
    assert_eq!(node.get_value().unwrap(), NodeValue::Str(long.clone()));
    session.with(|w| {
        assert_eq!(
            w.count("spinStringGetValue") - before,
            2,
            "size query + read"
        );
        // The fake refuses a short buffer the way the SDK does (and replaces
        // the last error doing so); the wrapper never triggers that.
        assert_eq!(w.short_buffers, 0);
    });
    assert_eq!(node.to_string_value().unwrap(), long);

    for (name, len) in [("Exactly255", 255), ("Exactly256", 256)] {
        let value = map.node(name).unwrap().unwrap().get_value().unwrap();
        assert_eq!(value.as_str().map(str::len), Some(len), "{name}");
    }
    // A long node name survives the index walk.
    let index = map.node_index().unwrap();
    assert!(index.iter().any(|(name, _)| name.len() == 300));

    // A failed size-protocol call is a normal error, not a truncated string.
    session.with(|w| {
        w.fail(
            "spinStringGetValue",
            "DeviceModelName",
            -1010,
            "Read failed.",
        )
    });
    let error = map
        .node("DeviceModelName")
        .unwrap()
        .unwrap()
        .get_value()
        .unwrap_err();
    assert_eq!(error.to_string(), "Spinnaker: Read failed. [-1010]");
    assert!(error.is_code(SpinErrorCode::IO));

    // An error message longer than any fixed buffer arrives whole. (A guessed
    // buffer would be refused by the SDK and, worse, that refusal would
    // replace the message being fetched.)
    let message = format!(
        "Feature 'DeviceUserID' : {} : AccessException",
        "m".repeat(2000)
    );
    session.with(|w| {
        w.failures.clear();
        w.fail("spinStringGetValue", "DeviceUserID", -2006, &message);
    });
    let error = map
        .node("DeviceUserID")
        .unwrap()
        .unwrap()
        .get_value()
        .unwrap_err();
    assert_eq!(
        error,
        SpinError::spinnaker(SpinErrorCode::GENICAM_ACCESS, message)
    );
    session.with(|w| {
        assert_eq!(w.short_buffers, 0);
        w.failures.clear();
    });
    drop((camera, system));
    session.assert_clean();
}
