//! `SafetyPolicy` enforcement inside the FFI wrapper (plan §7.2, §9.3).
//!
//! The policy itself (the table and its conditions) is `spin-api`'s and is
//! tested there. These tests show that the **wrapper** asks it before every
//! node write, command execute, `Init`, discovery and side-effecting C call,
//! for all five nodemap kinds, with the right (kind, serial, node, value), and
//! that a denied operation makes no SDK call: the counting C-level fake logs
//! every write and execute that actually reaches it.
//!
//! The completeness tests run over every writable and command node of the
//! synthetic nodemap (`fixtures/nodemap/synthetic_bfs.json`) and over every
//! node the policy table names (which includes all quickSpin struct members).
//! Re-running them over the real nodemap dump is pending hardware (WP54).

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::fake_sdk::{self, FakeNode, Val, World, NA, RW, T_COMMAND, WO};
use common::{
    fixture_nodes, map_for, one_camera_world, open, production_policy, test_policy, SERIAL,
};
use spin_api::policy::{Activity, PolicyTarget, RuleOp, SafetyPolicy, TestGrants};
use spin_api::{
    Discover, InterfaceOps, Node, NodeMap, NodeMapKind, NodeValue, PolicyOp, RawCamera, SpinApi,
    SpinError, SpinResult,
};
use spinnaker::camera::{Camera, RawCam};
use spinnaker::interface::Interface;
use spinnaker::system::{System, WrapperEvent};

const OTHER: &str = "24122966";

// ---------------------------------------------------------------------------
// Policy setups
// ---------------------------------------------------------------------------

/// The policy configurations every sweep runs under.
const SETUPS: [&str; 6] = [
    "production",
    "production+activities",
    "production, camera not in the rig",
    "test",
    "test+everything",
    "test, camera not allowlisted",
];

/// Build the policy of a setup. Called twice per sweep: once for the wrapper
/// and once as an independent oracle, so the two share no state.
fn setup(name: &str) -> Arc<SafetyPolicy> {
    let everything = || {
        let one = || BTreeSet::from([SERIAL.to_owned()]);
        TestGrants {
            allowlist: one(),
            expendable: one(),
            sacrificial_force_ip: one(),
            gpio: one(),
            allow_destructive: true,
        }
    };
    let policy = match name {
        "production" | "production+activities" => {
            let policy = SafetyPolicy::production();
            policy.set_rig([SERIAL]);
            policy
        }
        "production, camera not in the rig" => {
            let policy = SafetyPolicy::production();
            policy.set_rig([OTHER]);
            policy
        }
        "test" => {
            let policy = SafetyPolicy::test(TestGrants::allowlist([SERIAL])).unwrap();
            policy.set_rig([SERIAL]);
            policy
        }
        "test+everything" => {
            let policy = SafetyPolicy::test(everything()).unwrap();
            policy.set_rig([SERIAL]);
            policy.set_ptp_window(true);
            policy
        }
        "test, camera not allowlisted" => {
            SafetyPolicy::test(TestGrants::allowlist([OTHER])).unwrap()
        }
        other => panic!("unknown setup {other}"),
    };
    if name.ends_with("+activities") || name.ends_with("+everything") {
        for activity in Activity::ALL {
            // The routine "runs" for the life of the policy.
            std::mem::forget(policy.enter(activity));
        }
    }
    Arc::new(policy)
}

/// The handles of a one-camera world, opened under `policy`.
struct Rig {
    system: System,
    interface: Interface,
    camera: RawCam,
}

impl Rig {
    fn open(policy: Arc<SafetyPolicy>) -> (Self, common::Events) {
        let (system, events) = open(policy);
        let interface = system.interfaces().unwrap().remove(0);
        let camera = system
            .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
            .unwrap()
            .unwrap();
        (
            Self {
                system,
                interface,
                camera,
            },
            events,
        )
    }

    /// Run `f` on the node `name` of the nodemap `kind`.
    fn node<T>(&self, kind: NodeMapKind, name: &str, f: impl FnOnce(&dyn DynNode) -> T) -> T {
        match kind {
            NodeMapKind::Camera | NodeMapKind::TlDevice | NodeMapKind::TlStream => {
                let map = self.camera.node_map(kind).unwrap();
                let node = map
                    .node(name)
                    .unwrap()
                    .unwrap_or_else(|| panic!("no node {name}"));
                f(&node)
            }
            NodeMapKind::IfaceTl => {
                let map = self.interface.tl_node_map().unwrap();
                let node = map
                    .node(name)
                    .unwrap()
                    .unwrap_or_else(|| panic!("no node {name}"));
                f(&node)
            }
            NodeMapKind::SystemTl => {
                let map = SpinApi::tl_node_map(&self.system).unwrap();
                let node = map
                    .node(name)
                    .unwrap()
                    .unwrap_or_else(|| panic!("no node {name}"));
                f(&node)
            }
        }
    }
}

/// The write and execute methods of `Node`, object-safe.
trait DynNode {
    fn set(&self, value: &NodeValue) -> SpinResult<()>;
    fn write_text(&self, text: &str) -> SpinResult<()>;
    fn set_int(&self, value: i64) -> SpinResult<()>;
    fn exec(&self) -> SpinResult<()>;
}

impl<N: Node> DynNode for N {
    fn set(&self, value: &NodeValue) -> SpinResult<()> {
        self.set_value(value, true)
    }
    fn write_text(&self, text: &str) -> SpinResult<()> {
        self.from_string(text)
    }
    fn set_int(&self, value: i64) -> SpinResult<()> {
        self.enum_set_int_value(value)
    }
    fn exec(&self) -> SpinResult<()> {
        self.execute()
    }
}

fn target(kind: NodeMapKind) -> PolicyTarget<'static> {
    match kind {
        NodeMapKind::IfaceTl => PolicyTarget::interface(),
        NodeMapKind::SystemTl => PolicyTarget::system(),
        kind => PolicyTarget::camera(kind, SERIAL),
    }
}

fn denied(result: &SpinResult<()>, op: PolicyOp) -> bool {
    match result {
        Err(SpinError::PolicyDenied { op: got, .. }) => {
            assert_eq!(*got, op);
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Named rules of plan §9.3
// ---------------------------------------------------------------------------

/// Nodes that reach other rigs' cameras or change a camera's network state:
/// denied in every mode, whatever is granted (plan §9.3, D20).
const ALWAYS_DENIED: [(NodeMapKind, &str); 19] = [
    (NodeMapKind::IfaceTl, "GevDeviceAutoForceIP"),
    (NodeMapKind::IfaceTl, "GevDeviceForceIP"),
    (NodeMapKind::IfaceTl, "GevDeviceForceIPAddress"),
    (NodeMapKind::IfaceTl, "GevDeviceForceSubnetMask"),
    (NodeMapKind::IfaceTl, "GevDeviceForceGateway"),
    (NodeMapKind::IfaceTl, "DeviceUnlock"),
    (NodeMapKind::IfaceTl, "GevDeviceEnableDiscovery"),
    (NodeMapKind::IfaceTl, "GevDeviceDisableDiscovery"),
    (NodeMapKind::IfaceTl, "GevActionAckRequired"),
    (NodeMapKind::IfaceTl, "DeviceUpdateList"),
    (NodeMapKind::TlDevice, "GevDeviceAutoForceIP"),
    (NodeMapKind::TlDevice, "DeviceReset"),
    (NodeMapKind::TlDevice, "GevDeviceDiscoverMaximumPacketSize"),
    (NodeMapKind::TlDevice, "DeviceUserID"),
    (NodeMapKind::Camera, "GevDeviceAutoForceIP"),
    (NodeMapKind::Camera, "GevDeviceForceIP"),
    (NodeMapKind::TlStream, "StreamBufferCountManual"),
    (NodeMapKind::SystemTl, "TLVendorName"),
    // Not in the table at all: default deny.
    (NodeMapKind::Camera, "NodeTheTableHasNeverHeardOf"),
];

#[test]
fn network_reaching_nodes_are_denied_in_every_mode_as_write_and_as_command() {
    for as_command in [false, true] {
        let mut world = one_camera_world();
        for (kind, name) in ALWAYS_DENIED {
            let node = if as_command {
                FakeNode::command(name, WO)
            } else {
                FakeNode::int(name, RW, 0)
            };
            map_for(&mut world, kind, SERIAL).push(node);
        }
        let session = fake_sdk::session(world);
        for name in SETUPS {
            let (mut rig, events) = Rig::open(setup(name));
            if rig.camera.init().is_err() {
                // The camera is outside this setup's scope; its camera
                // nodemap is unreachable, which is a denial already.
                assert!(name.contains("not allowlisted"), "{name}");
            }
            events.take();
            let mut attempts = 0;
            for (kind, node) in ALWAYS_DENIED {
                if kind == NodeMapKind::Camera && !rig.camera.is_initialized().unwrap() {
                    continue;
                }
                let results = rig.node(kind, node, |n| {
                    if as_command {
                        vec![(n.exec(), PolicyOp::Execute)]
                    } else {
                        vec![
                            (n.set(&NodeValue::Int(1)), PolicyOp::Write),
                            (n.write_text("1"), PolicyOp::Write),
                        ]
                    }
                });
                for (result, op) in results {
                    attempts += 1;
                    assert!(denied(&result, op), "{name}: {kind} {node}: {result:?}");
                }
            }
            // Every refusal was reported, and nothing else happened.
            let events = events.take();
            assert_eq!(events.len(), attempts, "{name}");
            assert!(
                events
                    .iter()
                    .all(|e| matches!(e, WrapperEvent::Denied { .. })),
                "{name}"
            );
        }
        session.with(|w| {
            assert_eq!(w.writes, [], "no write reached the SDK");
            assert_eq!(w.executes, [], "no command reached the SDK");
            for function in [
                "spinIntegerSetValueEx",
                "spinNodeFromString",
                "spinCommandExecute",
                "spinEnumerationSetIntValue",
            ] {
                assert_eq!(w.count(function), 0, "{function}");
            }
        });
        session.assert_clean();
    }
}

#[test]
fn discover_max_packet_size_is_denied_in_every_mode() {
    let session = fake_sdk::session(one_camera_world());
    for name in SETUPS {
        let (rig, events) = Rig::open(setup(name));
        let error = rig.camera.discover_max_packet_size().unwrap_err();
        match &error {
            SpinError::PolicyDenied {
                op: PolicyOp::Call,
                target,
                ..
            } => {
                assert_eq!(target, "spinCameraDiscoverMaxPacketSize");
            }
            other => panic!("{name}: {other}"),
        }
        assert!(matches!(
            events.take().last(),
            Some(WrapperEvent::Denied {
                op: PolicyOp::Call,
                ..
            })
        ));
        // The typestate handle goes through the same gate.
        let typed: Camera = rig.camera.into();
        assert!(typed.tl_device_node_map().is_ok());
    }
    session.with(|w| assert_eq!(w.count("spinCameraDiscoverMaxPacketSize"), 0));
    session.assert_clean();
}

#[test]
fn camera_writes_are_scoped_to_the_rig_or_the_allowlist() {
    let mut world = one_camera_world();
    world.plug(0, OTHER);
    world
        .camera_map(OTHER, NodeMapKind::Camera)
        .push(FakeNode::float("ExposureTime", RW, 1.0));
    // A third camera whose serial cannot be read: never in anyone's scope.
    world.plug(0, "unreadable");
    world
        .camera_map("unreadable", NodeMapKind::TlDevice)
        .get_mut("DeviceSerialNumber")
        .access = NA;
    world
        .camera_map("unreadable", NodeMapKind::Camera)
        .push(FakeNode::float("ExposureTime", RW, 1.0));
    let session = fake_sdk::session(world);

    let write_exposure = |camera: &RawCam| {
        let map = camera.node_map(NodeMapKind::Camera).unwrap();
        let node = map.node("ExposureTime").unwrap().unwrap();
        node.set_value(&NodeValue::Float(5000.0), true)
    };

    // Production: the rig is SERIAL only.
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    assert_eq!(
        cameras[2].serial(),
        None,
        "an unreadable serial is None, not a guess"
    );
    for camera in &mut cameras {
        camera.init().unwrap(); // production Inits whatever Python would
    }
    assert!(write_exposure(&cameras[0]).is_ok());
    assert!(denied(&write_exposure(&cameras[1]), PolicyOp::Write));
    assert!(denied(&write_exposure(&cameras[2]), PolicyOp::Write));
    drop((cameras, system));

    // Test mode: the allowlist is SERIAL only; even Init is refused elsewhere.
    let (system, events) = open(test_policy(&[SERIAL]));
    let mut cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    events.take();
    assert!(cameras[0].init().is_ok());
    assert!(denied(&cameras[1].init(), PolicyOp::Init));
    assert!(denied(&cameras[2].init(), PolicyOp::Init));
    assert_eq!(
        events.take(),
        [
            WrapperEvent::Init {
                serial: Some(SERIAL.to_owned())
            },
            WrapperEvent::Denied {
                op: PolicyOp::Init,
                kind: NodeMapKind::Camera,
                serial: Some(OTHER.to_owned()),
                target: OTHER.to_owned()
            },
            WrapperEvent::Denied {
                op: PolicyOp::Init,
                kind: NodeMapKind::Camera,
                serial: None,
                target: String::new()
            },
        ]
    );
    assert!(write_exposure(&cameras[0]).is_ok());
    // (The other cameras are initialised from the production pass above.)
    assert!(denied(&write_exposure(&cameras[1]), PolicyOp::Write));
    assert!(denied(&write_exposure(&cameras[2]), PolicyOp::Write));
    drop((cameras, system));

    session.with(|w| {
        let written: Vec<_> = w.writes.iter().map(|r| r.serial.clone().unwrap()).collect();
        assert_eq!(
            written,
            [SERIAL, SERIAL],
            "only the in-scope camera was ever written"
        );
        assert_eq!(w.camera(OTHER).init_calls, 1, "the production pass only");
        assert_eq!(
            w.camera("unreadable").init_calls,
            1,
            "the production pass only"
        );
    });
    session.assert_clean();
}

#[test]
fn value_rules_and_the_ptp_gate_apply_to_the_value_actually_written() {
    let session = fake_sdk::session(one_camera_world());
    let policy = test_policy(&[SERIAL]);
    let (mut rig, _events) = Rig::open(policy.clone());
    rig.camera.init().unwrap();

    // The packet size is 9000, or 1500 on a link without jumbo packets.
    let size = |v: i64| {
        rig.node(NodeMapKind::Camera, "GevSCPSPacketSize", |n| {
            n.set(&NodeValue::Int(v))
        })
    };
    assert!(denied(&size(1400), PolicyOp::Write));
    assert!(size(1500).is_ok());
    assert!(size(9000).is_ok());
    // ... and nothing else through FromString either.
    let text = rig.node(NodeMapKind::Camera, "GevSCPSPacketSize", |n| {
        n.write_text("1400")
    });
    assert!(denied(&text, PolicyOp::Write));

    // A GevIEEE1588 write needs the PTP gate (production idle window).
    let ptp = || {
        rig.node(NodeMapKind::Camera, "GevIEEE1588", |n| {
            n.set(&NodeValue::Bool(true))
        })
    };
    assert!(denied(&ptp(), PolicyOp::Write));
    policy.set_ptp_window(true);
    assert!(ptp().is_ok());
    policy.set_ptp_window(false);
    assert!(denied(&ptp(), PolicyOp::Write));

    session.with(|w| {
        let log: Vec<_> = w
            .writes
            .iter()
            .map(|r| (r.node.as_str(), r.value.as_str()))
            .collect();
        let sizes = [("GevSCPSPacketSize", "1500"), ("GevSCPSPacketSize", "9000")];
        assert_eq!(log, [sizes[0], sizes[1], ("GevIEEE1588", "1")]);
    });
    drop(rig);
    session.assert_clean();
}

#[test]
fn interface_nodes_selectors_action_keys_and_action_command() {
    let build = || {
        let mut world = one_camera_world();
        world
            .interface_map(0)
            .push(FakeNode::int("IncompatibleDeviceSelector", RW, 0))
            .push(FakeNode::int("DeviceSelector", RW, 0))
            .push(FakeNode::int("GevActionDeviceKey", RW, 0))
            .push(FakeNode::int("GevActionGroupKey", RW, 0))
            .push(FakeNode::int("GevActionGroupMask", RW, 0))
            .push(FakeNode::int("GevActionTime", RW, 0))
            .push(FakeNode::command("ActionCommand", WO));
        world
            .camera_map(SERIAL, NodeMapKind::Camera)
            .push(FakeNode::int("ActionDeviceKey", RW, 0))
            .push(FakeNode::int("ActionGroupKey", RW, 0))
            .push(FakeNode::int("ActionGroupMask", RW, 0));
        world
    };
    let script = |rig: &Rig| {
        let iface = |name: &str, v: i64| {
            rig.node(NodeMapKind::IfaceTl, name, |n| n.set(&NodeValue::Int(v)))
                .unwrap();
        };
        // The health enumerator's selector writes (h:622-631).
        iface("IncompatibleDeviceSelector", 3);
        iface("DeviceSelector", 1);
        // B-10: the recorder writes keys 0 / 1 / 1.
        iface("GevActionDeviceKey", 0);
        iface("GevActionGroupKey", 1);
        iface("GevActionGroupMask", 1);
        iface("GevActionTime", 0);
        for (name, v) in [
            ("ActionDeviceKey", 0),
            ("ActionGroupKey", 1),
            ("ActionGroupMask", 1),
        ] {
            rig.node(NodeMapKind::Camera, name, |n| n.set(&NodeValue::Int(v)))
                .unwrap();
        }
    };
    let written = |session: &fake_sdk::Session| -> Vec<(String, String)> {
        session.with(|w| {
            w.writes
                .iter()
                .map(|r| (r.node.clone(), r.value.clone()))
                .collect()
        })
    };
    let pairs = |keys: [&str; 3]| -> Vec<(String, String)> {
        [
            ("IncompatibleDeviceSelector", "3"),
            ("DeviceSelector", "1"),
            ("GevActionDeviceKey", keys[0]),
            ("GevActionGroupKey", keys[1]),
            ("GevActionGroupMask", keys[2]),
            ("GevActionTime", "0"),
            ("ActionDeviceKey", keys[0]),
            ("ActionGroupKey", keys[1]),
            ("ActionGroupMask", keys[2]),
        ]
        .into_iter()
        .map(|(n, v)| (n.to_owned(), v.to_owned()))
        .collect()
    };

    // Production: the values go out as written.
    let session = fake_sdk::session(build());
    let policy = SafetyPolicy::production();
    let policy = Arc::new(policy);
    let (mut rig, _events) = Rig::open(policy.clone());
    rig.camera.init().unwrap();
    // No rig configured yet: camera writes are out of scope, the trigger is refused.
    let trigger = || rig.node(NodeMapKind::IfaceTl, "ActionCommand", |n| n.exec());
    assert!(denied(&trigger(), PolicyOp::Execute));
    policy.set_rig([SERIAL]);
    script(&rig);
    assert_eq!(written(&session), pairs(["0", "1", "1"]));
    trigger().unwrap();
    policy.clear_rig();
    assert!(denied(&trigger(), PolicyOp::Execute));
    session.with(|w| {
        assert_eq!(
            w.executes,
            [(NodeMapKind::IfaceTl, None, "ActionCommand".to_owned())]
        );
        assert!(w
            .writes
            .iter()
            .take(6)
            .all(|r| r.kind == NodeMapKind::IfaceTl && r.serial.is_none()));
    });
    drop(rig);
    session.assert_clean();
    drop(session);

    // Test mode: both the interface and the camera keys are rewritten to the
    // test values, so a test trigger can never fire production cameras.
    let session = fake_sdk::session(build());
    let policy = test_policy(&[SERIAL]);
    let (mut rig, events) = Rig::open(policy.clone());
    rig.camera.init().unwrap();
    policy.set_rig([SERIAL]);
    events.take();
    script(&rig);
    let device_key = 0x4D43_5452_i64.to_string();
    let group_key = 0x5254_i64.to_string();
    let group_mask = 0x8000_0000_i64.to_string();
    assert_eq!(
        written(&session),
        pairs([&device_key, &group_key, &group_mask])
    );
    // The wrapper's write log shows the value that went out, not the request.
    assert!(events.take().contains(&WrapperEvent::Write {
        kind: NodeMapKind::IfaceTl,
        serial: None,
        node: "GevActionDeviceKey".to_owned(),
        value: NodeValue::Int(0x4D43_5452),
    }));
    // ActionCommand needs every held camera to be allowlisted.
    rig.node(NodeMapKind::IfaceTl, "ActionCommand", |n| n.exec())
        .unwrap();
    policy.set_rig([SERIAL, OTHER]);
    let refused = rig.node(NodeMapKind::IfaceTl, "ActionCommand", |n| n.exec());
    assert!(denied(&refused, PolicyOp::Execute));
    session.with(|w| assert_eq!(w.executes.len(), 1));
    drop(rig);
    session.assert_clean();
}

#[test]
fn tl_device_force_ip_only_inside_force_camera_ip() {
    let mut world = one_camera_world();
    world
        .camera_map(SERIAL, NodeMapKind::TlDevice)
        .push(FakeNode::int("GevDeviceForceIPAddress", RW, 0))
        .push(FakeNode::int("GevDeviceForceSubnetMask", RW, 0))
        .push(FakeNode::int("GevDeviceForceGateway", RW, 0))
        .push(FakeNode::command("GevDeviceForceIP", WO));
    let session = fake_sdk::session(world);
    let policy = production_policy(&[SERIAL]);
    let (rig, _events) = Rig::open(policy.clone());
    let force = || -> Vec<SpinResult<()>> {
        let mut results: Vec<_> = [
            "GevDeviceForceIPAddress",
            "GevDeviceForceSubnetMask",
            "GevDeviceForceGateway",
        ]
        .into_iter()
        .map(|name| {
            rig.node(NodeMapKind::TlDevice, name, |n| {
                n.set(&NodeValue::Int(0x0A00_0001))
            })
        })
        .collect();
        results.push(rig.node(NodeMapKind::TlDevice, "GevDeviceForceIP", |n| n.exec()));
        results
    };
    // Outside force_camera_ip: all four refused, nothing sent. No Init needed
    // for the TL-device nodemap, so the policy is the only gate.
    let outside = force();
    assert!(outside[..3].iter().all(|r| denied(r, PolicyOp::Write)));
    assert!(denied(&outside[3], PolicyOp::Execute));
    session.with(|w| assert!(w.writes.is_empty() && w.executes.is_empty()));
    {
        let _routine = policy.enter(Activity::ForceIp);
        assert!(force().iter().all(Result::is_ok));
    }
    assert!(denied(&force()[3], PolicyOp::Execute));
    session.with(|w| {
        assert_eq!(w.writes.len(), 3);
        assert!(w
            .writes
            .iter()
            .all(|r| r.kind == NodeMapKind::TlDevice && r.serial.as_deref() == Some(SERIAL)));
        assert_eq!(
            w.executes,
            [(
                NodeMapKind::TlDevice,
                Some(SERIAL.to_owned()),
                "GevDeviceForceIP".to_owned()
            )]
        );
        assert_eq!(w.camera(SERIAL).init_calls, 0);
    });
    drop(rig);
    session.assert_clean();
}

// ---------------------------------------------------------------------------
// Completeness sweeps
// ---------------------------------------------------------------------------

/// `true` for the TL-device node the wrapper reads the camera's serial from.
/// A sweep may make it writable but must leave it a string holding the
/// serial: with anything else there the camera has no known serial and every
/// camera-scoped operation is refused (shown by
/// `camera_writes_are_scoped_to_the_rig_or_the_allowlist`).
fn serial_node(kind: NodeMapKind, name: &str) -> bool {
    kind == NodeMapKind::TlDevice && name == "DeviceSerialNumber"
}

/// One operation of a sweep and the value it carries.
#[derive(Debug, Clone)]
enum Attempt {
    Set(NodeValue),
    FromString(String),
    SetInt(i64),
    Execute,
}

/// Every write/execute path the wrapper offers for a fake node, with values
/// the fake itself accepts (so only the policy can refuse).
fn attempts_for(node: &FakeNode) -> Vec<Attempt> {
    if node.ty == T_COMMAND {
        return vec![Attempt::Execute];
    }
    match &node.value {
        Val::Int(v) => vec![
            Attempt::Set(NodeValue::Int(*v)),
            Attempt::FromString(v.to_string()),
        ],
        Val::Float(v) => vec![
            Attempt::Set(NodeValue::Float(*v)),
            Attempt::FromString(v.to_string()),
        ],
        Val::Bool(v) => vec![
            Attempt::Set(NodeValue::Bool(*v)),
            Attempt::FromString(i32::from(*v).to_string()),
        ],
        Val::Str(v) => vec![
            Attempt::Set(NodeValue::Str(v.clone())),
            Attempt::FromString(v.clone()),
        ],
        Val::Enum(i) => vec![
            Attempt::FromString(node.entries[*i].name.clone()),
            Attempt::SetInt(node.entries[*i].value),
        ],
        Val::None => Vec::new(),
    }
}

/// Drive every attempt on every node through the wrapper under every setup,
/// and compare with an independent policy instance: the wrapper refuses
/// exactly what the policy refuses, sends exactly the value the policy
/// returns, and makes no SDK write for a refusal. Returns (allowed, denied).
fn sweep(nodes: &[(NodeMapKind, FakeNode)]) -> (usize, usize) {
    let mut world = World::new();
    world.plug(0, SERIAL);
    for (kind, node) in nodes {
        map_for(&mut world, *kind, SERIAL).push(node.clone());
    }
    // The wrapper identifies the camera by this node; the sweeps keep it a
    // readable string holding the serial (see `serial_node`).
    let serial_node = world
        .camera_map(SERIAL, NodeMapKind::TlDevice)
        .get("DeviceSerialNumber");
    assert_eq!(serial_node.value, Val::Str(SERIAL.to_owned()));
    let session = fake_sdk::session(world);
    // Init under a policy that allows it, so that every setup below can reach
    // the camera nodemap and only write/execute decisions are compared.
    let (mut opener, _events) = Rig::open(production_policy(&[SERIAL]));
    opener.camera.init().unwrap();

    let (mut allowed, mut refused) = (0, 0);
    for name in SETUPS {
        let oracle = setup(name);
        let (rig, events) = Rig::open(setup(name));
        events.take();
        for (kind, node) in nodes {
            for attempt in attempts_for(node) {
                let context = format!("{name}: {kind} {} {attempt:?}", node.name);
                let (before_writes, before_executes, before_calls) = session.with(|w| {
                    let calls: u64 = [
                        "spinIntegerSetValueEx",
                        "spinFloatSetValueEx",
                        "spinBooleanSetValue",
                        "spinStringSetValueEx",
                        "spinNodeFromString",
                        "spinEnumerationSetIntValue",
                        "spinCommandExecute",
                    ]
                    .iter()
                    .map(|f| w.count(f))
                    .sum();
                    (w.writes.len(), w.executes.len(), calls)
                });
                // What the policy says, asked independently of the wrapper.
                let expected: SpinResult<Option<NodeValue>> = match &attempt {
                    Attempt::Set(v) => oracle.check_write(target(*kind), &node.name, v).map(Some),
                    Attempt::FromString(s) => oracle
                        .check_write(target(*kind), &node.name, &NodeValue::Str(s.clone()))
                        .map(Some),
                    Attempt::SetInt(v) => oracle
                        .check_write(target(*kind), &node.name, &NodeValue::Int(*v))
                        .map(Some),
                    Attempt::Execute => oracle
                        .check_execute(target(*kind), &node.name)
                        .map(|()| None),
                };
                let (op, result) = rig.node(*kind, &node.name, |n| match &attempt {
                    Attempt::Set(v) => (PolicyOp::Write, n.set(v)),
                    Attempt::FromString(s) => (PolicyOp::Write, n.write_text(s)),
                    Attempt::SetInt(v) => (PolicyOp::Write, n.set_int(*v)),
                    Attempt::Execute => (PolicyOp::Execute, n.exec()),
                });
                let (writes, executes, calls) = session.with(|w| {
                    let calls: u64 = [
                        "spinIntegerSetValueEx",
                        "spinFloatSetValueEx",
                        "spinBooleanSetValue",
                        "spinStringSetValueEx",
                        "spinNodeFromString",
                        "spinEnumerationSetIntValue",
                        "spinCommandExecute",
                    ]
                    .iter()
                    .map(|f| w.count(f))
                    .sum();
                    (
                        w.writes[before_writes..].to_vec(),
                        w.executes[before_executes..].to_vec(),
                        calls,
                    )
                });
                match expected {
                    Err(_) => {
                        refused += 1;
                        assert!(
                            denied(&result, op),
                            "{context}: expected a denial, got {result:?}"
                        );
                        assert_eq!(
                            calls, before_calls,
                            "{context}: a denied operation reached the SDK"
                        );
                        assert!(writes.is_empty() && executes.is_empty(), "{context}");
                        assert!(
                            matches!(events.take().as_slice(), [WrapperEvent::Denied { .. }]),
                            "{context}"
                        );
                    }
                    Ok(value) => {
                        allowed += 1;
                        assert_eq!(result, Ok(()), "{context}: the policy allows this");
                        assert_eq!(calls, before_calls + 1, "{context}: exactly one SDK call");
                        let serial = match kind {
                            NodeMapKind::IfaceTl | NodeMapKind::SystemTl => None,
                            _ => Some(SERIAL.to_owned()),
                        };
                        match (&attempt, value) {
                            (Attempt::Execute, _) => {
                                assert_eq!(
                                    executes,
                                    [(*kind, serial, node.name.clone())],
                                    "{context}"
                                );
                                assert!(writes.is_empty(), "{context}");
                            }
                            (_, value) => {
                                assert_eq!(writes.len(), 1, "{context}");
                                assert_eq!(
                                    (writes[0].kind, &writes[0].serial, &writes[0].node),
                                    (*kind, &serial, &node.name),
                                    "{context}"
                                );
                                // The value the policy returned (remapped
                                // action keys in test mode) is what was sent.
                                if let (Attempt::Set(_), Some(NodeValue::Int(v))) =
                                    (&attempt, &value)
                                {
                                    assert_eq!(writes[0].value, v.to_string(), "{context}");
                                }
                                assert!(executes.is_empty(), "{context}");
                            }
                        }
                        assert_eq!(events.take().len(), 1, "{context}");
                    }
                }
            }
        }
        drop(rig);
    }
    drop(opener);
    session.assert_clean();
    (allowed, refused)
}

#[test]
fn completeness_over_the_synthetic_nodemap() {
    let fixture = fixture_nodes();
    let table = SafetyPolicy::production();
    let table = table.table();
    let mut nodes = Vec::new();
    let mut kinds = BTreeSet::new();
    for entry in &fixture {
        let is_command = entry.node.ty == T_COMMAND;
        if !(entry.writable || is_command) {
            continue;
        }
        kinds.insert(entry.kind);
        // Completeness (plan §9.3): every writable node and every command of
        // the dump has an explicit decision in policy.toml.
        let rule = table
            .rule_for(entry.kind, &entry.node.name)
            .unwrap_or_else(|| {
                panic!("{} node {} has no policy rule", entry.kind, entry.node.name)
            });
        let covers = match rule.op {
            RuleOp::Any => true,
            RuleOp::Write => !is_command,
            RuleOp::Execute => is_command,
        };
        assert!(
            covers,
            "{} {}: rule {} is for the wrong operation",
            entry.kind, entry.node.name, rule.id
        );
        assert!(
            !serial_node(entry.kind, &entry.node.name),
            "the serial node is read-only"
        );
        nodes.push((entry.kind, entry.node.clone()));
    }
    // The fixture has writable or command nodes in these four nodemaps; its
    // system nodemap is read-only (and is swept as such by the table test).
    assert_eq!(
        kinds.into_iter().collect::<Vec<_>>(),
        [
            NodeMapKind::Camera,
            NodeMapKind::TlDevice,
            NodeMapKind::TlStream,
            NodeMapKind::IfaceTl
        ]
    );
    assert!(
        nodes.len() >= 50,
        "only {} writable/command nodes in the fixture",
        nodes.len()
    );
    let (allowed, refused) = sweep(&nodes);
    println!(
        "synthetic nodemap: {} nodes, {allowed} allowed, {refused} refused",
        nodes.len()
    );
    // Not vacuous in either direction.
    assert!(allowed > 100, "allowed {allowed}");
    assert!(refused > 100, "refused {refused}");
}

#[test]
fn completeness_over_every_node_the_policy_table_names() {
    // Every node of every rule (all quickSpin members of the five nodemaps),
    // as a writable node for write rules and as a command for execute rules;
    // `any` rules get both. Value rules decide the node's type and value.
    let policy = SafetyPolicy::production();
    let table = policy.table();
    let mut as_values = Vec::new();
    let mut as_commands = Vec::new();
    let mut kinds = BTreeSet::new();
    for rule in table.rules() {
        kinds.insert(rule.kind);
        let sample = rule
            .values_test
            .as_ref()
            .or(rule.values_production.as_ref())
            .and_then(|values| values.first().cloned());
        for name in &rule.nodes {
            if serial_node(rule.kind, name) {
                as_values.push((rule.kind, FakeNode::string(name, RW, SERIAL)));
                continue;
            }
            if matches!(rule.op, RuleOp::Write | RuleOp::Any) {
                let node = match &sample {
                    Some(NodeValue::Bool(v)) => FakeNode::boolean(name, RW, *v),
                    Some(NodeValue::Float(v)) => FakeNode::float(name, RW, *v),
                    Some(NodeValue::Str(v)) => FakeNode::string(name, RW, v),
                    Some(NodeValue::Int(v)) => FakeNode::int(name, RW, *v),
                    None => FakeNode::int(name, RW, 1),
                };
                as_values.push((rule.kind, node));
            }
            if matches!(rule.op, RuleOp::Execute | RuleOp::Any) {
                as_commands.push((rule.kind, FakeNode::command(name, WO)));
            }
        }
    }
    assert_eq!(
        kinds.len(),
        5,
        "the table has rules for all five nodemap kinds"
    );
    assert!(as_values.len() + as_commands.len() > 1500);
    let (allowed_w, refused_w) = sweep(&as_values);
    let (allowed_x, refused_x) = sweep(&as_commands);
    println!(
        "policy table: {} value nodes ({allowed_w} allowed, {refused_w} refused), \
         {} command nodes ({allowed_x} allowed, {refused_x} refused)",
        as_values.len(),
        as_commands.len()
    );
    assert!(
        allowed_w > 100 && refused_w > 3000,
        "writes: {allowed_w} allowed, {refused_w} refused"
    );
    assert!(
        allowed_x > 5 && refused_x > 3000,
        "commands: {allowed_x} allowed, {refused_x} refused"
    );
}
