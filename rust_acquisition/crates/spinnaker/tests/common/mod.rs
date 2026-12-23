//! Shared support for the `spinnaker` integration tests: the counting C-level
//! fake of `libSpinnaker_C` ([`fake_sdk`]), a JSON reader for the nodemap
//! fixture ([`json`]) and helpers to build fake worlds and open the wrapper on
//! them.
//!
//! Each integration test is its own crate and uses a different part of this
//! module, hence the `dead_code` allowance.
#![allow(dead_code)]

pub mod fake_sdk;
pub mod json;

use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;
use spin_api::policy::{SafetyPolicy, TestGrants};
use spin_api::NodeMapKind;
use spinnaker::system::{EventSink, System, WrapperEvent};

use fake_sdk::{FakeMap, FakeNode, Owner, World, NA, RO, RW, WO};
use json::Json;

/// The camera every single-camera test uses.
pub const SERIAL: &str = "23336091";

/// A production-mode policy whose rig is `serials`: writes of the recorder's
/// own script are allowed on exactly those cameras.
pub fn production_policy(serials: &[&str]) -> Arc<SafetyPolicy> {
    let policy = SafetyPolicy::production();
    policy.set_rig(serials.iter().copied());
    Arc::new(policy)
}

/// A test-mode policy with `serials` allowlisted and no further grants.
pub fn test_policy(serials: &[&str]) -> Arc<SafetyPolicy> {
    Arc::new(SafetyPolicy::test(TestGrants::allowlist(serials.iter().copied())).unwrap())
}

/// The events a [`System`] reported, in order.
#[derive(Clone, Default)]
pub struct Events(Arc<Mutex<Vec<WrapperEvent>>>);

impl Events {
    pub fn sink(&self) -> EventSink {
        let events = Arc::clone(&self.0);
        Arc::new(move |event| events.lock().push(event.clone()))
    }
    pub fn take(&self) -> Vec<WrapperEvent> {
        std::mem::take(&mut self.0.lock())
    }
    pub fn snapshot(&self) -> Vec<WrapperEvent> {
        self.0.lock().clone()
    }
}

/// Open the wrapper on the fake.
pub fn open(policy: Arc<SafetyPolicy>) -> (System, Events) {
    let events = Events::default();
    let system = System::open_with(&fake_sdk::FAKE, policy, Some(events.sink()))
        .expect("the fake system opens");
    (system, events)
}

/// A world with one camera ([`SERIAL`]) carrying a small hand-written camera
/// nodemap that has one node of every type `SimpleCam` distinguishes.
pub fn one_camera_world() -> World {
    let mut world = World::new();
    world.plug(0, SERIAL);
    let map = world.camera_map(SERIAL, NodeMapKind::Camera);
    map.push(FakeNode::category("Root"))
        .push(FakeNode::string(
            "DeviceModelName",
            RO,
            "Blackfly S BFS-PGE-31S4C",
        ))
        .push(FakeNode::string("DeviceUserID", RW, ""))
        .push(FakeNode::int_max("Width", RW, 2048, 2048))
        .push(FakeNode::int("GevSCPSPacketSize", RW, 1400))
        .push(FakeNode::float("ExposureTime", RW, 15000.0))
        .push(FakeNode::float("Gain", NA, 0.0))
        .push(FakeNode::float("DeviceTemperature", RO, 41.5))
        .push(FakeNode::boolean("ReverseX", RW, false))
        .push(FakeNode::boolean("GevIEEE1588", RW, true))
        .push(FakeNode::enumeration(
            "GainAuto",
            RW,
            &[("Off", 0), ("Once", 1), ("Continuous", 2)],
            "Continuous",
        ))
        .push(FakeNode::enumeration(
            "PixelFormat",
            RO,
            &[("Mono8", 0), ("BayerRG8", 1)],
            "BayerRG8",
        ))
        .push(FakeNode::enumeration(
            "UserSetSelector",
            RW,
            &[("Default", 0), ("UserSet0", 1)],
            "UserSet0",
        ))
        .push(FakeNode::command("TimestampLatch", WO))
        .push(FakeNode::int("TimestampLatchValue", RO, 123_456_789))
        .push(FakeNode::command("UserSetLoad", WO))
        .push(FakeNode::command("DeviceReset", WO));
    world
}

/// `rust_acquisition/fixtures/nodemap/synthetic_bfs.json`.
pub fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/nodemap/synthetic_bfs.json")
}

/// One node of the nodemap fixture, reduced to what the policy tests need.
#[derive(Debug, Clone)]
pub struct FixtureNode {
    pub kind: NodeMapKind,
    pub node: FakeNode,
    /// The node is writable (or, for a command, executable) in at least one
    /// acquisition state.
    pub writable: bool,
}

/// The fixture's five nodemaps as fake nodes. Every node is given the most
/// permissive access mode it has in any acquisition state, so that the fake
/// SDK itself never refuses a write and only the policy decides.
pub fn fixture_nodes() -> Vec<FixtureNode> {
    let path = fixture_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let doc = Json::parse(&text).expect("the nodemap fixture is JSON");
    assert_eq!(doc.get("schema").and_then(Json::str), Some("mct-nodemap"));
    let maps = [
        ("camera", NodeMapKind::Camera),
        ("tl_device", NodeMapKind::TlDevice),
        ("tl_stream", NodeMapKind::TlStream),
        ("tl_interface", NodeMapKind::IfaceTl),
        ("tl_system", NodeMapKind::SystemTl),
    ];
    let mut out = Vec::new();
    for (key, kind) in maps {
        let nodes = doc
            .get("maps")
            .and_then(|m| m.get(key))
            .and_then(|m| m.get("nodes"))
            .unwrap_or_else(|| panic!("the fixture has no {key} nodemap"))
            .array();
        assert!(!nodes.is_empty(), "the {key} nodemap is empty");
        for raw in nodes {
            out.push(fixture_node(kind, raw));
        }
    }
    out
}

fn fixture_node(kind: NodeMapKind, raw: &Json) -> FixtureNode {
    let name = raw
        .get("name")
        .and_then(Json::str)
        .expect("a node has a name");
    let ty = raw
        .get("type")
        .and_then(Json::str)
        .expect("a node has a type");
    let modes: Vec<&str> = match raw.get("access").expect("a node has an access mode") {
        Json::String(mode) => vec![mode],
        Json::Object(states) => states.values().filter_map(Json::str).collect(),
        other => panic!("{name}: unexpected access {other:?}"),
    };
    let writable = modes.iter().any(|m| matches!(*m, "RW" | "WO"));
    let readable = modes.iter().any(|m| matches!(*m, "RW" | "RO"));
    let access = match (readable, writable) {
        (true, true) => RW,
        (false, true) => WO,
        (true, false) => RO,
        (false, false) => NA,
    };
    let value = raw.get("value");
    let node = match ty {
        "integer" => FakeNode::int(name, access, value.and_then(Json::int).unwrap_or(0)),
        "float" => FakeNode::float(name, access, value.and_then(Json::float).unwrap_or(0.0)),
        "boolean" => FakeNode::boolean(name, access, matches!(value, Some(Json::Bool(true)))),
        "string" => FakeNode::string(name, access, value.and_then(Json::str).unwrap_or("")),
        "command" => FakeNode::command(name, access),
        "category" => FakeNode::category(name),
        "enumeration" => {
            let entries: Vec<(&str, i64)> = raw
                .get("entries")
                .map(Json::array)
                .unwrap_or_default()
                .iter()
                .map(|e| {
                    (
                        e.get("name")
                            .and_then(Json::str)
                            .expect("an entry has a name"),
                        e.get("value")
                            .and_then(Json::int)
                            .expect("an entry has a value"),
                    )
                })
                .collect();
            let current = value.and_then(Json::str).unwrap_or(entries[0].0);
            FakeNode::enumeration(name, access, &entries, current)
        }
        other => panic!("{name}: unknown node type {other}"),
    };
    FixtureNode {
        kind,
        node,
        writable,
    }
}

/// The fake map of `kind` for the single camera / interface / system of a
/// [`one_camera_world`]-shaped world.
pub fn map_for<'w>(world: &'w mut World, kind: NodeMapKind, serial: &str) -> &'w mut FakeMap {
    match kind {
        NodeMapKind::Camera | NodeMapKind::TlDevice | NodeMapKind::TlStream => {
            world.camera_map(serial, kind)
        }
        NodeMapKind::IfaceTl => world.interface_map(0),
        NodeMapKind::SystemTl => world.system_tl_map(),
    }
}

/// `true` if `map` belongs to a camera.
pub fn camera_owned(map: &FakeMap) -> bool {
    matches!(map.owner, Owner::Camera(_))
}
