//! A `ScriptedRig` driven into the exact state of an oracle run, with a hook
//! where the oracle's grab threads ran (WP22 test support).
//!
//! `tests/replay_grab.rs` includes this file as a module. It replays the
//! Python oracle's `nodeops/global.jsonl` of an engine fixture on
//! `ScriptedSpin`, entry by entry, exactly as `tests/scripted_oracle_replay.rs`
//! (WP20) does: every configure, start, teardown and maintenance call is made
//! through the `spin-api` traits and what `ScriptedSpin` logs for it must equal
//! the oracle's entry. The cameras therefore reach each trial with the node
//! values, acquisition ordinal, device clock and liveness the oracle's cameras
//! had, which is what makes frame ids, timestamps, chunk data and scripted
//! faults of the trial equal to the oracle's.
//!
//! The difference from the WP20 test is the grab phase. There the oracle's
//! per-camera grab log is replayed call by call. Here the caller supplies a
//! [`GrabHook`]: it is handed every initialised camera at the point of a
//! trial where the oracle's grab threads were running (after the phase's
//! setup entries, before its teardown entries) and runs the **real grab loop**
//! on them.
//!
//! The call-mapping code (`Replay` and its `*_step` methods, `NodeDyn`) is
//! taken from `tests/scripted_oracle_replay.rs` unchanged; that file documents
//! the mapping table. It is duplicated because a file under `tests/` cannot be
//! shared between test crates without a common support module, which is
//! outside WP22's paths (follow-up for WP99: move it to one).
//!
//! Compiled on its own (cargo builds every `tests/*.rs` as a test crate) this
//! file has no tests.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::Value;

use acquisition_core::scripted::{
    diff_oracle_log, OpEntry, Part, RigOptions, Scenario, ScriptedCamera, ScriptedInterface,
    ScriptedRig, ScriptedSpin,
};
use spin_api::policy::Activity;
use spin_api::simple_cam::SimpleCam;
use spin_api::{
    Discover, InterfaceOps, InterfaceType, Node, NodeMap, NodeMapKind, NodeValue, RawCamera,
    SimpleCamOps, SpinApi, SpinResult,
};

/// One camera's `simple_pyspin.Camera`, shared between the driver and its grab thread.
pub type Shared = Arc<Mutex<SimpleCam<ScriptedCamera>>>;

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

pub fn read_jsonl(text: &str) -> Vec<Value> {
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("jsonl")).collect()
}

pub fn read_gz(path: &Path) -> String {
    let output = Command::new("gzip").arg("-dc").arg(path).output().expect("run gzip -dc");
    assert!(output.status.success(), "gzip -dc {} failed", path.display());
    String::from_utf8(output.stdout).expect("utf-8")
}

pub fn text<'a>(entry: &'a Value, key: &str) -> &'a str {
    entry.get(key).and_then(Value::as_str).unwrap_or("")
}

/// A logged value as the `NodeValue` that was written: by JSON type, which is
/// the type the oracle wrote (it logs the coerced value on success and the
/// original one on failure).
fn node_value(raw: &Value) -> NodeValue {
    match raw {
        Value::Bool(b) => NodeValue::Bool(*b),
        Value::Number(n) if n.is_f64() => NodeValue::Float(n.as_f64().expect("float")),
        Value::Number(n) => NodeValue::Int(n.as_i64().expect("int")),
        Value::String(s) => NodeValue::Str(s.clone()),
        other => panic!("unexpected logged value {other}"),
    }
}

fn map_kind(name: &str) -> NodeMapKind {
    match name {
        "camera" => NodeMapKind::Camera,
        "tl_device" => NodeMapKind::TlDevice,
        "tl_stream" => NodeMapKind::TlStream,
        other => panic!("unexpected camera map {other}"),
    }
}

/// Which Rust entries a call may add beyond the oracle's.
#[derive(Clone, Copy, Default)]
struct Extra {
    /// Successful `GetNodeMap` entries (re-resolving a node the oracle held).
    node_map: bool,
    /// Successful `GetNode` entries.
    node: bool,
    /// `GetByIndex` entries (one per handle of a returned list).
    by_index: bool,
}

impl Extra {
    const NONE: Self = Self { node_map: false, node: false, by_index: false };
    const LOOKUPS: Self = Self { node_map: true, node: true, by_index: false };
    const NODE_MAP: Self = Self { node_map: true, node: false, by_index: false };
    const BY_INDEX: Self = Self { node_map: false, node: false, by_index: true };
}

#[derive(Default)]
struct CamSlot {
    /// The handle most recently obtained from a system camera list.
    pending: Option<ScriptedCamera>,
    simple: Option<Shared>,
    /// The node of the last explicit `GetNode`, while later entries stay on it.
    explicit: Option<(String, String)>,
    /// What `GetEntryByName(...).GetValue()` returned, per `(node, symbol)`.
    entry_values: HashMap<(String, String), i64>,
}

struct Replay {
    name: String,
    rig: ScriptedRig,
    scenario: Scenario,
    entries: Vec<Value>,
    consumed: Vec<bool>,
    systems: Vec<ScriptedSpin>,
    ifaces: HashMap<String, ScriptedInterface>,
    iface_lists: HashMap<String, Vec<ScriptedCamera>>,
    system_list: Vec<ScriptedCamera>,
    cams: BTreeMap<String, CamSlot>,
    steps_applied: HashSet<usize>,
    calls: usize,
}

impl Replay {
    fn fail(&self, at: usize, message: &str) -> ! {
        panic!("{}: oracle entry {} ({}): {message}", self.name, at, self.entries[at]);
    }

    /// The next unconsumed non-grab entry after `at` in the same phase for
    /// which `same` holds.
    fn next_where(&self, at: usize, same: impl Fn(&Value) -> bool) -> Option<usize> {
        let phase = &self.entries[at]["phase"];
        (at + 1..self.entries.len())
            .take_while(|&j| &self.entries[j]["phase"] == phase)
            .find(|&j| !self.consumed[j] && same(&self.entries[j]))
    }

    fn next_same_scope(&self, at: usize) -> Option<usize> {
        let scope = self.entries[at]["scope"].clone();
        self.next_where(at, |e| e["scope"] == scope)
    }

    fn next_same_thread(&self, at: usize) -> Option<usize> {
        let thread = self.entries[at]["thread"].clone();
        self.next_where(at, |e| e["thread"] == thread)
    }

    /// Compare what the replay thread logged since `mark` with the oracle
    /// entries `oracle`, allowing the `extra` Rust-only entries.
    fn check(&mut self, mark: usize, oracle: &[usize], extra: Extra) -> Vec<OpEntry> {
        let all: Vec<OpEntry> =
            self.rig.oplog().since(mark).into_iter().filter(|e| e.part != Part::Grab).collect();
        let kept: Vec<Value> = all
            .iter()
            .filter(|e| {
                let lookup = e.is_successful_lookup();
                !((extra.node_map && lookup && e.op == "GetNodeMap")
                    || (extra.node && lookup && e.op == "GetNode")
                    || (extra.by_index && e.op == "GetByIndex" && e.error.is_none()))
            })
            .map(OpEntry::to_json)
            .collect();
        let want: Vec<Value> = oracle.iter().map(|&i| self.entries[i].clone()).collect();
        if let Err(difference) = diff_oracle_log(&kept, &want) {
            panic!(
                "{}: at oracle entry {}: {difference}\n  rust logged: {}\n  oracle: {}",
                self.name,
                oracle[0],
                serde_json::to_string(&all.iter().map(OpEntry::to_json).collect::<Vec<_>>()).unwrap(),
                serde_json::to_string(&want).unwrap(),
            );
        }
        for &i in oracle {
            self.consumed[i] = true;
        }
        self.calls += 1;
        all
    }

    fn mark(&self) -> usize {
        self.rig.oplog().len()
    }

    fn system(&self, at: usize) -> &ScriptedSpin {
        self.systems.last().unwrap_or_else(|| self.fail(at, "no system instance is held"))
    }

    fn slot(&mut self, serial: &str) -> &mut CamSlot {
        self.cams.entry(serial.to_owned()).or_default()
    }

    /// Run `f` on the camera's `CameraPtr`: the facade's handle if one exists,
    /// otherwise the handle from the last list.
    fn with_raw<R>(&mut self, at: usize, serial: &str, f: impl FnOnce(&mut ScriptedCamera) -> R) -> R {
        let slot = self.cams.get_mut(serial);
        match slot {
            Some(CamSlot { simple: Some(simple), .. }) => {
                let mut guard = simple.lock();
                f(guard.raw_mut().expect("the facade holds its handle"))
            }
            Some(CamSlot { pending: Some(raw), .. }) => f(raw),
            _ => {
                // A handle of a camera list the oracle iterated.
                let listed = self
                    .iface_lists
                    .values_mut()
                    .flatten()
                    .chain(self.system_list.iter_mut())
                    .find(|c| c.serial() == serial);
                match listed {
                    Some(raw) => f(raw),
                    None => self.fail(at, "no handle for this camera"),
                }
            }
        }
    }

    /// One node operation through the nodemap traits (lookups included).
    fn with_node<R>(
        &mut self,
        at: usize,
        f: impl FnOnce(&dyn Fn() -> String, Option<&dyn NodeDyn>) -> R,
    ) -> R {
        let entry = self.entries[at].clone();
        let scope = text(&entry, "scope").to_owned();
        let map = text(&entry, "map").to_owned();
        let node = text(&entry, "node").to_owned();
        let describe = || format!("{scope} {map} {node}");
        if let Some(serial) = scope.strip_prefix("cam:") {
            let kind = map_kind(&map);
            self.with_raw(at, serial, |raw| match raw.node_map(kind) {
                Ok(node_map) => match node_map.node(&node) {
                    Ok(Some(found)) => f(&describe, Some(&found)),
                    Ok(None) | Err(_) => f(&describe, None),
                },
                Err(_) => f(&describe, None),
            })
        } else {
            let iface = self.ifaces.get(&scope).unwrap_or_else(|| self.fail(at, "no interface handle"));
            let node_map = iface.tl_node_map().expect("interface nodemap");
            assert_eq!(node_map.kind(), NodeMapKind::IfaceTl);
            match node_map.node(&node) {
                Ok(Some(found)) => f(&describe, Some(&found)),
                _ => f(&describe, None),
            }
        }
    }

    /// Replay the oracle entry at `at` (and the entries that belong to the
    /// same call).
    fn step(&mut self, at: usize) {
        let entry = self.entries[at].clone();
        let scope = text(&entry, "scope").to_owned();
        let op = text(&entry, "op").to_owned();
        let mark = self.mark();
        if scope == "system" {
            self.system_step(at, &entry, &op, mark);
        } else if scope.starts_with("iface:") {
            self.iface_step(at, &entry, &scope, &op, mark);
        } else if let Some(serial) = scope.strip_prefix("cam:") {
            self.camera_step(at, &entry, serial, &op, mark);
        } else {
            self.fail(at, "unknown scope");
        }
    }

    fn system_step(&mut self, at: usize, entry: &Value, op: &str, mark: usize) {
        match op {
            "GetInstance" => {
                let system = self.rig.system();
                self.systems.push(system);
                self.check(mark, &[at], Extra::NONE);
            }
            "ReleaseInstance" => {
                let system = self.systems.pop().unwrap_or_else(|| self.fail(at, "no system to release"));
                system.release_instance().expect("ReleaseInstance");
                self.check(mark, &[at], Extra::NONE);
            }
            "GetInterfaces" => {
                let interfaces = self.system(at).interfaces().expect("GetInterfaces");
                self.ifaces = interfaces.into_iter().map(|i| (format!("iface:{}", i.id()), i)).collect();
                self.check(mark, &[at], Extra::NONE);
            }
            "discover" => {
                let args = &entry["args"];
                let discover = Discover::system(args["update_ifaces"] == 1, args["update_cams"] == 1);
                // The handles the same thread takes from this list.
                let mut taken = Vec::new();
                let mut cursor = at;
                while let Some(next) = self.next_same_thread(cursor) {
                    let e = &self.entries[next];
                    if !matches!(text(e, "op"), "GetBySerial" | "GetByIndex") || text(e, "scope").starts_with("iface:")
                    {
                        break;
                    }
                    taken.push(next);
                    cursor = next;
                    if text(e, "op") == "GetBySerial" {
                        break;
                    }
                }
                let first_op = taken.first().map(|&i| text(&self.entries[i], "op").to_owned());
                match (first_op.as_deref(), taken.len()) {
                    (Some("GetBySerial"), _) => {
                        let serial = text(&self.entries[taken[0]]["args"], "serial").to_owned();
                        let found = self.system(at).camera_by_serial(discover, &serial).expect("discovery");
                        let in_oracle = text(&self.entries[taken[0]], "scope") != "system";
                        assert_eq!(found.is_some(), in_oracle, "{}: GetBySerial({serial})", self.name);
                        if let Some(handle) = found {
                            assert_eq!(handle.serial(), serial);
                            self.slot(&serial).pending = Some(handle);
                        }
                        self.check(mark, &[at, taken[0]], Extra::NONE);
                    }
                    (Some("GetByIndex"), 1) => {
                        let index = self.entries[taken[0]]["args"]["index"].as_u64().expect("index");
                        let found = self
                            .system(at)
                            .camera_by_index(discover, usize::try_from(index).unwrap())
                            .expect("discovery");
                        if let Some(handle) = found {
                            let serial = handle.serial().to_owned();
                            self.slot(&serial).pending = Some(handle);
                        }
                        self.check(mark, &[at, taken[0]], Extra::NONE);
                    }
                    (Some(_), _) => {
                        // The oracle iterated the whole list: every handle is logged on both sides.
                        self.system_list = self.system(at).cameras(discover).expect("discovery");
                        let mut group = vec![at];
                        group.extend(&taken);
                        self.check(mark, &group, Extra::NONE);
                    }
                    (None, _) => {
                        // The oracle only counted the list.
                        self.system_list = self.system(at).cameras(discover).expect("discovery");
                        self.check(mark, &[at], Extra::BY_INDEX);
                    }
                }
            }
            "Clear" => {
                // Python-only: the list is dropped.
                if text(&entry["args"], "list") == "cameras" {
                    self.system_list.clear();
                }
                self.consumed[at] = true;
            }
            other => self.fail(at, &format!("no replay rule for system op {other}")),
        }
    }

    fn iface_step(&mut self, at: usize, entry: &Value, scope: &str, op: &str, mark: usize) {
        if entry.get("map").is_some() {
            return self.node_step(at, entry, op, mark);
        }
        let iface = self.ifaces.get_mut(scope).unwrap_or_else(|| panic!("{}: no handle for {scope}", self.name));
        match op {
            "UpdateCameras" => {
                let changed = iface.update_cameras().expect("UpdateCameras");
                assert_eq!(Value::Bool(changed), entry["value"], "{}: UpdateCameras result", self.name);
                self.check(mark, &[at], Extra::NONE);
            }
            "discover" => {
                let discover = Discover::interface(entry["args"]["update_cams"] == 1);
                let list = iface.cameras(discover).expect("interface discovery");
                let logged = self.check(mark, &[at], Extra::BY_INDEX);
                // Every handle of the list was logged as GetByIndex on its camera.
                let by_index: Vec<&str> =
                    logged.iter().filter(|e| e.op == "GetByIndex").map(|e| &*e.scope).collect();
                let want: Vec<String> = list.iter().map(|c| format!("cam:{}", c.serial())).collect();
                assert_eq!(by_index, want, "{}: one GetByIndex per handle", self.name);
                self.iface_lists.insert(scope.to_owned(), list);
            }
            "GetBySerial" => {
                // A serial the list does not hold (the oracle logs it on the list's scope).
                assert_eq!(entry["value"], Value::Bool(false));
                let serial = text(&entry["args"], "serial");
                let list = self.iface_lists.get(scope).map(Vec::as_slice).unwrap_or_default();
                assert!(
                    list.iter().all(|c| c.serial() != serial),
                    "{}: {serial} must be absent from {scope}",
                    self.name
                );
                self.consumed[at] = true;
            }
            "IsCameraInUse" => {
                let in_use = iface.is_in_use().expect("IsInUse");
                assert_eq!(Value::Bool(in_use), entry["value"]);
                self.check(mark, &[at], Extra::NONE);
            }
            "Clear" => {
                self.iface_lists.remove(scope);
                self.consumed[at] = true;
            }
            other => self.fail(at, &format!("no replay rule for interface op {other}")),
        }
    }

    fn camera_step(&mut self, at: usize, entry: &Value, serial: &str, op: &str, mark: usize) {
        if entry.get("map").is_some() && !matches!(op, "GetNodeMap" | "GetNodes") {
            return self.node_step(at, entry, op, mark);
        }
        match op {
            "GetBySerial" => {
                // From an interface's list: the Rust side logged GetByIndex for this handle.
                let held = self.iface_lists.values().flatten().any(|c| c.serial() == serial);
                if !held {
                    self.fail(at, "GetBySerial for a camera that no interface list holds");
                }
                self.consumed[at] = true;
            }
            "GetByIndex" => {
                // The oracle iterates a camera list lazily; the Rust list call
                // logged this handle's GetByIndex when the list was returned.
                let index = entry["args"]["index"].as_u64().and_then(|i| usize::try_from(i).ok());
                let listed = self
                    .iface_lists
                    .values()
                    .chain(std::iter::once(&self.system_list))
                    .any(|list| index.and_then(|i| list.get(i)).is_some_and(|c| c.serial() == serial));
                if !listed {
                    self.fail(at, "GetByIndex does not name this camera's place in a held camera list");
                }
                self.consumed[at] = true;
            }
            "IsValid" => {
                let handle = self.iface_lists.values().flatten().find(|c| c.serial() == serial);
                let valid = match handle {
                    Some(handle) => handle.is_valid(),
                    None => self.with_raw(at, serial, |raw| raw.is_valid()),
                };
                assert_eq!(Value::Bool(valid), entry["value"]);
                self.check(mark, &[at], Extra::NONE);
            }
            "Init" => {
                let next = self.next_same_scope(at);
                let after = next.and_then(|n| self.next_same_scope(n));
                let facade = match (next, after) {
                    (Some(n), Some(a))
                        if text(&self.entries[n], "op") == "GetNodeMap" && text(&self.entries[a], "op") == "GetNodes" =>
                    {
                        Some([at, n, a])
                    }
                    _ => None,
                };
                match facade {
                    Some(group) => {
                        // simple_pyspin.Camera(serial).init()
                        let raw = self.slot(serial).pending.take().unwrap_or_else(|| {
                            panic!("{}: Init of {serial} without a handle from a camera list", self.name)
                        });
                        let mut simple = SimpleCam::new(raw);
                        simple.init().expect("SimpleCam::init");
                        let nodes = self.entries[group[2]]["value"].as_u64().expect("GetNodes count");
                        assert_eq!(simple.node_types().len() as u64, nodes);
                        self.slot(serial).simple = Some(Arc::new(Mutex::new(simple)));
                        self.check(mark, &group, Extra::NONE);
                    }
                    None => {
                        let result = self.with_raw(at, serial, |raw| raw.init());
                        self.expect_outcome(at, &result);
                        self.check(mark, &[at], Extra::NONE);
                    }
                }
            }
            "DeInit" => {
                let result = self.with_raw(at, serial, |raw| raw.deinit());
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::NONE);
            }
            "BeginAcquisition" | "EndAcquisition" => {
                let begin = op == "BeginAcquisition";
                let simple = self.cams.get(serial).and_then(|s| s.simple.clone());
                let result = match simple {
                    Some(simple) => {
                        let mut cam = simple.lock();
                        match (begin, cam.is_running()) {
                            (true, false) => cam.start(),
                            (false, true) => cam.stop(),
                            (true, true) => cam.raw_mut().expect("handle").begin_acquisition(),
                            (false, false) => cam.raw_mut().expect("handle").end_acquisition(),
                        }
                    }
                    None => self.with_raw(at, serial, |raw| {
                        if begin {
                            raw.begin_acquisition()
                        } else {
                            raw.end_acquisition()
                        }
                    }),
                };
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::NONE);
            }
            "GetNodeMap" => {
                let result = self.with_raw(at, serial, |raw| raw.node_map(NodeMapKind::Camera).map(|_| ()));
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::NONE);
            }
            other => self.fail(at, &format!("no replay rule for camera op {other}")),
        }
    }

    fn expect_outcome<T>(&self, at: usize, result: &SpinResult<T>) {
        let want = self.entries[at].get("error").and_then(Value::as_str);
        let got = result.as_ref().err().map(ToString::to_string);
        if got.as_deref() != want {
            self.fail(at, &format!("the call returned {got:?}"));
        }
    }

    /// A node-level entry: through `SimpleCam` where simple_pyspin made the
    /// access, through the nodemap traits otherwise.
    fn node_step(&mut self, at: usize, entry: &Value, op: &str, mark: usize) {
        let scope = text(entry, "scope").to_owned();
        let map = text(entry, "map").to_owned();
        let node = text(entry, "node").to_owned();
        let serial = scope.strip_prefix("cam:").map(str::to_owned);

        if op == "GetNode" {
            let serial = serial.unwrap_or_else(|| self.fail(at, "GetNode on a non-camera scope"));
            let found = self.with_raw(at, &serial, |raw| match raw.node_map(map_kind(&map)) {
                Ok(node_map) => node_map.node(&node).map(|n| n.is_some()),
                Err(error) => Err(error),
            });
            self.expect_outcome(at, &found);
            if let Ok(found) = found {
                assert_eq!(Value::Bool(found), entry["value"]);
            }
            self.slot(&serial).explicit = Some((map, node));
            self.check(mark, &[at], Extra::NODE_MAP);
            return;
        }

        // simple_pyspin's attribute access: the camera map, with no explicit
        // GetNode of this node pending.
        let through_facade = match &serial {
            Some(serial) if map == "camera" => {
                let slot = self.slot(serial);
                if slot.explicit.as_ref().is_some_and(|(m, n)| *m == map && *n == node) {
                    false
                } else {
                    slot.explicit = None;
                    slot.simple.is_some()
                }
            }
            _ => false,
        };
        if through_facade {
            let serial = serial.expect("camera scope");
            let simple = self.slot(&serial).simple.clone().expect("facade");
            self.facade_step(at, entry, op, &node, &simple, mark);
            return;
        }

        match op {
            "is_available" | "is_readable" | "is_writable" => {
                let result = self.with_node(at, |describe, found| {
                    found.unwrap_or_else(|| panic!("node {} not found", describe())).access_mode_dyn()
                });
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::LOOKUPS);
            }
            "read" => {
                let result = self.with_node(at, |describe, found| {
                    found.unwrap_or_else(|| panic!("node {} not found", describe())).read_dyn()
                });
                self.expect_outcome(at, &result);
                if let Ok(value) = &result {
                    assert_eq!(*value, node_value(&entry["value"]), "{}: value of {node}", self.name);
                }
                self.check(mark, &[at], Extra::LOOKUPS);
            }
            "write" => {
                let value = node_value(&entry["value"]);
                let result = self.with_node(at, |describe, found| {
                    found.unwrap_or_else(|| panic!("node {} not found", describe())).write_dyn(&value)
                });
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::LOOKUPS);
            }
            "exec" => {
                let result = self.with_node(at, |describe, found| {
                    found.unwrap_or_else(|| panic!("node {} not found", describe())).execute_dyn()
                });
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::LOOKUPS);
            }
            "entry" => {
                // GetEntryByName, then IsAvailable(entry), then entry.GetValue().
                let symbol = text(entry, "value").to_owned();
                let mut group = vec![at];
                if entry.get("error").is_none() {
                    if let Some(next) = self.next_same_scope(at) {
                        let e = &self.entries[next];
                        if text(e, "op") == "is_available" && text(e, "node") == node {
                            group.push(next);
                        }
                    }
                }
                let result = self.with_node(at, |describe, found| {
                    found.unwrap_or_else(|| panic!("node {} not found", describe())).entry_dyn(&symbol)
                });
                if let (Ok(Some(value)), Some(serial)) = (&result, &serial) {
                    self.slot(serial).entry_values.insert((node.clone(), symbol), *value);
                }
                self.check(mark, &group, Extra::LOOKUPS);
            }
            "write_int" => {
                // The oracle logs the symbol it resolved; the integer is the one
                // GetEntryByName returned for it.
                let serial = serial.unwrap_or_else(|| self.fail(at, "write_int on a non-camera scope"));
                let key = (node.clone(), text(entry, "value").to_owned());
                let value = self.slot(&serial).entry_values.get(&key).copied();
                let Some(value) = value else {
                    self.fail(at, "SetIntValue without a preceding entry lookup");
                };
                let result = self.with_node(at, |describe, found| {
                    found.unwrap_or_else(|| panic!("node {} not found", describe())).set_int_dyn(value)
                });
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::LOOKUPS);
            }
            other => self.fail(at, &format!("no replay rule for node op {other}")),
        }
    }

    /// `cam.Name`, `cam.Name = v` or `cam.Name()` through `SimpleCam`.
    fn facade_step(&mut self, at: usize, entry: &Value, op: &str, node: &str, simple: &Shared, mark: usize) {
        let follower = |replay: &Self, wanted: &str| {
            if entry.get("error").is_some() || entry["value"] != Value::Bool(true) {
                return None;
            }
            replay.next_same_scope(at).filter(|&next| {
                let e = &replay.entries[next];
                text(e, "op") == wanted && text(e, "node") == node && text(e, "map") == "camera"
            })
        };
        match op {
            "is_readable" => {
                let read = follower(self, "read");
                let result = simple.lock().get(node);
                match read {
                    Some(read) => {
                        match &result {
                            Ok(value) => assert_eq!(
                                *value,
                                node_value(&self.entries[read]["value"]),
                                "{}: cam.{node}",
                                self.name
                            ),
                            Err(_) => self.expect_outcome(read, &result),
                        }
                        self.check(mark, &[at, read], Extra::NONE);
                    }
                    None => {
                        assert!(result.is_err(), "{}: cam.{node} must fail: {}", self.name, entry);
                        if entry.get("error").is_some() {
                            self.expect_outcome(at, &result);
                        } else {
                            let message = result.unwrap_err().to_string();
                            assert_eq!(message, format!("Camera property '{node}' is not readable"));
                        }
                        self.check(mark, &[at], Extra::NONE);
                    }
                }
            }
            "is_writable" => {
                let write = follower(self, "write");
                match write {
                    Some(write) => {
                        let value = node_value(&self.entries[write]["value"]);
                        let result = simple.lock().set(node, value);
                        self.expect_outcome(write, &result);
                        self.check(mark, &[at, write], Extra::NONE);
                    }
                    None => {
                        let ty = simple.lock().node_type(node);
                        let dummy = match ty {
                            Some(InterfaceType::Float) => NodeValue::Float(0.0),
                            Some(InterfaceType::Boolean) => NodeValue::Bool(false),
                            Some(InterfaceType::Integer) => NodeValue::Int(0),
                            _ => NodeValue::Str(String::new()),
                        };
                        let result = simple.lock().set(node, dummy);
                        assert!(result.is_err(), "{}: cam.{node} = ... must fail: {}", self.name, entry);
                        if entry.get("error").is_some() {
                            self.expect_outcome(at, &result);
                        } else {
                            let message = result.unwrap_err().to_string();
                            assert_eq!(message, format!("Property '{node}' is not currently writable!"));
                        }
                        self.check(mark, &[at], Extra::NONE);
                    }
                }
            }
            "exec" => {
                let result = simple.lock().call(node);
                self.expect_outcome(at, &result);
                self.check(mark, &[at], Extra::NONE);
            }
            other => self.fail(at, &format!("simple_pyspin does not make a bare '{other}' on the camera map")),
        }
    }
}

/// Object-safe view of the `Node` calls the replay makes.
trait NodeDyn {
    fn access_mode_dyn(&self) -> SpinResult<()>;
    fn read_dyn(&self) -> SpinResult<NodeValue>;
    fn write_dyn(&self, value: &NodeValue) -> SpinResult<()>;
    fn execute_dyn(&self) -> SpinResult<()>;
    fn entry_dyn(&self, symbol: &str) -> SpinResult<Option<i64>>;
    fn set_int_dyn(&self, value: i64) -> SpinResult<()>;
}

impl<N: Node> NodeDyn for N {
    fn access_mode_dyn(&self) -> SpinResult<()> {
        self.access_mode().map(|_| ())
    }
    fn read_dyn(&self) -> SpinResult<NodeValue> {
        if self.interface_type() == InterfaceType::Enumeration {
            self.to_string_value().map(NodeValue::Str)
        } else {
            self.get_value()
        }
    }
    fn write_dyn(&self, value: &NodeValue) -> SpinResult<()> {
        match (self.interface_type(), value) {
            (InterfaceType::Enumeration, NodeValue::Str(symbol)) => self.from_string(symbol),
            _ => self.set_value(value, true),
        }
    }
    fn execute_dyn(&self) -> SpinResult<()> {
        self.execute()
    }
    fn entry_dyn(&self, symbol: &str) -> SpinResult<Option<i64>> {
        self.enum_entry_int_value(symbol)
    }
    fn set_int_dyn(&self, value: i64) -> SpinResult<()> {
        self.enum_set_int_value(value)
    }
}


fn phase_step(phase: &str) -> Option<usize> {
    phase.rsplit_once('#').and_then(|(_, index)| index.parse().ok())
}

fn activity_of(phase: &str) -> Option<Activity> {
    match phase.split('#').next() {
        Some("force_ip") => Some(Activity::ForceIp),
        Some("reset_cameras") => Some(Activity::ResetCameras),
        Some("restore_defaults") => Some(Activity::RestoreDefaults),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The grab hook
// ---------------------------------------------------------------------------

/// One phase of an oracle run in which grab threads ran, at the point where
/// they were started: the phase's setup entries have been replayed, its
/// teardown entries have not.
pub struct GrabPhase<'a> {
    /// The fixture directory.
    pub dir: &'a Path,
    /// The scenario's name.
    pub name: &'a str,
    pub scenario: &'a Scenario,
    /// The oracle's phase label (`start#1`, `validate_sync#2`).
    pub phase: &'a str,
    /// The scenario step the phase belongs to.
    pub step: usize,
    pub rig: &'a ScriptedRig,
    /// Every camera the oracle's recorder holds a facade for, by serial.
    pub cams: BTreeMap<String, Shared>,
    /// The oracle's grab-loop entries of this phase, by serial. A camera whose
    /// grab thread made no SDK call that returned has no key.
    pub grab: BTreeMap<String, Vec<Value>>,
    /// The oracle's non-grab entries of this phase, in order.
    pub global: &'a [Value],
}

/// What runs where the oracle's grab threads ran.
pub trait GrabHook {
    /// The grab threads of one phase.
    type Running;

    /// Start the grab threads of `phase`. Return once every thread has either
    /// ended or sits in a `GetNextImage` that only the phase's teardown (or
    /// nothing) ends: the driver replays the teardown entries next, and they
    /// must find the cameras as the oracle's teardown found them.
    fn start(&mut self, phase: GrabPhase<'_>) -> Self::Running;

    /// The phase's teardown entries have been replayed: end and join the
    /// threads, and check what they did.
    fn finish(&mut self, running: Self::Running);
}

/// Replay the fixture `dir` on a fresh unpaced `ScriptedRig`, calling `hook`
/// for every phase that has grab-loop entries or belongs to a step for which
/// `wants(step)` holds (a trial whose cameras never returned an image has no
/// grab entries at all). Returns the number of oracle entries replayed by the
/// driver.
pub fn replay_with<H: GrabHook>(dir: &Path, hook: &mut H, wants: &dyn Fn(usize) -> bool) -> usize {
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let scenario_json: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("scenario.json")).expect("scenario.json"))
            .expect("scenario.json is JSON");
    let scenario = Scenario::from_json(scenario_json).unwrap_or_else(|e| panic!("{name}: {e}"));
    let rig = ScriptedRig::with_options(&scenario.rig, &RigOptions::unpaced()).unwrap_or_else(|e| panic!("{name}: {e}"));
    let entries = read_jsonl(&std::fs::read_to_string(dir.join("nodeops/global.jsonl")).expect("global.jsonl"));
    let mut grab: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for serial in rig.serials() {
        let path = dir.join(format!("nodeops/{serial}.grab.jsonl.gz"));
        if path.is_file() {
            grab.insert(serial.clone(), read_jsonl(&read_gz(&path)));
        }
    }

    let policy = Arc::clone(rig.policy());
    let mut replay = Replay {
        name: name.clone(),
        consumed: vec![false; entries.len()],
        entries,
        scenario,
        rig: rig.clone(),
        systems: Vec::new(),
        ifaces: HashMap::new(),
        iface_lists: HashMap::new(),
        system_list: Vec::new(),
        cams: BTreeMap::new(),
        steps_applied: HashSet::new(),
        calls: 0,
    };

    let mut at = 0;
    while at < replay.entries.len() {
        let phase = text(&replay.entries[at], "phase").to_owned();
        let end = (at..replay.entries.len())
            .find(|&j| text(&replay.entries[j], "phase") != phase)
            .unwrap_or(replay.entries.len());

        // Scripted interventions of the steps before this one (they log nothing).
        let upto = phase_step(&phase).unwrap_or(0);
        for index in 0..upto.min(replay.scenario.steps.len()) {
            if replay.steps_applied.insert(index) {
                let step = replay.scenario.steps[index].clone();
                rig.apply_intervention(&step).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        }

        rig.oplog().set_phase(&phase);
        let _activity = activity_of(&phase).map(|activity| policy.enter(activity));

        let phase_grab: BTreeMap<String, Vec<Value>> = grab
            .iter()
            .map(|(serial, all)| {
                (serial.clone(), all.iter().filter(|e| text(e, "phase") == phase).cloned().collect::<Vec<_>>())
            })
            .filter(|(_, entries)| !entries.is_empty())
            .collect();
        let hooked = phase_step(&phase).filter(|&step| !phase_grab.is_empty() || wants(step));
        let global: Vec<Value> = replay.entries[at..end].to_vec();

        let mut running: Option<H::Running> = None;
        let start = |replay: &Replay, hook: &mut H| -> Option<H::Running> {
            let step = hooked?;
            let cams: BTreeMap<String, Shared> = replay
                .cams
                .iter()
                .filter_map(|(serial, slot)| slot.simple.clone().map(|simple| (serial.clone(), simple)))
                .collect();
            Some(hook.start(GrabPhase {
                dir,
                name: &name,
                scenario: &replay.scenario,
                phase: &phase,
                step,
                rig: &rig,
                cams,
                grab: phase_grab.clone(),
                global: &global,
            }))
        };

        let mut started = false;
        for i in at..end {
            if replay.consumed[i] {
                continue;
            }
            if !started && text(&replay.entries[i], "part") == "teardown" {
                started = true;
                running = start(&replay, hook);
            }
            replay.step(i);
        }
        if !started {
            running = start(&replay, hook);
        }
        if let Some(running) = running {
            hook.finish(running);
        }
        at = end;
    }
    if let Some(left) = replay.consumed.iter().position(|c| !c) {
        panic!("{name}: oracle entry {left} was not replayed: {}", replay.entries[left]);
    }

    // Everything the replay took is given back when it lets go of it.
    let calls = replay.calls;
    let systems = std::mem::take(&mut replay.systems);
    drop(replay);
    let balance = rig.handle_balance();
    assert_eq!(balance.camera_handles, 0, "{name}: camera handles left");
    assert_eq!(balance.stream_handles, 0, "{name}: stream handles left");
    assert_eq!(balance.system_refs, i64::try_from(systems.len()).unwrap(), "{name}: system references");
    calls
}

/// Every fixture directory under `fixtures/engine`, sorted.
pub fn fixture_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(fixtures().join("engine"))
        .expect("fixtures/engine")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.join("nodeops/global.jsonl").is_file())
        .collect();
    dirs.sort();
    dirs
}
