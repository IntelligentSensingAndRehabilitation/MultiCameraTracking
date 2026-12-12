//! A counting, C-level fake of `libSpinnaker_C`.
//!
//! Every entry of the wrapper's [`Sdk`] table is implemented here as an
//! `unsafe extern "C" fn` with the signature of the checked-in bindings, so
//! the wrapper under test makes the same calls, through the same pointers, as
//! on the SDK. The fake never touches the real library, a camera or a network.
//!
//! What it models:
//!
//! * **Handles.** System, interface-list, camera-list, interface, camera and
//!   image handles are reference-counted objects with a live count per type
//!   and a release log, for the handle-balance tests. Nodemap and node
//!   handles are borrowed pointers, as in the SDK.
//! * **A process-global last error** (code and message), overwritten by every
//!   failing call on any thread, exactly the hazard `ERR_LOCK` exists for.
//! * **`ERR_LOCK` discipline.** Each call records whether the lock was held:
//!   a non-hot-path call made without it is a violation.
//! * **Discovery.** A camera plugged or unplugged becomes visible only through
//!   an updating enumeration; every `...GetCamerasEx` call is logged with its
//!   flags.
//! * **Nodes** with a type, access mode, value, enum entries and a maximum;
//!   writes and command executions are logged per (nodemap kind, serial, node).
//! * **The string size protocol** as the SDK implements it: a NULL buffer is
//!   a size query, and a buffer that is too small fails with
//!   `SPINNAKER_ERR_INVALID_BUFFER` **and replaces the last error**, also in
//!   the last-error getters themselves.
//! * **Successful calls clear the last error**, as the SDK does.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::CStr;
use std::os::raw::{c_char, c_uint, c_void};

use parking_lot::{Mutex, MutexGuard};
use spin_api::NodeMapKind;
use spinnaker::err_lock::ERR_LOCK;
use spinnaker::system::sdk::Sdk;
use spinnaker_sys::{
    bool8_t, spinAccessMode, spinCamera, spinCameraList, spinError, spinImage, spinImageStatus,
    spinInterface, spinInterfaceList, spinLibraryVersion, spinNodeHandle, spinNodeMapHandle,
    spinNodeType, spinPixelFormatEnums, spinSystem,
};

/// The fake as a function table for `System::open_with`.
pub static FAKE: Sdk = spinnaker::sdk_from_module!(self);

// ---------------------------------------------------------------------------
// Node model
// ---------------------------------------------------------------------------

pub const NI: u32 = 0;
pub const NA: u32 = 1;
pub const WO: u32 = 2;
pub const RO: u32 = 3;
pub const RW: u32 = 4;

pub const T_INTEGER: i32 = 2;
pub const T_BOOLEAN: i32 = 3;
pub const T_FLOAT: i32 = 4;
pub const T_COMMAND: i32 = 5;
pub const T_STRING: i32 = 6;
pub const T_ENUMERATION: i32 = 8;
pub const T_CATEGORY: i32 = 10;
pub const T_PORT: i32 = 11;

#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// Index into the node's entries.
    Enum(usize),
    None,
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub value: i64,
    pub available: bool,
}

#[derive(Debug, Clone)]
pub struct FakeNode {
    pub name: String,
    pub ty: i32,
    pub access: u32,
    pub value: Val,
    pub entries: Vec<Entry>,
    pub max: i64,
}

impl FakeNode {
    fn new(name: &str, ty: i32, access: u32, value: Val) -> Self {
        Self {
            name: name.to_owned(),
            ty,
            access,
            value,
            entries: Vec::new(),
            max: i64::MAX,
        }
    }
    pub fn int(name: &str, access: u32, value: i64) -> Self {
        Self::new(name, T_INTEGER, access, Val::Int(value))
    }
    pub fn int_max(name: &str, access: u32, value: i64, max: i64) -> Self {
        Self {
            max,
            ..Self::int(name, access, value)
        }
    }
    pub fn float(name: &str, access: u32, value: f64) -> Self {
        Self::new(name, T_FLOAT, access, Val::Float(value))
    }
    pub fn boolean(name: &str, access: u32, value: bool) -> Self {
        Self::new(name, T_BOOLEAN, access, Val::Bool(value))
    }
    pub fn string(name: &str, access: u32, value: &str) -> Self {
        Self::new(name, T_STRING, access, Val::Str(value.to_owned()))
    }
    pub fn command(name: &str, access: u32) -> Self {
        Self::new(name, T_COMMAND, access, Val::None)
    }
    /// An `IPort` node (`Device`, `ImagePort`, ...): libSpinnaker_C 4.2.0.46
    /// has no handle for it, see [`spinNodeMapGetNodeByIndex`].
    pub fn port(name: &str) -> Self {
        Self::new(name, T_PORT, RO, Val::None)
    }
    pub fn category(name: &str) -> Self {
        Self::new(name, T_CATEGORY, RO, Val::None)
    }
    /// An enumeration whose entries are `(symbol, value)`; `current` is a symbol.
    pub fn enumeration(name: &str, access: u32, entries: &[(&str, i64)], current: &str) -> Self {
        let entries: Vec<Entry> = entries
            .iter()
            .map(|(n, v)| Entry {
                name: (*n).to_owned(),
                value: *v,
                available: true,
            })
            .collect();
        let index = entries
            .iter()
            .position(|e| e.name == current)
            .expect("current is an entry");
        Self {
            entries,
            ..Self::new(name, T_ENUMERATION, access, Val::Enum(index))
        }
    }

    fn text(&self) -> String {
        match &self.value {
            Val::Int(v) => v.to_string(),
            Val::Float(v) => format!("{v}"),
            Val::Bool(v) => i32::from(*v).to_string(),
            Val::Str(v) => v.clone(),
            Val::Enum(i) => self.entries[*i].name.clone(),
            Val::None => String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    System,
    Interface(usize),
    /// Index into `World::cameras`.
    Camera(usize),
}

#[derive(Debug, Clone)]
pub struct FakeMap {
    pub kind: NodeMapKind,
    pub owner: Owner,
    pub nodes: Vec<FakeNode>,
}

impl FakeMap {
    pub fn push(&mut self, node: FakeNode) -> &mut Self {
        self.nodes.retain(|n| n.name != node.name);
        self.nodes.push(node);
        self
    }
    pub fn get(&self, name: &str) -> &FakeNode {
        self.nodes
            .iter()
            .find(|n| n.name == name)
            .unwrap_or_else(|| panic!("no fake node {name}"))
    }
    pub fn get_mut(&mut self, name: &str) -> &mut FakeNode {
        self.nodes
            .iter_mut()
            .find(|n| n.name == name)
            .unwrap_or_else(|| panic!("no fake node {name}"))
    }
}

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Frame {
    pub frame_id: u64,
    pub timestamp: u64,
    pub chunk_frame_id: i64,
    pub status: i32,
    pub incomplete: bool,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub pixel_format: u32,
    pub data: Vec<u8>,
}

impl Frame {
    /// A complete `width x height` 8-bit frame whose bytes count up from `seed`.
    pub fn new(frame_id: u64, width: usize, height: usize, seed: u8) -> Self {
        let data = (0..width * height)
            .map(|i| seed.wrapping_add(i as u8))
            .collect();
        Self {
            frame_id,
            timestamp: 1_000_000 * frame_id,
            chunk_frame_id: 100 + frame_id as i64,
            status: 0,
            incomplete: false,
            width,
            height,
            stride: width,
            pixel_format: 0x0108_0009,
            data,
        }
    }
}

#[derive(Debug)]
pub struct FakeCamera {
    pub serial: String,
    pub interface: usize,
    pub initialized: bool,
    pub streaming: bool,
    /// Scripted images, returned in order; an empty queue times out.
    pub frames: VecDeque<Frame>,
    /// Map ids of the camera, TL-device and TL-stream nodemaps.
    pub maps: [usize; 3],
    pub init_calls: u64,
    pub last_timeout: Option<u64>,
}

#[derive(Debug)]
pub struct FakeInterface {
    /// Cameras physically attached (indices into `World::cameras`).
    pub present: Vec<usize>,
    /// Cameras the SDK knows about since the last updating enumeration.
    pub visible: Vec<usize>,
    pub in_use: bool,
    pub map: usize,
}

#[derive(Debug)]
enum Object {
    System,
    InterfaceList { items: Vec<usize>, cleared: bool },
    CameraList { items: Vec<usize>, cleared: bool },
    Interface(usize),
    Camera(usize),
    Image { camera: usize, frame: Box<Frame> },
}

impl Object {
    fn type_name(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::InterfaceList { .. } => "interface_list",
            Self::CameraList { .. } => "camera_list",
            Self::Interface(_) => "interface",
            Self::Camera(_) => "camera",
            Self::Image { .. } => "image",
        }
    }
}

/// One logged node write.
#[derive(Debug, Clone, PartialEq)]
pub struct WriteRecord {
    pub kind: NodeMapKind,
    pub serial: Option<String>,
    pub node: String,
    /// The C function that performed the write.
    pub via: &'static str,
    /// The value as text (`FakeNode::text` after the write).
    pub value: String,
    pub verify: Option<bool>,
}

/// One logged discovery call: `(scope, bUpdateInterfaces, bUpdateCameras)`;
/// the first flag is `None` for the interface-scope function, which has none.
pub type DiscoveryRecord = (&'static str, Option<u8>, u8);

/// A scripted failure: `function` fails with `code`/`message` when called for
/// `key` (a camera serial or a node name; empty matches anything).
#[derive(Debug, Clone)]
pub struct ScriptedFailure {
    pub function: &'static str,
    pub key: String,
    pub code: i32,
    pub message: String,
}

#[derive(Debug)]
pub struct World {
    pub version: (u32, u32, u32, u32),
    pub interfaces: Vec<FakeInterface>,
    pub cameras: Vec<FakeCamera>,
    pub maps: Vec<FakeMap>,
    pub system_map: usize,
    objects: HashMap<usize, Object>,
    next_object: usize,
    system_refs: usize,
    pub failures: Vec<ScriptedFailure>,
    /// Append ` [code]` to last-error messages, as some SDK messages carry it.
    pub suffix_messages: bool,
    // --- logs ---
    pub calls: BTreeMap<&'static str, u64>,
    pub discoveries: Vec<DiscoveryRecord>,
    pub writes: Vec<WriteRecord>,
    pub executes: Vec<(NodeMapKind, Option<String>, String)>,
    pub releases: Vec<String>,
    pub violations: Vec<String>,
    /// Hot-path calls that were made while `ERR_LOCK` was held.
    pub hot_calls_under_lock: u64,
    /// String reads refused for a short buffer (refreshed by `Session::with`).
    pub short_buffers: u64,
}

/// Functions the wrapper calls without `ERR_LOCK`.
const HOT: &[&str] = &[
    // DeInit is made without the lock (it blocks for seconds on a rebooting
    // camera; see `CameraCore::slow_unlocked`).
    "spinCameraDeInit",
    "spinCameraGetNextImageEx",
    "spinImageRelease",
    "spinImageIsIncomplete",
    "spinImageGetStatus",
    "spinImageGetTimeStamp",
    "spinImageGetFrameID",
    "spinImageGetData",
    "spinImageGetWidth",
    "spinImageGetHeight",
    "spinImageGetStride",
    "spinImageGetBufferSize",
    "spinImageGetPixelFormat",
    "spinImageChunkDataGetIntValue",
];
/// Read-only node calls the wrapper makes without `ERR_LOCK`
/// (`err_lock::read`): the nodemap walk and lookups and a node's name, type,
/// access mode and value. They may also be made under the lock (other call
/// sites), so neither case is a violation.
const READS: &[&str] = &[
    "spinNodeMapGetNode",
    "spinNodeMapGetNumNodes",
    "spinNodeMapGetNodeByIndex",
    "spinNodeGetName",
    "spinNodeGetType",
    "spinNodeGetAccessMode",
    "spinNodeToString",
    "spinNodeIsAvailable",
    "spinIntegerGetValue",
    "spinIntegerGetMax",
    "spinFloatGetValue",
    "spinBooleanGetValue",
    "spinStringGetValue",
    "spinEnumerationGetEntryByName",
    "spinEnumerationEntryGetIntValue",
];
/// The last-error getters run under the lock but are not "calls" of their own.
const ERROR_GETTERS: &[&str] = &[
    "spinErrorGetLast",
    "spinErrorGetLastMessage",
    "spinErrorGetLastFullMessage",
];

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// One interface, no cameras, SDK version 4.2.0.46.
    pub fn new() -> Self {
        let mut world = Self {
            version: (4, 2, 0, 46),
            interfaces: Vec::new(),
            cameras: Vec::new(),
            maps: Vec::new(),
            system_map: 0,
            objects: HashMap::new(),
            next_object: 1,
            system_refs: 0,
            failures: Vec::new(),
            suffix_messages: false,
            calls: BTreeMap::new(),
            discoveries: Vec::new(),
            writes: Vec::new(),
            executes: Vec::new(),
            releases: Vec::new(),
            violations: Vec::new(),
            hot_calls_under_lock: 0,
            short_buffers: 0,
        };
        world.system_map = world.new_map(NodeMapKind::SystemTl, Owner::System);
        world.maps[0].push(FakeNode::string("TLVendorName", RO, "FLIR"));
        world.add_interface();
        world
    }

    fn new_map(&mut self, kind: NodeMapKind, owner: Owner) -> usize {
        self.maps.push(FakeMap {
            kind,
            owner,
            nodes: Vec::new(),
        });
        self.maps.len() - 1
    }

    pub fn add_interface(&mut self) -> usize {
        let index = self.interfaces.len();
        let map = self.new_map(NodeMapKind::IfaceTl, Owner::Interface(index));
        self.maps[map].push(FakeNode::string(
            "InterfaceID",
            RO,
            &format!("fake-eth{index}"),
        ));
        self.interfaces.push(FakeInterface {
            present: Vec::new(),
            visible: Vec::new(),
            in_use: false,
            map,
        });
        index
    }

    /// Attach a camera to `interface`. It becomes visible with the next
    /// updating enumeration.
    pub fn plug(&mut self, interface: usize, serial: &str) -> usize {
        let index = self.cameras.len();
        let owner = Owner::Camera(index);
        let maps = [
            self.new_map(NodeMapKind::Camera, owner),
            self.new_map(NodeMapKind::TlDevice, owner),
            self.new_map(NodeMapKind::TlStream, owner),
        ];
        self.maps[maps[1]].push(FakeNode::string("DeviceSerialNumber", RO, serial));
        self.maps[maps[2]].push(FakeNode::string("StreamID", RO, "0"));
        self.cameras.push(FakeCamera {
            serial: serial.to_owned(),
            interface,
            initialized: false,
            streaming: false,
            frames: VecDeque::new(),
            maps,
            init_calls: 0,
            last_timeout: None,
        });
        self.interfaces[interface].present.push(index);
        index
    }

    /// Detach a camera; handles to it stay valid objects, but it disappears
    /// from the next updating enumeration.
    pub fn unplug(&mut self, serial: &str) {
        let index = self.camera_index(serial);
        for interface in &mut self.interfaces {
            interface.present.retain(|c| *c != index);
        }
    }

    pub fn camera_index(&self, serial: &str) -> usize {
        self.cameras
            .iter()
            .position(|c| c.serial == serial)
            .expect("fake camera exists")
    }

    pub fn camera(&mut self, serial: &str) -> &mut FakeCamera {
        let index = self.camera_index(serial);
        &mut self.cameras[index]
    }

    /// A nodemap of a camera.
    pub fn camera_map(&mut self, serial: &str, kind: NodeMapKind) -> &mut FakeMap {
        let camera = &self.cameras[self.camera_index(serial)];
        let id = match kind {
            NodeMapKind::Camera => camera.maps[0],
            NodeMapKind::TlDevice => camera.maps[1],
            NodeMapKind::TlStream => camera.maps[2],
            other => panic!("a camera has no {other} nodemap"),
        };
        &mut self.maps[id]
    }

    pub fn interface_map(&mut self, interface: usize) -> &mut FakeMap {
        let id = self.interfaces[interface].map;
        &mut self.maps[id]
    }

    pub fn system_tl_map(&mut self) -> &mut FakeMap {
        let id = self.system_map;
        &mut self.maps[id]
    }

    pub fn fail(&mut self, function: &'static str, key: &str, code: i32, message: &str) {
        self.failures.push(ScriptedFailure {
            function,
            key: key.to_owned(),
            code,
            message: message.to_owned(),
        });
    }

    /// Calls made to `function`.
    pub fn count(&self, function: &str) -> u64 {
        self.calls.get(function).copied().unwrap_or(0)
    }

    /// Live reference-counted handles per type (types with none are absent).
    pub fn live(&self) -> BTreeMap<&'static str, usize> {
        let mut live = BTreeMap::new();
        for object in self.objects.values() {
            *live.entry(object.type_name()).or_insert(0) += 1;
        }
        // Each `System` object is one reference to the singleton.
        live
    }

    /// `true` when every handle was released and the singleton is closed.
    pub fn balanced(&self) -> bool {
        self.objects.is_empty() && self.system_refs == 0
    }

    // --- internals ---

    fn new_object(&mut self, object: Object) -> *mut c_void {
        let id = self.next_object;
        self.next_object += 1;
        self.objects.insert(id, object);
        encode(TAG_OBJECT, id)
    }

    fn object(&self, handle: *mut c_void) -> Result<(usize, &Object), Fail> {
        match decode(handle) {
            Some((TAG_OBJECT, id)) => self
                .objects
                .get(&id)
                .map(|o| (id, o))
                .ok_or_else(Fail::stale_handle),
            _ => Err(Fail::invalid_handle()),
        }
    }

    fn camera_of(&self, handle: spinCamera) -> Result<usize, Fail> {
        match self.object(handle)? {
            (_, Object::Camera(index)) => Ok(*index),
            _ => Err(Fail::invalid_handle()),
        }
    }

    fn interface_of(&self, handle: spinInterface) -> Result<usize, Fail> {
        match self.object(handle)? {
            (_, Object::Interface(index)) => Ok(*index),
            _ => Err(Fail::invalid_handle()),
        }
    }

    fn system_of(&self, handle: spinSystem) -> Result<(), Fail> {
        match self.object(handle)? {
            (_, Object::System) => Ok(()),
            _ => Err(Fail::invalid_handle()),
        }
    }

    fn frame_of(&self, handle: spinImage) -> Result<&Frame, Fail> {
        match self.object(handle) {
            Ok((_, Object::Image { frame, .. })) => Ok(frame),
            Ok(_) => Err(Fail::invalid_handle()),
            Err(fail) => Err(fail),
        }
    }

    fn release(&mut self, handle: *mut c_void, expected: &'static str) -> Result<Object, Fail> {
        let (id, object) = self.object(handle)?;
        if object.type_name() != expected {
            return Err(Fail::invalid_handle());
        }
        self.releases.push(expected.to_owned());
        Ok(self.objects.remove(&id).expect("object exists"))
    }

    fn scripted(&self, function: &str, key: &str) -> Result<(), Fail> {
        match self
            .failures
            .iter()
            .find(|f| f.function == function && (f.key.is_empty() || f.key == key))
        {
            Some(f) => Err(Fail {
                code: f.code,
                message: f.message.clone(),
            }),
            None => Ok(()),
        }
    }

    /// The map a nodemap handle names, checking that its owner is usable.
    fn map_of(&self, handle: spinNodeMapHandle) -> Result<usize, Fail> {
        match decode(handle) {
            Some((TAG_MAP, id)) if id < self.maps.len() => {
                self.check_map(id)?;
                Ok(id)
            }
            _ => Err(Fail::invalid_handle()),
        }
    }

    fn check_map(&self, id: usize) -> Result<(), Fail> {
        let map = &self.maps[id];
        if let (NodeMapKind::Camera, Owner::Camera(camera)) = (map.kind, map.owner) {
            if !self.cameras[camera].initialized {
                return Err(Fail::not_initialized());
            }
        }
        Ok(())
    }

    fn node_of(&self, handle: spinNodeHandle) -> Result<(usize, usize), Fail> {
        match decode(handle) {
            Some((TAG_NODE, payload)) => {
                let (map, node) = (payload >> 20, payload & 0xF_FFFF);
                if map >= self.maps.len() || node >= self.maps[map].nodes.len() {
                    return Err(Fail::invalid_handle());
                }
                self.check_map(map)?;
                Ok((map, node))
            }
            _ => Err(Fail::invalid_handle()),
        }
    }

    fn typed_node(
        &self,
        handle: spinNodeHandle,
        ty: i32,
        function: &str,
    ) -> Result<(usize, usize), Fail> {
        let (map, node) = self.node_of(handle)?;
        let n = &self.maps[map].nodes[node];
        if n.ty != ty {
            return Err(Fail::new(
                -2008,
                &format!("{function}: node '{}' has another type", n.name),
            ));
        }
        self.scripted(function, &n.name)?;
        Ok((map, node))
    }

    fn serial_of_map(&self, map: usize) -> Option<String> {
        match self.maps[map].owner {
            Owner::Camera(camera) => Some(self.cameras[camera].serial.clone()),
            _ => None,
        }
    }

    fn readable(&self, map: usize, node: usize) -> Result<&FakeNode, Fail> {
        let n = &self.maps[map].nodes[node];
        if n.access == RO || n.access == RW {
            Ok(n)
        } else {
            Err(Fail::new(
                -2006,
                &format!(
                    "Node is not readable. : AccessException thrown in node '{}'.",
                    n.name
                ),
            ))
        }
    }

    fn write(
        &mut self,
        map: usize,
        node: usize,
        via: &'static str,
        verify: Option<bool>,
        value: Val,
    ) -> Result<(), Fail> {
        let n = &self.maps[map].nodes[node];
        if n.access != WO && n.access != RW {
            return Err(Fail::new(
                -2006,
                &format!(
                    "Node is not writable. : AccessException thrown in node '{}'.",
                    n.name
                ),
            ));
        }
        if let Val::Int(v) = value {
            if v > n.max {
                return Err(Fail::new(
                    -2002,
                    &format!(
                        "Value {v} must be between 0 and {}. : OutOfRangeException thrown in node '{}'.",
                        n.max, n.name
                    ),
                ));
            }
        }
        let kind = self.maps[map].kind;
        let serial = self.serial_of_map(map);
        let n = &mut self.maps[map].nodes[node];
        n.value = value;
        let record = WriteRecord {
            kind,
            serial,
            node: n.name.clone(),
            via,
            value: n.text(),
            verify,
        };
        self.writes.push(record);
        Ok(())
    }

    fn refresh(&mut self, interface: usize) -> bool {
        let iface = &mut self.interfaces[interface];
        let changed = iface.visible != iface.present;
        iface.visible = iface.present.clone();
        changed
    }
}

// ---------------------------------------------------------------------------
// Handles, errors and the session
// ---------------------------------------------------------------------------

const TAG_OBJECT: usize = 0x51;
const TAG_MAP: usize = 0x52;
const TAG_NODE: usize = 0x53;
const TAG_ENTRY: usize = 0x54;

fn encode(tag: usize, payload: usize) -> *mut c_void {
    ((tag << 56) | payload) as *mut c_void
}

fn decode(handle: *mut c_void) -> Option<(usize, usize)> {
    let raw = handle as usize;
    let tag = raw >> 56;
    matches!(tag, TAG_OBJECT | TAG_MAP | TAG_NODE | TAG_ENTRY)
        .then_some((tag, raw & ((1 << 56) - 1)))
}

fn node_handle(map: usize, node: usize) -> spinNodeHandle {
    encode(TAG_NODE, (map << 20) | node)
}

fn entry_handle(map: usize, node: usize, entry: usize) -> spinNodeHandle {
    encode(TAG_ENTRY, (map << 36) | (node << 16) | entry)
}

fn entry_of(world: &World, handle: spinNodeHandle) -> Result<&Entry, Fail> {
    match decode(handle) {
        Some((TAG_ENTRY, payload)) => {
            let (map, node, entry) = (payload >> 36, (payload >> 16) & 0xF_FFFF, payload & 0xFFFF);
            world
                .maps
                .get(map)
                .and_then(|m| m.nodes.get(node))
                .and_then(|n| n.entries.get(entry))
                .ok_or_else(Fail::invalid_handle)
        }
        _ => Err(Fail::invalid_handle()),
    }
}

#[derive(Debug, Clone)]
struct Fail {
    code: i32,
    message: String,
}

impl Fail {
    fn new(code: i32, message: &str) -> Self {
        Self {
            code,
            message: message.to_owned(),
        }
    }
    fn invalid_handle() -> Self {
        Self::new(-1006, "Invalid handle.")
    }
    fn stale_handle() -> Self {
        Self::new(-1006, "Handle was already released.")
    }
    fn not_initialized() -> Self {
        Self::new(-1002, "Camera is not initialized.")
    }
}

/// String reads that were refused because the buffer was too small.
static SHORT_BUFFERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The process-global last error, as in the SDK.
static LAST_ERROR: Mutex<(i32, String)> = Mutex::new((0, String::new()));
static WORLD: Mutex<Option<World>> = Mutex::new(None);
static SESSION: Mutex<()> = Mutex::new(());

/// Exclusive use of the fake for one test. Tests in one binary run on several
/// threads, and the fake (like the SDK) is process-global.
pub struct Session {
    _exclusive: MutexGuard<'static, ()>,
}

/// Install `world` and take the fake for the calling test.
pub fn session(world: World) -> Session {
    let exclusive = SESSION.lock();
    *WORLD.lock() = Some(world);
    *LAST_ERROR.lock() = (0, String::new());
    SHORT_BUFFERS.store(0, std::sync::atomic::Ordering::SeqCst);
    Session {
        _exclusive: exclusive,
    }
}

impl Session {
    /// Inspect or change the fake world.
    pub fn with<T>(&self, f: impl FnOnce(&mut World) -> T) -> T {
        let mut guard = WORLD.lock();
        let world = guard.as_mut().expect("a world is installed");
        world.short_buffers = SHORT_BUFFERS.load(std::sync::atomic::Ordering::SeqCst);
        f(world)
    }

    /// Assert that nothing leaked and no rule of the SDK was broken.
    pub fn assert_clean(&self) {
        self.with(|w| {
            assert_eq!(w.violations, Vec::<String>::new(), "fake SDK violations");
            assert!(
                w.balanced(),
                "leaked handles: {:?}, system refs {}",
                w.live(),
                w.system_refs
            );
        });
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        *WORLD.lock() = None;
    }
}

/// Run one fake function: count it, check the lock discipline, and turn a
/// failure into the returned code plus the global last error.
fn with(function: &'static str, f: impl FnOnce(&mut World) -> Result<(), Fail>) -> spinError {
    let result = {
        let mut guard = WORLD.lock();
        let Some(world) = guard.as_mut() else {
            return set_error(Fail::new(-1001, "no fake world is installed"), false);
        };
        *world.calls.entry(function).or_insert(0) += 1;
        let locked = ERR_LOCK.is_locked();
        if HOT.contains(&function) {
            world.hot_calls_under_lock += u64::from(locked);
        } else if !locked && !ERROR_GETTERS.contains(&function) && !READS.contains(&function) {
            world
                .violations
                .push(format!("{function} was called without ERR_LOCK"));
        }
        let suffix = world.suffix_messages;
        f(world).map_err(|fail| (fail, suffix))
    };
    match result {
        Ok(()) => {
            // As observed on the SDK: a successful call clears the last error.
            *LAST_ERROR.lock() = (0, String::new());
            spinError(0)
        }
        Err((fail, suffix)) => set_error(fail, suffix),
    }
}

fn set_error(fail: Fail, suffix: bool) -> spinError {
    let message = if suffix {
        format!("{} [{}]", fail.message, fail.code)
    } else {
        fail.message
    };
    *LAST_ERROR.lock() = (fail.code, message);
    // Widen the window between a failure and its message fetch, so that a
    // wrapper without ERR_LOCK would be caught mixing up messages.
    std::thread::yield_now();
    spinError(fail.code)
}

/// The size protocol for string out-parameters, as libSpinnaker_C 4.2.0.46
/// behaves (observed with handle-free calls): a NULL buffer is a size query;
/// a buffer that is too small fails with `SPINNAKER_ERR_INVALID_BUFFER`
/// (`Buffer is too Small`) and leaves `*len` alone; success fills the buffer
/// and reports the length including the terminator.
unsafe fn put_string(text: &str, buf: *mut c_char, len: *mut usize) -> Result<(), Fail> {
    if len.is_null() {
        return Err(Fail::new(-1009, "Parameter is NULL"));
    }
    let needed = text.len() + 1;
    // SAFETY: the caller passes `*len` writable bytes at `buf` (or null).
    unsafe {
        if buf.is_null() {
            *len = needed;
            return Ok(());
        }
        if *len < needed {
            SHORT_BUFFERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return Err(Fail::new(-1013, "Buffer is too Small"));
        }
        std::ptr::write_bytes(buf, 0, *len);
        std::ptr::copy_nonoverlapping(text.as_ptr().cast::<c_char>(), buf, text.len());
        *len = needed;
    }
    Ok(())
}

unsafe fn c_str(text: *const c_char) -> Result<String, Fail> {
    if text.is_null() {
        return Err(Fail::new(-1009, "null string"));
    }
    // SAFETY: the wrapper passes NUL-terminated strings.
    Ok(unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned())
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn spinSystemGetInstance(phSystem: *mut spinSystem) -> spinError {
    with("spinSystemGetInstance", |w| {
        w.scripted("spinSystemGetInstance", "")?;
        w.system_refs += 1;
        let handle = w.new_object(Object::System);
        unsafe { *phSystem = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinSystemReleaseInstance(hSystem: spinSystem) -> spinError {
    with("spinSystemReleaseInstance", |w| {
        w.system_of(hSystem)?;
        // The last reference cannot go while device handles are alive.
        let others = w
            .objects
            .values()
            .filter(|o| !matches!(o, Object::System))
            .count();
        if w.system_refs == 1 && others > 0 {
            return Err(Fail::new(
                -1004,
                "Can't clear a camera because something still holds a reference to the camera",
            ));
        }
        w.release(hSystem, "system")?;
        w.system_refs -= 1;
        Ok(())
    })
}

pub unsafe extern "C" fn spinSystemGetLibraryVersion(
    hSystem: spinSystem,
    hLibraryVersion: *mut spinLibraryVersion,
) -> spinError {
    with("spinSystemGetLibraryVersion", |w| {
        w.system_of(hSystem)?;
        let (major, minor, type_, build) = w.version;
        unsafe {
            *hLibraryVersion = spinLibraryVersion {
                major,
                minor,
                type_,
                build,
            }
        };
        Ok(())
    })
}

pub unsafe extern "C" fn spinSystemGetTLNodeMap(
    hSystem: spinSystem,
    phNodeMap: *mut spinNodeMapHandle,
) -> spinError {
    with("spinSystemGetTLNodeMap", |w| {
        w.system_of(hSystem)?;
        unsafe { *phNodeMap = encode(TAG_MAP, w.system_map) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinSystemGetInterfaces(
    hSystem: spinSystem,
    hInterfaceList: spinInterfaceList,
) -> spinError {
    with("spinSystemGetInterfaces", |w| {
        w.system_of(hSystem)?;
        let all: Vec<usize> = (0..w.interfaces.len()).collect();
        let (id, _) = w.object(hInterfaceList)?;
        match w.objects.get_mut(&id) {
            Some(Object::InterfaceList { items, cleared }) => {
                *items = all;
                *cleared = false;
                Ok(())
            }
            _ => Err(Fail::invalid_handle()),
        }
    })
}

fn fill_camera_list(w: &mut World, list: spinCameraList, cameras: Vec<usize>) -> Result<(), Fail> {
    let (id, _) = w.object(list)?;
    match w.objects.get_mut(&id) {
        Some(Object::CameraList { items, cleared }) => {
            *items = cameras;
            *cleared = false;
            Ok(())
        }
        _ => Err(Fail::invalid_handle()),
    }
}

pub unsafe extern "C" fn spinSystemGetCamerasEx(
    hSystem: spinSystem,
    bUpdateInterfaces: bool8_t,
    bUpdateCameras: bool8_t,
    hCameraList: spinCameraList,
) -> spinError {
    with("spinSystemGetCamerasEx", |w| {
        w.system_of(hSystem)?;
        w.discoveries
            .push(("system", Some(bUpdateInterfaces), bUpdateCameras));
        w.scripted("spinSystemGetCamerasEx", "")?;
        if bUpdateCameras != 0 {
            for interface in 0..w.interfaces.len() {
                w.refresh(interface);
            }
        }
        let cameras = w
            .interfaces
            .iter()
            .flat_map(|i| i.visible.clone())
            .collect();
        fill_camera_list(w, hCameraList, cameras)
    })
}

// ---------------------------------------------------------------------------
// Lists
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn spinInterfaceListCreateEmpty(
    phInterfaceList: *mut spinInterfaceList,
) -> spinError {
    with("spinInterfaceListCreateEmpty", |w| {
        let handle = w.new_object(Object::InterfaceList {
            items: Vec::new(),
            cleared: true,
        });
        unsafe { *phInterfaceList = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinInterfaceListGetSize(
    hInterfaceList: spinInterfaceList,
    pSize: *mut usize,
) -> spinError {
    with("spinInterfaceListGetSize", |w| {
        match w.object(hInterfaceList)? {
            (_, Object::InterfaceList { items, .. }) => {
                unsafe { *pSize = items.len() };
                Ok(())
            }
            _ => Err(Fail::invalid_handle()),
        }
    })
}

pub unsafe extern "C" fn spinInterfaceListGet(
    hInterfaceList: spinInterfaceList,
    index: usize,
    phInterface: *mut spinInterface,
) -> spinError {
    with("spinInterfaceListGet", |w| {
        let interface = match w.object(hInterfaceList)? {
            (_, Object::InterfaceList { items, .. }) => *items
                .get(index)
                .ok_or_else(|| Fail::new(-1017, "Invalid index."))?,
            _ => return Err(Fail::invalid_handle()),
        };
        let handle = w.new_object(Object::Interface(interface));
        unsafe { *phInterface = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinInterfaceListClear(hInterfaceList: spinInterfaceList) -> spinError {
    with("spinInterfaceListClear", |w| {
        let (id, _) = w.object(hInterfaceList)?;
        match w.objects.get_mut(&id) {
            Some(Object::InterfaceList { items, cleared }) => {
                items.clear();
                *cleared = true;
                Ok(())
            }
            _ => Err(Fail::invalid_handle()),
        }
    })
}

pub unsafe extern "C" fn spinInterfaceListDestroy(hInterfaceList: spinInterfaceList) -> spinError {
    with("spinInterfaceListDestroy", |w| {
        if let Object::InterfaceList { cleared: false, .. } =
            w.release(hInterfaceList, "interface_list")?
        {
            w.violations
                .push("an interface list was destroyed without Clear".to_owned());
        }
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraListCreateEmpty(phCameraList: *mut spinCameraList) -> spinError {
    with("spinCameraListCreateEmpty", |w| {
        let handle = w.new_object(Object::CameraList {
            items: Vec::new(),
            cleared: true,
        });
        unsafe { *phCameraList = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraListGetSize(
    hCameraList: spinCameraList,
    pSize: *mut usize,
) -> spinError {
    with("spinCameraListGetSize", |w| {
        match w.object(hCameraList)? {
            (_, Object::CameraList { items, .. }) => {
                unsafe { *pSize = items.len() };
                Ok(())
            }
            _ => Err(Fail::invalid_handle()),
        }
    })
}

pub unsafe extern "C" fn spinCameraListGet(
    hCameraList: spinCameraList,
    index: usize,
    phCamera: *mut spinCamera,
) -> spinError {
    with("spinCameraListGet", |w| {
        let camera = match w.object(hCameraList)? {
            (_, Object::CameraList { items, .. }) => *items
                .get(index)
                .ok_or_else(|| Fail::new(-1017, "Invalid index."))?,
            _ => return Err(Fail::invalid_handle()),
        };
        let handle = w.new_object(Object::Camera(camera));
        unsafe { *phCamera = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraListGetBySerial(
    hCameraList: spinCameraList,
    pSerial: *const c_char,
    phCamera: *mut spinCamera,
) -> spinError {
    with("spinCameraListGetBySerial", |w| {
        let serial = unsafe { c_str(pSerial) }?;
        let found = match w.object(hCameraList)? {
            (_, Object::CameraList { items, .. }) => items
                .iter()
                .copied()
                .find(|c| w.cameras[*c].serial == serial),
            _ => return Err(Fail::invalid_handle()),
        };
        // As documented in SpinnakerC.h: a NULL camera when nothing matches.
        let handle = match found {
            Some(camera) => w.new_object(Object::Camera(camera)),
            None => std::ptr::null_mut(),
        };
        unsafe { *phCamera = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraListClear(hCameraList: spinCameraList) -> spinError {
    with("spinCameraListClear", |w| {
        let (id, _) = w.object(hCameraList)?;
        match w.objects.get_mut(&id) {
            Some(Object::CameraList { items, cleared }) => {
                items.clear();
                *cleared = true;
                Ok(())
            }
            _ => Err(Fail::invalid_handle()),
        }
    })
}

pub unsafe extern "C" fn spinCameraListDestroy(hCameraList: spinCameraList) -> spinError {
    with("spinCameraListDestroy", |w| {
        if let Object::CameraList { cleared: false, .. } = w.release(hCameraList, "camera_list")? {
            w.violations
                .push("a camera list was destroyed without Clear".to_owned());
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn spinInterfaceUpdateCameras(
    hInterface: spinInterface,
    pbChanged: *mut bool8_t,
) -> spinError {
    with("spinInterfaceUpdateCameras", |w| {
        let interface = w.interface_of(hInterface)?;
        let changed = w.refresh(interface);
        // Any non-zero value is true for a bool8_t; use one that is not 1.
        unsafe { *pbChanged = if changed { 0x80 } else { 0 } };
        Ok(())
    })
}

pub unsafe extern "C" fn spinInterfaceGetCamerasEx(
    hInterface: spinInterface,
    bUpdateCameras: bool8_t,
    hCameraList: spinCameraList,
) -> spinError {
    with("spinInterfaceGetCamerasEx", |w| {
        let interface = w.interface_of(hInterface)?;
        w.discoveries.push(("iface", None, bUpdateCameras));
        if bUpdateCameras != 0 {
            w.refresh(interface);
        }
        let cameras = w.interfaces[interface].visible.clone();
        fill_camera_list(w, hCameraList, cameras)
    })
}

pub unsafe extern "C" fn spinInterfaceIsInUse(
    hInterface: spinInterface,
    pbIsInUse: *mut bool8_t,
) -> spinError {
    with("spinInterfaceIsInUse", |w| {
        let interface = w.interface_of(hInterface)?;
        unsafe { *pbIsInUse = bool8_t::from(w.interfaces[interface].in_use) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinInterfaceRelease(hInterface: spinInterface) -> spinError {
    with("spinInterfaceRelease", |w| {
        w.release(hInterface, "interface").map(|_| ())
    })
}

pub unsafe extern "C" fn spinInterfaceGetTLNodeMap(
    hInterface: spinInterface,
    phNodeMap: *mut spinNodeMapHandle,
) -> spinError {
    with("spinInterfaceGetTLNodeMap", |w| {
        let interface = w.interface_of(hInterface)?;
        unsafe { *phNodeMap = encode(TAG_MAP, w.interfaces[interface].map) };
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

fn camera_call(
    function: &'static str,
    handle: spinCamera,
    f: impl FnOnce(&mut World, usize) -> Result<(), Fail>,
) -> spinError {
    with(function, |w| {
        let camera = w.camera_of(handle)?;
        w.scripted(function, &w.cameras[camera].serial)?;
        f(w, camera)
    })
}

pub unsafe extern "C" fn spinCameraIsValid(
    hCamera: spinCamera,
    pbValid: *mut bool8_t,
) -> spinError {
    camera_call("spinCameraIsValid", hCamera, |_, _| {
        unsafe { *pbValid = 1 };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraInit(hCamera: spinCamera) -> spinError {
    camera_call("spinCameraInit", hCamera, |w, camera| {
        w.cameras[camera].init_calls += 1;
        w.cameras[camera].initialized = true;
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraDeInit(hCamera: spinCamera) -> spinError {
    camera_call("spinCameraDeInit", hCamera, |w, camera| {
        if w.cameras[camera].streaming {
            return Err(Fail::new(-1004, "Camera is streaming."));
        }
        w.cameras[camera].initialized = false;
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraRelease(hCamera: spinCamera) -> spinError {
    with("spinCameraRelease", |w| {
        let camera = w.camera_of(hCamera)?;
        w.release(hCamera, "camera")?;
        let still_held = w
            .objects
            .values()
            .any(|o| matches!(o, Object::Camera(c) if *c == camera));
        let images = w
            .objects
            .values()
            .any(|o| matches!(o, Object::Image { camera: c, .. } if *c == camera));
        if !still_held && images {
            w.violations.push(format!(
                "camera {} was released while one of its images was outstanding",
                w.cameras[camera].serial
            ));
        }
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraIsInitialized(
    hCamera: spinCamera,
    pbInit: *mut bool8_t,
) -> spinError {
    camera_call("spinCameraIsInitialized", hCamera, |w, camera| {
        unsafe { *pbInit = bool8_t::from(w.cameras[camera].initialized) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraIsStreaming(
    hCamera: spinCamera,
    pbIsStreaming: *mut bool8_t,
) -> spinError {
    camera_call("spinCameraIsStreaming", hCamera, |w, camera| {
        unsafe { *pbIsStreaming = bool8_t::from(w.cameras[camera].streaming) };
        Ok(())
    })
}

fn camera_map_call(
    function: &'static str,
    handle: spinCamera,
    slot: usize,
    out: *mut spinNodeMapHandle,
) -> spinError {
    camera_call(function, handle, |w, camera| {
        let map = w.cameras[camera].maps[slot];
        w.check_map(map)?;
        unsafe { *out = encode(TAG_MAP, map) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraGetNodeMap(
    hCamera: spinCamera,
    phNodeMap: *mut spinNodeMapHandle,
) -> spinError {
    camera_map_call("spinCameraGetNodeMap", hCamera, 0, phNodeMap)
}

pub unsafe extern "C" fn spinCameraGetTLDeviceNodeMap(
    hCamera: spinCamera,
    phNodeMap: *mut spinNodeMapHandle,
) -> spinError {
    camera_map_call("spinCameraGetTLDeviceNodeMap", hCamera, 1, phNodeMap)
}

pub unsafe extern "C" fn spinCameraGetTLStreamNodeMap(
    hCamera: spinCamera,
    phNodeMap: *mut spinNodeMapHandle,
) -> spinError {
    camera_map_call("spinCameraGetTLStreamNodeMap", hCamera, 2, phNodeMap)
}

pub unsafe extern "C" fn spinCameraBeginAcquisition(hCamera: spinCamera) -> spinError {
    camera_call("spinCameraBeginAcquisition", hCamera, |w, camera| {
        let cam = &mut w.cameras[camera];
        if !cam.initialized {
            return Err(Fail::not_initialized());
        }
        if cam.streaming {
            return Err(Fail::new(-1004, "Camera is already streaming."));
        }
        cam.streaming = true;
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraEndAcquisition(hCamera: spinCamera) -> spinError {
    camera_call("spinCameraEndAcquisition", hCamera, |w, camera| {
        if !w.cameras[camera].streaming {
            return Err(Fail::new(-1010, "Camera is not started."));
        }
        if w.objects
            .values()
            .any(|o| matches!(o, Object::Image { camera: c, .. } if *c == camera))
        {
            w.violations.push(format!(
                "EndAcquisition on {} with an image outstanding",
                w.cameras[camera].serial
            ));
        }
        w.cameras[camera].streaming = false;
        w.releases.push("end_acquisition".to_owned());
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraGetNextImageEx(
    hCamera: spinCamera,
    grabTimeout: u64,
    phImage: *mut spinImage,
) -> spinError {
    camera_call("spinCameraGetNextImageEx", hCamera, |w, camera| {
        let cam = &mut w.cameras[camera];
        cam.last_timeout = Some(grabTimeout);
        if !cam.streaming {
            return Err(Fail::new(-1010, "Camera is not started."));
        }
        let Some(frame) = cam.frames.pop_front() else {
            return Err(Fail::new(
                -1011,
                "Failed waiting for EventData on NEW_BUFFER_DATA event.",
            ));
        };
        let handle = w.new_object(Object::Image {
            camera,
            frame: Box::new(frame),
        });
        unsafe { *phImage = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinCameraDiscoverMaxPacketSize(
    hCamera: spinCamera,
    pMaxPacketSize: *mut c_uint,
) -> spinError {
    camera_call("spinCameraDiscoverMaxPacketSize", hCamera, |_, _| {
        unsafe { *pMaxPacketSize = 9000 };
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Image
// ---------------------------------------------------------------------------

fn image_call(
    function: &'static str,
    handle: spinImage,
    f: impl FnOnce(&Frame) -> Result<(), Fail>,
) -> spinError {
    with(function, |w| {
        w.scripted(function, "")?;
        match w.frame_of(handle) {
            Ok(frame) => f(frame),
            Err(fail) => {
                w.violations
                    .push(format!("{function} on an image that is not live"));
                Err(fail)
            }
        }
    })
}

pub unsafe extern "C" fn spinImageIsIncomplete(
    hImage: spinImage,
    pbIsIncomplete: *mut bool8_t,
) -> spinError {
    image_call("spinImageIsIncomplete", hImage, |f| {
        unsafe { *pbIsIncomplete = bool8_t::from(f.incomplete) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetStatus(
    hImage: spinImage,
    pStatus: *mut spinImageStatus,
) -> spinError {
    image_call("spinImageGetStatus", hImage, |f| {
        unsafe { *pStatus = spinImageStatus(f.status) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetStatusDescription(
    status: spinImageStatus,
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    with("spinImageGetStatusDescription", |_| {
        let text = match status.0 {
            0 => "Image has no error.",
            9 => "Image data is incomplete.",
            _ => return Err(Fail::new(-1009, "Unknown image status.")),
        };
        unsafe { put_string(text, pBuf, pBufLen) }
    })
}

pub unsafe extern "C" fn spinImageGetTimeStamp(
    hImage: spinImage,
    pTimeStamp: *mut u64,
) -> spinError {
    image_call("spinImageGetTimeStamp", hImage, |f| {
        unsafe { *pTimeStamp = f.timestamp };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetFrameID(hImage: spinImage, pFrameID: *mut u64) -> spinError {
    image_call("spinImageGetFrameID", hImage, |f| {
        unsafe { *pFrameID = f.frame_id };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetData(
    hImage: spinImage,
    ppData: *mut *mut c_void,
) -> spinError {
    image_call("spinImageGetData", hImage, |f| {
        unsafe { *ppData = f.data.as_ptr().cast_mut().cast::<c_void>() };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetWidth(hImage: spinImage, pWidth: *mut usize) -> spinError {
    image_call("spinImageGetWidth", hImage, |f| {
        unsafe { *pWidth = f.width };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetHeight(hImage: spinImage, pHeight: *mut usize) -> spinError {
    image_call("spinImageGetHeight", hImage, |f| {
        unsafe { *pHeight = f.height };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetStride(hImage: spinImage, pStride: *mut usize) -> spinError {
    image_call("spinImageGetStride", hImage, |f| {
        unsafe { *pStride = f.stride };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetBufferSize(hImage: spinImage, pSize: *mut usize) -> spinError {
    image_call("spinImageGetBufferSize", hImage, |f| {
        unsafe { *pSize = f.data.len() };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageGetPixelFormat(
    hImage: spinImage,
    pPixelFormat: *mut spinPixelFormatEnums,
) -> spinError {
    image_call("spinImageGetPixelFormat", hImage, |f| {
        unsafe { *pPixelFormat = f.pixel_format };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageChunkDataGetIntValue(
    hImage: spinImage,
    pName: *const c_char,
    pValue: *mut i64,
) -> spinError {
    let name = match unsafe { c_str(pName) } {
        Ok(name) => name,
        Err(fail) => return set_error(fail, false),
    };
    image_call("spinImageChunkDataGetIntValue", hImage, |f| {
        if name != "ChunkFrameID" {
            return Err(Fail::new(-1018, "Error parsing chunk data."));
        }
        unsafe { *pValue = f.chunk_frame_id };
        Ok(())
    })
}

pub unsafe extern "C" fn spinImageRelease(hImage: spinImage) -> spinError {
    with("spinImageRelease", |w| {
        w.scripted("spinImageRelease", "")?;
        match w.release(hImage, "image") {
            Ok(_) => Ok(()),
            Err(fail) => {
                w.violations
                    .push("spinImageRelease on an image that is not live".to_owned());
                Err(fail)
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Nodemap and node
// ---------------------------------------------------------------------------

pub unsafe extern "C" fn spinNodeMapGetNumNodes(
    hNodeMap: spinNodeMapHandle,
    pValue: *mut usize,
) -> spinError {
    with("spinNodeMapGetNumNodes", |w| {
        let map = w.map_of(hNodeMap)?;
        unsafe { *pValue = w.maps[map].nodes.len() };
        Ok(())
    })
}

pub unsafe extern "C" fn spinNodeMapGetNodeByIndex(
    hNodeMap: spinNodeMapHandle,
    index: usize,
    phNode: *mut spinNodeHandle,
) -> spinError {
    with("spinNodeMapGetNodeByIndex", |w| {
        let map = w.map_of(hNodeMap)?;
        if index >= w.maps[map].nodes.len() {
            return Err(Fail::new(-1017, "Invalid index."));
        }
        // As observed on libSpinnaker_C 4.2.0.46 with a BFS-PGE-31S4C: the
        // index of an `IPort` node is answered with the generic error, a NULL
        // handle and an empty message.
        if w.maps[map].nodes[index].ty == T_PORT {
            unsafe { *phNode = std::ptr::null_mut() };
            return Err(Fail::new(-1001, ""));
        }
        unsafe { *phNode = node_handle(map, index) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinNodeMapGetNode(
    hNodeMap: spinNodeMapHandle,
    pName: *const c_char,
    phNode: *mut spinNodeHandle,
) -> spinError {
    with("spinNodeMapGetNode", |w| {
        let map = w.map_of(hNodeMap)?;
        let name = unsafe { c_str(pName) }?;
        w.scripted("spinNodeMapGetNode", &name)?;
        // A NULL node when the nodemap has none of that name.
        let handle = match w.maps[map].nodes.iter().position(|n| n.name == name) {
            Some(node) => node_handle(map, node),
            None => std::ptr::null_mut(),
        };
        unsafe { *phNode = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinNodeGetName(
    hNode: spinNodeHandle,
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    with("spinNodeGetName", |w| {
        let (map, node) = w.node_of(hNode)?;
        unsafe { put_string(&w.maps[map].nodes[node].name, pBuf, pBufLen) }
    })
}

pub unsafe extern "C" fn spinNodeGetType(
    hNode: spinNodeHandle,
    pType: *mut spinNodeType,
) -> spinError {
    with("spinNodeGetType", |w| {
        let ty = match decode(hNode) {
            Some((TAG_ENTRY, _)) => {
                entry_of(w, hNode)?;
                9
            }
            _ => {
                let (map, node) = w.node_of(hNode)?;
                w.maps[map].nodes[node].ty
            }
        };
        unsafe { *pType = spinNodeType(ty) };
        Ok(())
    })
}

fn access_flag(
    function: &'static str,
    handle: spinNodeHandle,
    out: *mut bool8_t,
    test: impl FnOnce(u32) -> bool,
) -> spinError {
    with(function, |w| {
        let access = match decode(handle) {
            Some((TAG_ENTRY, _)) => {
                if entry_of(w, handle)?.available {
                    RO
                } else {
                    NA
                }
            }
            _ => {
                let (map, node) = w.node_of(handle)?;
                w.maps[map].nodes[node].access
            }
        };
        unsafe { *out = bool8_t::from(test(access)) };
        Ok(())
    })
}

pub unsafe extern "C" fn spinNodeIsAvailable(
    hNode: spinNodeHandle,
    pbResult: *mut bool8_t,
) -> spinError {
    access_flag("spinNodeIsAvailable", hNode, pbResult, |a| a >= WO)
}

pub unsafe extern "C" fn spinNodeIsReadable(
    hNode: spinNodeHandle,
    pbResult: *mut bool8_t,
) -> spinError {
    access_flag("spinNodeIsReadable", hNode, pbResult, |a| {
        a == RO || a == RW
    })
}

pub unsafe extern "C" fn spinNodeIsWritable(
    hNode: spinNodeHandle,
    pbResult: *mut bool8_t,
) -> spinError {
    access_flag("spinNodeIsWritable", hNode, pbResult, |a| {
        a == WO || a == RW
    })
}

pub unsafe extern "C" fn spinNodeIsImplemented(
    hNode: spinNodeHandle,
    pbResult: *mut bool8_t,
) -> spinError {
    access_flag("spinNodeIsImplemented", hNode, pbResult, |a| a != NI)
}

pub unsafe extern "C" fn spinNodeGetAccessMode(
    hNode: spinNodeHandle,
    pAccessMode: *mut spinAccessMode,
) -> spinError {
    with("spinNodeGetAccessMode", |w| {
        let (map, node) = w.node_of(hNode)?;
        w.scripted("spinNodeGetAccessMode", &w.maps[map].nodes[node].name)?;
        unsafe { *pAccessMode = w.maps[map].nodes[node].access };
        Ok(())
    })
}

pub unsafe extern "C" fn spinNodeToString(
    hNode: spinNodeHandle,
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    with("spinNodeToString", |w| {
        let (map, node) = w.node_of(hNode)?;
        let text = w.readable(map, node)?.text();
        unsafe { put_string(&text, pBuf, pBufLen) }
    })
}

pub unsafe extern "C" fn spinNodeFromString(
    hNode: spinNodeHandle,
    pBuf: *const c_char,
) -> spinError {
    with("spinNodeFromString", |w| {
        let (map, node) = w.node_of(hNode)?;
        let text = unsafe { c_str(pBuf) }?;
        let n = &w.maps[map].nodes[node];
        let invalid = || {
            Fail::new(
                -2001,
                &format!(
                    "Feature '{}' : cannot convert value '{text}', the value is invalid. : \
                     InvalidArgumentException thrown in node '{}'.",
                    n.name, n.name
                ),
            )
        };
        let value = match n.ty {
            T_INTEGER => Val::Int(text.parse().map_err(|_| invalid())?),
            T_FLOAT => Val::Float(text.parse().map_err(|_| invalid())?),
            T_BOOLEAN => Val::Bool(match text.as_str() {
                "1" | "true" => true,
                "0" | "false" => false,
                _ => return Err(invalid()),
            }),
            T_STRING => Val::Str(text.clone()),
            T_ENUMERATION => Val::Enum(
                n.entries
                    .iter()
                    .position(|e| e.name == text)
                    .ok_or_else(invalid)?,
            ),
            _ => return Err(invalid()),
        };
        w.write(map, node, "spinNodeFromString", None, value)
    })
}

pub unsafe extern "C" fn spinIntegerGetValue(hNode: spinNodeHandle, pValue: *mut i64) -> spinError {
    with("spinIntegerGetValue", |w| {
        let (map, node) = w.typed_node(hNode, T_INTEGER, "spinIntegerGetValue")?;
        match w.readable(map, node)?.value {
            Val::Int(v) => unsafe { *pValue = v },
            _ => unreachable!("integer nodes hold integers"),
        }
        Ok(())
    })
}

pub unsafe extern "C" fn spinIntegerSetValueEx(
    hNode: spinNodeHandle,
    bVerify: bool8_t,
    value: i64,
) -> spinError {
    with("spinIntegerSetValueEx", |w| {
        let (map, node) = w.typed_node(hNode, T_INTEGER, "spinIntegerSetValueEx")?;
        w.write(
            map,
            node,
            "spinIntegerSetValueEx",
            Some(bVerify != 0),
            Val::Int(value),
        )
    })
}

pub unsafe extern "C" fn spinIntegerGetMax(hNode: spinNodeHandle, pValue: *mut i64) -> spinError {
    with("spinIntegerGetMax", |w| {
        let (map, node) = w.typed_node(hNode, T_INTEGER, "spinIntegerGetMax")?;
        unsafe { *pValue = w.maps[map].nodes[node].max };
        Ok(())
    })
}

pub unsafe extern "C" fn spinFloatGetValue(hNode: spinNodeHandle, pValue: *mut f64) -> spinError {
    with("spinFloatGetValue", |w| {
        let (map, node) = w.typed_node(hNode, T_FLOAT, "spinFloatGetValue")?;
        match w.readable(map, node)?.value {
            Val::Float(v) => unsafe { *pValue = v },
            _ => unreachable!("float nodes hold floats"),
        }
        Ok(())
    })
}

pub unsafe extern "C" fn spinFloatSetValueEx(
    hNode: spinNodeHandle,
    bVerify: bool8_t,
    value: f64,
) -> spinError {
    with("spinFloatSetValueEx", |w| {
        let (map, node) = w.typed_node(hNode, T_FLOAT, "spinFloatSetValueEx")?;
        w.write(
            map,
            node,
            "spinFloatSetValueEx",
            Some(bVerify != 0),
            Val::Float(value),
        )
    })
}

pub unsafe extern "C" fn spinBooleanGetValue(
    hNode: spinNodeHandle,
    pbValue: *mut bool8_t,
) -> spinError {
    with("spinBooleanGetValue", |w| {
        let (map, node) = w.typed_node(hNode, T_BOOLEAN, "spinBooleanGetValue")?;
        match w.readable(map, node)?.value {
            // Any non-zero value is true for a bool8_t; use one that is not 1.
            Val::Bool(v) => unsafe { *pbValue = if v { 0xFF } else { 0 } },
            _ => unreachable!("boolean nodes hold booleans"),
        }
        Ok(())
    })
}

pub unsafe extern "C" fn spinBooleanSetValue(hNode: spinNodeHandle, value: bool8_t) -> spinError {
    with("spinBooleanSetValue", |w| {
        let (map, node) = w.typed_node(hNode, T_BOOLEAN, "spinBooleanSetValue")?;
        w.write(
            map,
            node,
            "spinBooleanSetValue",
            None,
            Val::Bool(value != 0),
        )
    })
}

pub unsafe extern "C" fn spinStringGetValue(
    hNode: spinNodeHandle,
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    with("spinStringGetValue", |w| {
        let (map, node) = w.typed_node(hNode, T_STRING, "spinStringGetValue")?;
        let text = w.readable(map, node)?.text();
        unsafe { put_string(&text, pBuf, pBufLen) }
    })
}

pub unsafe extern "C" fn spinStringSetValueEx(
    hNode: spinNodeHandle,
    bVerify: bool8_t,
    pBuf: *const c_char,
) -> spinError {
    with("spinStringSetValueEx", |w| {
        let (map, node) = w.typed_node(hNode, T_STRING, "spinStringSetValueEx")?;
        let text = unsafe { c_str(pBuf) }?;
        w.write(
            map,
            node,
            "spinStringSetValueEx",
            Some(bVerify != 0),
            Val::Str(text),
        )
    })
}

pub unsafe extern "C" fn spinEnumerationGetEntryByName(
    hEnumNode: spinNodeHandle,
    pName: *const c_char,
    phEntry: *mut spinNodeHandle,
) -> spinError {
    with("spinEnumerationGetEntryByName", |w| {
        let (map, node) =
            w.typed_node(hEnumNode, T_ENUMERATION, "spinEnumerationGetEntryByName")?;
        let name = unsafe { c_str(pName) }?;
        let handle = match w.maps[map].nodes[node]
            .entries
            .iter()
            .position(|e| e.name == name)
        {
            Some(entry) => entry_handle(map, node, entry),
            None => std::ptr::null_mut(),
        };
        unsafe { *phEntry = handle };
        Ok(())
    })
}

pub unsafe extern "C" fn spinEnumerationEntryGetIntValue(
    hNode: spinNodeHandle,
    pValue: *mut i64,
) -> spinError {
    with("spinEnumerationEntryGetIntValue", |w| {
        unsafe { *pValue = entry_of(w, hNode)?.value };
        Ok(())
    })
}

pub unsafe extern "C" fn spinEnumerationSetIntValue(
    hEnumNode: spinNodeHandle,
    value: i64,
) -> spinError {
    with("spinEnumerationSetIntValue", |w| {
        let (map, node) = w.typed_node(hEnumNode, T_ENUMERATION, "spinEnumerationSetIntValue")?;
        let n = &w.maps[map].nodes[node];
        let entry = n
            .entries
            .iter()
            .position(|e| e.value == value)
            .ok_or_else(|| {
                Fail::new(
                    -2001,
                    &format!("Feature '{}' : no entry has the value {value}.", n.name),
                )
            })?;
        w.write(
            map,
            node,
            "spinEnumerationSetIntValue",
            None,
            Val::Enum(entry),
        )
    })
}

pub unsafe extern "C" fn spinEnumerationGetCurrentEntry(
    hEnumNode: spinNodeHandle,
    phEntry: *mut spinNodeHandle,
) -> spinError {
    with("spinEnumerationGetCurrentEntry", |w| {
        let (map, node) =
            w.typed_node(hEnumNode, T_ENUMERATION, "spinEnumerationGetCurrentEntry")?;
        match w.readable(map, node)?.value {
            Val::Enum(entry) => unsafe { *phEntry = entry_handle(map, node, entry) },
            _ => unreachable!("enumeration nodes hold an entry index"),
        }
        Ok(())
    })
}

pub unsafe extern "C" fn spinEnumerationEntryGetSymbolic(
    hNode: spinNodeHandle,
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    with("spinEnumerationEntryGetSymbolic", |w| {
        let name = entry_of(w, hNode)?.name.clone();
        unsafe { put_string(&name, pBuf, pBufLen) }
    })
}

pub unsafe extern "C" fn spinCommandExecute(hNode: spinNodeHandle) -> spinError {
    with("spinCommandExecute", |w| {
        let (map, node) = w.typed_node(hNode, T_COMMAND, "spinCommandExecute")?;
        let n = &w.maps[map].nodes[node];
        if n.access != WO && n.access != RW {
            return Err(Fail::new(
                -2006,
                &format!(
                    "Node is not writable. : AccessException thrown in node '{}'.",
                    n.name
                ),
            ));
        }
        let record = (w.maps[map].kind, w.serial_of_map(map), n.name.clone());
        w.executes.push(record);
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Last error
// ---------------------------------------------------------------------------

fn count_getter(function: &'static str) {
    if let Some(world) = WORLD.lock().as_mut() {
        *world.calls.entry(function).or_insert(0) += 1;
        if !ERR_LOCK.is_locked() {
            world
                .violations
                .push(format!("{function} was called without ERR_LOCK"));
        }
    }
}

pub unsafe extern "C" fn spinErrorGetLast(pError: *mut spinError) -> spinError {
    count_getter("spinErrorGetLast");
    unsafe { *pError = spinError(LAST_ERROR.lock().0) };
    spinError(0)
}

pub unsafe extern "C" fn spinErrorGetLastMessage(
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    count_getter("spinErrorGetLastMessage");
    let message = LAST_ERROR.lock().1.clone();
    match unsafe { put_string(&message, pBuf, pBufLen) } {
        Ok(()) => spinError(0),
        // As observed on the SDK: a getter that is given too small a buffer
        // REPLACES the last error with its own failure.
        Err(fail) => set_error(fail, false),
    }
}

pub unsafe extern "C" fn spinErrorGetLastFullMessage(
    pBuf: *mut c_char,
    pBufLen: *mut usize,
) -> spinError {
    count_getter("spinErrorGetLastFullMessage");
    let (code, message) = LAST_ERROR.lock().clone();
    let full = format!("Error Trace: fake.cpp ln 1, fake: Message = {message} Error code = {code}");
    match unsafe { put_string(&full, pBuf, pBufLen) } {
        Ok(()) => spinError(0),
        Err(fail) => set_error(fail, false),
    }
}
