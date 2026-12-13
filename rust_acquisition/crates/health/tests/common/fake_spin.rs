//! A counting, in-memory `SpinApi`: interfaces and cameras are tables of
//! nodes, and every call that would reach the SDK is appended to a log.
//!
//! It exists to prove what the health enumerators do **not** do (plan §9.3,
//! §7.11): no `Init`, no camera-nodemap write, no discovery while busy.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use spin_api::{
    AccessMode, Discover, DiscoverScope, GrabTimeout, ImageOps, ImageStatus, InterfaceOps,
    InterfaceType, LibraryVersion, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SpinApi,
    SpinError, SpinErrorCode, SpinResult, StreamOps,
};

/// One logged call.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// `system.GetInterfaces()`.
    Interfaces,
    /// A camera-list call with its flags.
    Discover(Discover),
    /// `GetTLNodeMap()` / `GetTLDeviceNodeMap()` / `GetNodeMap()`.
    NodeMap(NodeMapKind),
    /// `GetNode(name)`.
    Lookup(NodeMapKind, String),
    /// `GetAccessMode()`.
    Access(NodeMapKind, String),
    /// `GetValue()`.
    Read(NodeMapKind, String),
    /// `SetValue(value)` (also `FromString`, `SetIntValue`).
    Write(NodeMapKind, String, String),
    /// `Execute()`.
    Execute(NodeMapKind, String),
    /// Anything else (`Init`, `BeginAcquisition`, ...), by name.
    Other(String),
}

pub type Log = Arc<Mutex<Vec<Op>>>;

fn err(message: &str) -> SpinError {
    SpinError::spinnaker(SpinErrorCode::ERROR, message)
}

/// One node of a fake nodemap.
#[derive(Debug, Clone)]
pub struct NodeSpec {
    pub ty: InterfaceType,
    pub access: AccessMode,
    /// One value, or one per selector index when `per_index`. `None` makes
    /// the read fail.
    pub values: Vec<Option<NodeValue>>,
    pub per_index: bool,
    /// `GetAccessMode()` fails with this text.
    pub access_error: Option<String>,
    /// `SetValue` fails with this text.
    pub write_error: Option<String>,
}

impl NodeSpec {
    pub fn int(access: AccessMode, value: i64) -> Self {
        Self::scalar(InterfaceType::Integer, access, NodeValue::Int(value))
    }

    pub fn string(access: AccessMode, value: &str) -> Self {
        Self::scalar(InterfaceType::String, access, NodeValue::Str(value.to_owned()))
    }

    pub fn scalar(ty: InterfaceType, access: AccessMode, value: NodeValue) -> Self {
        Self { ty, access, values: vec![Some(value)], per_index: false, access_error: None, write_error: None }
    }

    pub fn per_index(ty: InterfaceType, values: Vec<Option<NodeValue>>) -> Self {
        Self { ty, access: AccessMode::RO, values, per_index: true, access_error: None, write_error: None }
    }

    /// The generator's encoding:
    /// `{"type": "int"|"str"|"float"|"bool", "access": "RO"|..., "value": v}`
    /// or `"values": [v, null, ...]` (per selector index; `null` = the read
    /// raises), plus optional `"access_raises"` / `"write_raises"` texts.
    pub fn from_json(v: &Value) -> Self {
        let ty = match v["type"].as_str().expect("type") {
            "int" => InterfaceType::Integer,
            "str" => InterfaceType::String,
            "float" => InterfaceType::Float,
            "bool" => InterfaceType::Boolean,
            other => panic!("node type {other}"),
        };
        let access = match v["access"].as_str().unwrap_or("RO") {
            "NI" => AccessMode::NI,
            "NA" => AccessMode::NA,
            "WO" => AccessMode::WO,
            "RO" => AccessMode::RO,
            "RW" => AccessMode::RW,
            other => panic!("access {other}"),
        };
        let value = |v: &Value| match v {
            Value::Null => None,
            Value::Bool(b) => Some(NodeValue::Bool(*b)),
            Value::String(s) => Some(NodeValue::Str(s.clone())),
            Value::Number(n) if n.is_i64() || n.is_u64() => Some(NodeValue::Int(n.as_i64().expect("i64"))),
            Value::Number(n) => Some(NodeValue::Float(n.as_f64().expect("f64"))),
            other => panic!("node value {other}"),
        };
        let (values, per_index) = match v.get("values") {
            Some(list) => (list.as_array().expect("values").iter().map(value).collect(), true),
            None => (vec![value(&v["value"])], false),
        };
        Self {
            ty,
            access,
            values,
            per_index,
            access_error: v.get("access_raises").and_then(Value::as_str).map(str::to_owned),
            write_error: v.get("write_raises").and_then(Value::as_str).map(str::to_owned),
        }
    }
}

pub type Nodes = BTreeMap<String, NodeSpec>;

pub fn nodes_from_json(v: &Value) -> Nodes {
    v.as_object().expect("nodes").iter().map(|(k, v)| (k.clone(), NodeSpec::from_json(v))).collect()
}

/// A nodemap table with its selector state.
#[derive(Debug, Default)]
pub struct Table {
    pub nodes: Nodes,
    /// The value last written to any node (the device selector).
    pub selector: Mutex<i64>,
    /// `GetNode` of this name fails with the text.
    pub lookup_errors: BTreeMap<String, String>,
    /// Getting the nodemap itself fails with this text.
    pub map_error: Option<String>,
}

impl Table {
    pub fn new(nodes: Nodes) -> Arc<Self> {
        Arc::new(Self { nodes, ..Self::default() })
    }

    /// `{"nodes": {...}, "map_raises"?: text, "lookup_raises"?: {name: text}}`.
    pub fn from_json(v: &Value) -> Arc<Self> {
        Arc::new(Self {
            nodes: nodes_from_json(&v["nodes"]),
            selector: Mutex::new(0),
            lookup_errors: v
                .get("lookup_raises")
                .and_then(Value::as_object)
                .map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().expect("text").to_owned())).collect())
                .unwrap_or_default(),
            map_error: v.get("map_raises").and_then(Value::as_str).map(str::to_owned),
        })
    }
}

/// The fake system.
#[derive(Clone)]
pub struct FakeSpin {
    pub log: Log,
    pub interfaces: Vec<Arc<Table>>,
    /// TL device nodemap of each camera, in list order.
    pub cameras: Vec<Arc<Table>>,
    pub interfaces_error: Option<String>,
    pub cameras_error: Option<String>,
}

impl FakeSpin {
    pub fn new(interfaces: Vec<Arc<Table>>, cameras: Vec<Arc<Table>>) -> Self {
        Self { log: Log::default(), interfaces, cameras, interfaces_error: None, cameras_error: None }
    }

    pub fn ops(&self) -> Vec<Op> {
        self.log.lock().unwrap().clone()
    }

    pub fn clear_log(&self) {
        self.log.lock().unwrap().clear();
    }

    fn push(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    fn list_cameras(&self, discover: Discover) -> SpinResult<Vec<FakeCamera>> {
        self.push(Op::Discover(discover));
        if let Some(text) = &self.cameras_error {
            return Err(err(text));
        }
        Ok(self
            .cameras
            .iter()
            .map(|table| FakeCamera { log: self.log.clone(), tl_device: table.clone(), empty: Table::new(Nodes::new()) })
            .collect())
    }
}

impl SpinApi for FakeSpin {
    type Camera = FakeCamera;
    type Interface = FakeInterface;
    type NodeMap<'a> = FakeNodeMap<'a>;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        self.push(Op::Other("library_version".into()));
        Ok(LibraryVersion { major: 4, minor: 2, kind: 0, build: 46 })
    }

    fn interfaces(&self) -> SpinResult<Vec<FakeInterface>> {
        self.push(Op::Interfaces);
        if let Some(text) = &self.interfaces_error {
            return Err(err(text));
        }
        Ok(self.interfaces.iter().map(|table| FakeInterface { log: self.log.clone(), table: table.clone() }).collect())
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<FakeCamera>> {
        assert_eq!(discover.scope, DiscoverScope::System);
        self.list_cameras(discover)
    }

    fn camera_by_serial(&self, discover: Discover, _serial: &str) -> SpinResult<Option<FakeCamera>> {
        self.push(Op::Other("camera_by_serial".into()));
        self.list_cameras(discover).map(|_| None)
    }

    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<FakeCamera>> {
        self.push(Op::Other("camera_by_index".into()));
        self.list_cameras(discover).map(|mut cams| (index < cams.len()).then(|| cams.swap_remove(index)))
    }

    fn tl_node_map(&self) -> SpinResult<FakeNodeMap<'_>> {
        self.push(Op::NodeMap(NodeMapKind::SystemTl));
        Err(err("no system nodemap in the fake"))
    }

    fn release_instance(&self) -> SpinResult<()> {
        self.push(Op::Other("release_instance".into()));
        Ok(())
    }
}

pub struct FakeInterface {
    log: Log,
    table: Arc<Table>,
}

impl InterfaceOps for FakeInterface {
    type Camera = FakeCamera;
    type NodeMap<'a> = FakeNodeMap<'a>;

    fn update_cameras(&mut self) -> SpinResult<bool> {
        self.log.lock().unwrap().push(Op::Other("iface.update_cameras".into()));
        Ok(false)
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<FakeCamera>> {
        self.log.lock().unwrap().push(Op::Discover(discover));
        Ok(Vec::new())
    }

    fn is_in_use(&self) -> SpinResult<bool> {
        self.log.lock().unwrap().push(Op::Other("iface.is_in_use".into()));
        Ok(false)
    }

    fn tl_node_map(&self) -> SpinResult<FakeNodeMap<'_>> {
        self.log.lock().unwrap().push(Op::NodeMap(NodeMapKind::IfaceTl));
        if let Some(text) = &self.table.map_error {
            return Err(err(text));
        }
        Ok(FakeNodeMap { kind: NodeMapKind::IfaceTl, table: &self.table, log: &self.log })
    }
}

pub struct FakeCamera {
    log: Log,
    tl_device: Arc<Table>,
    empty: Arc<Table>,
}

impl FakeCamera {
    fn other(&self, name: &str) {
        self.log.lock().unwrap().push(Op::Other(name.to_owned()));
    }
}

impl RawCamera for FakeCamera {
    type NodeMap<'a> = FakeNodeMap<'a>;
    type Stream = FakeStream;

    fn is_valid(&self) -> bool {
        true
    }
    fn is_initialized(&self) -> SpinResult<bool> {
        self.other("cam.is_initialized");
        Ok(false)
    }
    fn is_streaming(&self) -> SpinResult<bool> {
        self.other("cam.is_streaming");
        Ok(false)
    }
    fn init(&mut self) -> SpinResult<()> {
        self.other("cam.init");
        Ok(())
    }
    fn deinit(&mut self) -> SpinResult<()> {
        self.other("cam.deinit");
        Ok(())
    }
    fn begin_acquisition(&mut self) -> SpinResult<()> {
        self.other("cam.begin_acquisition");
        Ok(())
    }
    fn end_acquisition(&mut self) -> SpinResult<()> {
        self.other("cam.end_acquisition");
        Ok(())
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<FakeNodeMap<'_>> {
        self.log.lock().unwrap().push(Op::NodeMap(kind));
        let table = if kind == NodeMapKind::TlDevice { &self.tl_device } else { &self.empty };
        if let Some(text) = &table.map_error {
            return Err(err(text));
        }
        Ok(FakeNodeMap { kind, table, log: &self.log })
    }

    fn stream(&self) -> SpinResult<FakeStream> {
        self.other("cam.stream");
        Err(err("no stream in the fake"))
    }
}

pub struct FakeStream;

impl StreamOps for FakeStream {
    type Image<'a> = NoImage;

    fn next_image(&mut self, _timeout: GrabTimeout) -> SpinResult<NoImage> {
        Err(err("no images in the fake"))
    }
}

/// The fake never produces an image.
pub enum NoImage {}

impl ImageOps for NoImage {
    fn is_incomplete(&self) -> SpinResult<bool> {
        match *self {}
    }
    fn status(&self) -> SpinResult<ImageStatus> {
        match *self {}
    }
    fn status_description(&self, _status: ImageStatus) -> String {
        match *self {}
    }
    fn timestamp(&self) -> SpinResult<u64> {
        match *self {}
    }
    fn frame_id(&self) -> SpinResult<u64> {
        match *self {}
    }
    fn chunk_frame_id(&self) -> SpinResult<i64> {
        match *self {}
    }
    fn width(&self) -> SpinResult<u32> {
        match *self {}
    }
    fn height(&self) -> SpinResult<u32> {
        match *self {}
    }
    fn stride(&self) -> SpinResult<u32> {
        match *self {}
    }
    fn data(&self) -> SpinResult<&[u8]> {
        match *self {}
    }
    fn release(self) -> SpinResult<()> {
        match self {}
    }
}

pub struct FakeNodeMap<'a> {
    kind: NodeMapKind,
    table: &'a Table,
    log: &'a Log,
}

impl NodeMap for FakeNodeMap<'_> {
    type Node<'b>
        = FakeNode<'b>
    where
        Self: 'b;

    fn kind(&self) -> NodeMapKind {
        self.kind
    }

    fn node(&self, name: &str) -> SpinResult<Option<FakeNode<'_>>> {
        self.log.lock().unwrap().push(Op::Lookup(self.kind, name.to_owned()));
        if let Some(text) = self.table.lookup_errors.get(name) {
            return Err(err(text));
        }
        Ok(self.table.nodes.get_key_value(name).map(|(name, spec)| FakeNode {
            kind: self.kind,
            name,
            spec,
            table: self.table,
            log: self.log,
        }))
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        self.log.lock().unwrap().push(Op::Other("node_index".into()));
        Ok(self.table.nodes.iter().map(|(k, v)| (k.clone(), v.ty)).collect())
    }
}

pub struct FakeNode<'a> {
    kind: NodeMapKind,
    name: &'a str,
    spec: &'a NodeSpec,
    table: &'a Table,
    log: &'a Log,
}

impl FakeNode<'_> {
    fn push(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    fn write(&self, text: String) -> SpinResult<()> {
        self.push(Op::Write(self.kind, self.name.to_owned(), text));
        match &self.spec.write_error {
            Some(error) => Err(err(error)),
            None => Ok(()),
        }
    }
}

impl Node for FakeNode<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn interface_type(&self) -> InterfaceType {
        self.spec.ty
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        self.push(Op::Access(self.kind, self.name.to_owned()));
        match &self.spec.access_error {
            Some(error) => Err(err(error)),
            None => Ok(self.spec.access),
        }
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        self.push(Op::Read(self.kind, self.name.to_owned()));
        let index = if self.spec.per_index { *self.table.selector.lock().unwrap() } else { 0 };
        usize::try_from(index)
            .ok()
            .and_then(|i| self.spec.values.get(i))
            .cloned()
            .flatten()
            .ok_or_else(|| err("read failed"))
    }

    fn set_value(&self, value: &NodeValue, _verify: bool) -> SpinResult<()> {
        self.write(format!("{value:?}"))?;
        if let NodeValue::Int(v) = value {
            *self.table.selector.lock().unwrap() = *v;
        }
        Ok(())
    }

    fn int_max(&self) -> SpinResult<i64> {
        self.push(Op::Other("int_max".into()));
        Ok(i64::MAX)
    }

    fn to_string_value(&self) -> SpinResult<String> {
        self.push(Op::Read(self.kind, self.name.to_owned()));
        Err(err("not an enumeration"))
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        self.write(text.to_owned())
    }

    fn enum_entry_int_value(&self, _symbol: &str) -> SpinResult<Option<i64>> {
        self.push(Op::Other("enum_entry_int_value".into()));
        Ok(None)
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        self.write(value.to_string())
    }

    fn execute(&self) -> SpinResult<()> {
        self.push(Op::Execute(self.kind, self.name.to_owned()));
        Ok(())
    }
}
