//! A node-level test double of one camera's GenICam nodemap, mirroring the
//! parts of the oracle's `fake_pyspin` that `simple_pyspin` reaches: access
//! modes per acquisition state, typed reads and writes with range and entry
//! checks, command execution, dead cameras in both dead modes, and a node-op
//! log in `fake_pyspin`'s entry format.
//!
//! It loads `tests/golden/nodemap_static.json` (the nodemap fixture without
//! device behaviours), so values are plain stored values. It is deliberately
//! small: the full scripted backend is `acquisition-core::scripted`
//! (`ScriptedSpin`, WP20).
//!
//! Log entries are JSON objects `{op, map?, node?, value?, error?}` with
//! tagged values (`{"t": "int", "v": 3}`), as the golden generator writes
//! them. The one difference from Python is the access check: PySpin's
//! `IsReadable`/`IsWritable` are logged by `fake_pyspin` as
//! `is_readable`/`is_writable` with the boolean result, whereas the
//! [`Node::access_mode`] call the Rust side makes is logged here as `access`
//! with the mode; the golden test maps one onto the other.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use spin_api::simple_cam::in_cached_pointer_lookup;
use spin_api::surface::{self, Capability};
use spin_api::{
    AccessMode, GrabTimeout, ImageOps, ImageStatus, InterfaceType, Node, NodeMap, NodeMapKind,
    NodeValue, RawCamera, SpinError, SpinErrorCode, SpinResult, StreamOps,
};

/// A value with its Python type tag, as in the goldens.
pub fn tag(value: &NodeValue) -> Value {
    match value {
        NodeValue::Int(v) => json!({"t": "int", "v": v}),
        NodeValue::Float(v) => json!({"t": "float", "v": v}),
        NodeValue::Bool(v) => json!({"t": "bool", "v": v}),
        NodeValue::Str(v) => json!({"t": "str", "v": v}),
    }
}

/// Inverse of [`tag`]; `None` for the `none` and `callable` tags.
pub fn untag(tagged: &Value) -> Option<NodeValue> {
    let v = &tagged["v"];
    match tagged["t"].as_str()? {
        "int" => Some(NodeValue::Int(v.as_i64()?)),
        "float" => Some(NodeValue::Float(v.as_f64()?)),
        "bool" => Some(NodeValue::Bool(v.as_bool()?)),
        "str" => Some(NodeValue::Str(v.as_str()?.to_owned())),
        _ => None,
    }
}

fn parse_access(text: &str) -> AccessMode {
    match text {
        "NI" => AccessMode::NI,
        "NA" => AccessMode::NA,
        "WO" => AccessMode::WO,
        "RO" => AccessMode::RO,
        "RW" => AccessMode::RW,
        other => panic!("unknown access mode {other:?}"),
    }
}

/// The fixture spelling of an access mode.
pub fn access_name(mode: AccessMode) -> &'static str {
    match mode {
        AccessMode::NI => "NI",
        AccessMode::NA => "NA",
        AccessMode::WO => "WO",
        AccessMode::RO => "RO",
        AccessMode::RW => "RW",
    }
}

/// The principal interface type of a fixture `type` string.
pub fn interface_type(kind: &str) -> InterfaceType {
    match kind {
        "integer" => InterfaceType::Integer,
        "float" => InterfaceType::Float,
        "boolean" => InterfaceType::Boolean,
        "string" => InterfaceType::String,
        "enumeration" => InterfaceType::Enumeration,
        "command" => InterfaceType::Command,
        "category" => InterfaceType::Category,
        other => panic!("unknown node type {other:?}"),
    }
}

/// One node of the fixture.
#[derive(Debug, Clone)]
struct Spec {
    name: String,
    ty: InterfaceType,
    access_idle: AccessMode,
    access_streaming: AccessMode,
    default: Option<NodeValue>,
    entries: Vec<(String, i64)>,
    min: Option<Value>,
    max: Option<Value>,
    max_node: Option<String>,
    selected_by: Option<String>,
    persistent: bool,
}

impl Spec {
    fn parse(raw: &Value) -> Self {
        let name = raw["name"].as_str().expect("node name").to_owned();
        let ty = interface_type(raw["type"].as_str().expect("node type"));
        let (access_idle, access_streaming) = match &raw["access"] {
            Value::String(mode) => (parse_access(mode), parse_access(mode)),
            Value::Object(by_state) => (
                parse_access(by_state["idle"].as_str().expect("idle access")),
                parse_access(by_state["streaming"].as_str().expect("streaming access")),
            ),
            other => panic!("{name}: bad access {other}"),
        };
        for key in ["dynamic", "effect"] {
            assert!(raw.get(key).is_none(), "{name}: the static nodemap must not have '{key}'");
        }
        let default = match (ty, raw.get("value")) {
            (InterfaceType::Integer, Some(v)) => Some(NodeValue::Int(v.as_i64().expect("int"))),
            (InterfaceType::Float, Some(v)) => {
                assert!(v.is_f64(), "{name}: a float node needs a float default");
                Some(NodeValue::Float(v.as_f64().expect("float")))
            }
            (InterfaceType::Boolean, Some(v)) => Some(NodeValue::Bool(v.as_bool().expect("bool"))),
            (InterfaceType::String | InterfaceType::Enumeration, Some(v)) => {
                Some(NodeValue::Str(v.as_str().expect("str").to_owned()))
            }
            _ => None,
        };
        let entries = raw
            .get("entries")
            .and_then(Value::as_array)
            .map(|entries| {
                entries
                    .iter()
                    .map(|e| {
                        (e["name"].as_str().expect("entry").to_owned(), e["value"].as_i64().expect("entry value"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self {
            name,
            ty,
            access_idle,
            access_streaming,
            default,
            entries,
            min: raw.get("min").cloned(),
            max: raw.get("max").cloned(),
            max_node: raw.get("max_node").and_then(Value::as_str).map(str::to_owned),
            selected_by: raw.get("selected_by").and_then(Value::as_str).map(str::to_owned),
            persistent: raw.get("persistent").and_then(Value::as_bool).unwrap_or(false),
        }
    }
}

/// A stored value: plain, or one per entry of a selector node.
#[derive(Debug, Clone)]
enum Stored {
    Plain(NodeValue),
    PerSelector(HashMap<String, NodeValue>),
}

#[derive(Debug)]
struct State {
    specs: Vec<Spec>,
    index: HashMap<String, usize>,
    values: HashMap<String, Stored>,
    errors: Map<String, Value>,
    initialized: bool,
    streaming: bool,
    dead: bool,
    dead_mode_raise: bool,
    log: Vec<Value>,
}

/// Python's `str.format` rendering of a JSON number or a missing limit.
fn py_number(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::Number(n)) if n.is_f64() => format!("{:?}", n.as_f64().unwrap_or(f64::NAN)),
        Some(other) => other.to_string(),
    }
}

/// Python's `str()` of a written value inside an error text.
fn py_value(value: &NodeValue) -> String {
    match value {
        NodeValue::Int(v) => v.to_string(),
        NodeValue::Float(v) => format!("{v:?}"),
        NodeValue::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
        NodeValue::Str(v) => v.clone(),
    }
}

impl State {
    fn spec(&self, name: &str) -> &Spec {
        &self.specs[self.index[name]]
    }

    fn error(&self, key: &str, fields: &[(&str, String)]) -> SpinError {
        let entry = self.errors.get(key).unwrap_or_else(|| panic!("no error {key:?} in the fixture"));
        let mut message = entry["message"].as_str().expect("error message").to_owned();
        for (field, text) in fields {
            message = message.replace(&format!("{{{field}}}"), text);
        }
        let code = i32::try_from(entry["code"].as_i64().expect("error code")).expect("code fits");
        SpinError::spinnaker(SpinErrorCode(code), message)
    }

    fn default_for(&self, spec: &Spec) -> Option<Stored> {
        let value = spec.default.clone()?;
        Some(match &spec.selected_by {
            Some(selector) => Stored::PerSelector(
                self.spec(selector).entries.iter().map(|(name, _)| (name.clone(), value.clone())).collect(),
            ),
            None => Stored::Plain(value),
        })
    }

    /// `_NodeMapState.reset`: defaults for everything, keeping persistent
    /// values unless asked to include them.
    fn reset(&mut self, include_persistent: bool) {
        for i in 0..self.specs.len() {
            let spec = self.specs[i].clone();
            if spec.persistent && !include_persistent && self.values.contains_key(&spec.name) {
                continue;
            }
            if let Some(stored) = self.default_for(&spec) {
                self.values.insert(spec.name, stored);
            }
        }
    }

    fn selector_value(&self, selector: &str) -> String {
        match &self.values[selector] {
            Stored::Plain(NodeValue::Str(symbol)) => symbol.clone(),
            other => panic!("selector {selector} holds {other:?}"),
        }
    }

    fn value(&self, name: &str) -> NodeValue {
        let spec = self.spec(name);
        match (&self.values[name], &spec.selected_by) {
            (Stored::Plain(value), _) => value.clone(),
            (Stored::PerSelector(by_entry), Some(selector)) => by_entry[&self.selector_value(selector)].clone(),
            (Stored::PerSelector(_), None) => unreachable!("per-selector value without a selector"),
        }
    }

    fn put(&mut self, name: &str, value: NodeValue) {
        let selector = self.spec(name).selected_by.clone();
        match selector {
            Some(selector) => {
                let key = self.selector_value(&selector);
                if let Some(Stored::PerSelector(by_entry)) = self.values.get_mut(name) {
                    by_entry.insert(key, value);
                }
            }
            None => {
                self.values.insert(name.to_owned(), Stored::Plain(value));
            }
        }
    }

    fn check_alive(&self) -> SpinResult<()> {
        if self.dead {
            Err(self.error("camera_dead", &[]))
        } else {
            Ok(())
        }
    }

    fn check_map(&self) -> SpinResult<()> {
        if self.initialized {
            Ok(())
        } else {
            Err(self.error("not_initialized", &[]))
        }
    }

    /// `_access_mode`: the mode forced by the device state, else the spec's.
    fn access(&self, name: &str) -> SpinResult<AccessMode> {
        if self.dead {
            if self.dead_mode_raise {
                return Err(self.error("camera_dead", &[]));
            }
            return Ok(AccessMode::NA);
        }
        if !self.initialized {
            return Ok(AccessMode::NA);
        }
        let spec = self.spec(name);
        Ok(if self.streaming { spec.access_streaming } else { spec.access_idle })
    }

    fn log(&mut self, op: &str, node: Option<&str>, value: Option<Value>, error: Option<&SpinError>) {
        let mut entry = Map::new();
        entry.insert("op".to_owned(), json!(op));
        if let Some(node) = node {
            entry.insert("map".to_owned(), json!("camera"));
            entry.insert("node".to_owned(), json!(node));
        }
        if let Some(value) = value {
            entry.insert("value".to_owned(), value);
        }
        if let Some(error) = error {
            entry.insert("error".to_owned(), json!(error.to_string()));
        }
        self.log.push(Value::Object(entry));
    }

    /// `_require`: liveness, then the access mode must be one of `allowed`.
    fn require(&self, name: &str, writable: bool, denied_error: &str) -> SpinResult<()> {
        self.check_alive()?;
        let mode = self.access(name)?;
        let ok = if writable { mode.is_writable() } else { mode.is_readable() };
        if ok {
            Ok(())
        } else {
            Err(self.error(denied_error, &[("node", name.to_owned())]))
        }
    }

    /// `_coerce`: range and entry checks of a value that already has the
    /// node's type.
    fn validate(&self, name: &str, value: &NodeValue) -> SpinResult<()> {
        let spec = self.spec(name);
        let out_of_range = |lo: Option<&Value>, hi: Option<&Value>| {
            self.error(
                "out_of_range",
                &[
                    ("node", name.to_owned()),
                    ("value", py_value(value)),
                    ("min", py_number(lo)),
                    ("max", py_number(hi)),
                ],
            )
        };
        match (spec.ty, value) {
            (InterfaceType::Integer, NodeValue::Int(v)) => {
                let hi = match &spec.max_node {
                    Some(node) => Some(json!(self.value(node).as_int().expect("integer limit"))),
                    None => spec.max.clone(),
                };
                let below = spec.min.as_ref().and_then(Value::as_i64).is_some_and(|lo| *v < lo);
                let above = hi.as_ref().and_then(Value::as_i64).is_some_and(|hi| *v > hi);
                if below || above {
                    return Err(out_of_range(spec.min.as_ref(), hi.as_ref()));
                }
                Ok(())
            }
            (InterfaceType::Float, NodeValue::Float(v)) => {
                let below = spec.min.as_ref().and_then(Value::as_f64).is_some_and(|lo| *v < lo);
                let above = spec.max.as_ref().and_then(Value::as_f64).is_some_and(|hi| *v > hi);
                if below || above {
                    return Err(out_of_range(spec.min.as_ref(), spec.max.as_ref()));
                }
                Ok(())
            }
            (InterfaceType::Boolean, NodeValue::Bool(_)) | (InterfaceType::String, NodeValue::Str(_)) => Ok(()),
            (InterfaceType::Enumeration, NodeValue::Str(symbol)) => {
                if spec.entries.iter().any(|(entry, _)| entry == symbol) {
                    Ok(())
                } else {
                    Err(self.error(
                        "invalid_enum_entry",
                        &[("node", name.to_owned()), ("value", symbol.clone())],
                    ))
                }
            }
            (ty, value) => panic!(
                "test double: {name} ({ty:?}) was written with {value:?}; SimpleCam must convert \
                 or refuse the value before it reaches the node"
            ),
        }
    }

    /// `_BasePtr._write`.
    fn write(&mut self, name: &str, value: &NodeValue, op: &str) -> SpinResult<()> {
        let checked = self.require(name, true, "access_denied").and_then(|()| self.validate(name, value));
        match checked {
            Ok(()) => {
                self.put(name, value.clone());
                self.log(op, Some(name), Some(tag(value)), None);
                Ok(())
            }
            Err(error) => {
                self.log(op, Some(name), Some(tag(value)), Some(&error));
                Err(error)
            }
        }
    }

    /// `_BasePtr._read`.
    fn read(&mut self, name: &str) -> SpinResult<NodeValue> {
        match self.require(name, false, "not_readable") {
            Ok(()) => {
                let value = self.value(name);
                self.log("read", Some(name), Some(tag(&value)), None);
                Ok(value)
            }
            Err(error) => {
                self.log("read", Some(name), None, Some(&error));
                Err(error)
            }
        }
    }
}

/// The camera handle given to `SimpleCam`.
#[derive(Debug)]
pub struct FakeCam {
    state: Arc<Mutex<State>>,
}

/// The test's own view of the camera: the log, the state, interventions.
#[derive(Debug, Clone)]
pub struct FakeHandle {
    state: Arc<Mutex<State>>,
}

impl FakeCam {
    /// A camera over the `camera` map of a static nodemap fixture.
    /// `dead_mode` is `unreadable` or `raise`.
    pub fn new(nodemap: &Value, dead_mode: &str) -> (Self, FakeHandle) {
        let specs: Vec<Spec> = nodemap["maps"]["camera"]["nodes"]
            .as_array()
            .expect("camera nodes")
            .iter()
            .map(Spec::parse)
            .collect();
        let index = specs.iter().enumerate().map(|(i, s)| (s.name.clone(), i)).collect();
        let dead_mode_raise = match dead_mode {
            "raise" => true,
            "unreadable" => false,
            other => panic!("unknown dead_mode {other:?}"),
        };
        let mut state = State {
            specs,
            index,
            values: HashMap::new(),
            errors: nodemap["errors"].as_object().expect("errors table").clone(),
            initialized: false,
            streaming: false,
            dead: false,
            dead_mode_raise,
            log: Vec::new(),
        };
        state.reset(true);
        let state = Arc::new(Mutex::new(state));
        (Self { state: Arc::clone(&state) }, FakeHandle { state })
    }
}

impl FakeHandle {
    /// Remove and return the log entries recorded so far.
    pub fn take_log(&self) -> Vec<Value> {
        std::mem::take(&mut self.state.lock().log)
    }

    /// The cable is pulled: every later access fails.
    pub fn kill(&self) {
        self.state.lock().dead = true;
    }

    /// `true` while a `FakeCam` handle for this camera exists.
    pub fn handle_alive(&self) -> bool {
        Arc::strong_count(&self.state) > 1
    }

    /// `(initialized, streaming)` of the device.
    pub fn device_state(&self) -> (bool, bool) {
        let state = self.state.lock();
        (state.initialized, state.streaming)
    }

    /// The names and principal interface types of all nodes, in fixture order.
    pub fn nodes(&self) -> Vec<(String, InterfaceType)> {
        self.state.lock().specs.iter().map(|s| (s.name.clone(), s.ty)).collect()
    }
}

/// The camera nodemap of a [`FakeCam`].
#[derive(Debug)]
pub struct FakeMap<'a> {
    cam: &'a FakeCam,
}

/// One node of a [`FakeMap`].
#[derive(Debug)]
pub struct FakeNode<'a> {
    cam: &'a FakeCam,
    name: String,
    ty: InterfaceType,
}

impl RawCamera for FakeCam {
    type NodeMap<'a> = FakeMap<'a>;
    type Stream = NoStream;

    fn is_valid(&self) -> bool {
        true
    }

    fn is_initialized(&self) -> SpinResult<bool> {
        Ok(self.state.lock().initialized)
    }

    fn is_streaming(&self) -> SpinResult<bool> {
        Ok(self.state.lock().streaming)
    }

    fn init(&mut self) -> SpinResult<()> {
        let mut state = self.state.lock();
        if state.dead {
            // A camera that was unplugged and came back powers up with defaults.
            state.dead = false;
            state.streaming = false;
            state.reset(false);
        }
        state.initialized = true;
        state.log("Init", None, None, None);
        Ok(())
    }

    fn deinit(&mut self) -> SpinResult<()> {
        let mut state = self.state.lock();
        let result = state.check_alive();
        if result.is_ok() {
            state.streaming = false;
            state.initialized = false;
        }
        state.log("DeInit", None, None, result.as_ref().err());
        result
    }

    fn begin_acquisition(&mut self) -> SpinResult<()> {
        let mut state = self.state.lock();
        let result = state.check_alive().and_then(|()| state.check_map()).and_then(|()| {
            if state.streaming {
                Err(SpinError::spinnaker(SpinErrorCode::NOT_IMPLEMENTED, "Camera is already streaming."))
            } else {
                Ok(())
            }
        });
        if result.is_ok() {
            state.streaming = true;
        }
        state.log("BeginAcquisition", None, None, result.as_ref().err());
        result
    }

    fn end_acquisition(&mut self) -> SpinResult<()> {
        let mut state = self.state.lock();
        let result = state.check_alive().and_then(|()| {
            if state.streaming {
                Ok(())
            } else {
                Err(state.error("not_streaming", &[]))
            }
        });
        if result.is_ok() {
            state.streaming = false;
        }
        state.log("EndAcquisition", None, None, result.as_ref().err());
        result
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<FakeMap<'_>> {
        assert_eq!(kind, NodeMapKind::Camera, "the test double has the camera nodemap only");
        if in_cached_pointer_lookup() {
            // simple_pyspin uses a pointer cached at init(): no PySpin call here.
            return Ok(FakeMap { cam: self });
        }
        let mut state = self.state.lock();
        let result = state.check_alive().and_then(|()| state.check_map());
        let mut entry = Map::new();
        entry.insert("op".to_owned(), json!("GetNodeMap"));
        entry.insert("map".to_owned(), json!("camera"));
        if let Err(error) = &result {
            entry.insert("error".to_owned(), json!(error.to_string()));
        }
        state.log.push(Value::Object(entry));
        result.map(|()| FakeMap { cam: self })
    }

    fn stream(&self) -> SpinResult<NoStream> {
        Ok(NoStream)
    }
}

impl NodeMap for FakeMap<'_> {
    type Node<'a>
        = FakeNode<'a>
    where
        Self: 'a;

    fn kind(&self) -> NodeMapKind {
        NodeMapKind::Camera
    }

    fn node(&self, name: &str) -> SpinResult<Option<FakeNode<'_>>> {
        let mut state = self.cam.state.lock();
        let found = state.index.get(name).map(|&i| state.specs[i].ty);
        if !in_cached_pointer_lookup() {
            let result = state.check_alive().and_then(|()| state.check_map());
            let mut entry = Map::new();
            entry.insert("op".to_owned(), json!("GetNode"));
            entry.insert("map".to_owned(), json!("camera"));
            entry.insert("node".to_owned(), json!(name));
            match &result {
                Ok(()) => entry.insert("value".to_owned(), json!({"t": "bool", "v": found.is_some()})),
                Err(error) => entry.insert("error".to_owned(), json!(error.to_string())),
            };
            state.log.push(Value::Object(entry));
            result?;
        }
        Ok(found.map(|ty| FakeNode { cam: self.cam, name: name.to_owned(), ty }))
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        let mut state = self.cam.state.lock();
        let result = state.check_alive().and_then(|()| state.check_map());
        let mut entry = Map::new();
        entry.insert("op".to_owned(), json!("GetNodes"));
        entry.insert("map".to_owned(), json!("camera"));
        match &result {
            Ok(()) => entry.insert("value".to_owned(), json!({"t": "int", "v": state.specs.len()})),
            Err(error) => entry.insert("error".to_owned(), json!(error.to_string())),
        };
        state.log.push(Value::Object(entry));
        result?;
        Ok(state.specs.iter().map(|s| (s.name.clone(), s.ty)).collect())
    }
}

impl Node for FakeNode<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn interface_type(&self) -> InterfaceType {
        self.ty
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        let mut state = self.cam.state.lock();
        let result = state.access(&self.name);
        let mut entry = Map::new();
        entry.insert("op".to_owned(), json!("access"));
        entry.insert("map".to_owned(), json!("camera"));
        entry.insert("node".to_owned(), json!(self.name));
        match &result {
            Ok(mode) => entry.insert("mode".to_owned(), json!(access_name(*mode))),
            Err(error) => entry.insert("error".to_owned(), json!(error.to_string())),
        };
        state.log.push(Value::Object(entry));
        result
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        surface::require(self.ty, Capability::GetValue)?;
        self.cam.state.lock().read(&self.name)
    }

    fn set_value(&self, value: &NodeValue, verify: bool) -> SpinResult<()> {
        surface::require(self.ty, Capability::SetValue)?;
        assert!(verify, "simple_pyspin writes with verify on");
        self.cam.state.lock().write(&self.name, value, "write")
    }

    fn int_max(&self) -> SpinResult<i64> {
        assert_eq!(self.ty, InterfaceType::Integer, "GetMax is used on integer nodes only");
        let state = self.cam.state.lock();
        let spec = state.spec(&self.name);
        Ok(match &spec.max_node {
            Some(node) => state.value(node).as_int().expect("integer limit"),
            None => spec.max.as_ref().and_then(Value::as_i64).unwrap_or(i64::MAX),
        })
    }

    fn to_string_value(&self) -> SpinResult<String> {
        surface::require(self.ty, Capability::ToString)?;
        let value = self.cam.state.lock().read(&self.name)?;
        Ok(match value {
            NodeValue::Bool(v) => if v { "1" } else { "0" }.to_owned(),
            other => py_value(&other),
        })
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        surface::require(self.ty, Capability::FromString)?;
        assert_eq!(self.ty, InterfaceType::Enumeration, "simple_pyspin uses FromString for enumerations only");
        self.cam.state.lock().write(&self.name, &NodeValue::Str(text.to_owned()), "write")
    }

    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>> {
        surface::require(self.ty, Capability::GetEntryByName)?;
        let state = self.cam.state.lock();
        state.check_alive()?;
        Ok(state.spec(&self.name).entries.iter().find(|(name, _)| name == symbol).map(|(_, v)| *v))
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        surface::require(self.ty, Capability::SetIntValue)?;
        let mut state = self.cam.state.lock();
        let symbol = state.spec(&self.name).entries.iter().find(|(_, v)| *v == value).map(|(name, _)| name.clone());
        match symbol {
            Some(symbol) => state.write(&self.name, &NodeValue::Str(symbol), "write_int"),
            None => Err(state.error(
                "invalid_enum_entry",
                &[("node", self.name.clone()), ("value", value.to_string())],
            )),
        }
    }

    fn execute(&self) -> SpinResult<()> {
        surface::require(self.ty, Capability::Execute)?;
        let mut state = self.cam.state.lock();
        let result = state.require(&self.name, true, "access_denied");
        state.log("exec", Some(&self.name), None, result.as_ref().err());
        result
    }
}

/// The stream of a [`FakeCam`]: the test double delivers no images.
#[derive(Debug)]
pub struct NoStream;

/// The image type of [`NoStream`]; never constructed.
#[derive(Debug)]
pub enum NoImage {}

impl StreamOps for NoStream {
    type Image<'a> = NoImage;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<NoImage> {
        if let GrabTimeout::After(wait) = timeout {
            assert!(wait <= Duration::from_secs(60));
        }
        Err(surface::fallback_error(SpinErrorCode::TIMEOUT))
    }
}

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
