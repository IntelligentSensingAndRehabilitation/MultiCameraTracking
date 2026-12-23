//! [`SimpleCam`]: the single implementation of [`SimpleCamOps`], with the
//! semantics of `simple_pyspin.Camera` (`simple_pyspin/__init__.py:91-265`,
//! simple-pyspin 0.1.1; plan §7.2).
//!
//! It is generic over [`RawCamera`] and reaches the camera only through the
//! [`NodeMap`]/[`Node`] traits, so the code proven against scripted cameras is
//! the code that runs on hardware. Its behaviour is table-tested against the
//! real `simple_pyspin` running on the oracle's `fake_pyspin`
//! (`tests/simple_cam_golden.rs`, goldens from `tests/gen_simple_cam_golden.py`).
//!
//! # What is reproduced
//!
//! | Python | Here |
//! |---|---|
//! | `cam.init()`: `Init()`, then `GetNodeMap().GetNodes()` filed by principal interface type | [`SimpleCamOps::init`]: [`RawCamera::init`], then one [`NodeMap::node_index`] walk of the **camera nodemap only** (K14: TL-stream nodes such as `StreamDroppedFrameCount` are unknown names) |
//! | `cam.Name` | [`SimpleCamOps::get`]: `IsReadable` or `Camera property '{name}' is not readable`; `GetValue()` if the pointer class has it, else `ToString()` (enumerations) |
//! | `cam.Name = v` | [`SimpleCamOps::set`]: `IsWritable` or `Property '{name}' is not currently writable!`; `SetValue(v)` (with verify) if the class has it, else `FromString(v)` (enumerations) |
//! | `cam.Name()` | [`SimpleCamOps::call`]: `Execute()`, with no access check and no `IsDone` wait |
//! | unknown name, read | `AttributeError(name)`: [`SpinError::Attribute`] with the bare name |
//! | unknown name, write | before `init()` (or with `lock=False`) it becomes a plain Python attribute; after `init()` with `lock=True` it is `Unknown property '{name}'.` |
//! | assigning to a command | `Camera method '{name}' is a function -- you can't assign it a value!` |
//! | `start()` / `stop()` | idempotent through the `running` flag |
//! | `close()` | `stop()`, drop the handle (**no `DeInit`**), forget the index |
//!
//! Which class has which method comes from [`crate::surface`], the table
//! checked against the installed `PySpin.py`.
//!
//! # Argument conversion (the SWIG layer)
//!
//! Python passes any object to `SetValue`; SWIG converts it or raises
//! `TypeError` before the SDK is called. [`SimpleCam`] does the same on
//! [`NodeValue`] (see [`convert_for_write`]): a `bool` is accepted for an
//! integer node, an `int` for a float node (the plan's "ints written to float
//! nodes are converted") and for a boolean node; everything else is refused
//! with SWIG's text, and the node is never touched.
//!
//! # Limits set by the frozen interface
//!
//! * [`SpinError`] has no `TypeError` variant, so the two Python `TypeError`
//!   cases (an unconvertible argument, and calling a non-command attribute)
//!   are returned as [`SpinError::Camera`] with Python's exact text;
//!   [`SpinError::python_type_name`] therefore reports `CameraError` for them.
//! * Reading a command without calling it (`cam.TimestampLatch`) yields a bound
//!   method in Python. [`NodeValue`] cannot hold one, so [`SimpleCamOps::get`]
//!   returns an error for it ([`method_read`]).
//! * The Python object's own members (`cam`, `running`, `lock`, `init`, ...)
//!   are not reachable through [`SimpleCamOps::get`]/[`SimpleCamOps::set`];
//!   only GenICam feature names and names the caller assigned are.
//!
//! # Node handles and the node-op log
//!
//! simple_pyspin keeps the node pointers it obtained during `init()`, so an
//! attribute access performs **no** `GetNodeMap()`/`GetNode()` call: the
//! oracle's node-op log shows `is_readable`, `read`. A [`Node`] borrows its
//! nodemap, which borrows the camera, so [`SimpleCam`] cannot store nodes and
//! re-resolves `node_map(Camera)` + `node(name)` on every access. Backends
//! must make these two lookups behave like the cached pointer:
//!
//! * they are wrapped in a thread-local scope, visible through
//!   [`in_cached_pointer_lookup`]. A logging backend (`ScriptedSpin`) must not
//!   log lookups made inside it, and must not apply liveness or
//!   "not initialized" checks to them: on a dead camera the Python access
//!   reaches `IsReadable(pointer)`, which is where the failure shows;
//! * if the lookup fails anyway, the error is returned as is; if the node is
//!   gone (`Ok(None)`), reads and writes report it as not readable / not
//!   writable, which is what an invalid pointer gives in Python.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use crate::error::{SpinError, SpinErrorCode, SpinResult};
use crate::node::{InterfaceType, Node, NodeMap, NodeMapKind, NodeValue};
use crate::surface::{self, Capability, PointerClass, SimpleRole};
use crate::traits::{RawCamera, SimpleCamOps};

thread_local! {
    /// Nesting depth of [`CachedPointerLookup`] scopes on this thread.
    static CACHED_LOOKUP_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// `true` while [`SimpleCam`] is re-resolving a node that simple_pyspin would
/// reach through a pointer cached at `init()`. A [`RawCamera::node_map`] or
/// [`NodeMap::node`] call made while this is true corresponds to **no** PySpin
/// call: do not log it and do not fail it for a dead or uninitialized camera
/// (see the module documentation).
pub fn in_cached_pointer_lookup() -> bool {
    CACHED_LOOKUP_DEPTH.with(|depth| depth.get() > 0)
}

/// RAII scope behind [`in_cached_pointer_lookup`].
struct CachedPointerLookup;

impl CachedPointerLookup {
    fn enter() -> Self {
        CACHED_LOOKUP_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for CachedPointerLookup {
    fn drop(&mut self) {
        CACHED_LOOKUP_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

/// simple_pyspin: `Camera(...)` found an empty camera list.
pub fn no_cameras_detected() -> SpinError {
    SpinError::Camera("No cameras detected.".to_owned())
}

/// Rust-only: a command was read instead of called (Python would return the
/// bound `Execute` method, which [`NodeValue`] cannot represent).
pub fn method_read(name: &str) -> SpinError {
    SpinError::Camera(format!("Camera method '{name}' is a function -- call it instead of reading it"))
}

/// Python's `TypeError` for calling a value: `'int' object is not callable`.
/// Carried as [`SpinError::Camera`] (see the module documentation).
pub fn not_callable(value: &NodeValue) -> SpinError {
    SpinError::Camera(format!("'{}' object is not callable", python_type_name(value)))
}

/// The Python type name of a value read from or assigned to a camera.
pub const fn python_type_name(value: &NodeValue) -> &'static str {
    match value {
        NodeValue::Int(_) => "int",
        NodeValue::Float(_) => "float",
        NodeValue::Bool(_) => "bool",
        NodeValue::Str(_) => "str",
    }
}

/// SWIG's `TypeError` text for an argument it cannot convert, by pointer
/// class. Carried as [`SpinError::Camera`] (see the module documentation).
pub fn swig_type_error(class: PointerClass) -> SpinError {
    let (method, c_type) = match class {
        PointerClass::CIntegerPtr => ("CIntegerPtr_SetValue", "int64_t"),
        PointerClass::CFloatPtr => ("_SWIG_CFltPtr_SetValue", "double"),
        PointerClass::CBooleanPtr => ("CBooleanPtr_SetValue", "bool"),
        PointerClass::CStringPtr => ("CStringPtr_SetValue", "Spinnaker::GenICam::gcstring"),
        PointerClass::CEnumerationPtr => {
            ("CEnumerationPtr_FromString", "Spinnaker::GenICam::gcstring const &")
        }
        PointerClass::CCommandPtr => ("CCommandPtr_FromString", "Spinnaker::GenICam::gcstring const &"),
        PointerClass::CValuePtr => ("CValuePtr_FromString", "Spinnaker::GenICam::gcstring const &"),
        PointerClass::CEnumEntryPtr => {
            ("CEnumEntryPtr_FromString", "Spinnaker::GenICam::gcstring const &")
        }
        PointerClass::CNodePtr => ("CNodePtr_FromString", "Spinnaker::GenICam::gcstring const &"),
    };
    SpinError::Camera(format!("in method '{method}', argument 2 of type '{c_type}'"))
}

/// Convert an assigned value to what `SetValue` of `class` receives, as the
/// SWIG wrapper does, or refuse it with [`swig_type_error`]:
///
/// | node | accepted | passed on as |
/// |---|---|---|
/// | integer | `int`, `bool` | `Int` (`True` is 1) |
/// | float | `float`, `int` | `Float` |
/// | boolean | `bool`, `int` | `Bool` (non-zero is true) |
/// | string | `str` | `Str` |
///
/// Classes without `SetValue` (enumerations) take a `str` for `FromString`.
pub fn convert_for_write(class: PointerClass, value: NodeValue) -> SpinResult<NodeValue> {
    let converted = match (class, value) {
        (PointerClass::CIntegerPtr, NodeValue::Int(v)) => NodeValue::Int(v),
        (PointerClass::CIntegerPtr, NodeValue::Bool(v)) => NodeValue::Int(i64::from(v)),
        (PointerClass::CFloatPtr, NodeValue::Float(v)) => NodeValue::Float(v),
        // Python's float(int): round to nearest, as `as f64` does.
        #[allow(clippy::cast_precision_loss)]
        (PointerClass::CFloatPtr, NodeValue::Int(v)) => NodeValue::Float(v as f64),
        (PointerClass::CBooleanPtr, NodeValue::Bool(v)) => NodeValue::Bool(v),
        (PointerClass::CBooleanPtr, NodeValue::Int(v)) => NodeValue::Bool(v != 0),
        (PointerClass::CStringPtr, NodeValue::Str(v)) => NodeValue::Str(v),
        (
            PointerClass::CEnumerationPtr
            | PointerClass::CCommandPtr
            | PointerClass::CValuePtr
            | PointerClass::CEnumEntryPtr
            | PointerClass::CNodePtr,
            NodeValue::Str(v),
        ) => NodeValue::Str(v),
        (class, _) => return Err(swig_type_error(class)),
    };
    Ok(converted)
}

/// `AttributeError: cam`: the handle was dropped by `close()`.
fn handle_deleted() -> SpinError {
    SpinError::unknown_attribute("cam")
}

/// The `simple_pyspin.Camera` facade over any [`RawCamera`].
///
/// Construct it with the handle that `Camera(serial)` would have selected
/// ([`crate::SpinApi::camera_by_serial`] with [`crate::Discover::PYSPIN_SYSTEM`]:
/// simple_pyspin runs one full discovery per construction, B-11).
#[derive(Debug)]
pub struct SimpleCam<C: RawCamera> {
    /// `self.cam`; `None` after `close()`.
    cam: Option<C>,
    /// `self.running`.
    running: bool,
    /// `self.initialized`.
    initialized: bool,
    /// `self.lock`.
    lock: bool,
    /// `camera_attributes`: name -> the pointer class the node was cast to.
    attributes: HashMap<String, PointerClass>,
    /// `camera_methods`: the command nodes.
    methods: HashSet<String>,
    /// `camera_node_types`: every node of the walk, in walk order.
    node_types: Vec<(String, InterfaceType)>,
    /// Plain Python attributes created by assignments to unknown names.
    py_attrs: HashMap<String, NodeValue>,
}

impl<C: RawCamera> SimpleCam<C> {
    /// `Camera(serial, lock=True)`: what the recorder constructs.
    pub fn new(raw: C) -> Self {
        Self::with_lock(raw, true)
    }

    /// `Camera(serial, lock=lock)`. With `lock = false`, assignments to
    /// unknown names never fail (they create plain attributes).
    pub fn with_lock(raw: C, lock: bool) -> Self {
        Self {
            cam: Some(raw),
            running: false,
            initialized: false,
            lock,
            attributes: HashMap::new(),
            methods: HashSet::new(),
            node_types: Vec::new(),
            py_attrs: HashMap::new(),
        }
    }

    /// simple_pyspin's `initialized` flag: `init()` has run and `close()` has not.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// simple_pyspin's `lock` flag.
    pub fn is_locked(&self) -> bool {
        self.lock
    }

    /// `name in cam.camera_attributes`.
    pub fn has_attribute(&self, name: &str) -> bool {
        self.attributes.contains_key(name)
    }

    /// `name in cam.camera_methods`.
    pub fn has_method(&self, name: &str) -> bool {
        self.methods.contains(name)
    }

    /// `cam.camera_node_types`: every node of the `init()` walk with its
    /// principal interface type, in walk order. Empty before `init()` and
    /// after `close()`.
    pub fn node_types(&self) -> &[(String, InterfaceType)] {
        &self.node_types
    }

    /// The principal interface type the `init()` walk recorded for `name`.
    pub fn node_type(&self, name: &str) -> Option<InterfaceType> {
        self.node_types.iter().rev().find(|(n, _)| n == name).map(|(_, ty)| *ty)
    }

    /// Consume the facade and return the handle, if `close()` has not dropped
    /// it. No SDK call is made.
    pub fn into_raw(self) -> Option<C> {
        self.cam
    }
}

/// `cam.Name` on an attribute node: the access check, then `GetValue()` or
/// `ToString()` depending on the pointer class.
fn read_attribute<N: Node>(node: &N, name: &str, class: PointerClass) -> SpinResult<NodeValue> {
    if !node.access_mode()?.is_readable() {
        return Err(SpinError::not_readable(name));
    }
    if class.has(Capability::GetValue) {
        node.get_value()
    } else if class.has(Capability::ToString) {
        node.to_string_value().map(NodeValue::Str)
    } else {
        Err(SpinError::not_readable(name))
    }
}

/// `cam.Name = value` on an attribute node: the access check, then
/// `SetValue(value)` (verify on) or `FromString(value)`.
fn write_attribute<N: Node>(
    node: &N,
    name: &str,
    class: PointerClass,
    value: NodeValue,
) -> SpinResult<()> {
    if !node.access_mode()?.is_writable() {
        return Err(SpinError::not_writable(name));
    }
    let value = convert_for_write(class, value)?;
    if class.has(Capability::SetValue) {
        node.set_value(&value, true)
    } else {
        match value {
            NodeValue::Str(text) => node.from_string(&text),
            _ => Err(swig_type_error(class)),
        }
    }
}

/// The error for a pointer cached at `init()` whose node no longer exists.
fn vanished_command() -> SpinError {
    surface::fallback_error(SpinErrorCode::INVALID_HANDLE)
}

impl<C: RawCamera> SimpleCamOps for SimpleCam<C> {
    type Raw = C;

    fn init(&mut self) -> SpinResult<()> {
        let cam = self.cam.as_mut().ok_or_else(handle_deleted)?;
        cam.init()?;
        let walk = cam.node_map(NodeMapKind::Camera)?.node_index()?;
        for (name, ty) in walk {
            match surface::simple_role(ty) {
                SimpleRole::Attribute => {
                    self.attributes.insert(name.clone(), PointerClass::for_interface_type(ty));
                }
                SimpleRole::Method => {
                    self.methods.insert(name.clone());
                }
                SimpleRole::Hidden => {}
            }
            self.node_types.push((name, ty));
        }
        self.initialized = true;
        Ok(())
    }

    fn start(&mut self) -> SpinResult<()> {
        if !self.running {
            self.cam.as_mut().ok_or_else(handle_deleted)?.begin_acquisition()?;
            self.running = true;
        }
        Ok(())
    }

    fn stop(&mut self) -> SpinResult<()> {
        if self.running {
            // As in Python, a failing EndAcquisition leaves `running` set.
            self.cam.as_mut().ok_or_else(handle_deleted)?.end_acquisition()?;
        }
        self.running = false;
        Ok(())
    }

    fn close(&mut self) -> SpinResult<()> {
        self.stop()?;
        // `del self.cam`: releases the handle; never DeInit.
        if self.cam.take().is_none() {
            return Err(handle_deleted());
        }
        self.attributes.clear();
        self.methods.clear();
        self.node_types.clear();
        self.initialized = false;
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running
    }

    fn get(&self, name: &str) -> SpinResult<NodeValue> {
        // Normal attribute lookup finds a plain attribute before `__getattr__` runs.
        if let Some(value) = self.py_attrs.get(name) {
            return Ok(value.clone());
        }
        if let Some(&class) = self.attributes.get(name) {
            let cam = self.cam.as_ref().ok_or_else(handle_deleted)?;
            let scope = CachedPointerLookup::enter();
            let map = cam.node_map(NodeMapKind::Camera)?;
            let node = map.node(name)?;
            drop(scope);
            return match node {
                Some(node) => read_attribute(&node, name, class),
                None => Err(SpinError::not_readable(name)),
            };
        }
        if self.methods.contains(name) {
            return Err(method_read(name));
        }
        Err(SpinError::unknown_attribute(name))
    }

    fn set(&mut self, name: &str, value: NodeValue) -> SpinResult<()> {
        if let Some(&class) = self.attributes.get(name) {
            let cam = self.cam.as_ref().ok_or_else(handle_deleted)?;
            let scope = CachedPointerLookup::enter();
            let map = cam.node_map(NodeMapKind::Camera)?;
            let node = map.node(name)?;
            drop(scope);
            return match node {
                Some(node) => write_attribute(&node, name, class, value),
                None => Err(SpinError::not_writable(name)),
            };
        }
        if self.methods.contains(name) {
            return Err(SpinError::assign_to_method(name));
        }
        if !self.py_attrs.contains_key(name) && self.lock && self.initialized {
            return Err(SpinError::unknown_property(name));
        }
        self.py_attrs.insert(name.to_owned(), value);
        Ok(())
    }

    fn call(&mut self, name: &str) -> SpinResult<()> {
        // `cam.Name()` is `cam.Name` followed by a call of the result.
        if let Some(value) = self.py_attrs.get(name) {
            return Err(not_callable(value));
        }
        if self.attributes.contains_key(name) {
            let value = self.get(name)?;
            return Err(not_callable(&value));
        }
        if self.methods.contains(name) {
            let cam = self.cam.as_ref().ok_or_else(handle_deleted)?;
            let scope = CachedPointerLookup::enter();
            let map = cam.node_map(NodeMapKind::Camera)?;
            let node = map.node(name)?;
            drop(scope);
            // No access check and no IsDone wait: the bound `Execute` is called directly.
            return match node {
                Some(node) => node.execute(),
                None => Err(vanished_command()),
            };
        }
        Err(SpinError::unknown_attribute(name))
    }

    fn raw(&self) -> Option<&C> {
        self.cam.as_ref()
    }

    fn raw_mut(&mut self) -> Option<&mut C> {
        self.cam.as_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_follow_the_swig_layer() {
        use NodeValue::{Bool, Float, Int, Str};
        use PointerClass as P;
        let s = || Str("x".to_owned());
        // (class, input, result or None for TypeError)
        let table: Vec<(P, NodeValue, Option<NodeValue>)> = vec![
            (P::CIntegerPtr, Int(8), Some(Int(8))),
            (P::CIntegerPtr, Bool(true), Some(Int(1))),
            (P::CIntegerPtr, Bool(false), Some(Int(0))),
            (P::CIntegerPtr, Float(8.0), None),
            (P::CIntegerPtr, s(), None),
            (P::CFloatPtr, Float(2.5), Some(Float(2.5))),
            (P::CFloatPtr, Int(15000), Some(Float(15000.0))),
            (P::CFloatPtr, Int(-3), Some(Float(-3.0))),
            (P::CFloatPtr, Bool(true), None),
            (P::CFloatPtr, s(), None),
            (P::CBooleanPtr, Bool(true), Some(Bool(true))),
            (P::CBooleanPtr, Int(0), Some(Bool(false))),
            (P::CBooleanPtr, Int(7), Some(Bool(true))),
            (P::CBooleanPtr, Float(1.0), None),
            (P::CBooleanPtr, s(), None),
            (P::CStringPtr, s(), Some(s())),
            (P::CStringPtr, Int(1), None),
            (P::CStringPtr, Bool(true), None),
            (P::CEnumerationPtr, s(), Some(s())),
            (P::CEnumerationPtr, Int(1), None),
            (P::CEnumerationPtr, Float(1.0), None),
            (P::CEnumerationPtr, Bool(true), None),
        ];
        for (class, input, expected) in table {
            let got = convert_for_write(class, input.clone());
            match expected {
                Some(value) => assert_eq!(got, Ok(value), "{class:?} <- {input:?}"),
                None => assert_eq!(got, Err(swig_type_error(class)), "{class:?} <- {input:?}"),
            }
        }
    }

    #[test]
    fn error_texts() {
        assert_eq!(no_cameras_detected().to_string(), "No cameras detected.");
        assert_eq!(no_cameras_detected().python_type_name(), "CameraError");
        assert_eq!(
            swig_type_error(PointerClass::CIntegerPtr).to_string(),
            "in method 'CIntegerPtr_SetValue', argument 2 of type 'int64_t'"
        );
        assert_eq!(
            swig_type_error(PointerClass::CFloatPtr).to_string(),
            "in method '_SWIG_CFltPtr_SetValue', argument 2 of type 'double'"
        );
        assert_eq!(not_callable(&NodeValue::Float(1.0)).to_string(), "'float' object is not callable");
        assert_eq!(handle_deleted().to_string(), "cam");
        assert_eq!(handle_deleted().python_type_name(), "AttributeError");
    }

    #[test]
    fn lookup_scope_nests_and_is_thread_local() {
        assert!(!in_cached_pointer_lookup());
        let outer = CachedPointerLookup::enter();
        assert!(in_cached_pointer_lookup());
        {
            let _inner = CachedPointerLookup::enter();
            assert!(in_cached_pointer_lookup());
        }
        assert!(in_cached_pointer_lookup());
        std::thread::scope(|scope| {
            scope.spawn(|| assert!(!in_cached_pointer_lookup()));
        });
        drop(outer);
        assert!(!in_cached_pointer_lookup());
    }
}
