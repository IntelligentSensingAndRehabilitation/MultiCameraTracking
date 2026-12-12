//! The FFI implementation of `spin_api::{NodeMap, Node}`: [`NodeMapRef`] and
//! [`NodeRef`].
//!
//! `spin_api::SimpleCam` (the `simple_pyspin` facade) is written once against
//! those traits, so it runs unchanged on these types.
//!
//! # Lifetimes
//!
//! Nodemap and node handles are not reference counted by the SDK: they are
//! valid only while the camera, interface or system they came from is. A
//! [`NodeMapRef`] therefore borrows its owner and a [`NodeRef`] borrows its
//! nodemap, which the `trybuild` tests in `tests/ui` prove: a node cannot
//! outlive its camera. Both types hold raw handles and are neither `Send` nor
//! `Sync`; they are created, used and dropped under the owning camera's
//! control lock (plan §4.3).
//!
//! # Safety policy
//!
//! Every write ([`Node::set_value`], [`Node::from_string`],
//! [`Node::enum_set_int_value`]) and [`Node::execute`] asks the
//! [`SafetyPolicy`](spin_api::policy::SafetyPolicy) **before** any SDK call,
//! for all five nodemap kinds, with the owning camera's serial where there is
//! one. An allowed operation is reported as a
//! [`WrapperEvent`] with the value actually sent
//! (the policy may replace action keys in test mode); a denied one makes no
//! SDK call at all. Reads are not policy-checked.
//!
//! # Type dispatch
//!
//! Which typed methods a node has follows PySpin's pointer classes
//! (`spin_api::surface`): for example an enumeration has no `GetValue`, and
//! calling [`Node::get_value`] on one returns the `AttributeError` PySpin
//! raises, without an SDK call.

use std::ffi::CString;
use std::fmt;
use std::os::raw::c_char;

use spin_api::policy::PolicyTarget;
use spin_api::simple_cam::{convert_for_write, swig_type_error};
use spin_api::surface::{self, Capability, PointerClass};
use spin_api::{
    AccessMode, InterfaceType, Node, NodeMap, NodeMapKind, NodeValue, SpinError, SpinErrorCode,
    SpinResult,
};
use spinnaker_sys::{bool8_t, spinAccessMode, spinNodeHandle, spinNodeMapHandle, spinNodeType};

use crate::err_lock::{locked, read, read_string_unlocked};
use crate::system::{SystemInner, WrapperEvent};

/// A C string for a node, entry or chunk name. A name with an interior NUL
/// cannot exist in a nodemap; it is refused as an invalid parameter.
pub(crate) fn c_name(name: &str) -> SpinResult<CString> {
    CString::new(name).map_err(|_| surface::fallback_error(SpinErrorCode::INVALID_PARAMETER))
}

/// `bool8_t` → `bool` (Appendix E rule 5).
pub(crate) fn truthy(value: bool8_t) -> bool {
    value != 0
}

/// One nodemap of a camera, interface or system. Borrows its owner.
#[derive(Clone, Copy)]
pub struct NodeMapRef<'a> {
    sys: &'a SystemInner,
    handle: spinNodeMapHandle,
    kind: NodeMapKind,
    /// The owning camera's serial (camera-owned kinds), for the policy.
    serial: Option<&'a str>,
}

impl fmt::Debug for NodeMapRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeMapRef")
            .field("kind", &self.kind)
            .field("serial", &self.serial)
            .finish()
    }
}

impl<'a> NodeMapRef<'a> {
    /// Wrap a nodemap handle the SDK just returned. A null handle (returned
    /// together with a success code) is reported as an invalid-handle error
    /// rather than passed to later calls.
    pub(crate) fn new(
        sys: &'a SystemInner,
        handle: spinNodeMapHandle,
        kind: NodeMapKind,
        serial: Option<&'a str>,
    ) -> SpinResult<Self> {
        if handle.is_null() {
            return Err(surface::fallback_error(SpinErrorCode::INVALID_HANDLE));
        }
        Ok(Self {
            sys,
            handle,
            kind,
            serial,
        })
    }

    /// The serial of the camera that owns this nodemap, if it is camera-owned
    /// and the serial could be read.
    #[must_use]
    pub fn serial(&self) -> Option<&'a str> {
        self.serial
    }

    fn wrap(&self, handle: spinNodeHandle, name: String) -> SpinResult<NodeRef<'_>> {
        let sdk = self.sys.sdk;
        let mut raw = spinNodeType(-1);
        // SAFETY: `handle` is a non-null node of this live nodemap.
        read(sdk, || unsafe { (sdk.spinNodeGetType)(handle, &mut raw) })?;
        Ok(NodeRef {
            sys: self.sys,
            handle,
            kind: self.kind,
            serial: self.serial,
            name,
            ty: InterfaceType::from_raw(raw.0),
        })
    }
}

impl NodeMap for NodeMapRef<'_> {
    type Node<'b>
        = NodeRef<'b>
    where
        Self: 'b;

    fn kind(&self) -> NodeMapKind {
        self.kind
    }

    fn node(&self, name: &str) -> SpinResult<Option<NodeRef<'_>>> {
        let Ok(c_name) = CString::new(name) else {
            return Ok(None);
        };
        let sdk = self.sys.sdk;
        let mut handle: spinNodeHandle = std::ptr::null_mut();
        // SAFETY: live nodemap handle, NUL-terminated name, valid out storage.
        read(sdk, || unsafe {
            (sdk.spinNodeMapGetNode)(self.handle, c_name.as_ptr(), &mut handle)
        })?;
        if handle.is_null() {
            return Ok(None);
        }
        self.wrap(handle, name.to_owned()).map(Some)
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        let sdk = self.sys.sdk;
        let mut count = 0usize;
        // SAFETY: live nodemap handle, valid out storage.
        read(sdk, || unsafe {
            (sdk.spinNodeMapGetNumNodes)(self.handle, &mut count)
        })?;
        let mut index = Vec::with_capacity(count);
        // Indices libSpinnaker_C could not hand out a node for, and the first
        // such error.
        let mut unwrappable = 0usize;
        let mut first_refusal = None;
        for i in 0..count {
            let mut handle: spinNodeHandle = std::ptr::null_mut();
            // SAFETY: as above; `i` is below the size just read.
            let got = read(sdk, || unsafe {
                (sdk.spinNodeMapGetNodeByIndex)(self.handle, i, &mut handle)
            });
            match got {
                Ok(()) => {}
                // libSpinnaker_C 4.2.0.46 has no handle type for `IPort`
                // nodes (`Device`, `ImagePort`, the chunk and event ports: 24
                // of the 3320 camera-nodemap nodes of a BFS-PGE): for their
                // indices it returns the generic SPINNAKER_ERR_ERROR (-1001)
                // with a NULL handle and an empty message, where PySpin's
                // `GetNodes()` yields a node of type `intfIPort`.
                // simple_pyspin files such a node under no attribute and no
                // method, so leaving it out of the walk changes nothing the
                // engine can observe. Any other code is a real failure.
                Err(error)
                    if handle.is_null() && error.is_code(SpinErrorCode::ERROR) =>
                {
                    unwrappable += 1;
                    first_refusal.get_or_insert(error);
                    continue;
                }
                Err(error) => return Err(error),
            }
            if handle.is_null() {
                continue;
            }
            // SAFETY: non-null node handle; the closure gets a buffer of `*len` bytes.
            let name = read_string_unlocked(sdk, |buf, len| unsafe {
                (sdk.spinNodeGetName)(handle, buf, len)
            })?;
            let node = self.wrap(handle, name)?;
            index.push((node.name, node.ty));
        }
        if let Some(error) = first_refusal {
            // Every index refused is a broken nodemap, not a few port nodes.
            if index.is_empty() {
                return Err(error);
            }
            tracing::debug!(
                target: "spinnaker",
                kind = %self.kind,
                skipped = unwrappable,
                of = count,
                "nodes without a C handle (IPort) left out of the nodemap walk"
            );
        }
        Ok(index)
    }
}

/// One GenICam node. Borrows its nodemap, and through it the owner.
pub struct NodeRef<'a> {
    sys: &'a SystemInner,
    handle: spinNodeHandle,
    kind: NodeMapKind,
    serial: Option<&'a str>,
    name: String,
    ty: InterfaceType,
}

impl fmt::Debug for NodeRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeRef")
            .field("kind", &self.kind)
            .field("serial", &self.serial)
            .field("name", &self.name)
            .field("type", &self.ty)
            .finish()
    }
}

impl NodeRef<'_> {
    fn class(&self) -> PointerClass {
        PointerClass::for_interface_type(self.ty)
    }

    fn target(&self) -> PolicyTarget<'_> {
        PolicyTarget {
            kind: self.kind,
            serial: self.serial,
        }
    }

    fn owned_serial(&self) -> Option<String> {
        self.serial.map(str::to_owned)
    }

    /// The policy gate of every write: returns the value to send (the
    /// policy's replacement, if any) after reporting it, or the denial.
    fn checked_write(&self, value: &NodeValue) -> SpinResult<NodeValue> {
        let verdict = self
            .sys
            .policy
            .check_write(self.target(), &self.name, value);
        let value = self.sys.enforce(verdict, self.serial)?;
        self.sys.emit(&WrapperEvent::Write {
            kind: self.kind,
            serial: self.owned_serial(),
            node: self.name.clone(),
            value: value.clone(),
        });
        Ok(value)
    }

    /// Read a string out-parameter of this node.
    fn string(
        &self,
        call: unsafe extern "C" fn(
            spinNodeHandle,
            *mut c_char,
            *mut usize,
        ) -> spinnaker_sys::spinError,
    ) -> SpinResult<String> {
        // SAFETY: live node handle; the closure gets a buffer of `*len` bytes.
        read_string_unlocked(self.sys.sdk, |buf, len| unsafe {
            call(self.handle, buf, len)
        })
    }
}

/// The text `FromString` receives for a value the policy substituted.
fn value_text(value: NodeValue) -> String {
    match value {
        NodeValue::Str(text) => text,
        NodeValue::Int(v) => v.to_string(),
        NodeValue::Float(v) => v.to_string(),
        NodeValue::Bool(v) => if v { "1" } else { "0" }.to_owned(),
    }
}

impl Node for NodeRef<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn interface_type(&self) -> InterfaceType {
        self.ty
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        let sdk = self.sys.sdk;
        let mut raw: spinAccessMode = 0;
        // SAFETY: live node handle, valid out storage.
        read(sdk, || unsafe {
            (sdk.spinNodeGetAccessMode)(self.handle, &mut raw)
        })?;
        Ok(match raw {
            spinnaker_sys::_spinAccessMode_NA => AccessMode::NA,
            spinnaker_sys::_spinAccessMode_WO => AccessMode::WO,
            spinnaker_sys::_spinAccessMode_RO => AccessMode::RO,
            spinnaker_sys::_spinAccessMode_RW => AccessMode::RW,
            // NI, and GenApi's internal "undefined" and "cycle detected"
            // markers, for which IsAvailable/IsReadable/IsWritable are false.
            _ => AccessMode::NI,
        })
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        surface::require(self.ty, Capability::GetValue)?;
        let sdk = self.sys.sdk;
        let handle = self.handle;
        // SAFETY (all arms): live node handle of the matching type, valid out storage.
        match self.class() {
            PointerClass::CIntegerPtr => {
                let mut value = 0i64;
                read(sdk, || unsafe {
                    (sdk.spinIntegerGetValue)(handle, &mut value)
                })?;
                Ok(NodeValue::Int(value))
            }
            PointerClass::CFloatPtr => {
                let mut value = 0f64;
                read(sdk, || unsafe {
                    (sdk.spinFloatGetValue)(handle, &mut value)
                })?;
                Ok(NodeValue::Float(value))
            }
            PointerClass::CBooleanPtr => {
                let mut value: bool8_t = 0;
                read(sdk, || unsafe {
                    (sdk.spinBooleanGetValue)(handle, &mut value)
                })?;
                Ok(NodeValue::Bool(truthy(value)))
            }
            PointerClass::CStringPtr => self.string(sdk.spinStringGetValue).map(NodeValue::Str),
            PointerClass::CEnumEntryPtr => {
                let mut value = 0i64;
                read(sdk, || unsafe {
                    (sdk.spinEnumerationEntryGetIntValue)(handle, &mut value)
                })?;
                Ok(NodeValue::Int(value))
            }
            class => Err(surface::missing_method(class, Capability::GetValue)),
        }
    }

    fn set_value(&self, value: &NodeValue, verify: bool) -> SpinResult<()> {
        surface::require(self.ty, Capability::SetValue)?;
        let class = self.class();
        let value = convert_for_write(class, value.clone())?;
        let value = self.checked_write(&value)?;
        let sdk = self.sys.sdk;
        let handle = self.handle;
        let verify = bool8_t::from(verify);
        // SAFETY (all arms): live node handle of the matching type.
        match (class, value) {
            (PointerClass::CIntegerPtr, NodeValue::Int(v)) => locked(sdk, || unsafe {
                (sdk.spinIntegerSetValueEx)(handle, verify, v)
            }),
            (PointerClass::CFloatPtr, NodeValue::Float(v)) => locked(sdk, || unsafe {
                (sdk.spinFloatSetValueEx)(handle, verify, v)
            }),
            (PointerClass::CBooleanPtr, NodeValue::Bool(v)) => {
                // The C API has no verify flag for booleans.
                locked(sdk, || unsafe {
                    (sdk.spinBooleanSetValue)(handle, bool8_t::from(v))
                })
            }
            (PointerClass::CStringPtr, NodeValue::Str(v)) => {
                let text = c_name(&v)?;
                locked(sdk, || unsafe {
                    (sdk.spinStringSetValueEx)(handle, verify, text.as_ptr())
                })
            }
            // Only reachable if the policy substituted a value of another type.
            (class, _) => Err(swig_type_error(class)),
        }
    }

    fn int_max(&self) -> SpinResult<i64> {
        if self.class() != PointerClass::CIntegerPtr {
            return Err(SpinError::Attribute(format!(
                "'{}' object has no attribute 'GetMax'",
                self.class().name()
            )));
        }
        let sdk = self.sys.sdk;
        let mut value = 0i64;
        // SAFETY: live integer node handle, valid out storage.
        read(sdk, || unsafe {
            (sdk.spinIntegerGetMax)(self.handle, &mut value)
        })?;
        Ok(value)
    }

    fn to_string_value(&self) -> SpinResult<String> {
        surface::require(self.ty, Capability::ToString)?;
        self.string(self.sys.sdk.spinNodeToString)
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        surface::require(self.ty, Capability::FromString)?;
        let value = self.checked_write(&NodeValue::Str(text.to_owned()))?;
        let text = c_name(&value_text(value))?;
        let sdk = self.sys.sdk;
        // SAFETY: live node handle, NUL-terminated text.
        locked(sdk, || unsafe {
            (sdk.spinNodeFromString)(self.handle, text.as_ptr())
        })
    }

    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>> {
        surface::require(self.ty, Capability::GetEntryByName)?;
        let Ok(symbol) = CString::new(symbol) else {
            return Ok(None);
        };
        let sdk = self.sys.sdk;
        let mut entry: spinNodeHandle = std::ptr::null_mut();
        // SAFETY: live enumeration node handle, NUL-terminated name, valid out storage.
        read(sdk, || unsafe {
            (sdk.spinEnumerationGetEntryByName)(self.handle, symbol.as_ptr(), &mut entry)
        })?;
        if entry.is_null() {
            return Ok(None);
        }
        let mut available: bool8_t = 0;
        // SAFETY: non-null entry handle of this live nodemap.
        read(sdk, || unsafe {
            (sdk.spinNodeIsAvailable)(entry, &mut available)
        })?;
        if !truthy(available) {
            return Ok(None);
        }
        let mut value = 0i64;
        // SAFETY: as above.
        read(sdk, || unsafe {
            (sdk.spinEnumerationEntryGetIntValue)(entry, &mut value)
        })?;
        Ok(Some(value))
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        surface::require(self.ty, Capability::SetIntValue)?;
        let value = match self.checked_write(&NodeValue::Int(value))? {
            NodeValue::Int(v) => v,
            _ => return Err(swig_type_error(PointerClass::CIntegerPtr)),
        };
        let sdk = self.sys.sdk;
        // SAFETY: live enumeration node handle.
        locked(sdk, || unsafe {
            (sdk.spinEnumerationSetIntValue)(self.handle, value)
        })
    }

    fn execute(&self) -> SpinResult<()> {
        surface::require(self.ty, Capability::Execute)?;
        let verdict = self.sys.policy.check_execute(self.target(), &self.name);
        self.sys.enforce(verdict, self.serial)?;
        self.sys.emit(&WrapperEvent::Execute {
            kind: self.kind,
            serial: self.owned_serial(),
            node: self.name.clone(),
        });
        let sdk = self.sys.sdk;
        // SAFETY: live command node handle. No `IsDone` wait follows (simple_pyspin).
        locked(sdk, || unsafe { (sdk.spinCommandExecute)(self.handle) })
    }
}
