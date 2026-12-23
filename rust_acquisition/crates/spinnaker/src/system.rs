//! [`System`]: the Spinnaker system singleton, the root of the RAII ownership
//! graph, and the place where the safety policy and the audit log live.
//!
//! ```text
//!   System (Arc) ──► InterfaceList ──► Interface ──► CameraList ──► Camera<Uninit>
//!        │                                                              │ init()
//!        └──────────► CameraList ──► Camera<Uninit>                     ▼
//!                                                Streaming ◄─begin()─ Camera<Init>
//!                                                    │ next_image()
//!                                                    ▼
//!                                                 Image<'s>
//! ```
//!
//! * [`System`] is a cheap clone of one `Arc`; `spinSystemReleaseInstance`
//!   runs when the last clone **and** the last interface, list and camera
//!   handle are gone (each of them holds the same `Arc`), or earlier through
//!   an explicit [`System::release_instance`].
//! * Every discovery call goes through `spinSystemGetCamerasEx` /
//!   `spinInterfaceGetCamerasEx` with explicit flags, is checked against the
//!   [`SafetyPolicy`] and is reported as one [`WrapperEvent::Discover`]
//!   (plan §7.2 "Discovery calls"). No list is ever cached.
//! * Every node write, command execute, `Init` and side-effecting C call is
//!   checked against the same policy before the SDK is touched, and reported
//!   as a [`WrapperEvent`] (the wrapper's write log, used by the hardware
//!   harness for H0/H1).
//!
//! All SDK calls are made through an [`Sdk`] function table; see [`sdk`].

pub mod sdk;

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use spin_api::discovery;
use spin_api::policy::SafetyPolicy;
use spin_api::{
    Discover, DiscoverScope, LibraryVersion, NodeMapKind, NodeValue, PolicyOp, SpinApi, SpinError,
    SpinResult,
};
use spinnaker_sys::{spinLibraryVersion, spinNodeMapHandle, spinSystem};

use crate::camera::{CameraList, RawCam};
use crate::err_lock::locked;
use crate::interface::{Interface, InterfaceList};
use crate::node::NodeMapRef;
use sdk::Sdk;

/// Environment variable of the no-hardware guard (plan §9.0): when it is `1`,
/// [`System::open_with`] refuses to call the real `spinSystemGetInstance`.
pub const ENV_NO_HW: &str = "MCT_NO_HW";

/// One policy-relevant action of the wrapper. Allowed actions are reported
/// immediately **before** the SDK call; denied ones are reported instead of it.
#[derive(Debug, Clone, PartialEq)]
pub enum WrapperEvent {
    /// A `...GetCamerasEx` call with these flags: one per call site.
    Discover(Discover),
    /// `spinInterfaceUpdateCameras` (PySpin `InterfacePtr.UpdateCameras()`).
    UpdateCameras,
    /// `spinCameraInit` on the camera with this serial.
    Init {
        /// The camera's serial, if it could be read.
        serial: Option<String>,
    },
    /// A node write. `value` is what was sent to the SDK, i.e. after the
    /// policy's test-mode action-key remap.
    Write {
        /// The nodemap the node belongs to.
        kind: NodeMapKind,
        /// The owning camera's serial (camera-owned nodemaps only).
        serial: Option<String>,
        /// The node name.
        node: String,
        /// The value written.
        value: NodeValue,
    },
    /// A command node `Execute`.
    Execute {
        /// The nodemap the node belongs to.
        kind: NodeMapKind,
        /// The owning camera's serial (camera-owned nodemaps only).
        serial: Option<String>,
        /// The node name.
        node: String,
    },
    /// The policy refused an operation; no SDK call was made.
    Denied {
        /// What was refused.
        op: PolicyOp,
        /// The nodemap kind the refusal is filed under.
        kind: NodeMapKind,
        /// The owning camera's serial, if any.
        serial: Option<String>,
        /// The node name, C function name, serial or discovery descriptor.
        target: String,
    },
}

/// Receives every [`WrapperEvent`] of one [`System`]. Called on the thread
/// that performs the operation; it must not call back into the wrapper.
pub type EventSink = Arc<dyn Fn(&WrapperEvent) + Send + Sync>;

/// The shared core of a [`System`]: the handle, the function table, the
/// policy and the event sink. Every interface, list and camera holds an `Arc`
/// of it, so the system outlives all of them.
pub(crate) struct SystemInner {
    pub(crate) sdk: &'static Sdk,
    handle: spinSystem,
    pub(crate) policy: Arc<SafetyPolicy>,
    sink: Option<EventSink>,
    /// Set once `spinSystemReleaseInstance` has succeeded.
    released: AtomicBool,
}

// SAFETY: `handle` is an opaque token for the process-wide system singleton;
// the SDK allows calls on it from any thread, and this crate serialises every
// call that takes it through `ERR_LOCK`.
unsafe impl Send for SystemInner {}
// SAFETY: as above; all other fields are `Sync`.
unsafe impl Sync for SystemInner {}

impl SystemInner {
    /// The system handle, or Python's error for a missing system
    /// (`'NoneType' object has no attribute 'GetInterfaces'`, plan §7.2).
    pub(crate) fn handle(&self) -> SpinResult<spinSystem> {
        if self.released.load(Ordering::SeqCst) {
            Err(SpinError::missing_system())
        } else {
            Ok(self.handle)
        }
    }

    /// Report an event to the log and to the sink.
    pub(crate) fn emit(&self, event: &WrapperEvent) {
        tracing::info!(target: "spinnaker::audit", ?event, "wrapper event");
        if let Some(sink) = &self.sink {
            sink(event);
        }
    }

    /// Pass a policy verdict through, reporting a denial.
    pub(crate) fn enforce<T>(&self, verdict: SpinResult<T>, serial: Option<&str>) -> SpinResult<T> {
        if let Err(SpinError::PolicyDenied {
            kind, target, op, ..
        }) = &verdict
        {
            self.emit(&WrapperEvent::Denied {
                op: *op,
                kind: *kind,
                serial: serial.map(str::to_owned),
                target: target.clone(),
            });
        }
        verdict
    }

    /// The policy check and event of one discovery call of scope `expected`.
    pub(crate) fn check_discover(
        &self,
        discover: Discover,
        expected: DiscoverScope,
    ) -> SpinResult<()> {
        let verdict = match discovery::validate_for(discover, expected) {
            Ok(()) => self.policy.check_discover(discover),
            Err(reason) => Err(SpinError::PolicyDenied {
                kind: match expected {
                    DiscoverScope::System => NodeMapKind::SystemTl,
                    DiscoverScope::Interface => NodeMapKind::IfaceTl,
                },
                target: discovery::event_text(discover),
                op: PolicyOp::Discover,
                reason,
            }),
        };
        self.enforce(verdict, None)?;
        self.emit(&WrapperEvent::Discover(discover));
        Ok(())
    }

    fn release(&self) -> SpinResult<()> {
        let handle = self.handle()?;
        // SAFETY: `handle` came from `spinSystemGetInstance` and has not been
        // released (checked above).
        locked(self.sdk, || unsafe {
            (self.sdk.spinSystemReleaseInstance)(handle)
        })?;
        self.released.store(true, Ordering::SeqCst);
        Ok(())
    }
}

impl Drop for SystemInner {
    fn drop(&mut self) {
        if self.released.load(Ordering::SeqCst) {
            return;
        }
        if let Err(error) = self.release() {
            tracing::warn!(target: "spinnaker", %error, "spinSystemReleaseInstance failed on drop");
        }
    }
}

/// The Spinnaker system singleton (`PySpin.System.GetInstance()`).
///
/// Cloning is cheap and shares the instance. See the
/// [module documentation](self) for the ownership rules.
#[derive(Clone)]
pub struct System {
    pub(crate) inner: Arc<SystemInner>,
}

impl fmt::Debug for System {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("System")
            .field("sdk", self.inner.sdk)
            .field("policy_mode", &self.inner.policy.mode())
            .field("released", &self.inner.released.load(Ordering::SeqCst))
            .finish()
    }
}

/// Decide the no-hardware guard from the value of [`ENV_NO_HW`].
pub fn no_hw_guard(value: Option<&str>) -> SpinResult<()> {
    match value.map(str::trim) {
        Some("1") => Err(SpinError::PolicyDenied {
            kind: NodeMapKind::SystemTl,
            target: "spinSystemGetInstance".to_owned(),
            op: PolicyOp::Call,
            reason: format!("{ENV_NO_HW}=1: this process must not open the Spinnaker system"),
        }),
        _ => Ok(()),
    }
}

impl System {
    /// Open the system of the linked SDK (`spinSystemGetInstance`).
    ///
    /// Refused when `MCT_NO_HW=1` and for a policy that is not
    /// [usable on hardware](SafetyPolicy::usable_on_hardware).
    #[cfg(feature = "link-spinnaker")]
    pub fn open(policy: Arc<SafetyPolicy>) -> SpinResult<Self> {
        // Checked here as well as in `open_with`, so that this entry point
        // does not depend on the table-identity test there.
        no_hw_guard(std::env::var(ENV_NO_HW).ok().as_deref())?;
        Self::open_with(Sdk::real(), policy, None)
    }

    /// Open the system through an explicit function table, optionally with an
    /// [`EventSink`].
    ///
    /// Steps, in order: refuse the parity policy (it exists for `ScriptedSpin`
    /// only); apply the no-hardware guard if `sdk` is the real table;
    /// `spinSystemGetInstance`; assert that the library reports the version
    /// the bindings were generated from, releasing the instance again if not.
    pub fn open_with(
        sdk: &'static Sdk,
        policy: Arc<SafetyPolicy>,
        sink: Option<EventSink>,
    ) -> SpinResult<Self> {
        if !policy.usable_on_hardware() {
            return Err(SpinError::PolicyDenied {
                kind: NodeMapKind::SystemTl,
                target: "spinSystemGetInstance".to_owned(),
                op: PolicyOp::Call,
                reason: "the parity policy is for simulation only and never runs on the SDK"
                    .to_owned(),
            });
        }
        if sdk.is_real() {
            no_hw_guard(std::env::var(ENV_NO_HW).ok().as_deref())?;
        }
        let mut handle: spinSystem = std::ptr::null_mut();
        // SAFETY: `handle` is valid storage for the out-parameter.
        locked(sdk, || unsafe { (sdk.spinSystemGetInstance)(&mut handle) })?;
        if handle.is_null() {
            return Err(spin_api::surface::fallback_error(
                spin_api::SpinErrorCode::INVALID_HANDLE,
            ));
        }
        // From here on the instance is owned: dropping `system` releases it.
        let system = Self {
            inner: Arc::new(SystemInner {
                sdk,
                handle,
                policy,
                sink,
                released: AtomicBool::new(false),
            }),
        };
        let found = system.library_version()?;
        let reported = spinLibraryVersion {
            major: found.major,
            minor: found.minor,
            type_: found.kind,
            build: found.build,
        };
        spinnaker_sys::check_library_version(&reported)
            .map_err(|mismatch| SpinError::Camera(mismatch.to_string()))?;
        Ok(system)
    }

    /// The safety policy every operation of this system is checked against.
    #[must_use]
    pub fn policy(&self) -> &Arc<SafetyPolicy> {
        &self.inner.policy
    }

    /// `spinSystemGetLibraryVersion`.
    pub fn library_version(&self) -> SpinResult<LibraryVersion> {
        let inner = &*self.inner;
        let handle = inner.handle()?;
        let mut raw = spinLibraryVersion {
            major: 0,
            minor: 0,
            type_: 0,
            build: 0,
        };
        // SAFETY: live system handle; `raw` is valid storage.
        locked(inner.sdk, || unsafe {
            (inner.sdk.spinSystemGetLibraryVersion)(handle, &mut raw)
        })?;
        Ok(LibraryVersion {
            major: raw.major,
            minor: raw.minor,
            kind: raw.type_,
            build: raw.build,
        })
    }

    /// `system.GetInterfaces()` as an owned list (`spinSystemGetInterfaces`).
    pub fn interface_list(&self) -> SpinResult<InterfaceList> {
        let inner = &self.inner;
        let handle = inner.handle()?;
        let list = InterfaceList::create(Arc::clone(inner))?;
        // SAFETY: live system and list handles.
        locked(inner.sdk, || unsafe {
            (inner.sdk.spinSystemGetInterfaces)(handle, list.handle())
        })?;
        Ok(list)
    }

    /// One discovery: `spinSystemGetCamerasEx(h, update_interfaces,
    /// update_cameras, list)` with the flags of `discover`, which must have
    /// system scope. Policy-checked and reported as one
    /// [`WrapperEvent::Discover`].
    pub fn camera_list(&self, discover: Discover) -> SpinResult<CameraList> {
        let inner = &self.inner;
        let handle = inner.handle()?;
        inner.check_discover(discover, DiscoverScope::System)?;
        let list = CameraList::create(Arc::clone(inner))?;
        let (update_interfaces, update_cameras) = discovery::ex_flags(discover);
        // SAFETY: live system and list handles.
        locked(inner.sdk, || unsafe {
            (inner.sdk.spinSystemGetCamerasEx)(
                handle,
                update_interfaces,
                update_cameras,
                list.handle(),
            )
        })?;
        Ok(list)
    }

    /// The system transport-layer nodemap (`spinSystemGetTLNodeMap`).
    pub fn tl_node_map(&self) -> SpinResult<NodeMapRef<'_>> {
        let inner = &*self.inner;
        let handle = inner.handle()?;
        let mut map: spinNodeMapHandle = std::ptr::null_mut();
        // SAFETY: live system handle; `map` is valid storage.
        locked(inner.sdk, || unsafe {
            (inner.sdk.spinSystemGetTLNodeMap)(handle, &mut map)
        })?;
        NodeMapRef::new(inner, map, NodeMapKind::SystemTl, None)
    }

    /// `ReleaseInstance()` now, instead of at the last drop.
    ///
    /// The SDK's verdict is reported as is: with interface, list or camera
    /// handles still alive it refuses, and the instance stays open (and is
    /// released at the last drop as usual). After a successful release every
    /// method of this system fails with Python's missing-system error.
    pub fn release_instance(&self) -> SpinResult<()> {
        self.inner.release()
    }
}

impl SpinApi for System {
    type Camera = RawCam;
    type Interface = Interface;
    type NodeMap<'a> = NodeMapRef<'a>;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        System::library_version(self)
    }

    fn interfaces(&self) -> SpinResult<Vec<Interface>> {
        self.interface_list()?.to_vec()
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<RawCam>> {
        self.camera_list(discover)?.to_vec()
    }

    fn camera_by_serial(&self, discover: Discover, serial: &str) -> SpinResult<Option<RawCam>> {
        self.camera_list(discover)?.get_by_serial(serial)
    }

    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<RawCam>> {
        let list = self.camera_list(discover)?;
        if index < list.len()? {
            list.get(index).map(Some)
        } else {
            Ok(None)
        }
    }

    fn tl_node_map(&self) -> SpinResult<NodeMapRef<'_>> {
        System::tl_node_map(self)
    }

    fn release_instance(&self) -> SpinResult<()> {
        System::release_instance(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_hw_guard_refuses_only_the_value_one() {
        assert!(no_hw_guard(None).is_ok());
        assert!(no_hw_guard(Some("0")).is_ok());
        assert!(no_hw_guard(Some("")).is_ok());
        let err = no_hw_guard(Some(" 1 ")).unwrap_err();
        assert!(matches!(
            err,
            SpinError::PolicyDenied {
                op: PolicyOp::Call,
                ..
            }
        ));
        assert!(err.to_string().contains("MCT_NO_HW=1"));
    }
}
