//! Network interfaces: [`InterfaceList`] and [`Interface`], the FFI
//! implementation of `spin_api::InterfaceOps`.
//!
//! The interface transport-layer nodemap is where `GevDeviceAutoForceIP` and
//! the interface-level `GevDeviceForceIP*` nodes live; they reach other rigs'
//! cameras on a shared segment and are denied by the safety policy in every
//! mode (plan §9.3). All writes go through [`crate::node::NodeRef`], which
//! enforces that.

use std::fmt;
use std::sync::Arc;

use spin_api::{
    discovery, surface, Discover, DiscoverScope, InterfaceOps, NodeMapKind, SpinErrorCode,
    SpinResult,
};
use spinnaker_sys::{bool8_t, spinInterface, spinInterfaceList, spinNodeMapHandle};

use crate::camera::{CameraList, RawCam};
use crate::err_lock::locked;
use crate::node::{truthy, NodeMapRef};
use crate::system::{SystemInner, WrapperEvent};

/// An owned `spinInterfaceList`: cleared and destroyed on drop.
pub struct InterfaceList {
    sys: Arc<SystemInner>,
    handle: spinInterfaceList,
}

// SAFETY: the list handle is an opaque token usable from any thread; every
// call on it is serialised by `ERR_LOCK`.
unsafe impl Send for InterfaceList {}

impl fmt::Debug for InterfaceList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InterfaceList").finish_non_exhaustive()
    }
}

impl InterfaceList {
    /// `spinInterfaceListCreateEmpty`.
    pub(crate) fn create(sys: Arc<SystemInner>) -> SpinResult<Self> {
        let sdk = sys.sdk;
        let mut handle: spinInterfaceList = std::ptr::null_mut();
        // SAFETY: valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceListCreateEmpty)(&mut handle)
        })?;
        if handle.is_null() {
            return Err(surface::fallback_error(SpinErrorCode::INVALID_HANDLE));
        }
        Ok(Self { sys, handle })
    }

    pub(crate) fn handle(&self) -> spinInterfaceList {
        self.handle
    }

    /// `GetSize()`.
    pub fn len(&self) -> SpinResult<usize> {
        let sdk = self.sys.sdk;
        let mut size = 0usize;
        // SAFETY: live list handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceListGetSize)(self.handle, &mut size)
        })?;
        Ok(size)
    }

    /// `GetSize() == 0`.
    pub fn is_empty(&self) -> SpinResult<bool> {
        self.len().map(|n| n == 0)
    }

    /// `GetByIndex(index)`: a new handle to the interface at `index`.
    pub fn get(&self, index: usize) -> SpinResult<Interface> {
        let sdk = self.sys.sdk;
        let mut interface: spinInterface = std::ptr::null_mut();
        // SAFETY: live list handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceListGet)(self.handle, index, &mut interface)
        })?;
        if interface.is_null() {
            return Err(surface::fallback_error(SpinErrorCode::INVALID_HANDLE));
        }
        Ok(Interface {
            sys: Arc::clone(&self.sys),
            handle: interface,
        })
    }

    /// Every interface of the list, in SDK order.
    pub fn to_vec(&self) -> SpinResult<Vec<Interface>> {
        (0..self.len()?).map(|i| self.get(i)).collect()
    }
}

impl Drop for InterfaceList {
    fn drop(&mut self) {
        let sdk = self.sys.sdk;
        // SAFETY: the list handle is live until `Destroy` below; it is not
        // used afterwards.
        let cleared = locked(sdk, || unsafe { (sdk.spinInterfaceListClear)(self.handle) });
        let destroyed = locked(sdk, || unsafe {
            (sdk.spinInterfaceListDestroy)(self.handle)
        });
        if let Err(error) = cleared.and(destroyed) {
            tracing::warn!(target: "spinnaker", %error, "releasing an interface list failed");
        }
    }
}

/// One network interface (`InterfacePtr`); `spinInterfaceRelease` on drop.
pub struct Interface {
    sys: Arc<SystemInner>,
    handle: spinInterface,
}

// SAFETY: an interface handle may be used from any thread; every call on it
// is serialised by `ERR_LOCK`. It is deliberately not `Sync`.
unsafe impl Send for Interface {}

impl fmt::Debug for Interface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interface").finish_non_exhaustive()
    }
}

impl Interface {
    /// One discovery: `spinInterfaceGetCamerasEx(h, update_cameras, list)`
    /// with the flag of `discover`, which must have interface scope.
    /// Policy-checked and reported as one [`WrapperEvent::Discover`].
    pub fn camera_list(&self, discover: Discover) -> SpinResult<CameraList> {
        self.sys
            .check_discover(discover, DiscoverScope::Interface)?;
        let list = CameraList::create(Arc::clone(&self.sys))?;
        let (_, update_cameras) = discovery::ex_flags(discover);
        let sdk = self.sys.sdk;
        // SAFETY: live interface and list handles.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceGetCamerasEx)(self.handle, update_cameras, list.handle())
        })?;
        Ok(list)
    }
}

impl InterfaceOps for Interface {
    type Camera = RawCam;
    type NodeMap<'a> = NodeMapRef<'a>;

    /// `UpdateCameras()` re-runs GigE discovery on this interface, so it is
    /// policy-checked like a discovery call. It is reported as
    /// [`WrapperEvent::UpdateCameras`], not as a `Discover` event, matching
    /// the oracle's node-op log (`UpdateCameras` is its own op there).
    fn update_cameras(&mut self) -> SpinResult<bool> {
        let verdict = self.sys.policy.check_discover(Discover::interface(true));
        self.sys.enforce(verdict, None)?;
        self.sys.emit(&WrapperEvent::UpdateCameras);
        let sdk = self.sys.sdk;
        let mut changed: bool8_t = 0;
        // SAFETY: live interface handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceUpdateCameras)(self.handle, &mut changed)
        })?;
        Ok(truthy(changed))
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<RawCam>> {
        self.camera_list(discover)?.to_vec()
    }

    fn is_in_use(&self) -> SpinResult<bool> {
        let sdk = self.sys.sdk;
        let mut in_use: bool8_t = 0;
        // SAFETY: live interface handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceIsInUse)(self.handle, &mut in_use)
        })?;
        Ok(truthy(in_use))
    }

    fn tl_node_map(&self) -> SpinResult<NodeMapRef<'_>> {
        let sdk = self.sys.sdk;
        let mut map: spinNodeMapHandle = std::ptr::null_mut();
        // SAFETY: live interface handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinInterfaceGetTLNodeMap)(self.handle, &mut map)
        })?;
        NodeMapRef::new(&self.sys, map, NodeMapKind::IfaceTl, None)
    }
}

impl Drop for Interface {
    fn drop(&mut self) {
        let sdk = self.sys.sdk;
        // SAFETY: the handle came from an interface list and is released once.
        if let Err(error) = locked(sdk, || unsafe { (sdk.spinInterfaceRelease)(self.handle) }) {
            tracing::warn!(target: "spinnaker", %error, "spinInterfaceRelease failed");
        }
    }
}
