//! Camera handles: [`CameraList`], the `CameraPtr`-level [`RawCam`] and the
//! typestate [`Camera`].
//!
//! Two views of one camera handle exist, sharing the same code:
//!
//! * [`RawCam`] implements `spin_api::RawCamera`, the dynamic `CameraPtr`
//!   surface that `spin_api::SimpleCam` and the engine use. Like Python's
//!   `del cam`, dropping it only releases the handle: it never calls `DeInit`
//!   or `EndAcquisition`.
//! * [`Camera<Uninit>`](Camera) → [`Camera::init`] → `Camera<Init>` →
//!   [`Camera::begin`] → [`Streaming`] is the typestate view for code that
//!   wants the compiler to order the calls: the camera nodemap exists only on
//!   `Camera<Init>`, a node borrows the camera, and an image borrows the
//!   `Streaming` (proved by the `trybuild` tests in `tests/ui`).
//!
//! The typestate tracks what **this handle** did. The SDK shares one device
//! object between all handles of a camera, so a `Camera<Uninit>` obtained by
//! a new discovery may refer to a device another handle already initialised;
//! [`Camera::is_initialized`] asks the SDK.
//!
//! # Threads (plan §4.3)
//!
//! A camera handle is `Send` and not `Sync`: the engine keeps each camera's
//! control surface behind a per-camera mutex. The grab thread gets its own
//! [`GrabStream`] from [`RawCam::grab_stream`]; `spinCameraGetNextImageEx` is
//! the one call the SDK supports concurrently with control calls on the same
//! camera, exactly as PySpin does with the GIL released.

use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::c_uint;
use std::sync::Arc;

use spin_api::{
    surface, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SpinError, SpinErrorCode, SpinResult,
};
use spinnaker_sys::{bool8_t, spinCamera, spinCameraList, spinNodeMapHandle};

use crate::err_lock::{hot, locked};
use crate::node::{truthy, NodeMapRef};
use crate::streaming::{GrabStream, Streaming};
use crate::system::{SystemInner, WrapperEvent};

/// An owned `spinCameraList`: cleared and destroyed on drop.
///
/// Produced by one discovery call ([`crate::system::System::camera_list`] or
/// [`crate::interface::Interface::camera_list`]); it is a snapshot and is
/// never refreshed or reused for a later lookup.
pub struct CameraList {
    sys: Arc<SystemInner>,
    handle: spinCameraList,
}

// SAFETY: the list handle is an opaque token usable from any thread; every
// call on it is serialised by `ERR_LOCK`.
unsafe impl Send for CameraList {}

impl fmt::Debug for CameraList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CameraList").finish_non_exhaustive()
    }
}

impl CameraList {
    /// `spinCameraListCreateEmpty`.
    pub(crate) fn create(sys: Arc<SystemInner>) -> SpinResult<Self> {
        let sdk = sys.sdk;
        let mut handle: spinCameraList = std::ptr::null_mut();
        // SAFETY: valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinCameraListCreateEmpty)(&mut handle)
        })?;
        if handle.is_null() {
            return Err(surface::fallback_error(SpinErrorCode::INVALID_HANDLE));
        }
        Ok(Self { sys, handle })
    }

    pub(crate) fn handle(&self) -> spinCameraList {
        self.handle
    }

    /// `GetSize()`.
    pub fn len(&self) -> SpinResult<usize> {
        let sdk = self.sys.sdk;
        let mut size = 0usize;
        // SAFETY: live list handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinCameraListGetSize)(self.handle, &mut size)
        })?;
        Ok(size)
    }

    /// `GetSize() == 0`.
    pub fn is_empty(&self) -> SpinResult<bool> {
        self.len().map(|n| n == 0)
    }

    /// `GetByIndex(index)`: a new handle to the camera at `index`.
    pub fn get(&self, index: usize) -> SpinResult<RawCam> {
        let sdk = self.sys.sdk;
        let mut camera: spinCamera = std::ptr::null_mut();
        // SAFETY: live list handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinCameraListGet)(self.handle, index, &mut camera)
        })?;
        if camera.is_null() {
            return Err(surface::fallback_error(SpinErrorCode::INVALID_HANDLE));
        }
        Ok(RawCam::adopt(Arc::clone(&self.sys), camera))
    }

    /// `GetBySerial(serial)`: `None` when the list has no such camera (the C
    /// function then returns a null handle; a handle that is not valid is
    /// released and treated the same way).
    pub fn get_by_serial(&self, serial: &str) -> SpinResult<Option<RawCam>> {
        let Ok(c_serial) = std::ffi::CString::new(serial) else {
            return Ok(None);
        };
        let sdk = self.sys.sdk;
        let mut camera: spinCamera = std::ptr::null_mut();
        // SAFETY: live list handle, NUL-terminated serial, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinCameraListGetBySerial)(self.handle, c_serial.as_ptr(), &mut camera)
        })?;
        if camera.is_null() {
            return Ok(None);
        }
        let camera = RawCam::adopt(Arc::clone(&self.sys), camera);
        Ok(camera.is_valid().then_some(camera))
    }

    /// Every camera of the list, in list order.
    pub fn to_vec(&self) -> SpinResult<Vec<RawCam>> {
        (0..self.len()?).map(|i| self.get(i)).collect()
    }
}

impl Drop for CameraList {
    fn drop(&mut self) {
        let sdk = self.sys.sdk;
        // SAFETY: the list handle is live until `Destroy` below; it is not
        // used afterwards.
        let cleared = locked(sdk, || unsafe { (sdk.spinCameraListClear)(self.handle) });
        let destroyed = locked(sdk, || unsafe { (sdk.spinCameraListDestroy)(self.handle) });
        if let Err(error) = cleared.and(destroyed) {
            tracing::warn!(target: "spinnaker", %error, "releasing a camera list failed");
        }
    }
}

/// The camera handle shared by a [`RawCam`] and its [`GrabStream`]s;
/// `spinCameraRelease` runs when the last of them is dropped.
pub(crate) struct CameraCore {
    pub(crate) sys: Arc<SystemInner>,
    pub(crate) handle: spinCamera,
    /// `DeviceSerialNumber` from the TL-device nodemap, read once when the
    /// handle was obtained. `None` if it could not be read: such a camera is
    /// never in the policy's scope.
    pub(crate) serial: Option<String>,
}

// SAFETY: a camera handle may be used from any thread. Control calls are
// serialised by `ERR_LOCK` (and by the engine's per-camera mutex); the only
// calls made concurrently with them are the grab thread's
// `spinCameraGetNextImageEx` and image calls, which the SDK supports.
unsafe impl Send for CameraCore {}
// SAFETY: as above; the struct is immutable after construction.
unsafe impl Sync for CameraCore {}

impl Drop for CameraCore {
    fn drop(&mut self) {
        let sdk = self.sys.sdk;
        // SAFETY: the handle came from a camera list and is released once.
        if let Err(error) = locked(sdk, || unsafe { (sdk.spinCameraRelease)(self.handle) }) {
            tracing::warn!(
                target: "spinnaker",
                serial = self.serial.as_deref().unwrap_or("?"),
                %error,
                "spinCameraRelease failed"
            );
        }
    }
}

impl CameraCore {
    fn flag(
        &self,
        call: unsafe extern "C" fn(spinCamera, *mut bool8_t) -> spinnaker_sys::spinError,
    ) -> SpinResult<bool> {
        let mut value: bool8_t = 0;
        // SAFETY: live camera handle, valid out storage.
        locked(self.sys.sdk, || unsafe { call(self.handle, &mut value) })?;
        Ok(truthy(value))
    }

    fn simple(
        &self,
        call: unsafe extern "C" fn(spinCamera) -> spinnaker_sys::spinError,
    ) -> SpinResult<()> {
        // SAFETY: live camera handle.
        locked(self.sys.sdk, || unsafe { call(self.handle) })
    }

    /// `DeInit`: made **without** `ERR_LOCK`, like the hot path (the lock is
    /// taken only after a failure, to fetch an attributable message; a
    /// crossed message falls back to the per-code text, and DeInit errors are
    /// only printed, `DeInit on {serial} raised (continuing)`). `DeInit` of a
    /// camera that is rebooting after `DeviceReset` blocks for about 5 s, and
    /// under the lock it serialised every other camera's SDK calls: a reset of 11 cameras
    /// issued its `DeviceReset`s over 26 s instead of within 0.1 s (Python's
    /// `reset_cameras` runs them concurrently: 11 DeInits of 5.2 s in
    /// parallel, hardware 2026-12-10). `Init` stays locked (its message is
    /// classified; it takes ~0.13 s). The code is always the returned one.
    fn slow_unlocked(
        &self,
        call: unsafe extern "C" fn(spinCamera) -> spinnaker_sys::spinError,
    ) -> SpinResult<()> {
        // SAFETY: live camera handle.
        hot(self.sys.sdk, unsafe { call(self.handle) })
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<NodeMapRef<'_>> {
        let sdk = self.sys.sdk;
        let getter = match kind {
            NodeMapKind::Camera => sdk.spinCameraGetNodeMap,
            NodeMapKind::TlDevice => sdk.spinCameraGetTLDeviceNodeMap,
            NodeMapKind::TlStream => sdk.spinCameraGetTLStreamNodeMap,
            NodeMapKind::IfaceTl | NodeMapKind::SystemTl => {
                return Err(SpinError::Camera(format!("a camera has no {kind} nodemap")));
            }
        };
        let mut map: spinNodeMapHandle = std::ptr::null_mut();
        // SAFETY: live camera handle, valid out storage.
        locked(sdk, || unsafe { getter(self.handle, &mut map) })?;
        NodeMapRef::new(&self.sys, map, kind, self.serial.as_deref())
    }

    /// `Init()`, gated by the policy on this camera's serial.
    fn init(&self) -> SpinResult<()> {
        let serial = self.serial.as_deref();
        // A camera whose serial is unknown is checked under the empty serial,
        // which no allowlist contains.
        let verdict = self.sys.policy.check_init(serial.unwrap_or(""));
        self.sys.enforce(verdict, serial)?;
        self.sys.emit(&WrapperEvent::Init {
            serial: self.serial.clone(),
        });
        self.simple(self.sys.sdk.spinCameraInit)
    }
}

/// One camera at the PySpin `CameraPtr` level: the FFI implementation of
/// `spin_api::RawCamera`. See the [module documentation](self).
pub struct RawCam {
    core: Arc<CameraCore>,
    /// `Send` but not `Sync`.
    _not_sync: PhantomData<Cell<()>>,
}

impl fmt::Debug for RawCam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawCam")
            .field("serial", &self.core.serial)
            .finish_non_exhaustive()
    }
}

impl RawCam {
    /// Take ownership of a camera handle the SDK just returned and read its
    /// serial from the TL-device nodemap (no `Init` needed, no GVCP traffic:
    /// the SDK serves it from the discovery data).
    pub(crate) fn adopt(sys: Arc<SystemInner>, handle: spinCamera) -> Self {
        let mut core = CameraCore {
            sys,
            handle,
            serial: None,
        };
        let serial = core
            .node_map(NodeMapKind::TlDevice)
            .and_then(|map| match map.node("DeviceSerialNumber")? {
                Some(node) if node.access_mode()?.is_readable() => node.get_value().map(Some),
                _ => Ok(None),
            })
            .ok()
            .flatten()
            .and_then(|value| match value {
                NodeValue::Str(text) if !text.is_empty() => Some(text),
                _ => None,
            });
        core.serial = serial;
        Self {
            core: Arc::new(core),
            _not_sync: PhantomData,
        }
    }

    /// The camera's serial number (`TLDevice.DeviceSerialNumber`), if it
    /// could be read when the handle was obtained.
    #[must_use]
    pub fn serial(&self) -> Option<&str> {
        self.core.serial.as_deref()
    }

    /// A stream handle for this camera's grab thread. Same as
    /// [`RawCamera::stream`], without the `Result`.
    #[must_use]
    pub fn grab_stream(&self) -> GrabStream {
        GrabStream::new(Arc::clone(&self.core))
    }

    /// `spinCameraDiscoverMaxPacketSize`. **Denied by the safety policy in
    /// every mode** (it changes the camera's packet size, plan §9.3); the
    /// wrapper exists so that the denial, not the absence of a binding, is
    /// what stops a caller.
    pub fn discover_max_packet_size(&self) -> SpinResult<u32> {
        let core = &*self.core;
        let serial = core.serial.as_deref();
        let verdict = core
            .sys
            .policy
            .check_call("spinCameraDiscoverMaxPacketSize", serial);
        core.sys.enforce(verdict, serial)?;
        let sdk = core.sys.sdk;
        let mut size: c_uint = 0;
        // SAFETY: live camera handle, valid out storage.
        locked(sdk, || unsafe {
            (sdk.spinCameraDiscoverMaxPacketSize)(core.handle, &mut size)
        })?;
        Ok(size)
    }
}

impl RawCamera for RawCam {
    type NodeMap<'a> = NodeMapRef<'a>;
    type Stream = GrabStream;

    fn is_valid(&self) -> bool {
        self.core
            .flag(self.core.sys.sdk.spinCameraIsValid)
            .unwrap_or(false)
    }

    fn is_initialized(&self) -> SpinResult<bool> {
        self.core.flag(self.core.sys.sdk.spinCameraIsInitialized)
    }

    fn is_streaming(&self) -> SpinResult<bool> {
        self.core.flag(self.core.sys.sdk.spinCameraIsStreaming)
    }

    fn init(&mut self) -> SpinResult<()> {
        self.core.init()
    }

    fn deinit(&mut self) -> SpinResult<()> {
        self.core.slow_unlocked(self.core.sys.sdk.spinCameraDeInit)
    }

    fn begin_acquisition(&mut self) -> SpinResult<()> {
        self.core
            .simple(self.core.sys.sdk.spinCameraBeginAcquisition)
    }

    fn end_acquisition(&mut self) -> SpinResult<()> {
        self.core.simple(self.core.sys.sdk.spinCameraEndAcquisition)
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<NodeMapRef<'_>> {
        self.core.node_map(kind)
    }

    fn stream(&self) -> SpinResult<GrabStream> {
        Ok(self.grab_stream())
    }
}

/// Typestate marker: `Init()` has not been called through this handle.
#[derive(Debug)]
pub enum Uninit {}
/// Typestate marker: this handle called `Init()`.
#[derive(Debug)]
pub enum Init {}

/// A state transition that the SDK refused: the error, and the handle in the
/// state it was in before the call, so the caller can retry or release it.
#[derive(Debug)]
pub struct Refused<T> {
    /// Why the transition failed.
    pub error: SpinError,
    /// The handle, unchanged.
    pub handle: T,
}

impl<T> fmt::Display for Refused<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl<T: fmt::Debug> std::error::Error for Refused<T> {}

/// A camera whose initialisation state is tracked in its type. See the
/// [module documentation](self).
pub struct Camera<S = Uninit> {
    raw: RawCam,
    _state: PhantomData<fn() -> S>,
}

impl<S> fmt::Debug for Camera<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Camera")
            .field("serial", &self.raw.serial())
            .field("state", &std::any::type_name::<S>())
            .finish()
    }
}

impl<S> Camera<S> {
    fn in_state(raw: RawCam) -> Self {
        Self {
            raw,
            _state: PhantomData,
        }
    }

    /// The camera's serial number, if it could be read.
    #[must_use]
    pub fn serial(&self) -> Option<&str> {
        self.raw.serial()
    }

    /// `IsValid()`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.raw.is_valid()
    }

    /// `IsInitialized()` as the SDK sees the device (see the module
    /// documentation for why this can differ from the typestate).
    pub fn is_initialized(&self) -> SpinResult<bool> {
        self.raw.is_initialized()
    }

    /// `IsStreaming()`.
    pub fn is_streaming(&self) -> SpinResult<bool> {
        self.raw.is_streaming()
    }

    /// The transport-layer device nodemap; readable without `Init`.
    pub fn tl_device_node_map(&self) -> SpinResult<NodeMapRef<'_>> {
        self.raw.node_map(NodeMapKind::TlDevice)
    }

    /// Give up the typestate and continue at the `CameraPtr` level. No SDK
    /// call is made.
    #[must_use]
    pub fn into_raw(self) -> RawCam {
        self.raw
    }

    /// The `CameraPtr`-level view of this camera.
    #[must_use]
    pub fn as_raw(&self) -> &RawCam {
        &self.raw
    }
}

impl From<RawCam> for Camera<Uninit> {
    /// Treat a `CameraPtr`-level handle as not initialised by this handle.
    fn from(raw: RawCam) -> Self {
        Self::in_state(raw)
    }
}

impl Camera<Uninit> {
    /// `Init()`. Policy-checked: refused for a camera the policy does not
    /// allow this process to take the control channel of.
    pub fn init(self) -> Result<Camera<Init>, Refused<Self>> {
        match self.raw.core.init() {
            Ok(()) => Ok(Camera::in_state(self.raw)),
            Err(error) => Err(Refused {
                error,
                handle: self,
            }),
        }
    }
}

impl Camera<Init> {
    /// Re-wrap a handle that this crate knows to be in the `Init` state.
    pub(crate) fn assume_init(raw: RawCam) -> Self {
        Self::in_state(raw)
    }

    /// The GenICam device nodemap (`GetNodeMap()`).
    pub fn node_map(&self) -> SpinResult<NodeMapRef<'_>> {
        self.raw.node_map(NodeMapKind::Camera)
    }

    /// The transport-layer stream nodemap (`GetTLStreamNodeMap()`).
    pub fn tl_stream_node_map(&self) -> SpinResult<NodeMapRef<'_>> {
        self.raw.node_map(NodeMapKind::TlStream)
    }

    /// `DeInit()`.
    pub fn deinit(mut self) -> Result<Camera<Uninit>, Refused<Self>> {
        match self.raw.deinit() {
            Ok(()) => Ok(Camera::in_state(self.raw)),
            Err(error) => Err(Refused {
                error,
                handle: self,
            }),
        }
    }

    /// `BeginAcquisition()`. The returned [`Streaming`] calls
    /// `EndAcquisition()` when it is dropped.
    pub fn begin(mut self) -> Result<Streaming, Refused<Self>> {
        match self.raw.begin_acquisition() {
            Ok(()) => Ok(Streaming::new(self)),
            Err(error) => Err(Refused {
                error,
                handle: self,
            }),
        }
    }

    /// See [`RawCam::discover_max_packet_size`]: denied in every mode.
    pub fn discover_max_packet_size(&self) -> SpinResult<u32> {
        self.raw.discover_max_packet_size()
    }
}
