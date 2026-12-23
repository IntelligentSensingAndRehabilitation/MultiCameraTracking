//! Handle-level Spinnaker traits: system, interface, camera, stream and image.
//!
//! Frozen by WP00. The traits name the PySpin operations the Python recorder
//! performs, one method per SDK call, so that an implementation's node-op log
//! can be compared with the Python oracle's per camera (plan §7, Appendix D).
//!
//! ```text
//!   SpinApi ──interfaces()──► InterfaceOps ──cameras()──► RawCamera
//!      │                          │ tl_node_map()             │ node_map(kind)
//!      └──cameras()──► RawCamera  ▼                           ▼
//!                               NodeMap                     NodeMap
//!   RawCamera ──stream()──► StreamOps ──next_image()──► ImageOps
//!   SimpleCam<RawCamera> : SimpleCamOps        (simple_pyspin facade, WP19)
//! ```
//!
//! Implementations: the `spinnaker` crate (FFI, used through
//! `acquisition-hw::spin_real`), `acquisition-core::scripted::ScriptedSpin`
//! (scripted node-level fake) and `acquisition-core::synth::SynthSpin`
//! (full-rate synthetic source).
//!
//! # Threading (plan §4.3)
//!
//! * A [`RawCamera`] is `Send`. The engine keeps each camera's control surface
//!   behind a per-camera `parking_lot::Mutex`, which replaces the serialization
//!   Python gets from the GIL.
//! * A [`StreamOps`] handle is `Send` but used by **one** grab thread only.
//!   `next_image` and `release` run without the control lock.
//! * An [`ImageOps`] value borrows its stream, so it cannot outlive it and at
//!   most one image per camera is outstanding.
//!
//! # Discovery (plan §7.2 "Discovery calls")
//!
//! Every camera-list call is a full GigE discovery when its update flags are
//! set, and PySpin's defaults set them. Each method that lists cameras
//! therefore takes an explicit [`Discover`] descriptor, is policy-checked, and
//! is logged as the node-op event `discover(scope, update_ifaces, update_cams)`.
//! Implementations never serve a cached list.

use std::time::Duration;

use crate::error::SpinResult;
use crate::node::{NodeMap, NodeMapKind, NodeValue};

/// `spinLibraryVersion`: the SDK version, asserted at startup against the
/// version the bindings were generated from (4.2.0.46).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LibraryVersion {
    pub major: u32,
    pub minor: u32,
    pub kind: u32,
    pub build: u32,
}

impl std::fmt::Display for LibraryVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}.{}", self.major, self.minor, self.kind, self.build)
    }
}

/// Where a discovery call is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiscoverScope {
    /// `System.GetCameras(...)` (`spinSystemGetCamerasEx`).
    System,
    /// `InterfacePtr.GetCameras(...)` (`spinInterfaceGetCamerasEx`).
    Interface,
}

impl DiscoverScope {
    /// The name used in the node-op event.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Interface => "iface",
        }
    }
}

/// A discovery-call descriptor: the scope and the update flags that are passed
/// to the `...GetCamerasEx` function, never left to the SDK's defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Discover {
    pub scope: DiscoverScope,
    /// `updateInterfaces`; always `false` for [`DiscoverScope::Interface`].
    pub update_interfaces: bool,
    /// `updateCameras`.
    pub update_cameras: bool,
}

impl Discover {
    /// PySpin's `System.GetCameras()` defaults: both flags true
    /// (`PySpin.py:37991`), i.e. `spinSystemGetCamerasEx(h, 1, 1, list)`.
    pub const PYSPIN_SYSTEM: Self =
        Self { scope: DiscoverScope::System, update_interfaces: true, update_cameras: true };

    /// PySpin's `InterfacePtr.GetCameras()` default: `updateCameras=True`
    /// (`PySpin.py:37646`), i.e. `spinInterfaceGetCamerasEx(h, 1, list)`.
    pub const PYSPIN_INTERFACE: Self =
        Self { scope: DiscoverScope::Interface, update_interfaces: false, update_cameras: true };
}

/// Timeout of one `GetNextImage` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrabTimeout {
    /// `EVENT_TIMEOUT_INFINITE`: what Python passes. Rust never uses it on a
    /// grab thread (DV3); it exists for parity tooling.
    Infinite,
    /// A finite timeout, rounded to whole milliseconds by the SDK. The call
    /// fails with [`crate::SpinErrorCode::TIMEOUT`] when it expires.
    After(Duration),
}

impl GrabTimeout {
    /// The engine's grab timeout (DV3): 1000 ms.
    pub const ENGINE: Self = Self::After(Duration::from_millis(1000));
}

/// A raw `spinImageStatus` value (`GetImageStatus()`), kept numeric so that an
/// unknown status from a newer firmware is still reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageStatus(pub i32);

/// The serial chunk of one image, as read by `process_serial_data`
/// (`ChunkSerialDataLength`, then `ChunkSerialData` only if the length is 5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkSerial {
    /// `ChunkSerialDataLength`.
    pub length: i64,
    /// `ChunkSerialData`, read only when the caller asked for it.
    pub data: Option<String>,
}

/// The Spinnaker system singleton (`PySpin.System.GetInstance()`).
pub trait SpinApi: Send + Sync {
    /// The camera handle type (`CameraPtr`).
    type Camera: RawCamera;
    /// The interface handle type (`InterfacePtr`).
    type Interface: InterfaceOps<Camera = Self::Camera>;
    /// The system transport-layer nodemap.
    type NodeMap<'a>: NodeMap
    where
        Self: 'a;

    /// `spinSystemGetLibraryVersion`.
    fn library_version(&self) -> SpinResult<LibraryVersion>;

    /// `system.GetInterfaces()`, in SDK order.
    fn interfaces(&self) -> SpinResult<Vec<Self::Interface>>;

    /// `system.GetCameras(updateInterfaces, updateCameras)`, in list order.
    /// `discover.scope` must be [`DiscoverScope::System`].
    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>>;

    /// One discovery, then `GetBySerial(serial)`: what
    /// `simple_pyspin.Camera(serial)` does for every construction (B-11).
    /// `Ok(None)` when no camera has that serial.
    fn camera_by_serial(
        &self,
        discover: Discover,
        serial: &str,
    ) -> SpinResult<Option<Self::Camera>>;

    /// One discovery, then `GetByIndex(index)`: `simple_pyspin.Camera(index)`,
    /// the no-config path. `Ok(None)` when the index is out of range.
    fn camera_by_index(&self, discover: Discover, index: usize)
        -> SpinResult<Option<Self::Camera>>;

    /// The system transport-layer nodemap ([`NodeMapKind::SystemTl`]).
    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>>;

    /// `ReleaseInstance()` (B-62). Every camera, list and interface handle
    /// must have been dropped first; the implementation reports the SDK's
    /// error otherwise and never forces the release.
    fn release_instance(&self) -> SpinResult<()>;
}

/// One network interface (`InterfacePtr`).
pub trait InterfaceOps: Send {
    /// The camera handle type.
    type Camera: RawCamera;
    /// The interface transport-layer nodemap.
    type NodeMap<'a>: NodeMap
    where
        Self: 'a;

    /// `UpdateCameras()`: returns whether the camera list changed.
    fn update_cameras(&mut self) -> SpinResult<bool>;

    /// `GetCameras(updateCameras)`. `discover.scope` must be
    /// [`DiscoverScope::Interface`].
    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>>;

    /// `IsInUse()` (printed by `select_interface`, B-8).
    fn is_in_use(&self) -> SpinResult<bool>;

    /// The interface transport-layer nodemap ([`NodeMapKind::IfaceTl`]):
    /// `GevAction*`, `ActionCommand`, `IncompatibleDevice*`, `InterfaceID`.
    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>>;
}

/// One camera at the PySpin `CameraPtr` level. Dropping the value releases the
/// handle (`del cam`); it never calls `DeInit` or `EndAcquisition` implicitly.
pub trait RawCamera: Send {
    /// The nodemap type for all three camera nodemap kinds.
    type NodeMap<'a>: NodeMap
    where
        Self: 'a;
    /// The image stream handle given to the grab thread.
    type Stream: StreamOps;

    /// `IsValid()`.
    fn is_valid(&self) -> bool;
    /// `IsInitialized()`.
    fn is_initialized(&self) -> SpinResult<bool>;
    /// `IsStreaming()`.
    fn is_streaming(&self) -> SpinResult<bool>;

    /// `Init()`. Policy-checked: refused for a camera outside the allowlist.
    fn init(&mut self) -> SpinResult<()>;
    /// `DeInit()`.
    fn deinit(&mut self) -> SpinResult<()>;
    /// `BeginAcquisition()`.
    fn begin_acquisition(&mut self) -> SpinResult<()>;
    /// `EndAcquisition()`.
    fn end_acquisition(&mut self) -> SpinResult<()>;

    /// `GetNodeMap()`, `GetTLDeviceNodeMap()` or `GetTLStreamNodeMap()`.
    /// `kind` must be one of the three camera kinds; the TL device nodemap is
    /// readable without `Init`.
    fn node_map(&self, kind: NodeMapKind) -> SpinResult<Self::NodeMap<'_>>;

    /// The stream handle for this camera's grab thread. It may be taken before
    /// `begin_acquisition`; `next_image` fails until the camera streams.
    fn stream(&self) -> SpinResult<Self::Stream>;
}

/// The image stream of one camera, owned by that camera's grab thread.
pub trait StreamOps: Send {
    /// The image type; it borrows the stream.
    type Image<'a>: ImageOps
    where
        Self: 'a;

    /// `GetNextImage(timeout)` (`spinCameraGetNextImageEx`). Hot path: the
    /// implementation classifies a failure from the returned code alone.
    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<Self::Image<'_>>;
}

/// One grabbed image (`ImagePtr`). The buffer belongs to the SDK until
/// [`ImageOps::release`]; the engine copies the pixels out before releasing.
/// Dropping an image without `release` also returns the buffer, ignoring the
/// SDK's result.
pub trait ImageOps {
    /// `IsIncomplete()`.
    fn is_incomplete(&self) -> SpinResult<bool>;
    /// `GetImageStatus()`.
    fn status(&self) -> SpinResult<ImageStatus>;
    /// `PySpin.Image.GetImageStatusDescription(status)`.
    fn status_description(&self, status: ImageStatus) -> String;
    /// `GetTimeStamp()` in nanoseconds.
    fn timestamp(&self) -> SpinResult<u64>;
    /// `GetFrameID()`.
    fn frame_id(&self) -> SpinResult<u64>;
    /// `GetChunkData().GetFrameID()` (`ChunkFrameID`).
    fn chunk_frame_id(&self) -> SpinResult<i64>;
    /// `GetWidth()` in pixels.
    fn width(&self) -> SpinResult<u32>;
    /// `GetHeight()` in pixels.
    fn height(&self) -> SpinResult<u32>;
    /// `GetStride()` in bytes.
    fn stride(&self) -> SpinResult<u32>;
    /// The pixel bytes: what `GetNDArray()` copies (`GetData()`, `stride *
    /// height` long; never the chunk data that follows them in the buffer
    /// when `ChunkModeActive` is set).
    fn data(&self) -> SpinResult<&[u8]>;
    /// `Release()`.
    fn release(self) -> SpinResult<()>;
}

/// The `simple_pyspin.Camera` facade: what the engine calls.
///
/// Semantics follow `simple_pyspin/__init__.py:141-265` (plan §7.2):
///
/// * `init` runs `Init()` and walks the **camera nodemap only** into a name
///   index. Attribute access before `init` fails as in Python.
/// * [`SimpleCamOps::get`] checks `IsReadable` and fails with
///   `Camera property '{name}' is not readable`; an unknown name fails with
///   `AttributeError(name)`. Enumerations are read with `ToString()`.
/// * [`SimpleCamOps::set`] checks `IsWritable` and fails with
///   `Property '{name}' is not currently writable!`; an unknown name fails
///   with `Unknown property '{name}'.`. Values are written with verification;
///   enumerations with `FromString`; an integer written to a float node is
///   converted.
/// * [`SimpleCamOps::call`] executes a command node with no `IsDone` wait.
/// * `start`/`stop` are idempotent; `close` is `stop` plus dropping the handle,
///   **without** `DeInit`.
pub trait SimpleCamOps: Send {
    /// The underlying `CameraPtr`-level handle (`cam.cam` in Python).
    type Raw: RawCamera;

    /// `cam.init()`.
    fn init(&mut self) -> SpinResult<()>;
    /// `cam.start()`: `BeginAcquisition()` unless already running.
    fn start(&mut self) -> SpinResult<()>;
    /// `cam.stop()`: `EndAcquisition()` if running.
    fn stop(&mut self) -> SpinResult<()>;
    /// `cam.close()`: `stop()`, then drop the camera handle. No `DeInit`.
    fn close(&mut self) -> SpinResult<()>;
    /// simple_pyspin's `running` flag.
    fn is_running(&self) -> bool;

    /// Attribute read: `cam.Name`.
    fn get(&self, name: &str) -> SpinResult<NodeValue>;
    /// Attribute write: `cam.Name = value`.
    fn set(&mut self, name: &str, value: NodeValue) -> SpinResult<()>;
    /// Command call: `cam.Name()`.
    fn call(&mut self, name: &str) -> SpinResult<()>;

    /// `cam.cam`: direct `CameraPtr` access (`DeInit`, TL nodemaps, explicit
    /// nodemap calls in `restore_camera_defaults`). `None` after `close`.
    fn raw(&self) -> Option<&Self::Raw>;
    /// Mutable `cam.cam`.
    fn raw_mut(&mut self) -> Option<&mut Self::Raw>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyspin_default_discovery_flags() {
        // spinSystemGetCamerasEx(h, 1, 1, list)
        assert_eq!(
            Discover::PYSPIN_SYSTEM,
            Discover { scope: DiscoverScope::System, update_interfaces: true, update_cameras: true }
        );
        // spinInterfaceGetCamerasEx(h, 1, list)
        assert_eq!(
            Discover::PYSPIN_INTERFACE,
            Discover {
                scope: DiscoverScope::Interface,
                update_interfaces: false,
                update_cameras: true
            }
        );
        assert_eq!(DiscoverScope::System.as_str(), "system");
        assert_eq!(DiscoverScope::Interface.as_str(), "iface");
    }

    #[test]
    fn engine_grab_timeout_is_one_second() {
        assert_eq!(GrabTimeout::ENGINE, GrabTimeout::After(Duration::from_millis(1000)));
    }

    #[test]
    fn library_version_display() {
        let v = LibraryVersion { major: 4, minor: 2, kind: 0, build: 46 };
        assert_eq!(v.to_string(), "4.2.0.46");
    }
}
