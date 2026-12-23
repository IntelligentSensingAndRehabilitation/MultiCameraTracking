//! `configure_cameras`: interface selection, `init_camera`, the encoder
//! capacity check, PTP synchronization and the pixel-format check (plan §7.3,
//! Appendix D.2 B-6 … B-14; Python `fra:38-100`, `357-485`, `1106-1284`).
//!
//! [`configure_cameras`] is a statement-for-statement port of the Python
//! method. It runs on the [`spin_api`] traits and `spin-api`'s [`SimpleCam`],
//! so the node operations it performs on scripted cameras are the ones it
//! performs on hardware, and its per-camera node-op sub-log is compared with
//! the Python oracle's across the configure matrix (the tests of this module).
//!
//! # Order (normative)
//!
//! 1. Rust-only: refuse while the [`NeedsRestart`] latch is set (plan §14.2
//!    X4). Nothing is touched and the status does not change.
//! 2. `set_status("Configuring")`; store `config_file`; `GetInterfaces()`.
//! 3. Load the YAML and drop the excluded serials (K16), or take `num_cams`.
//!    Print `Requested cameras: ...`.
//! 4. [`select_interface`] on each interface in order until one matches
//!    (`UpdateCameras`, one interface discovery, `GetBySerial(...).IsValid()`
//!    per requested camera). Print `Using interface ...`. If none matches, the
//!    **last** interface is kept and the camera construction below fails with
//!    Python's `TypeError` (K28).
//! 5. Interface `GevActionDeviceKey = 0`, `GevActionGroupKey = 1`,
//!    `GevActionGroupMask = 1`. No interface event handlers (K33).
//! 6. One `simple_pyspin.Camera(...)` per selected camera: one **system-wide**
//!    discovery plus `GetBySerial`/`GetByIndex` each (B-11).
//! 7. Parse the config (B-11) and print it.
//! 8. [`init_camera`] on every camera in parallel, one thread per camera. All
//!    threads finish; the first failure **in submission order** is classified,
//!    fired once with serial `"?"`, and returned (B-12).
//! 9. Rust-only: the encoder capacity check (plan §6.4). On refusal the
//!    cameras are `DeInit`ed and released, and the status stays `Configuring`.
//! 10. PTP: read `GevIEEE1588` on every camera; if any is false publish
//!     `Synchronizing`, write `True` on all and sleep 10 s. Always publish
//!     `Synchronized`. There is no convergence gate (B-14).
//! 11. Sort the cameras by their **string** `DeviceSerialNumber`.
//! 12. Read `PixelFormat` on every camera and require
//!     `{BayerRG8, BayerBG8, Mono8}`.
//! 13. Rust-only: [`crate::buffers::prefault`] per camera, synchronously
//!     (plan §14.2 X9), now that width, height and pixel format are known.
//! 14. `set_status("Idle")`.
//!
//! A failure returns at the statement where Python raises. K19 (the status
//! stays `Configuring`/`Synchronized`) is **deliberately not kept**
//! (capture-system#148, it wedged every BUSY-guarded route behind a 409):
//! the request (the config file and `num_cams`) is validated before
//! `Configuring` is set, so a bad request changes nothing, and a later
//! failure, or a panic, rolls the status back to `Idle` if cameras are still
//! configured and to `Uninitialized` otherwise ([`StatusRollbackGuard`]).
//!
//! # State on failure
//!
//! Python mutates `self` as it goes, and a later `close()`/`reset()` acts on
//! whatever a failed configure left behind. [`RigState`] is mutated at the
//! same statements: after a failed `init_camera`, [`RigState::cams`] holds
//! every camera handle that was obtained (initialized or not), so the caller's
//! `close` `DeInit`s them exactly as Python's does. Two differences remain:
//!
//! * the capacity refusal (step 9) releases the cameras itself;
//! * when the YAML loads but has no usable `camera-info`, Python has already
//!   replaced `self.camera_config` with the broken document; here
//!   [`RigState::camera_config`] keeps its previous value.
//!
//! # Differences from Python that the frozen interfaces force
//!
//! * [`InterfaceOps::cameras`] returns every camera handle of the interface;
//!   there is no `GetBySerial` on an interface list. [`select_interface`]
//!   therefore identifies the handles by reading `DeviceSerialNumber` from
//!   each one's transport-layer device nodemap (no `Init`, no device
//!   round-trip in the SDK). A backend's node-op log shows one handle per
//!   interface camera and these reads where Python's shows one `GetBySerial`
//!   per requested camera; the tests normalise exactly this.
//! * [`SpinApi::camera_by_serial`] reports a missing camera as `Ok(None)`
//!   whether the camera list was empty or not. Python raises
//!   `CameraError("No cameras detected.")` at construction for an empty list
//!   and otherwise fails later, in `Init()` on the invalid pointer. Here both
//!   cases fail in the camera's init step with [`invalid_camera_pointer`].
//! * SWIG's `TypeError` for an unconvertible node value arrives as
//!   [`SpinError::Camera`] with SWIG's text; [`ConfigureError::exception_type`]
//!   reports it as `TypeError`.
//!
//! # Not written, ever (plan §7.3)
//!
//! `AcquisitionFrameRate*`, `PixelFormat`, `Gain`, `DeviceLinkThroughputLimit`,
//! any TL-stream node, any UserSet node. `jumbo_packet` is always on
//! (`GevSCPSPacketSize = 9000`), as the backend calls it.

use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use encoder::capacity::{
    self, CameraDemand, CapacityError, Host, LaneAssignment, LaneEncoder, Rig as EncoderRig,
};
use encoder::sink::EncoderSetting;
use pycompat::pyjson::{PyInt, PyValue};
use spin_api::simple_cam::SimpleCam;
use spin_api::{
    Discover, InterfaceOps, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SimpleCamOps,
    SpinApi, SpinError, SpinErrorCode,
};

use crate::buffers;
use crate::clock::Clock;
use crate::config::{AcquisitionSettings, CameraConfig, ConfigError};
use crate::console::pyfmt::{py_bool, py_float, py_str_list_repr, py_str_repr};
use crate::console::{line, Console};
use crate::diag::{DiagnosticsOnce, UNKNOWN_SERIAL};
use crate::engine_handle::{ConfigureRequest, EngineError};
use crate::errors;
use crate::status::{EngineStatus, NeedsRestart, StatusReporter, StatusRollbackGuard};
use crate::types::{CameraGeometry, RawPixelFormat};

/// The PTP settling wait of `synchronize_cameras`: `await asyncio.sleep(10)`.
pub const PTP_SETTLE: Duration = Duration::from_secs(10);

/// `GevSCPSPacketSize` with `jumbo_packet=True`, which is hard-coded.
pub const JUMBO_PACKET_SIZE: i64 = 9000;

/// `GevSCPD`, the inter-packet delay.
pub const PACKET_DELAY: i64 = 25_000;

/// The frame rate charged to a camera in the capacity check when the YAML
/// `frame_rate` is not a positive number. Python accepts any value there (it
/// only compares it with 60), and the cameras then run at their default rate.
pub const FALLBACK_DEMAND_FPS: f64 = 30.0;

const SERIAL_NODE: &str = "DeviceSerialNumber";
const PTP_NODE: &str = "GevIEEE1588";

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why `configure_cameras` failed: the Python exception raised at the same
/// statement, or one of the two Rust-only refusals.
#[derive(Debug)]
pub enum ConfigureError {
    /// Rust-only (plan §14.2 X4): the process needs a restart. The payload is
    /// the operator message.
    NeedsRestart(String),
    /// Loading or interpreting the camera config failed.
    Config(ConfigError),
    /// A Spinnaker or `simple_pyspin` call failed.
    Spin(SpinError),
    /// A Python `assert` failed; the payload is its message.
    Assertion(String),
    /// A Python `TypeError`.
    Type(String),
    /// A Python `ValueError`.
    Value(String),
    /// A Python `UnboundLocalError` (no interface at all).
    UnboundLocal(String),
    /// Rust-only (plan §6.4): the rig exceeds the host's encode capacity.
    Capacity {
        /// The refusal, with the operator text of plan §6.4.
        error: CapacityError,
        /// An extra sentence when the host has no measured capacity at all.
        hint: Option<String>,
    },
}

impl ConfigureError {
    /// `type(e).__name__` of the Python exception. The Rust-only refusals
    /// report `RuntimeError`; a config that only this server refuses (the
    /// fail-closed YAML forms) reports `ValueError`.
    pub fn exception_type(&self) -> &'static str {
        match self {
            Self::NeedsRestart(_) | Self::Capacity { .. } => "RuntimeError",
            Self::Config(error) => error.python_exception().unwrap_or("ValueError"),
            Self::Spin(error) if is_swig_type_error(error) => "TypeError",
            Self::Spin(error) => error.python_type_name(),
            Self::Assertion(_) => "AssertionError",
            Self::Type(_) => "TypeError",
            Self::Value(_) => "ValueError",
            Self::UnboundLocal(_) => "UnboundLocalError",
        }
    }

    /// `true` for the refusals Python does not have.
    pub fn is_rust_only(&self) -> bool {
        match self {
            Self::NeedsRestart(_) | Self::Capacity { .. } => true,
            Self::Config(error) => error.python_exception().is_none(),
            Self::Spin(error) => matches!(error, SpinError::PolicyDenied { .. }),
            _ => false,
        }
    }
}

impl fmt::Display for ConfigureError {
    /// `str(e)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeedsRestart(text)
            | Self::Assertion(text)
            | Self::Type(text)
            | Self::Value(text)
            | Self::UnboundLocal(text) => f.write_str(text),
            Self::Config(error) => fmt::Display::fmt(error, f),
            Self::Spin(error) => fmt::Display::fmt(error, f),
            Self::Capacity { error, hint } => {
                fmt::Display::fmt(error, f)?;
                match hint {
                    Some(hint) => write!(f, " {hint}"),
                    None => Ok(()),
                }
            }
        }
    }
}

impl std::error::Error for ConfigureError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            Self::Spin(error) => Some(error),
            Self::Capacity { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl From<ConfigError> for ConfigureError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<SpinError> for ConfigureError {
    fn from(error: SpinError) -> Self {
        Self::Spin(error)
    }
}

impl From<ConfigureError> for EngineError {
    fn from(error: ConfigureError) -> Self {
        EngineError::new(error.exception_type(), error.to_string())
    }
}

/// SWIG's argument-conversion `TypeError`, which `SimpleCam` has to carry as
/// a [`SpinError::Camera`].
fn is_swig_type_error(error: &SpinError) -> bool {
    matches!(error, SpinError::Camera(text)
        if text.starts_with("in method '") && text.contains("', argument 2 of type '"))
}

/// The failure of a camera whose `CameraPtr` is invalid because the system
/// camera list no longer held its serial: what `Init()` on the invalid
/// pointer raises in the oracle's fake (`Spinnaker: Invalid handle. [-1006]`;
/// provisional until confirmed on hardware).
pub fn invalid_camera_pointer() -> SpinError {
    SpinError::spinnaker(SpinErrorCode::INVALID_HANDLE, "Invalid handle.")
}

// ---------------------------------------------------------------------------
// What is requested and what was selected
// ---------------------------------------------------------------------------

/// `requested_cameras`: the `camera-info` keys of the config, or `num_cams`.
#[derive(Debug, Clone, PartialEq)]
pub enum RequestedCameras {
    /// `list(camera_config["camera-info"].keys())`: the keys as the YAML
    /// holds them (integers in every production config).
    Ids(Vec<PyValue>),
    /// `num_cams` on the no-config path.
    Count(u32),
}

impl RequestedCameras {
    /// `repr(requested_cameras)`, as `Requested cameras: ...` prints it.
    pub fn py_repr(&self) -> String {
        match self {
            Self::Ids(ids) => py_list_of(ids),
            Self::Count(count) => count.to_string(),
        }
    }
}

/// What [`select_interface`] returns for a matching interface
/// (`self.iface_cameras`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectedCameras {
    /// `camera_id_list`: `str(c)` of the requested cameras that are on the
    /// interface, in config order.
    Serials(Vec<String>),
    /// `num_cams`: the first cameras of the system list, by index.
    Count(u32),
}

impl SelectedCameras {
    /// `repr(selected_cams)`.
    pub fn py_repr(&self) -> String {
        match self {
            Self::Serials(serials) => py_str_list_repr(serials),
            Self::Count(count) => count.to_string(),
        }
    }

    /// Number of cameras that will be constructed.
    pub fn len(&self) -> usize {
        match self {
            Self::Serials(serials) => serials.len(),
            Self::Count(count) => *count as usize,
        }
    }

    /// `true` if no camera will be constructed.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One configured camera, in [`RigState::cams`] order: what later stages need
/// to build its lane.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfiguredCamera {
    /// `DeviceSerialNumber`.
    pub serial: String,
    /// Frame geometry after binning and the pixel format.
    pub geometry: CameraGeometry,
    /// The frame rate charged in the capacity check (the YAML `frame_rate`).
    /// The encoder's CFR rate is the camera's `AcquisitionFrameRate`, read at
    /// trial start, never this value.
    pub demand_fps: f64,
    /// The encoder the capacity check assigned to this camera.
    pub lane: LaneAssignment,
}

/// The part of `FlirRecorder`'s state that `configure_cameras` writes.
///
/// The engine owns one and passes it to every configure. Fields are public:
/// the engine reads them for trials, status reads and teardown, and empties
/// them in `close`/`reset`.
pub struct RigState<S: SpinApi> {
    /// `self.config_file`.
    pub config_file: Option<PathBuf>,
    /// `self.camera_config`: `None` until a configure loaded a config or took
    /// the no-config path (`{}`).
    pub camera_config: Option<CameraConfig>,
    /// `self.iface`: the interface the action command is sent on.
    pub iface: Option<S::Interface>,
    /// Index of [`RigState::iface`] in `GetInterfaces()` order.
    pub iface_index: Option<usize>,
    /// `self.iface_cameras`; `None` when no interface matched (K28).
    pub iface_cameras: Option<SelectedCameras>,
    /// `self.trigger`.
    pub trigger: bool,
    /// `self.cams`: sorted by string serial after a successful configure.
    pub cams: Vec<SimpleCam<S::Camera>>,
    /// `self.gpio_settings`, `self.chunk_data`, `self.camera_info` and
    /// `self.serial_enabled`, with the exposure and binning.
    pub settings: Option<AcquisitionSettings>,
    /// One entry per camera, in [`RigState::cams`] order; filled by a
    /// successful configure and empty otherwise.
    pub cameras: Vec<ConfiguredCamera>,
}

impl<S: SpinApi> RigState<S> {
    /// The state of a freshly constructed recorder.
    pub fn new() -> Self {
        Self {
            config_file: None,
            camera_config: None,
            iface: None,
            iface_index: None,
            iface_cameras: None,
            trigger: true,
            cams: Vec::new(),
            settings: None,
            cameras: Vec::new(),
        }
    }

    /// `true` after a configure that reached `Idle` and before the cameras
    /// are released.
    pub fn is_configured(&self) -> bool {
        !self.cams.is_empty() && self.cameras.len() == self.cams.len()
    }

    /// The serials of the configured cameras, in [`RigState::cams`] order.
    pub fn serials(&self) -> Vec<String> {
        self.cameras.iter().map(|c| c.serial.clone()).collect()
    }
}

impl<S: SpinApi> Default for RigState<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: SpinApi> fmt::Debug for RigState<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RigState")
            .field("config_file", &self.config_file)
            .field("iface_index", &self.iface_index)
            .field("iface_cameras", &self.iface_cameras)
            .field("trigger", &self.trigger)
            .field("cams", &self.cams.len())
            .field("cameras", &self.cameras)
            .finish_non_exhaustive()
    }
}

/// Everything `configure_cameras` uses besides the cameras.
#[derive(Clone, Copy)]
pub struct ConfigureContext<'a> {
    /// The status holder (`set_status`).
    pub status: &'a StatusReporter,
    /// The once-per-`(serial, code)` diagnostics filter. Configure never
    /// clears it: only a trial start does.
    pub diagnostics: &'a DiagnosticsOnce,
    /// Where Python's `print` lines go.
    pub console: &'a dyn Console,
    /// The PTP wait goes through [`Clock::sleep`].
    pub clock: &'a dyn Clock,
    /// The host's encoder settings and measured capacity
    /// (`HostConfig::encoder_host`).
    pub encoder_host: &'a Host,
    /// The first-pass restart latch (plan §14.2 X4).
    pub needs_restart: &'a NeedsRestart,
}

// ---------------------------------------------------------------------------
// Python formatting helpers
// ---------------------------------------------------------------------------

/// `repr(value)` of a loaded YAML value, as `print(self.camera_config)` shows
/// it.
pub fn py_repr(value: &PyValue) -> String {
    match value {
        PyValue::None => "None".to_owned(),
        PyValue::Bool(flag) => py_bool(*flag).to_owned(),
        PyValue::Int(int) => int.to_string(),
        PyValue::Float(float) => py_float(*float),
        PyValue::Str(text) => py_str_repr(&text.to_string_lossy()),
        PyValue::List(items) => py_list_of(items),
        PyValue::Dict(pairs) => {
            let mut out = String::from("{");
            for (i, (key, item)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr(key));
                out.push_str(": ");
                out.push_str(&py_repr(item));
            }
            out.push('}');
            out
        }
    }
}

fn py_list_of(items: &[PyValue]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&py_repr(item));
    }
    out.push(']');
    out
}

/// `str(value)`, as an f-string formats it.
fn py_str(value: &PyValue) -> String {
    match value.py_str() {
        Some(text) => text.to_string_lossy(),
        None => py_repr(value),
    }
}

/// `value == text` for a Python `str` literal.
fn py_eq_str(value: &PyValue, text: &str) -> bool {
    value.as_str() == Some(text)
}

/// `str(node_value)`: how a value read from a camera prints.
fn node_text(value: &NodeValue) -> String {
    match value {
        NodeValue::Str(text) => text.clone(),
        NodeValue::Int(int) => int.to_string(),
        NodeValue::Float(float) => py_float(*float),
        NodeValue::Bool(flag) => py_bool(*flag).to_owned(),
    }
}

/// Python truthiness of a value read from a camera.
fn node_truthy(value: &NodeValue) -> bool {
    match value {
        NodeValue::Bool(flag) => *flag,
        NodeValue::Int(int) => *int != 0,
        NodeValue::Float(float) => *float != 0.0,
        NodeValue::Str(text) => !text.is_empty(),
    }
}

/// A YAML value as the argument of a node write.
///
/// [`NodeValue`] cannot hold `None`, a list, a dict or an integer beyond 64
/// bits. Python passes those to SWIG, which raises `TypeError` after the
/// writability check; the same happens here because such a value is handed
/// over as a type the node's pointer class refuses: text for a numeric node,
/// a number for a text or enumeration node.
fn node_argument(value: &PyValue, numeric_node: bool) -> NodeValue {
    let refused = || {
        if numeric_node {
            NodeValue::Str(String::new())
        } else {
            NodeValue::Int(0)
        }
    };
    match value {
        PyValue::Bool(flag) => NodeValue::Bool(*flag),
        PyValue::Int(int) => match int.to_i64() {
            Some(small) => NodeValue::Int(small),
            // float(int) of a larger integer, as SWIG converts it for a
            // double argument.
            None if numeric_node => match int.to_string().parse::<f64>() {
                Ok(float) if float.is_finite() => NodeValue::Float(float),
                _ => refused(),
            },
            None => refused(),
        },
        PyValue::Float(float) => NodeValue::Float(*float),
        PyValue::Str(text) => match text.as_str() {
            Some(text) => NodeValue::Str(text.to_owned()),
            None => refused(),
        },
        PyValue::None | PyValue::List(_) | PyValue::Dict(_) => refused(),
    }
}

// ---------------------------------------------------------------------------
// select_interface
// ---------------------------------------------------------------------------

/// `DeviceSerialNumber` from a handle's transport-layer device nodemap, which
/// is readable without `Init`. `None` when it cannot be read: such a handle
/// matches no requested serial.
fn tl_device_serial<C: RawCamera>(camera: &C) -> Option<String> {
    let map = camera.node_map(NodeMapKind::TlDevice).ok()?;
    let node = map.node(SERIAL_NODE).ok()??;
    node.get_value().ok().map(|value| node_text(&value))
}

/// `select_interface(interface, cameras)` (`fra:38-100`, B-8): which of the
/// requested cameras this interface has.
///
/// Returns `Ok(None)` when the interface has no cameras, or none of the
/// requested ones. One `UpdateCameras()` and one interface discovery
/// (`GetCameras()` with PySpin's default `updateCameras=True`) are made per
/// call; the camera list is released before returning.
///
/// # Errors
///
/// A failing SDK call, or Python's `AssertionError` when `num_cams` exceeds
/// the number of cameras on an interface that has some.
pub fn select_interface<I: InterfaceOps>(
    interface: &mut I,
    requested: &RequestedCameras,
    console: &dyn Console,
) -> Result<Option<SelectedCameras>, ConfigureError> {
    let changed = interface.update_cameras()?;
    console.line(&line::update_cameras(changed));

    let interface_cams = interface.cameras(Discover::PYSPIN_INTERFACE)?;
    let num_interface_cams = interface_cams.len();
    let mut selected = None;

    if num_interface_cams > 0 {
        match requested {
            RequestedCameras::Ids(ids) => {
                let on_interface: Vec<Option<String>> = if ids.is_empty() {
                    Vec::new()
                } else {
                    interface_cams.iter().map(tl_device_serial).collect()
                };
                let mut camera_id_list: Vec<String> = Vec::new();
                for id in ids {
                    let serial = py_str(id);
                    // interface_cams.GetBySerial(str(c)).IsValid()
                    let handle = on_interface
                        .iter()
                        .position(|s| s.as_deref() == Some(serial.as_str()))
                        .map(|at| &interface_cams[at]);
                    if handle.is_some_and(RawCamera::is_valid) {
                        camera_id_list.push(serial);
                    }
                }
                if !camera_id_list.is_empty() {
                    let invalid_ids: Vec<PyValue> = ids
                        .iter()
                        .filter(|id| !camera_id_list.contains(&py_str(id)))
                        .cloned()
                        .collect();
                    if !invalid_ids.is_empty() {
                        // The text's "from are" is Python's.
                        console.line(&format!(
                            "The following camera ID(s) from are missing: {} but continuing",
                            py_list_of(&invalid_ids)
                        ));
                    }
                    selected = Some(SelectedCameras::Serials(camera_id_list));
                }
            }
            RequestedCameras::Count(num_cams) => {
                if *num_cams as usize > num_interface_cams {
                    return Err(ConfigureError::Assertion(format!(
                        "num_cams={num_cams} but the current interface only has \
                         {num_interface_cams} cameras."
                    )));
                }
                console.line(&line::no_config_selecting(i64::from(*num_cams)));
                selected = Some(SelectedCameras::Count(*num_cams));
            }
        }
    }

    // interface_cams.Clear()
    drop(interface_cams);
    Ok(selected)
}

/// `iface.TLInterface.<name>.SetValue(value)`: a direct write with no access
/// check, as QuickSpin does it.
fn write_interface_int<I: InterfaceOps>(
    interface: &I,
    name: &str,
    value: i64,
) -> Result<(), SpinError> {
    let map = interface.tl_node_map()?;
    let node = map.node(name)?.ok_or_else(|| {
        SpinError::spinnaker(
            SpinErrorCode::GENICAM_ACCESS,
            format!("Node '{name}' is not available on the interface."),
        )
    })?;
    node.set_value(&NodeValue::Int(value), true)
}

// ---------------------------------------------------------------------------
// init_camera
// ---------------------------------------------------------------------------

/// The arguments of `init_camera` that vary (`config_params`, `fra:1240-1249`).
/// `jumbo_packet` is always true; `resend_enable` and `throughput_limit` are
/// unused by Python.
#[derive(Debug, Clone, Copy)]
pub struct InitParams<'a> {
    /// `triggering`: network-synchronized start (always true from the backend).
    pub triggering: bool,
    /// Exposure, binning, GPIO lines, chunk data and `camera-info`.
    pub settings: &'a AcquisitionSettings,
}

/// What `init_camera` learned about a camera without extra node reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitOutcome {
    /// `DeviceSerialNumber`, as read for the `Initializing ...` line.
    pub serial: String,
    /// `WidthMax` at binning 1.
    pub width_max: i64,
    /// `HeightMax` at binning 1.
    pub height_max: i64,
    /// The binning that was applied (1 or 2).
    pub binning: i64,
}

impl InitOutcome {
    /// Frame width after binning.
    pub fn width(&self) -> u32 {
        binned(self.width_max, self.binning)
    }

    /// Frame height after binning.
    pub fn height(&self) -> u32 {
        binned(self.height_max, self.binning)
    }
}

fn binned(max: i64, binning: i64) -> u32 {
    u32::try_from(max / binning.max(1)).unwrap_or(0)
}

/// Why `init_camera` failed for one camera.
#[derive(Debug)]
pub enum InitFailure {
    /// A Spinnaker or `simple_pyspin` error.
    Spin(SpinError),
    /// The config has a shape `init_camera` cannot use (`KeyError` for a
    /// missing GPIO line or a camera missing from `camera-info`, `TypeError`
    /// for a `chunk_data` that cannot be iterated, ...).
    Config(ConfigError),
}

impl fmt::Display for InitFailure {
    /// `str(init_err)`: what `classify_spinnaker_error` matches on.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spin(error) => fmt::Display::fmt(error, f),
            Self::Config(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl From<SpinError> for InitFailure {
    fn from(error: SpinError) -> Self {
        Self::Spin(error)
    }
}

impl From<ConfigError> for InitFailure {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<InitFailure> for ConfigureError {
    fn from(failure: InitFailure) -> Self {
        match failure {
            InitFailure::Spin(error) => Self::Spin(error),
            InitFailure::Config(error) => Self::Config(error),
        }
    }
}

/// `"flip_image" in camera_info[int(serial)]`, for the shapes Python can
/// evaluate. `None` when the lookup itself fails; the caller then takes the
/// error from [`AcquisitionSettings::flip_image`].
fn flip_key_present(camera_info: &PyValue, serial: &str) -> Option<bool> {
    let key = PyInt::parse_decimal(serial.trim())?;
    let entry = match camera_info {
        PyValue::Dict(_) => camera_info.get_key(&PyValue::Int(key))?,
        PyValue::List(items) => {
            let index = key.to_i64()?;
            let len = i64::try_from(items.len()).ok()?;
            let at = if index < 0 { index + len } else { index };
            items.get(usize::try_from(at).ok()?)?
        }
        _ => return None,
    };
    match entry {
        PyValue::Dict(_) => Some(entry.get("flip_image").is_some()),
        PyValue::List(items) => Some(items.iter().any(|item| py_eq_str(item, "flip_image"))),
        PyValue::Str(text) => Some(text.to_string_lossy().contains("flip_image")),
        _ => None,
    }
}

/// `for chunk_var in chunk_data`: the values Python's iteration yields.
fn chunk_variables(chunk_data: &PyValue) -> Result<Vec<PyValue>, ConfigError> {
    match chunk_data {
        PyValue::List(items) => Ok(items.clone()),
        PyValue::Dict(pairs) => Ok(pairs.iter().map(|(key, _)| key.clone()).collect()),
        PyValue::Str(text) => {
            Ok(text.to_string_lossy().chars().map(|c| PyValue::from(c.to_string())).collect())
        }
        other => Err(ConfigError::Type(format!("'{}' object is not iterable", other.type_name()))),
    }
}

/// `gpio_settings["lineN"]`.
fn gpio_line<'a>(settings: &'a AcquisitionSettings, name: &str) -> Result<&'a PyValue, ConfigError> {
    settings.gpio_line(name).ok_or_else(|| ConfigError::Key(py_str_repr(name)))
}

/// `init_camera(c, **config_params)` (`fra:357-485`, B-13): `Init`, then the
/// node script, in Python's exact order. Each numbered step of B-13 is one
/// block below.
///
/// # Errors
///
/// The first failing statement's error; nothing is rolled back.
pub fn init_camera<C: SimpleCamOps>(
    cam: &mut C,
    params: &InitParams<'_>,
    console: &dyn Console,
) -> Result<InitOutcome, InitFailure> {
    let settings = params.settings;
    let serial_of = |cam: &C| cam.get(SERIAL_NODE).map(|value| node_text(&value));

    // 1-2. Init, the name index walk, the first print.
    cam.init()?;
    let serial = serial_of(cam)?;
    console.line(&line::initializing(&serial));

    // 3. Binning 1 so that the maximum frame size is available.
    cam.set("BinningHorizontal", NodeValue::Int(1))?;
    cam.set("BinningVertical", NodeValue::Int(1))?;

    // 4. Full frame.
    let width_max = cam.get("WidthMax")?;
    cam.set("Width", width_max.clone())?;
    let height_max = cam.get("HeightMax")?;
    cam.set("Height", height_max.clone())?;

    // 5. No flip by default.
    cam.set("ReverseX", NodeValue::Bool(false))?;
    cam.set("ReverseY", NodeValue::Bool(false))?;

    // 6. Flip if camera-info says so. Python reads DeviceSerialNumber once
    //    for the `in` test, once for the lookup and once for the print.
    if settings.camera_info.is_truthy() {
        let serial = serial_of(cam)?;
        let present = match flip_key_present(&settings.camera_info, &serial) {
            Some(true) => true,
            Some(false) | None => {
                // Raises what Python raises for a camera that is not in
                // camera-info (K28: string keys) or a malformed entry.
                settings.flip_image(&serial)?;
                false
            }
        };
        if present {
            let serial = serial_of(cam)?;
            if settings.flip_image(&serial)? {
                let serial = serial_of(cam)?;
                console.line(&line::flipping_image(&serial));
                cam.set("ReverseX", NodeValue::Bool(true))?;
                cam.set("ReverseY", NodeValue::Bool(true))?;
            }
        }
    }

    // 7. The binning the frame rate needs.
    cam.set("BinningHorizontal", NodeValue::Int(settings.binning))?;
    cam.set("BinningVertical", NodeValue::Int(settings.binning))?;

    // 8-9. Fixed exposure for synchronization, automatic gain.
    cam.set("ExposureAuto", NodeValue::from("Off"))?;
    cam.set("ExposureTime", node_argument(&settings.exposure_time, true))?;
    cam.set("GainAuto", NodeValue::from("Continuous"))?;

    // 10. Jumbo packets and the inter-packet delay.
    cam.set("GevSCPSPacketSize", NodeValue::Int(JUMBO_PACKET_SIZE))?;
    cam.set("GevSCPD", NodeValue::Int(PACKET_DELAY))?;

    let line0 = gpio_line(settings, "line0")?;
    let line2 = gpio_line(settings, "line2")?;
    let line3 = gpio_line(settings, "line3")?;

    // 11. line2: 3.3 V output.
    if py_eq_str(line2, "3V3_Enable") {
        cam.set("LineSelector", NodeValue::from("Line2"))?;
        cam.set("LineMode", NodeValue::from("Output"))?;
    } else if !py_eq_str(line2, "Off") {
        console.line(&line::invalid_line_setting(2, &py_str(line2)));
    }

    // 12. Chunk data.
    if settings.chunk_data.is_truthy() {
        cam.set("ChunkModeActive", NodeValue::Bool(true))?;
        for chunk_var in chunk_variables(&settings.chunk_data)? {
            cam.set("ChunkSelector", node_argument(&chunk_var, false))?;
            cam.set("ChunkEnable", NodeValue::Bool(true))?;
        }
    }

    if params.triggering {
        // 13. Action masks.
        cam.set("ActionDeviceKey", NodeValue::Int(0))?;
        cam.set("ActionGroupKey", NodeValue::Int(1))?;
        cam.set("ActionGroupMask", NodeValue::Int(1))?;

        // 14. line0: hardware trigger per frame, or the scheduled action
        //     command as the acquisition start.
        if py_eq_str(line0, "ArduinoTrigger") {
            cam.set("TriggerMode", NodeValue::from("Off"))?;
            cam.set("TriggerSelector", NodeValue::from("FrameStart"))?;
            cam.set("TriggerSource", NodeValue::from("Line0"))?;
            cam.set("TriggerActivation", NodeValue::from("RisingEdge"))?;
            cam.set("TriggerOverlap", NodeValue::from("ReadOut"))?;
            cam.set("TriggerMode", NodeValue::from("On"))?;
        } else {
            if !py_eq_str(line0, "Off") {
                console.line(&line::invalid_line_setting(0, &py_str(line0)));
            }
            cam.set("TriggerMode", NodeValue::from("Off"))?;
            cam.set("TriggerSelector", NodeValue::from("AcquisitionStart"))?;
            cam.set("TriggerSource", NodeValue::from("Action0"))?;
            cam.set("TriggerMode", NodeValue::from("On"))?;
        }

        // 15. line3: serial input.
        if py_eq_str(line3, "SerialOn") {
            cam.set("SerialPortSelector", NodeValue::from("SerialPort0"))?;
            cam.set("SerialPortSource", NodeValue::from("Line3"))?;
            cam.set("SerialPortBaudRate", NodeValue::from("Baud115200"))?;
            cam.set("SerialPortDataBits", NodeValue::Int(8))?;
            cam.set("SerialPortStopBits", NodeValue::from("Bits1"))?;
            cam.set("SerialPortParity", NodeValue::from("None"))?;
        } else if !py_eq_str(line3, "Off") {
            console.line(&line::invalid_line_setting(3, &py_str(line3)));
        }
    }

    Ok(InitOutcome {
        serial,
        width_max: width_max.as_int().unwrap_or(0),
        height_max: height_max.as_int().unwrap_or(0),
        binning: settings.binning,
    })
}

/// `list(executor.map(lambda c: init_camera(c, **config_params), self.cams))`
/// with `max_workers=len(self.cams)`: every camera on its own thread, all of
/// them joined, results in submission order.
///
/// `None` is a camera whose pointer is invalid; it fails as `Init()` would.
fn init_all<C: RawCamera>(
    cams: &mut [Option<SimpleCam<C>>],
    params: &InitParams<'_>,
    console: &dyn Console,
) -> Vec<Result<InitOutcome, InitFailure>> {
    let run = |slot: &mut Option<SimpleCam<C>>| match slot {
        Some(cam) => init_camera(cam, params, console),
        None => Err(InitFailure::Spin(invalid_camera_pointer())),
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = cams
            .iter_mut()
            .enumerate()
            .map(|(index, slot)| {
                let run = &run;
                let spawned = std::thread::Builder::new()
                    .name(format!("init-cam-{index}"))
                    .spawn_scoped(scope, move || run(slot));
                (index, spawned)
            })
            .collect();
        workers
            .into_iter()
            .map(|(index, spawned)| match spawned {
                Ok(handle) => match handle.join() {
                    Ok(result) => result,
                    Err(panic) => std::panic::resume_unwind(panic),
                },
                Err(error) => Err(InitFailure::Spin(SpinError::spinnaker(
                    SpinErrorCode::RESOURCE_EXHAUSTED,
                    format!("could not start the init thread of camera {index}: {error}"),
                ))),
            })
            .collect()
    })
}

// ---------------------------------------------------------------------------
// Capacity check
// ---------------------------------------------------------------------------

/// The frame rate the capacity check charges for the YAML `frame_rate`.
fn demand_fps(settings: &AcquisitionSettings) -> f64 {
    match settings.frame_rate_f64() {
        Some(fps) if fps.is_finite() && fps > 0.0 => fps,
        other => {
            tracing::warn!(
                target: "mct::rust_only",
                condition = "frame_rate_not_a_positive_number",
                "frame_rate {other:?} is not a positive number; the capacity check assumes \
                 {FALLBACK_DEMAND_FPS} fps per camera"
            );
            FALLBACK_DEMAND_FPS
        }
    }
}

/// An extra sentence for a refusal on a host whose CPU capacity was never
/// measured: without it the plan's message reads as if the rig were too big.
fn unmeasured_hint(host: &Host) -> Option<String> {
    let on_cpu = matches!(host.encoder, EncoderSetting::Auto | EncoderSetting::Cpu);
    let unmeasured = on_cpu && host.cpu.for_codec(host.codec) <= 0.0;
    unmeasured.then(|| {
        format!(
            "This host has no measured CPU encode capacity for codec {codec}: set \
             encoder.cpu_capacity_fps.{codec} in the host config.",
            codec = host.codec.as_str()
        )
    })
}

/// The encoder demand of the initialized cameras (plan §6.4): the YAML frame
/// rate and the geometry `init_camera` already read.
fn encoder_rig(outcomes: &[InitOutcome], fps: f64) -> EncoderRig {
    EncoderRig {
        cameras: outcomes
            .iter()
            .map(|outcome| CameraDemand {
                serial: outcome.serial.clone(),
                fps,
                width: outcome.width(),
                height: outcome.height(),
            })
            .collect(),
    }
}

/// Release the cameras after a capacity refusal: `DeInit`, then drop the
/// handle. Failures are logged and do not stop the release of the others.
fn release_cameras<C: RawCamera>(cams: &mut Vec<SimpleCam<C>>) {
    for mut cam in cams.drain(..) {
        if let Some(raw) = cam.raw_mut() {
            if let Err(error) = raw.deinit() {
                tracing::warn!(
                    target: "mct::rust_only",
                    condition = "deinit_after_capacity_refusal_failed",
                    "DeInit failed while releasing a camera after a capacity refusal: {error}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// configure_cameras
// ---------------------------------------------------------------------------

/// `FlirRecorder.configure_cameras(config_file, num_cams, trigger)` with
/// `self.excluded_serials == excluded`. See the module docs for the order and
/// the state a failure leaves.
///
/// Blocking: it sleeps [`PTP_SETTLE`] through [`Clock::sleep`] when PTP has to
/// be enabled, and runs one thread per camera during `init_camera`. The
/// server calls it from a blocking thread while holding its control lock.
///
/// # Errors
///
/// [`ConfigureError`]: the Python exception of the failing statement, or a
/// Rust-only refusal ([`ConfigureError::is_rust_only`]).
pub fn configure_cameras<S: SpinApi>(
    spin: &S,
    rig: &mut RigState<S>,
    request: &ConfigureRequest,
    excluded: &BTreeSet<String>,
    ctx: &ConfigureContext<'_>,
) -> Result<(), ConfigureError> {
    if let Some(message) = ctx.needs_restart.refusal_message() {
        return Err(ConfigureError::NeedsRestart(message));
    }

    // capture-system#148: the request is validated before the status changes.
    // A missing or unparsable YAML, or a missing `num_cams`, fails here with
    // the status, `config_file` and the previous config untouched (Python's
    // original order set "Configuring" first and stranded it there).
    // `if config_file:` is false for None and for "".
    let config_file = request.config_file.clone().filter(|path| !path.as_os_str().is_empty());
    let loaded = match &config_file {
        Some(path) => {
            let excluded: Vec<&str> = excluded.iter().map(String::as_str).collect();
            Loaded::Config(CameraConfig::load_file(path, &excluded)?)
        }
        None => Loaded::Count(request.num_cams.ok_or(ConfigError::NumCamsRequired)?),
    };

    // B-6
    ctx.status.set(EngineStatus::Configuring);
    // Any failure from here on leaves a non-busy status: Idle if cameras
    // stayed configured, Uninitialized otherwise (also on a panic).
    let mut rollback = StatusRollbackGuard::new(ctx.status);
    let result = configure_validated(spin, rig, request, loaded, ctx);
    match &result {
        Ok(()) => rollback.disarm(),
        Err(_) if !rig.cameras.is_empty() => rollback.set_fallback(EngineStatus::Idle),
        Err(_) => {}
    }
    result
}

/// What the validated request asks for (B-7).
enum Loaded {
    Config(CameraConfig),
    Count(u32),
}

/// [`configure_cameras`] from B-6 on, with the request already validated.
fn configure_validated<S: SpinApi>(
    spin: &S,
    rig: &mut RigState<S>,
    request: &ConfigureRequest,
    loaded: Loaded,
    ctx: &ConfigureContext<'_>,
) -> Result<(), ConfigureError> {
    let console = ctx.console;
    rig.config_file.clone_from(&request.config_file);
    let mut interfaces = spin.interfaces()?;

    // B-7
    let requested = match loaded {
        Loaded::Config(config) => {
            let requested = RequestedCameras::Ids(config.requested_cameras());
            rig.camera_config = Some(config);
            requested
        }
        Loaded::Count(num_cams) => {
            rig.camera_config = Some(CameraConfig::no_config());
            RequestedCameras::Count(num_cams)
        }
    };
    console.line(&format!("Requested cameras: {}", requested.py_repr()));

    // B-8: the first interface that has requested cameras; the last one if
    // none has.
    let mut current: Option<(usize, Option<SelectedCameras>)> = None;
    for (index, interface) in interfaces.iter_mut().enumerate() {
        let selected = select_interface(interface, &requested, console)?;
        let matched = selected.is_some();
        current = Some((index, selected));
        if matched {
            break;
        }
    }

    // B-9
    let Some((iface_index, selected)) = current else {
        // The loop variables were never bound (CPython 3.10 wording).
        return Err(ConfigureError::UnboundLocal(
            "local variable 'i' referenced before assignment".to_owned(),
        ));
    };
    let in_use = interfaces[iface_index].is_in_use()?;
    console.line(&format!(
        "Using interface {iface_index} with {} cameras. In use: {}",
        selected.as_ref().map_or_else(|| "None".to_owned(), SelectedCameras::py_repr),
        py_bool(in_use)
    ));
    // iface_list.Clear(): the other interface handles are released.
    let interface = interfaces.swap_remove(iface_index);
    drop(interfaces);
    rig.iface_index = Some(iface_index);
    rig.iface_cameras.clone_from(&selected);
    rig.trigger = request.trigger;
    let interface = rig.iface.insert(interface);

    // B-10
    write_interface_int(interface, "GevActionDeviceKey", 0)?;
    write_interface_int(interface, "GevActionGroupKey", 1)?;
    write_interface_int(interface, "GevActionGroupMask", 1)?;

    // B-11: one simple_pyspin.Camera per selected camera, each with its own
    // system-wide discovery.
    let mut constructed: Vec<Option<SimpleCam<S::Camera>>> = match &selected {
        Some(SelectedCameras::Count(count)) => {
            let mut cams = Vec::with_capacity(*count as usize);
            for index in 0..*count as usize {
                let raw = spin.camera_by_index(Discover::PYSPIN_SYSTEM, index)?.ok_or_else(|| {
                    SpinError::spinnaker(
                        SpinErrorCode::INVALID_PARAMETER,
                        format!("Index {index} is out of range."),
                    )
                })?;
                cams.push(Some(SimpleCam::new(raw)));
            }
            cams
        }
        Some(SelectedCameras::Serials(serials)) => {
            let mut cams = Vec::with_capacity(serials.len());
            for serial in serials {
                let raw = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, serial)?;
                cams.push(raw.map(SimpleCam::new));
            }
            cams
        }
        // `[Camera(i, lock=True) for i in None]` (K28).
        None => return Err(ConfigureError::Type("'NoneType' object is not iterable".to_owned())),
    };
    // `self.cams = [...]`: the previous handles are released (no DeInit).
    rig.cams.clear();
    rig.cameras.clear();

    // B-11: the config parse.
    let camera_config = rig.camera_config.as_ref().unwrap_or_else(|| unreachable!("set in B-7"));
    if camera_config.is_configured() {
        console.line(&py_repr(camera_config.value()));
    }
    let settings = match camera_config.settings() {
        Ok(settings) => settings,
        Err(error) => {
            rig.cams = constructed.into_iter().flatten().collect();
            return Err(error.into());
        }
    };
    if camera_config.is_configured() && settings.chunk_data.is_truthy() {
        console.line(&format!(
            "Extracting the following variables from chunk data: {}",
            py_repr(&settings.chunk_data)
        ));
    }
    rig.settings = Some(settings.clone());

    // B-12
    if constructed.is_empty() {
        // ThreadPoolExecutor(max_workers=0)
        return Err(ConfigureError::Value("max_workers must be greater than 0".to_owned()));
    }
    let params = InitParams { triggering: request.trigger, settings: &settings };
    let results = init_all(&mut constructed, &params, console);
    rig.cams = constructed.into_iter().flatten().collect();
    let mut outcomes = Vec::with_capacity(results.len());
    for result in results {
        match result {
            Ok(outcome) => outcomes.push(outcome),
            Err(failure) => {
                report_init_failure(ctx.diagnostics, &failure);
                return Err(failure.into());
            }
        }
    }

    // Rust-only: the encoder capacity check (plan §6.4), with the geometry
    // init_camera already read and before the PTP step.
    let fps = demand_fps(&settings);
    let assignment = match capacity::check(&encoder_rig(&outcomes, fps), ctx.encoder_host) {
        Ok(assignment) => assignment,
        Err(error) => {
            release_cameras(&mut rig.cams);
            let hint = match &error {
                CapacityError::Exceeded { .. } => unmeasured_hint(ctx.encoder_host),
                CapacityError::NvencUnavailable { .. } | CapacityError::VaapiUnavailable { .. } => None,
            };
            return Err(ConfigureError::Capacity { error, hint });
        }
    };

    // B-14: synchronize_cameras. Every camera is read (no short circuit).
    let mut ptp_enabled = Vec::with_capacity(rig.cams.len());
    for cam in &rig.cams {
        ptp_enabled.push(node_truthy(&cam.get(PTP_NODE)?));
    }
    if !ptp_enabled.iter().all(|enabled| *enabled) {
        ctx.status.set(EngineStatus::Synchronizing);
        console.line(&line::cameras_not_synchronized());
        for cam in &mut rig.cams {
            cam.set(PTP_NODE, NodeValue::Bool(true))?;
        }
        ctx.clock.sleep(PTP_SETTLE);
    }
    ctx.status.set(EngineStatus::Synchronized);

    // `self.cams.sort(key=lambda x: x.DeviceSerialNumber)`: one read per
    // camera, then a stable sort on the strings. A failing read leaves the
    // order as it was.
    let mut keys = Vec::with_capacity(rig.cams.len());
    for cam in &rig.cams {
        keys.push(node_text(&cam.get(SERIAL_NODE)?));
    }
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|a, b| keys[*a].cmp(&keys[*b]));
    let mut unsorted: Vec<Option<(SimpleCam<S::Camera>, InitOutcome)>> =
        rig.cams.drain(..).zip(outcomes).map(Some).collect();
    let mut outcomes = Vec::with_capacity(order.len());
    for at in order {
        let (cam, outcome) = unsorted[at].take().unwrap_or_else(|| unreachable!("a permutation"));
        rig.cams.push(cam);
        outcomes.push(outcome);
    }

    // The pixel format of each camera.
    let mut pixel_formats = Vec::with_capacity(rig.cams.len());
    for cam in &rig.cams {
        pixel_formats.push(node_text(&cam.get("PixelFormat")?));
    }
    let unrecognized: Vec<&String> =
        pixel_formats.iter().filter(|symbol| RawPixelFormat::parse(symbol).is_none()).collect();
    if !unrecognized.is_empty() {
        return Err(ConfigureError::Assertion(format!(
            "Unrecognized pixel format(s): {}",
            py_str_list_repr(&unrecognized)
        )));
    }

    // Rust-only: what the lanes need, and the synchronous pre-fault (X9).
    let mut cameras = Vec::with_capacity(rig.cams.len());
    for (outcome, symbol) in outcomes.into_iter().zip(&pixel_formats) {
        let pixel_format =
            RawPixelFormat::parse(symbol).unwrap_or_else(|| unreachable!("checked above"));
        let geometry =
            CameraGeometry { width: outcome.width(), height: outcome.height(), pixel_format };
        buffers::prefault(&geometry);
        // A camera the assignment does not list is a CPU lane (the rule of
        // `capacity::verify`).
        let lane = assignment.lane(&outcome.serial).cloned().unwrap_or_else(|| LaneAssignment {
            serial: outcome.serial.clone(),
            encoder: LaneEncoder::Cpu,
            codec: ctx.encoder_host.codec,
        });
        cameras.push(ConfiguredCamera { serial: outcome.serial, geometry, demand_fps: fps, lane });
    }
    rig.cameras = cameras;

    ctx.status.set(EngineStatus::Idle);
    Ok(())
}

/// The `except Exception as init_err` body of B-12: classify the failure and,
/// if it classifies, fire it once with serial `"?"` and `str(init_err)` in
/// `details.spinnaker_error`. Unclassified failures fire nothing (the backend
/// then broadcasts its generic `reconfigure_failed` envelope).
fn report_init_failure(diagnostics: &DiagnosticsOnce, failure: &InitFailure) {
    if let Some(diagnostic) = errors::configure_init_failure(&failure.to_string()) {
        diagnostics.fire(UNKNOWN_SERIAL, diagnostic);
    }
}

#[cfg(test)]
mod tests {
    //! Configure against the Python oracle's goldens (`fixtures/engine/*`,
    //! recorded from O on `fake_pyspin` by `oracle/gen_engine.py`), plus
    //! behaviour tests of the Rust-only parts.
    //!
    //! For every scenario with a `configure` step, [`configure_cameras`] runs
    //! on a [`ScriptedRig`] built from the scenario the oracle ran, and these
    //! must equal the oracle's:
    //!
    //! * the outcome: return, or the exception type and `str(e)`;
    //! * the status sequence and the requested waits (the PTP 10 s);
    //! * each camera's configure-phase node-op sub-log
    //!   (`nodeops/<serial>.cst.jsonl`), and the system and interface entries
    //!   of `nodeops/global.jsonl`, discovery events included;
    //! * the camera order and geometry a following `camera_status` returned.
    //!
    //! The Appendix D.9 partial order is checked on the Rust global log.
    //!
    //! The Rust log differs from Python's where the frozen `spin-api` traits
    //! differ from PySpin (see `crate::scripted`); [`rust_camera_log`] and
    //! [`rust_shared_log`] apply exactly those differences and nothing else,
    //! and [`check_selection_reads`] pins what was removed.

    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use chrono::NaiveDateTime;
    use encoder::capacity::CpuCapacity;
    use encoder::sink::Codec;
    use parking_lot::Mutex;
    use serde_json::{json, Value};

    use super::*;
    use crate::clock::SystemClock;
    use crate::console::CaptureConsole;
    use crate::engine_handle::{BusEvent, DiagLevel, RecordingStatusBus};
    use crate::scripted::{
        diff_oracle_log, OpEntry, OpLog, RigOptions, RigSpec, Scenario, ScriptedCamera,
        ScriptedRig, ScriptedSpin,
    };

    const PHASE: &str = "configure#0";

    // ----- harness -----

    /// A clock whose `sleep` records the request (and the node-op log length
    /// at that moment) instead of waiting.
    struct RecordingClock {
        log: OpLog,
        sleeps: Mutex<Vec<(Duration, usize)>>,
    }

    impl Clock for RecordingClock {
        fn monotonic(&self) -> Duration {
            SystemClock.monotonic()
        }
        fn utc_now(&self) -> NaiveDateTime {
            SystemClock.utc_now()
        }
        fn local_now(&self) -> NaiveDateTime {
            SystemClock.local_now()
        }
        fn sleep(&self, duration: Duration) {
            self.sleeps.lock().push((duration, self.log.len()));
        }
    }

    type LineHook = Box<dyn Fn(&str) + Send + Sync>;

    /// A capturing console that can act on a line (scripted interventions at
    /// a known point of the configure).
    struct HookConsole {
        lines: CaptureConsole,
        hook: Option<LineHook>,
    }

    impl Console for HookConsole {
        fn line(&self, text: &str) {
            self.lines.line(text);
            if let Some(hook) = &self.hook {
                hook(text);
            }
        }
    }

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
    }

    fn read_json(path: &Path) -> Value {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn read_jsonl(path: &Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("jsonl"))
            .collect()
    }

    /// A host that passes the capacity check for every scripted rig.
    fn roomy_host() -> Host {
        Host {
            encoder: EncoderSetting::Cpu,
            codec: Codec::H265,
            nvenc: None,
            vaapi_fps: None,
            cpu: CpuCapacity { h265: 10_000.0, h264: 10_000.0, mp4v: 10_000.0 },
            headroom: 1.3,
        }
    }

    struct Harness {
        rig: ScriptedRig,
        spin: ScriptedSpin,
        /// `simple_pyspin.list_cameras()` of the constructor: never cleared.
        _listed: Vec<ScriptedCamera>,
        state: RigState<ScriptedSpin>,
        bus: Arc<RecordingStatusBus>,
        console: Arc<HookConsole>,
        status: StatusReporter,
        diagnostics: DiagnosticsOnce,
        clock: RecordingClock,
        needs_restart: NeedsRestart,
        host: Host,
    }

    impl Harness {
        /// The recorder's constructor (B-1) on a scripted rig: `GetInstance`,
        /// one system discovery, status `Uninitialized`.
        fn new(spec: &RigSpec, hook: Option<fn(&ScriptedRig, &str)>) -> Self {
            let rig = ScriptedRig::with_options(spec, &RigOptions::unpaced()).expect("rig");
            rig.oplog().set_phase("construct");
            let spin = rig.system();
            let listed = spin.cameras(Discover::PYSPIN_SYSTEM).expect("constructor discovery");
            let bus = Arc::new(RecordingStatusBus::new());
            let hook = hook.map(|hook| {
                let rig = rig.clone();
                Box::new(move |text: &str| hook(&rig, text)) as LineHook
            });
            let console = Arc::new(HookConsole { lines: CaptureConsole::new(), hook });
            let status = StatusReporter::new(bus.clone(), console.clone());
            let diagnostics = DiagnosticsOnce::new(bus.clone(), console.clone());
            let clock = RecordingClock { log: rig.oplog(), sleeps: Mutex::new(Vec::new()) };
            Self {
                rig,
                spin,
                _listed: listed,
                state: RigState::new(),
                bus,
                console,
                status,
                diagnostics,
                clock,
                needs_restart: NeedsRestart::new(),
                host: roomy_host(),
            }
        }

        fn configure(
            &mut self,
            request: &ConfigureRequest,
            excluded: &BTreeSet<String>,
        ) -> Result<(), ConfigureError> {
            self.rig.oplog().set_phase(PHASE);
            let ctx = ConfigureContext {
                status: &self.status,
                diagnostics: &self.diagnostics,
                console: &*self.console,
                clock: &self.clock,
                encoder_host: &self.host,
                needs_restart: &self.needs_restart,
            };
            configure_cameras(&self.spin, &mut self.state, request, excluded, &ctx)
        }

        /// The configure-phase entries of the Rust node-op log.
        fn log(&self) -> Vec<OpEntry> {
            self.rig.oplog().snapshot().into_iter().filter(|e| &*e.phase == PHASE).collect()
        }

        fn lines(&self) -> Vec<String> {
            self.console.lines.lines()
        }

        fn diagnostics_published(&self) -> Vec<crate::engine_handle::DiagnosticEnvelope> {
            self.bus
                .events()
                .into_iter()
                .filter_map(|event| match event {
                    BusEvent::Diagnostic(envelope) => Some(envelope),
                    BusEvent::Status(_) => None,
                })
                .collect()
        }
    }

    // ----- the documented log differences -----

    fn is_lookup(entry: &OpEntry) -> bool {
        entry.op == "GetNode" && entry.is_successful_lookup()
    }

    /// The read by which `select_interface` identifies an interface-list
    /// handle (module docs, first difference).
    fn is_selection_read(entry: &OpEntry) -> bool {
        entry.map == Some("tl_device") && entry.node.as_deref() == Some(SERIAL_NODE)
    }

    /// Sequence number of the first interface action-key write: everything a
    /// camera logs before it belongs to `select_interface`.
    fn selection_end(log: &[OpEntry]) -> u64 {
        log.iter()
            .find(|e| e.op == "write" && e.node.as_deref() == Some("GevActionDeviceKey"))
            .map_or(u64::MAX, |e| e.seq)
    }

    /// One camera's configure sub-log in the oracle's terms:
    ///
    /// * node lookups Python makes through cached or QuickSpin pointers are
    ///   dropped;
    /// * the `GetByIndex` of an interface-list handle followed by `IsValid`
    ///   is Python's `GetBySerial(serial)` on that list; a handle that was
    ///   not asked about (a camera outside the config) leaves nothing, as in
    ///   Python, and neither does the identifying read.
    fn rust_camera_log(log: &[OpEntry], serial: &str) -> Vec<Value> {
        let scope = format!("cam:{serial}");
        let end = selection_end(log);
        let mine: Vec<&OpEntry> = log
            .iter()
            .filter(|e| *e.scope == *scope && !is_lookup(e) && !is_selection_read(e))
            .collect();
        let mut out = Vec::new();
        for (at, entry) in mine.iter().enumerate() {
            if entry.op == "GetByIndex" && entry.error.is_none() && entry.seq < end {
                if mine.get(at + 1).is_some_and(|next| next.op == "IsValid") {
                    let mut value = entry.to_json();
                    value["op"] = json!("GetBySerial");
                    value["args"] = json!({ "serial": serial });
                    out.push(value);
                }
                continue;
            }
            out.push(entry.to_json());
        }
        out
    }

    /// The system and interface entries in the oracle's terms: lookups
    /// dropped.
    fn rust_shared_log(log: &[OpEntry]) -> Vec<Value> {
        log.iter()
            .filter(|e| !e.scope.starts_with("cam:") && !is_lookup(e))
            .map(OpEntry::to_json)
            .collect()
    }

    /// The oracle's system and interface entries, without what has no Rust
    /// call: `Clear` of a list (a `Vec` is dropped) and the `GetBySerial` of
    /// a serial that the interface list does not hold (Rust compares serials
    /// it already read).
    fn oracle_shared_log(global: &[Value]) -> Vec<Value> {
        global
            .iter()
            .filter(|e| e["phase"] == PHASE && !e["scope"].as_str().unwrap().starts_with("cam:"))
            .filter(|e| e["op"] != "Clear")
            .filter(|e| !(e["op"] == "GetBySerial" && e["value"] == false))
            .cloned()
            .collect()
    }

    /// Pin the Rust-only selection entries: with a camera list requested,
    /// every interface camera has exactly one list handle and one identifying
    /// read per interface discovery, all before the action-key writes, and no
    /// transport-layer read exists anywhere else.
    fn check_selection_reads(log: &[OpEntry], serials: &[String], by_ids: bool) -> Result<(), String> {
        let end = selection_end(log);
        let discoveries = log.iter().filter(|e| e.scope.starts_with("iface:") && e.op == "discover").count();
        for serial in serials {
            let scope = format!("cam:{serial}");
            let mine: Vec<&OpEntry> = log.iter().filter(|e| *e.scope == *scope).collect();
            let handles = mine.iter().filter(|e| e.op == "GetByIndex" && e.seq < end).count();
            let reads: Vec<&&OpEntry> = mine.iter().filter(|e| is_selection_read(e) && !is_lookup(e)).collect();
            if handles != discoveries {
                return Err(format!("{serial}: {handles} interface-list handles for {discoveries} discoveries"));
            }
            let want_reads = if by_ids { discoveries } else { 0 };
            if reads.len() != want_reads || reads.iter().any(|e| e.op != "read" || e.seq >= end) {
                return Err(format!("{serial}: unexpected identifying reads: {reads:?}"));
            }
            if mine.iter().any(|e| e.map.is_some_and(|m| m != "camera") && !is_selection_read(e)) {
                return Err(format!("{serial}: a transport-layer access outside the selection"));
            }
        }
        Ok(())
    }

    // ----- Appendix D.9, configure part -----

    fn check_partial_order(log: &[OpEntry], sleep_marks: &[usize], n_cams: usize) -> Result<(), String> {
        let seqs = |pred: &dyn Fn(&OpEntry) -> bool| -> Vec<u64> {
            log.iter().filter(|e| pred(e)).map(|e| e.seq).collect()
        };
        let before = |what: &str, earlier: &[u64], later: &[u64]| -> Result<(), String> {
            match (earlier.iter().max(), later.iter().min()) {
                (Some(a), Some(b)) if a >= b => Err(format!("D.9 violated: {what} ({a} >= {b})")),
                _ => Ok(()),
            }
        };
        let cam = |e: &OpEntry| e.scope.starts_with("cam:");
        let node = |e: &OpEntry, name: &str| e.node.as_deref() == Some(name);

        // 1.1
        let get_interfaces = seqs(&|e| e.op == "GetInterfaces");
        let select = seqs(&|e| e.scope.starts_with("iface:") && matches!(e.op, "UpdateCameras" | "discover"));
        let action_keys = seqs(&|e| e.map == Some("tl_interface") && e.op == "write");
        let system_discover = seqs(&|e| &*e.scope == "system" && e.op == "discover");
        let end = selection_end(log);
        let constructions =
            seqs(&|e| cam(e) && matches!(e.op, "GetBySerial" | "GetByIndex") && e.seq > end);
        let inits = seqs(&|e| e.op == "Init");
        if get_interfaces.len() != 1 {
            return Err(format!("{} GetInterfaces calls", get_interfaces.len()));
        }
        before("GetInterfaces < select", &get_interfaces, &select)?;
        before("select < interface action keys", &select, &action_keys)?;
        before("interface action keys < system discovery", &action_keys, &system_discover)?;
        before("camera construction < Init", &constructions, &inits)?;
        if system_discover.len() != n_cams || constructions.len() != n_cams {
            return Err(format!(
                "{} system discoveries and {} handles for {n_cams} Camera() constructions",
                system_discover.len(),
                constructions.len()
            ));
        }
        // One discovery immediately before each construction, in submission order.
        for (discover, handle) in system_discover.iter().zip(&constructions) {
            if *handle != discover + 1 {
                return Err(format!("construction at {handle} does not follow its discovery at {discover}"));
            }
        }

        // 1.2
        let ptp_reads = seqs(&|e| cam(e) && node(e, PTP_NODE) && e.op == "read");
        let ptp_writes = seqs(&|e| cam(e) && node(e, PTP_NODE) && e.op == "write");
        let ptp_first = seqs(&|e| cam(e) && node(e, PTP_NODE));
        let pixel_formats = seqs(&|e| cam(e) && node(e, "PixelFormat"));
        // The init scripts are what the per-camera worker threads logged;
        // everything else runs on the thread that called GetInterfaces.
        let driver = log.iter().find(|e| e.op == "GetInterfaces").map(|e| e.thread);
        let scripts = seqs(&|e| cam(e) && Some(e.thread) != driver);
        let script_inits = seqs(&|e| e.op == "Init" && Some(e.thread) != driver);
        if script_inits != inits {
            return Err("an Init ran outside an init_camera worker".to_owned());
        }
        if seqs(&|e| node(e, PTP_NODE) || node(e, "PixelFormat")).iter().any(|s| scripts.contains(s)) {
            return Err("an init_camera worker touched GevIEEE1588 or PixelFormat".to_owned());
        }
        before("camera construction < init scripts", &constructions, &scripts)?;
        before("init scripts < GevIEEE1588 accesses", &scripts, &ptp_first)?;
        before("GevIEEE1588 reads < writes", &ptp_reads, &ptp_writes)?;
        before("GevIEEE1588 writes < PixelFormat reads", &ptp_writes, &pixel_formats)?;
        before("GevIEEE1588 reads < PixelFormat reads", &ptp_reads, &pixel_formats)?;
        if ptp_writes.is_empty() != sleep_marks.is_empty() {
            return Err("the PTP sleep and the GevIEEE1588 writes do not go together".to_owned());
        }
        for mark in sleep_marks {
            let mark = *mark as u64;
            // `mark` is the log length at the sleep: entries before it have seq < mark.
            if ptp_writes.iter().any(|w| *w >= mark) || pixel_formats.iter().any(|p| *p < mark) {
                return Err("the PTP sleep is not between the writes and the PixelFormat reads".to_owned());
            }
        }
        Ok(())
    }

    // ----- the configure matrix against the oracle -----

    /// The `config:` block of a scenario YAML as a standalone document, text
    /// for text (the mapping the oracle's harness wrote to the config file).
    fn config_block(scenario_yaml: &str) -> Option<String> {
        let mut lines = scenario_yaml.lines().skip_while(|l| l.trim_end() != "config:").skip(1).peekable();
        lines.peek()?;
        let mut out = String::new();
        for line in lines {
            if !line.is_empty() && !line.starts_with(' ') {
                break;
            }
            out.push_str(line.strip_prefix("  ").unwrap_or(line));
            out.push('\n');
        }
        Some(out)
    }

    struct ScenarioRun {
        harness: Harness,
        result: Result<(), ConfigureError>,
        requested_by_ids: bool,
        _config_dir: tempfile::TempDir,
    }

    fn run_scenario(name: &str) -> ScenarioRun {
        let dir = fixtures().join("engine").join(name);
        let document = read_json(&dir.join("scenario.json"));
        let scenario = Scenario::from_json(document.clone()).expect("scenario");
        let step = &document["steps"][0];
        assert_eq!(step["op"], "configure", "{name}: configure is the first step");

        let config_dir = tempfile::tempdir().expect("tempdir");
        let scenario_yaml = fixtures().join("scenarios").join(format!("{name}.yaml"));
        let mut request = ConfigureRequest::default();
        if let Some(file) = document.get("config_file").and_then(Value::as_str) {
            request.config_file = Some(fixtures().join("scenarios").join(file));
        } else if let Some(num_cams) = document.get("num_cams").and_then(Value::as_u64) {
            request.num_cams = Some(u32::try_from(num_cams).unwrap());
        } else {
            let text = std::fs::read_to_string(&scenario_yaml).expect("scenario yaml");
            let block = config_block(&text).unwrap_or_else(|| panic!("{name}: no config block"));
            // The block is the config the oracle ran: same camera keys.
            let loaded = CameraConfig::load_bytes::<&str>(block.as_bytes(), &[]).expect("config block");
            let mut keys: Vec<String> =
                document["config"]["camera-info"].as_object().unwrap().keys().cloned().collect();
            keys.sort();
            let mut loaded_keys = loaded.requested_serials();
            loaded_keys.sort();
            assert_eq!(loaded_keys, keys, "{name}: config block");
            let path = config_dir.path().join("config.yaml");
            std::fs::write(&path, block).unwrap();
            request.config_file = Some(path);
        }
        if let Some(trigger) = step.get("trigger").and_then(Value::as_bool) {
            request.trigger = trigger;
        }
        let excluded: BTreeSet<String> = step
            .get("excluded_serials")
            .and_then(Value::as_array)
            .map(|list| list.iter().map(|s| s.as_str().unwrap().to_owned()).collect())
            .unwrap_or_default();

        let mut harness = Harness::new(&scenario.rig, None);
        let result = harness.configure(&request, &excluded);
        let requested_by_ids = request.config_file.is_some();
        ScenarioRun { harness, result, requested_by_ids, _config_dir: config_dir }
    }

    /// Compare one scenario; returns the number of oracle node-op entries
    /// that were matched.
    fn compare_with_oracle(name: &str) -> Result<usize, String> {
        let dir = fixtures().join("engine").join(name);
        let run = run_scenario(name);
        let harness = &run.harness;
        let step = &read_json(&dir.join("steps.json"))[0];

        // Outcome.
        match (&run.result, step.get("raised")) {
            (Ok(()), None) => {}
            (Err(error), Some(raised)) => {
                if raised["type"] != error.exception_type() || raised["message"] != error.to_string() {
                    return Err(format!(
                        "raised {}({:?}), the oracle raised {raised}",
                        error.exception_type(),
                        error.to_string()
                    ));
                }
            }
            (Ok(()), Some(raised)) => return Err(format!("returned, the oracle raised {raised}")),
            (Err(error), None) => return Err(format!("raised {error:?}, the oracle returned")),
        }

        // Waits (the oracle's harness records them on a return only).
        let sleeps = harness.clock.sleeps.lock().clone();
        if let Some(waits) = step.get("waits_requested_s") {
            let got: Vec<Value> = sleeps.iter().map(|(d, _)| json!(d.as_secs())).collect();
            if waits.as_array() != Some(&got) {
                return Err(format!("waits {got:?}, the oracle requested {waits}"));
            }
        }

        // Statuses: the oracle's list covers the whole scenario; configure's
        // are its beginning, and what follows is another step's.
        let oracle_statuses: Vec<String> = read_json(&dir.join("status.json"))
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["kind"] == "status")
            .map(|e| e["status"].as_str().unwrap().to_owned())
            .collect();
        let mut statuses = harness.bus.statuses();
        // capture-system#148: a failed configure that left a busy status
        // publishes one rollback status the (pre-fix) oracle does not have.
        if run.result.is_err() {
            strip_rollback(&mut statuses)?;
        }
        let n = statuses.len();
        if oracle_statuses.len() < n || oracle_statuses[..n] != statuses[..] {
            return Err(format!("statuses {statuses:?}, the oracle published {oracle_statuses:?}"));
        }
        if let Some(next) = oracle_statuses.get(n) {
            if ["Configuring", "Synchronizing", "Synchronized", "Idle"].contains(&next.as_str()) {
                return Err(format!("the oracle's configure also published {next}"));
            }
        }
        if run.result.is_ok() {
            let ptp_was_off = !sleeps.is_empty();
            let want: Vec<&str> = std::iter::once("Uninitialized")
                .chain(EngineStatus::configure_sequence(ptp_was_off).into_iter().map(EngineStatus::as_str))
                .collect();
            if statuses != want {
                return Err(format!("statuses {statuses:?} are not the configure sequence"));
            }
        }

        // No oracle configure fires a diagnostic.
        if !harness.diagnostics_published().is_empty() {
            return Err(format!("diagnostics fired: {:?}", harness.diagnostics_published()));
        }
        if step.get("raised").is_some() && read_json(&dir.join("diagnostics.json")) != json!([]) {
            return Err("the oracle fired a diagnostic in a failed configure".to_owned());
        }

        // Node-op logs.
        let log = harness.log();
        let global = read_jsonl(&dir.join("nodeops/global.jsonl"));
        let shared = oracle_shared_log(&global);
        diff_oracle_log(&rust_shared_log(&log), &shared).map_err(|e| format!("system/interface log: {e}"))?;
        let mut matched = shared.len();
        for serial in harness.rig.serials() {
            let file = dir.join(format!("nodeops/{serial}.cst.jsonl"));
            let oracle: Vec<Value> = if file.exists() {
                read_jsonl(&file).into_iter().filter(|e| e["phase"] == PHASE).collect()
            } else {
                Vec::new()
            };
            diff_oracle_log(&rust_camera_log(&log, serial), &oracle)
                .map_err(|e| format!("camera {serial}: {e}"))?;
            matched += oracle.len();
        }
        check_selection_reads(&log, harness.rig.serials(), run.requested_by_ids)?;
        let n_constructed = harness.state.iface_cameras.as_ref().map_or(0, SelectedCameras::len);
        let marks: Vec<usize> = sleeps.iter().map(|(_, mark)| *mark).collect();
        check_partial_order(&log, &marks, n_constructed)?;

        // What a following camera_status saw: order (string sort) and geometry.
        if run.result.is_ok() {
            let state = &harness.state;
            if !state.is_configured() || state.settings.is_none() || state.iface.is_none() {
                return Err("a successful configure left the state incomplete".to_owned());
            }
            let mut sorted = state.serials();
            sorted.sort();
            if sorted != state.serials() {
                return Err(format!("cameras are not sorted by string serial: {:?}", state.serials()));
            }
            let steps = read_json(&dir.join("steps.json"));
            if let Some(status) = steps.get(1).filter(|s| s["op"] == "camera_status") {
                let want: Vec<(String, u64, u64, String)> = status["returned"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| {
                        (
                            c["SerialNumber"].as_str().unwrap().to_owned(),
                            c["Width"].as_u64().unwrap(),
                            c["Height"].as_u64().unwrap(),
                            c["PixelFormat"].as_str().unwrap().to_owned(),
                        )
                    })
                    .collect();
                let got: Vec<(String, u64, u64, String)> = state
                    .cameras
                    .iter()
                    .map(|c| {
                        (
                            c.serial.clone(),
                            u64::from(c.geometry.width),
                            u64::from(c.geometry.height),
                            c.geometry.pixel_format.as_str().to_owned(),
                        )
                    })
                    .collect();
                if got != want {
                    return Err(format!("cameras {got:?}, the oracle's camera_status saw {want:?}"));
                }
            }
        }
        Ok(matched)
    }

    fn configure_scenarios() -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(fixtures().join("engine"))
            .expect("fixtures/engine")
            .filter_map(Result::ok)
            .filter(|entry| entry.path().join("scenario.json").exists())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| {
                let document = read_json(&fixtures().join("engine").join(name).join("scenario.json"));
                document["steps"].as_array().unwrap().iter().any(|s| s["op"] == "configure")
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn every_oracle_configure_is_reproduced() {
        let names = configure_scenarios();
        assert_eq!(names.len(), 122, "scenarios with a configure step");
        let mut failures = Vec::new();
        let mut matched = 0;
        for name in &names {
            match compare_with_oracle(name) {
                Ok(entries) => matched += entries,
                Err(difference) => failures.push(format!("{name}: {difference}")),
            }
        }
        assert!(failures.is_empty(), "{} of {} differ:\n{}", failures.len(), names.len(), failures.join("\n"));
        // Every configure-phase entry of every oracle log was matched: the
        // per-camera sub-logs and the system and interface entries (without
        // the list `Clear`s and failed list lookups, which have no Rust call).
        let mut oracle_entries = 0;
        for name in &names {
            let global = read_jsonl(&fixtures().join("engine").join(name).join("nodeops/global.jsonl"));
            oracle_entries += global
                .iter()
                .filter(|e| e["phase"] == PHASE)
                .filter(|e| e["op"] != "Clear" && !(e["op"] == "GetBySerial" && e["value"] == false))
                .count();
        }
        assert_eq!(matched, oracle_entries);
        assert!(matched > 20_000, "{matched} oracle entries");
        println!("{} scenarios, {matched} oracle node-op entries matched", names.len());
    }

    /// The matrix covers what the acceptance row names; a fixture set that
    /// lost one of these would make the test above pass vacuously.
    #[test]
    fn the_oracle_matrix_covers_the_configure_branches() {
        let mut seen = std::collections::BTreeSet::new();
        for name in configure_scenarios() {
            let dir = fixtures().join("engine").join(&name);
            let document = read_json(&dir.join("scenario.json"));
            let step = &read_json(&dir.join("steps.json"))[0];
            if let Some(raised) = step.get("raised") {
                seen.insert(format!("raise:{}", raised["type"].as_str().unwrap()));
            }
            if step["waits_requested_s"] == json!([10]) {
                seen.insert("ptp-wait".to_owned());
            }
            if document.get("num_cams").is_some_and(|v| !v.is_null()) {
                seen.insert("no-config".to_owned());
            }
            if document["steps"][0].get("excluded_serials").is_some() {
                seen.insert("excluded".to_owned());
            }
            if document["steps"][0]["trigger"] == false {
                seen.insert("no-trigger".to_owned());
            }
            let config = &document["config"];
            for (key, value) in [("line0", "ArduinoTrigger"), ("line2", "3V3_Enable"), ("line3", "SerialOn")] {
                if config["gpio-settings"][key] == value {
                    seen.insert(format!("{key}:{value}"));
                }
            }
            if config["acquisition-settings"]["frame_rate"] == 60 {
                seen.insert("fps60".to_owned());
            }
            if config["camera-info"].as_object().is_some_and(|m| m.values().any(|c| c["flip_image"] == true)) {
                seen.insert("flip".to_owned());
            }
            if name == "serial-string-sort" || name == "config-missing-serial" || name == "pixel-formats" {
                seen.insert(name);
            }
        }
        for branch in [
            "raise:AssertionError",
            "raise:TypeError",
            "raise:KeyError",
            "ptp-wait",
            "no-config",
            "excluded",
            "no-trigger",
            "line0:ArduinoTrigger",
            "line2:3V3_Enable",
            "line3:SerialOn",
            "fps60",
            "flip",
            "serial-string-sort",
            "config-missing-serial",
            "pixel-formats",
        ] {
            assert!(seen.contains(branch), "no oracle scenario covers {branch}");
        }
    }

    /// The comparison is not vacuous: tampering with the Rust log in the
    /// ways a wrong port would is detected.
    #[test]
    fn log_differences_are_detected() {
        let name = "configure-matrix-05";
        let dir = fixtures().join("engine").join(name);
        let run = run_scenario(name);
        run.result.as_ref().expect("configure");
        let log = run.harness.log();
        let serial = "24000001";
        let oracle: Vec<Value> = read_jsonl(&dir.join(format!("nodeops/{serial}.cst.jsonl")))
            .into_iter()
            .filter(|e| e["phase"] == PHASE)
            .collect();
        let good = rust_camera_log(&log, serial);
        diff_oracle_log(&good, &oracle).expect("the untampered log matches");

        let at = |node: &str| good.iter().position(|e| e["node"] == node && e["op"] == "write").unwrap();
        let mut swapped = good.clone();
        swapped.swap(at("ExposureAuto"), at("GainAuto"));
        assert!(diff_oracle_log(&swapped, &oracle).is_err(), "an order change");
        let mut value = good.clone();
        value[at("GevSCPSPacketSize")]["value"] = json!(1500);
        assert!(diff_oracle_log(&value, &oracle).is_err(), "a value change");
        let mut missing = good.clone();
        missing.remove(at("GevSCPD"));
        assert!(diff_oracle_log(&missing, &oracle).is_err(), "a missing write");
        let mut extra = good.clone();
        extra.push(json!({"scope": "cam:24000001", "map": "camera", "op": "write", "node": "Gain",
            "value": 1.0, "phase": PHASE, "part": "setup"}));
        assert!(diff_oracle_log(&extra, &oracle).is_err(), "an extra write");

        // The excluded camera is on the interface and is never asked about.
        assert_eq!(rust_camera_log(&log, "24000002"), Vec::<Value>::new());
        // Dropping the discovery of a Camera() construction is detected.
        let global = read_jsonl(&dir.join("nodeops/global.jsonl"));
        let mut shared = rust_shared_log(&log);
        let discover = shared.iter().rposition(|e| e["scope"] == "system" && e["op"] == "discover").unwrap();
        shared.remove(discover);
        assert!(diff_oracle_log(&shared, &oracle_shared_log(&global)).is_err());
        // And so is a broken partial order.
        let mut reordered = log.clone();
        let first_ptp = reordered.iter().position(|e| e.node.as_deref() == Some(PTP_NODE)).unwrap();
        let init = reordered.iter().position(|e| e.op == "Init").unwrap();
        let (a, b) = (reordered[first_ptp].seq, reordered[init].seq);
        reordered[first_ptp].seq = b;
        reordered[init].seq = a;
        assert!(check_partial_order(&reordered, &[], 2).is_err());
        check_partial_order(&log, &[], 2).expect("the real order holds");
    }

    /// The console output of the oracle's configure for five scenarios:
    /// `stdout.log` of `oracle/scenario_runner.py run fixtures/scenarios/<name>.yaml`
    /// on O, from the constructor's first line to the end of the configure
    /// step. Lines of the `init_camera` worker threads (which Python may
    /// interleave) are listed separately and compared as a set.
    const ORACLE_STDOUT: [(&str, &[&str], &[&str]); 5] = [
        (
            "configure-matrix-05",
            &[
                "setting status:  Uninitialized",
                "setting status:  Configuring",
                "Requested cameras: [24000001, 24000003]",
                "Update cameras: False",
                "Using interface 0 with ['24000001', '24000003'] cameras. In use: False",
                "{'meta-info': {'setup': 'synthetic', 'note': 'WP05 engine scenario'}, \
                 'acquisition-type': 'max_frames', 'acquisition-settings': {'exposure_time': 15000, \
                 'frame_rate': 30, 'chunk_data': ['FrameID', 'SerialData'], 'video_segment_len': 0}, \
                 'gpio-settings': {'line0': 'ArduinoTrigger', 'line2': '3V3_Enable', 'line3': 'SerialOn'}, \
                 'camera-info': {24000001: {'lens_info': 'synthetic', 'flip_image': True}, \
                 24000003: {'lens_info': 'synthetic'}}}",
                "Extracting the following variables from chunk data: ['FrameID', 'SerialData']",
                "setting status:  Synchronized",
                "setting status:  Idle",
            ],
            &["Flipping image for camera 24000001", "Initializing 24000001", "Initializing 24000003"],
        ),
        (
            "ieee1588-initially-off",
            &[
                "setting status:  Uninitialized",
                "setting status:  Configuring",
                "Requested cameras: [24000001, 24000002]",
                "Update cameras: False",
                "Using interface 0 with ['24000001', '24000002'] cameras. In use: False",
                "{'meta-info': {'setup': 'synthetic', 'note': 'WP05 engine scenario'}, \
                 'acquisition-type': 'max_frames', 'acquisition-settings': {'exposure_time': 15000, \
                 'frame_rate': 30, 'chunk_data': [], 'video_segment_len': 0}, 'gpio-settings': \
                 {'line0': 'Off', 'line2': 'Off', 'line3': 'Off'}, 'camera-info': \
                 {24000001: {'lens_info': 'synthetic'}, 24000002: {'lens_info': 'synthetic'}}}",
                "setting status:  Synchronizing",
                "Cameras not synchronized. Enabling IEEE1588 (takes 10 seconds)",
                "setting status:  Synchronized",
                "setting status:  Idle",
            ],
            &["Initializing 24000001", "Initializing 24000002"],
        ),
        (
            "config-missing-serial",
            &[
                "setting status:  Uninitialized",
                "setting status:  Configuring",
                "Requested cameras: [24000001, 24999999]",
                "Update cameras: False",
                "The following camera ID(s) from are missing: [24999999] but continuing",
                "Using interface 0 with ['24000001'] cameras. In use: False",
                "{'meta-info': {'setup': 'synthetic', 'note': 'WP05 engine scenario'}, \
                 'acquisition-type': 'max_frames', 'acquisition-settings': {'exposure_time': 15000, \
                 'frame_rate': 30, 'chunk_data': [], 'video_segment_len': 0}, 'gpio-settings': \
                 {'line0': 'Off', 'line2': 'Off', 'line3': 'Off'}, 'camera-info': \
                 {24000001: {'lens_info': 'synthetic'}, 24999999: {'lens_info': 'synthetic'}}}",
                "setting status:  Synchronized",
                "setting status:  Idle",
            ],
            &["Initializing 24000001"],
        ),
        (
            "noconfig-2cam",
            &[
                "setting status:  Uninitialized",
                "setting status:  Configuring",
                "Requested cameras: 2",
                "Update cameras: False",
                "No config file passed. Selecting the first 2 cameras in the list.",
                "Using interface 0 with 2 cameras. In use: False",
                "setting status:  Synchronized",
                "setting status:  Idle",
            ],
            &["Initializing 24000001", "Initializing 24000002"],
        ),
        (
            "k28-no-interface-match",
            &[
                "setting status:  Uninitialized",
                "setting status:  Configuring",
                "Requested cameras: [24999998, 24999999]",
                "Update cameras: False",
                "Using interface 0 with None cameras. In use: False",
            ],
            &[],
        ),
    ];

    /// Remove the rollback status a failed configure publishes after a busy
    /// one (capture-system#148), which the pre-fix oracle does not have; it
    /// must be there whenever the failure left a busy status.
    fn strip_rollback(statuses: &mut Vec<String>) -> Result<(), String> {
        let n = statuses.len();
        let busy_before = n >= 2 && EngineStatus::parse(&statuses[n - 2]).is_some_and(EngineStatus::is_busy);
        let last = statuses.last().map(String::as_str);
        if busy_before && matches!(last, Some("Uninitialized" | "Idle")) {
            statuses.pop();
            Ok(())
        } else if last.and_then(EngineStatus::parse).is_some_and(EngineStatus::is_busy) {
            Err(format!("a failed configure left the busy status in {statuses:?}"))
        } else {
            Ok(())
        }
    }

    #[test]
    fn console_output_equals_the_oracle_stdout() {
        for (name, main_thread, workers) in ORACLE_STDOUT {
            let run = run_scenario(name);
            let is_worker_line = |l: &String| l.starts_with("Initializing ") || l.starts_with("Flipping ");
            let (mut from_workers, mut from_main): (Vec<String>, Vec<String>) =
                run.harness.lines().into_iter().partition(is_worker_line);
            // capture-system#148: the rollback line after a failed configure.
            if run.result.is_err() {
                assert_eq!(from_main.pop().as_deref(), Some("setting status:  Uninitialized"), "{name}");
            }
            from_workers.sort();
            assert_eq!(from_main, main_thread, "{name}");
            assert_eq!(from_workers, workers, "{name}");
        }
    }

    // ----- behaviour without an oracle golden -----

    fn rig_spec(serials: &[&str]) -> RigSpec {
        let cameras: Vec<Value> = serials
            .iter()
            .map(|serial| json!({"serial": serial, "sensor": {"width": 128, "height": 96}}))
            .collect();
        RigSpec::from_json(&json!({ "cameras": cameras })).expect("rig spec")
    }

    const CONFIG: &str = "\
meta-info:
  setup: test
acquisition-type: max_frames
acquisition-settings:
  exposure_time: 15000
  frame_rate: 30
  chunk_data: [FrameID]
  video_segment_len: 0
gpio-settings:
  line0: 'Off'
  line2: Bogus
  line3: 'Off'
camera-info:
  24000002:
    lens_info: a
    flip_image: true
  24000001:
    lens_info: b
";

    fn write_config(text: &str) -> (tempfile::TempDir, ConfigureRequest) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(&path, text).unwrap();
        (dir, ConfigureRequest { config_file: Some(path), ..ConfigureRequest::default() })
    }

    #[test]
    fn console_lines_follow_the_python_prints() {
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002", "24000003"]), None);
        harness.configure(&request, &BTreeSet::new()).expect("configure");
        let lines = harness.lines();
        let main_thread: Vec<&str> = lines
            .iter()
            .map(String::as_str)
            .filter(|l| {
                !(l.starts_with("Initializing ") || l.starts_with("Flipping ") || l.contains(" is not valid for "))
            })
            .collect();
        assert_eq!(
            main_thread,
            [
                "setting status:  Uninitialized",
                "setting status:  Configuring",
                "Requested cameras: [24000002, 24000001]",
                "Update cameras: False",
                "Using interface 0 with ['24000002', '24000001'] cameras. In use: False",
                "{'meta-info': {'setup': 'test'}, 'acquisition-type': 'max_frames', \
                 'acquisition-settings': {'exposure_time': 15000, 'frame_rate': 30, \
                 'chunk_data': ['FrameID'], 'video_segment_len': 0}, 'gpio-settings': \
                 {'line0': 'Off', 'line2': 'Bogus', 'line3': 'Off'}, 'camera-info': \
                 {24000002: {'lens_info': 'a', 'flip_image': True}, 24000001: {'lens_info': 'b'}}}",
                "Extracting the following variables from chunk data: ['FrameID']",
                "setting status:  Synchronized",
                "setting status:  Idle",
            ]
        );
        // Each worker prints its own lines in order.
        for serial in ["24000001", "24000002"] {
            let mine: Vec<&str> = lines
                .iter()
                .map(String::as_str)
                .filter(|l| l.ends_with(serial) && !l.starts_with("Requested"))
                .collect();
            let mut want = vec![format!("Initializing {serial}")];
            if serial == "24000002" {
                want.push(format!("Flipping image for camera {serial}"));
            }
            assert_eq!(mine, want);
        }
        assert_eq!(lines.iter().filter(|l| *l == "Bogus is not valid for line2. Setting to 'Off'").count(), 2);
        // The same texts as the golden-tested formatters of `console::line`.
        use crate::console::line::CameraSelection;
        use crate::console::pyfmt::PyItem;
        let ids = [PyItem::Int(24_000_002), PyItem::Int(24_000_001)];
        assert!(lines.contains(&line::requested_cameras(CameraSelection::Ids(&ids))));
        let selected = [PyItem::Str("24000002"), PyItem::Str("24000001")];
        assert!(lines.contains(&line::using_interface(0, CameraSelection::Ids(&selected), false)));
        assert!(lines.contains(&line::chunk_data_variables(&["FrameID"])));
        assert_eq!(
            format!("The following camera ID(s) from are missing: {} but continuing", py_list_of(&[PyValue::from(7_i64)])),
            line::missing_camera_ids(&[PyItem::Int(7)])
        );

        // Sorted by string serial, with the encoder lanes of the capacity check.
        assert_eq!(harness.state.serials(), ["24000001", "24000002"]);
        assert_eq!(harness.state.iface_index, Some(0));
        assert!(harness.state.cameras.iter().all(|c| {
            c.lane.encoder == LaneEncoder::Cpu
                && c.demand_fps == 30.0
                && (c.geometry.width, c.geometry.height) == (128, 96)
        }));
        assert!(harness.state.settings.as_ref().is_some_and(|s| !s.serial_enabled && s.binning == 1));
    }

    #[test]
    fn needs_restart_refuses_before_anything_is_touched() {
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), None);
        harness.needs_restart.set("mux thread of camera 24000001 did not exit within 30 s");
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert!(matches!(error, ConfigureError::NeedsRestart(_)) && error.is_rust_only());
        assert_eq!(error.exception_type(), "RuntimeError");
        assert!(error.to_string().contains("must be restarted"), "{error}");
        assert!(error.to_string().contains("mux thread of camera 24000001"), "{error}");
        assert_eq!(harness.bus.statuses(), ["Uninitialized"]);
        assert!(harness.log().is_empty());
        let engine_error = EngineError::from(error);
        assert!(engine_error.is_type("RuntimeError"));
    }

    #[test]
    fn capacity_refusal_releases_the_cameras_before_the_ptp_step() {
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), None);
        // Two 128x96 cameras at 30 fps need 0.234 reference fps; at 1.3x
        // headroom that is 0.305.
        harness.host.cpu = CpuCapacity { h265: 0.3, h264: 0.3, mp4v: 0.3 };
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert!(matches!(&error, ConfigureError::Capacity { hint: None, .. }), "{error:?}");
        assert!(error.is_rust_only());
        assert_eq!(error.exception_type(), "RuntimeError");
        assert!(error.to_string().starts_with("Encoder capacity exceeded: 2 cameras need "), "{error}");
        // capture-system#148: no longer stranded in Configuring (the K19
        // class); the cameras are released, so the rollback is Uninitialized.
        assert_eq!(harness.bus.statuses(), ["Uninitialized", "Configuring", "Uninitialized"]);
        assert!(harness.state.cams.is_empty() && harness.state.cameras.is_empty());
        let log = harness.log();
        for serial in ["24000001", "24000002"] {
            let scope = format!("cam:{serial}");
            let ops: Vec<&str> = log.iter().filter(|e| *e.scope == *scope).map(|e| e.op).collect();
            assert_eq!(ops.iter().filter(|op| **op == "Init").count(), 1);
            assert_eq!(ops.last(), Some(&"DeInit"), "{serial}");
        }
        assert!(!log.iter().any(|e| e.node.as_deref() == Some(PTP_NODE)));
        assert!(!log.iter().any(|e| e.node.as_deref() == Some("PixelFormat")));
        // The init scripts ran in full before the check (geometry known).
        assert_eq!(log.iter().filter(|e| e.op == "write" && e.node.as_deref() == Some("TriggerSource")).count(), 2);

        // Just enough capacity passes; the same rig then configures.
        harness.host.cpu = CpuCapacity { h265: 0.31, h264: 0.31, mp4v: 0.31 };
        harness.configure(&request, &BTreeSet::new()).expect("within capacity");
        assert_eq!(harness.status.status(), "Idle");

        // A host that was never measured says so.
        harness.host.cpu = CpuCapacity { h265: 0.0, h264: 0.0, mp4v: 0.0 };
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert!(error.to_string().contains("set encoder.cpu_capacity_fps.h265 in the host config"), "{error}");
        // capture-system#148: the refusal released the cameras; not stranded.
        assert_eq!(harness.status.status(), "Uninitialized");
    }

    #[test]
    fn frame_rate_60_halves_the_geometry_and_doubles_the_demand() {
        let config = CONFIG.replace("frame_rate: 30", "frame_rate: 60");
        let (_dir, request) = write_config(&config);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), None);
        harness.configure(&request, &BTreeSet::new()).expect("configure");
        let camera = &harness.state.cameras[0];
        assert_eq!((camera.geometry.width, camera.geometry.height, camera.demand_fps), (64, 48, 60.0));
        // A frame rate Python accepts but that is no number: charged as 30.
        let settings = AcquisitionSettings { frame_rate: PyValue::from("fast"), ..AcquisitionSettings::no_config() };
        assert_eq!(demand_fps(&settings), FALLBACK_DEMAND_FPS);
    }

    #[test]
    fn an_init_failure_keeps_the_handles_and_is_reported_like_python() {
        // The camera dies right after its `Initializing` line: the next
        // statement of its script fails, the other camera finishes.
        fn kill_on_initializing(rig: &ScriptedRig, text: &str) {
            if text == "Initializing 24000002" {
                rig.camera("24000002").unwrap().kill();
            }
        }
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), Some(kill_on_initializing));
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert_eq!(error.exception_type(), "CameraError");
        assert_eq!(error.to_string(), "Property 'BinningHorizontal' is not currently writable!");
        assert!(!error.is_rust_only());
        // capture-system#148: rolled back; no camera is configured.
        assert_eq!(harness.bus.statuses(), ["Uninitialized", "Configuring", "Uninitialized"]);
        // Python's `self.cams` holds both cameras; `close()` DeInits them.
        assert_eq!(harness.state.cams.len(), 2);
        assert!(!harness.state.is_configured());
        // This text does not classify, so nothing is fired (the backend
        // broadcasts `reconfigure_failed`).
        assert_eq!(errors::configure_init_failure(&error.to_string()), None);
        assert!(harness.diagnostics_published().is_empty());
        // The healthy camera's worker ran its whole script.
        let log = harness.log();
        assert!(log.iter().any(|e| &*e.scope == "cam:24000001" && e.node.as_deref() == Some("TriggerSource")));
        assert!(!log.iter().any(|e| e.node.as_deref() == Some(PTP_NODE)));
    }

    #[test]
    fn a_classified_init_failure_fires_once_with_serial_question_mark() {
        let bus = Arc::new(RecordingStatusBus::new());
        let diagnostics = DiagnosticsOnce::new(bus.clone(), Arc::new(CaptureConsole::new()));
        let failure = InitFailure::Spin(SpinError::not_readable(SERIAL_NODE));
        report_init_failure(&diagnostics, &failure);
        report_init_failure(&diagnostics, &failure);
        report_init_failure(&diagnostics, &InitFailure::Config(ConfigError::Key("24000001".to_owned())));
        let events = bus.events();
        assert_eq!(events.len(), 1, "{events:?}");
        let BusEvent::Diagnostic(envelope) = &events[0] else { panic!("{events:?}") };
        assert_eq!(envelope.serial, "?");
        assert_eq!(envelope.code, errors::CAMERA_HANDLE_INVALID.code);
        assert_eq!(envelope.level, DiagLevel::Error);
        assert_eq!(envelope.message, errors::CAMERA_HANDLE_INVALID.message);
        assert_eq!(
            envelope.details,
            [("spinnaker_error".to_owned(), "Camera property 'DeviceSerialNumber' is not readable".into())]
        );
        assert_eq!(envelope.remediation, errors::CAMERA_HANDLE_INVALID.remediation);
    }

    #[test]
    fn a_camera_that_vanishes_before_construction_fails_in_its_init() {
        fn remove_on_selection(rig: &ScriptedRig, text: &str) {
            if text.starts_with("Using interface") {
                rig.camera("24000002").unwrap().remove();
            }
        }
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), Some(remove_on_selection));
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert_eq!(error.exception_type(), "SpinnakerException");
        assert_eq!(error.to_string(), "Spinnaker: Invalid handle. [-1006]");
        // Only the camera that has a handle is kept for close().
        assert_eq!(harness.state.cams.len(), 1);
        assert_eq!(harness.bus.statuses(), ["Uninitialized", "Configuring", "Uninitialized"]);
    }

    #[test]
    fn the_first_interface_with_requested_cameras_is_selected() {
        let spec = RigSpec::from_json(&json!({
            "interfaces": [{"id": "empty-0"}, {"id": "other-1"}, {"id": "cams-2"}, {"id": "later-3"}],
            "cameras": [
                {"serial": "24000009", "interface": 1, "sensor": {"width": 128, "height": 96}},
                {"serial": "24000001", "interface": 2, "sensor": {"width": 128, "height": 96}},
                {"serial": "24000002", "interface": 3, "sensor": {"width": 128, "height": 96}},
            ],
        }))
        .expect("rig spec");
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&spec, None);
        harness.configure(&request, &BTreeSet::new()).expect("configure");
        let lines = harness.lines();
        // Interfaces 0 (no cameras), 1 (none requested) and 2 were examined; 3 was not.
        assert_eq!(lines.iter().filter(|l| l.starts_with("Update cameras: ")).count(), 3);
        assert!(lines.contains(&"The following camera ID(s) from are missing: [24000002] but continuing".to_owned()));
        assert!(lines.contains(&"Using interface 2 with ['24000001'] cameras. In use: False".to_owned()));
        assert_eq!(harness.state.iface_index, Some(2));
        assert_eq!(harness.state.iface_cameras, Some(SelectedCameras::Serials(vec!["24000001".to_owned()])));
        assert_eq!(harness.state.serials(), ["24000001"]);
        let log = harness.log();
        let written: Vec<&str> = log
            .iter()
            .filter(|e| e.map == Some("tl_interface") && e.op == "write")
            .map(|e| &*e.scope)
            .collect();
        assert_eq!(written, ["iface:cams-2"; 3]);
        // Cameras the config does not name are never initialized.
        assert!(!log.iter().any(|e| &*e.scope == "cam:24000009" && e.op == "Init"));
        assert!(!log.iter().any(|e| &*e.scope == "cam:24000002"));
    }

    #[test]
    fn python_errors_of_the_argument_checks() {
        let spec = rig_spec(&["24000001", "24000002"]);
        let no_exclusions = BTreeSet::new();
        let expect = |request: ConfigureRequest, kind: &str, message: &str, statuses: &[&str]| {
            let mut harness = Harness::new(&spec, None);
            let error = harness.configure(&request, &no_exclusions).unwrap_err();
            assert_eq!((error.exception_type(), error.to_string().as_str()), (kind, message));
            assert_eq!(harness.bus.statuses(), statuses);
            harness
        };
        // capture-system#148: request errors are found before the status
        // changes; later failures roll back to Uninitialized.
        let rejected = ["Uninitialized"];
        let failed = ["Uninitialized", "Configuring", "Uninitialized"];

        // No config and no camera count; `""` is no config either.
        let message = "Must provide number of cameras if no config file is provided";
        let harness = expect(ConfigureRequest::default(), "AssertionError", message, &rejected);
        assert!(harness.log().is_empty(), "nothing is touched");
        let empty_path = ConfigureRequest { config_file: Some(PathBuf::new()), ..ConfigureRequest::default() };
        expect(empty_path, "AssertionError", message, &rejected);

        // More cameras than the interface has.
        let too_many = ConfigureRequest { num_cams: Some(3), ..ConfigureRequest::default() };
        let harness = expect(
            too_many,
            "AssertionError",
            "num_cams=3 but the current interface only has 2 cameras.",
            &failed,
        );
        assert!(harness.state.cams.is_empty() && harness.state.iface.is_none());

        // Zero cameras: ThreadPoolExecutor(max_workers=0).
        let zero = ConfigureRequest { num_cams: Some(0), ..ConfigureRequest::default() };
        let harness = expect(zero, "ValueError", "max_workers must be greater than 0", &failed);
        assert!(harness.lines().contains(&"No config file passed. Selecting the first 0 cameras in the list.".to_owned()));
        assert!(harness.lines().contains(&"Using interface 0 with 0 cameras. In use: False".to_owned()));

        // A config file that does not exist.
        let missing = ConfigureRequest {
            config_file: Some(PathBuf::from("/nonexistent/mct/config.yaml")),
            ..ConfigureRequest::default()
        };
        let harness = expect(
            missing,
            "FileNotFoundError",
            "[Errno 2] No such file or directory: '/nonexistent/mct/config.yaml'",
            &rejected,
        );
        // capture-system#148: the load precedes GetInterfaces and the status.
        assert!(harness.log().is_empty());
        assert!(harness.state.config_file.is_none(), "config_file is not replaced");

        // An unparsable YAML is rejected the same way.
        let (_dir, broken) = write_config("camera-info: [unclosed\n");
        let mut harness = Harness::new(&spec, None);
        harness.configure(&broken, &no_exclusions).unwrap_err();
        assert_eq!(harness.bus.statuses(), rejected);
        assert!(harness.log().is_empty());
    }

    #[test]
    fn a_rejected_config_keeps_the_previous_configuration() {
        // capture-system#148 (missing-YAML wedge): configure, then ask for a
        // config that does not exist; the first stays live and Idle.
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), None);
        harness.configure(&request, &BTreeSet::new()).expect("configure");
        let serials = harness.state.serials();
        let config_file = harness.state.config_file.clone();
        let missing = ConfigureRequest {
            config_file: Some(PathBuf::from("/configs/local_1080p30.yaml")),
            ..ConfigureRequest::default()
        };
        let error = harness.configure(&missing, &BTreeSet::new()).unwrap_err();
        assert_eq!(error.exception_type(), "FileNotFoundError");
        assert_eq!(harness.bus.statuses().last().map(String::as_str), Some("Idle"));
        assert_eq!(harness.state.serials(), serials);
        assert_eq!(harness.state.config_file, config_file);
    }

    #[test]
    fn a_failure_with_cameras_still_configured_rolls_back_to_idle() {
        // A reconfigure that fails before it replaces the cameras (here: no
        // interface matches) leaves the earlier cameras configured: Idle.
        let (_dir, request) = write_config(CONFIG);
        let mut harness = Harness::new(&rig_spec(&["24000001", "24000002"]), None);
        harness.configure(&request, &BTreeSet::new()).expect("configure");
        let other = CONFIG.replace("24000002:", "24999998:").replace("24000001:", "24999999:");
        let (_dir2, request) = write_config(&other);
        harness.configure(&request, &BTreeSet::new()).unwrap_err();
        let statuses = harness.bus.statuses();
        assert_eq!(&statuses[statuses.len() - 2..], ["Configuring", "Idle"], "{statuses:?}");
        assert!(!harness.state.serials().is_empty());
    }

    #[test]
    fn a_missing_gpio_line_and_a_scalar_chunk_list_raise_inside_the_script() {
        let spec = rig_spec(&["24000001"]);
        let one_camera = CONFIG.replace("  24000002:\n    lens_info: a\n    flip_image: true\n", "");

        let (_dir, request) = write_config(&one_camera.replace("  line0: 'Off'\n", ""));
        let mut harness = Harness::new(&spec, None);
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert_eq!((error.exception_type(), error.to_string().as_str()), ("KeyError", "'line0'"));
        // The lookup follows the GevSCPD write and precedes the line2 block.
        let ops: Vec<String> = harness
            .log()
            .iter()
            .filter(|e| e.op == "write" && &*e.scope == "cam:24000001")
            .filter_map(|e| e.node.clone())
            .collect();
        assert_eq!(ops.last().map(String::as_str), Some("GevSCPD"));

        let (_dir, request) = write_config(&one_camera.replace("chunk_data: [FrameID]", "chunk_data: 5"));
        let mut harness = Harness::new(&spec, None);
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert_eq!(
            (error.exception_type(), error.to_string().as_str()),
            ("TypeError", "'int' object is not iterable")
        );
        let last = harness.log().iter().filter(|e| e.op == "write").filter_map(|e| e.node.clone()).next_back();
        assert_eq!(last.as_deref(), Some("ChunkModeActive"));

        // A value SWIG cannot convert is a TypeError after the access check.
        let (_dir, request) = write_config(&one_camera.replace("exposure_time: 15000", "exposure_time: null"));
        let mut harness = Harness::new(&spec, None);
        let error = harness.configure(&request, &BTreeSet::new()).unwrap_err();
        assert_eq!(error.exception_type(), "TypeError");
        assert_eq!(error.to_string(), "in method '_SWIG_CFltPtr_SetValue', argument 2 of type 'double'");
    }

    #[test]
    fn python_reprs() {
        let value = PyValue::dict([
            (PyValue::from("a'b"), PyValue::List(vec![PyValue::None, PyValue::from(true), PyValue::from(1.5)])),
            (PyValue::from(24_000_001_i64), PyValue::dict([("x", PyValue::from(15_000.0))])),
        ]);
        assert_eq!(py_repr(&value), r#"{"a'b": [None, True, 1.5], 24000001: {'x': 15000.0}}"#);
        assert_eq!(RequestedCameras::Count(2).py_repr(), "2");
        assert_eq!(SelectedCameras::Serials(vec!["1".into(), "2".into()]).py_repr(), "['1', '2']");
        assert_eq!(SelectedCameras::Count(3).len(), 3);
        assert_eq!(py_str(&PyValue::None), "None");
        assert_eq!(py_str(&PyValue::List(vec![PyValue::from("x")])), "['x']");
    }

    #[test]
    fn node_arguments_keep_python_types() {
        assert_eq!(node_argument(&PyValue::from(15_000_i64), true), NodeValue::Int(15_000));
        assert_eq!(node_argument(&PyValue::from(1.5), true), NodeValue::Float(1.5));
        assert_eq!(node_argument(&PyValue::from("FrameID"), false), NodeValue::from("FrameID"));
        // Values a node write cannot take are handed over as a refused type.
        assert_eq!(node_argument(&PyValue::None, true), NodeValue::Str(String::new()));
        assert_eq!(node_argument(&PyValue::None, false), NodeValue::Int(0));
        let huge = PyValue::Int(PyInt::parse_decimal("100000000000000000000").unwrap());
        assert_eq!(node_argument(&huge, true), NodeValue::Float(1e20));
        assert_eq!(node_argument(&huge, false), NodeValue::Int(0));
    }
}
