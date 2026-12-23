//! `ScriptedSpin`: the scripted, hardware-free [`SpinApi`] backend (plan §8, WP20).
//!
//! It is the Rust twin of the Python oracle's `fake_pyspin`
//! (`rust_acquisition/oracle/fake_pyspin.py`) and fakes at the same level: the
//! GenICam **node** ([`Node`]/[`NodeMap`]) and the PySpin handle classes
//! ([`SpinApi`], [`InterfaceOps`], [`RawCamera`], [`StreamOps`], [`ImageOps`]).
//! The engine therefore runs on `spin-api`'s real `SimpleCam`, on scripted
//! cameras, and the code proven here is the code that runs on hardware.
//! Nothing in this module opens a socket or loads a vendor library.
//!
//! Both fakes read the same inputs:
//!
//! * the `rig` section of a **scenario YAML** (`fixtures/scenarios/*.yaml`,
//!   schema: `oracle/scenario_schema.py --doc`), see [`Scenario`] and
//!   [`RigSpec`];
//! * the **nodemap fixture** `fixtures/nodemap/<model>.json`
//!   ([`NodemapFixture`]): node names, types, access modes per acquisition
//!   state, enumeration entries, limits, device behaviours and the error
//!   table. The shipped fixture is `provenance: synthetic` (provisional until
//!   WP54 supplies a real dump).
//!
//! # What is modelled (as in `fake_pyspin`)
//!
//! * **Discovery with update flags.** A camera scripted as removed stays in a
//!   non-updating enumeration and disappears only from an updating one. Every
//!   camera-list call is logged as `discover` with the flags actually used.
//! * **Scripted frame streams** per camera: drops, incomplete images, errors,
//!   stalls, disconnects, silence, frame-id and timestamp jumps, serial chunk
//!   data. Frame ids and timestamps are functions of the script only, never of
//!   wall time.
//! * **The pixel code** ([`pixel_code`]): every frame carries its
//!   `(serial, frame_id)` in a 64x64 block, bit for bit as
//!   `oracle/pixel_code.py` writes it.
//! * **Dead cameras** (plan §7.7): after a scripted disconnect, kill or
//!   removal **every** node access, command, `GetNextImage`,
//!   `BeginAcquisition`, `EndAcquisition` and `DeInit` fails. With
//!   `dead_mode: unreadable` (default) access checks report `NA`, so
//!   `SimpleCam` raises `Camera property '...' is not readable`, and direct
//!   calls fail with `[-1002]`; with `dead_mode: raise` the access checks fail
//!   as well.
//! * **`SafetyPolicy::Parity`**: every write, execute, `Init` and discovery is
//!   checked against the compiled-in policy in parity mode before the fake is
//!   touched. No action key is remapped (logs show keys 0/1/1, as the Python
//!   fake's do). A denied operation returns [`SpinError::PolicyDenied`] and
//!   leaves no log entry. The maintenance flows enter their activity guards
//!   through [`ScriptedRig::policy`].
//!
//! # The node-op log
//!
//! Every call that would reach the SDK appends one [`OpEntry`] to the rig's
//! [`OpLog`], in `fake_pyspin`'s entry format (`seq`, `thread`, `scope`, `map`,
//! `op`, `node`, `value`, `args`, `error`, `phase`, `part`;
//! [`OpEntry::to_json`]). The per-camera sub-log is the entries with scope
//! `cam:<serial>` ([`OpLog::per_camera`]).
//!
//! Differences from the Python log, all forced by the frozen `spin-api`
//! traits and all handled by [`diff_oracle_log`]:
//!
//! | Python (`fake_pyspin`) | Here | Why |
//! |---|---|---|
//! | `is_available` / `is_readable` / `is_writable` with the boolean result | `access` with the mode (`"RW"`) | [`Node::access_mode`] is one call; the predicates are applied by the caller. One `access` entry may stand for several consecutive Python checks of the same node |
//! | `GetBySerial` on an interface's camera list | `GetByIndex` per returned handle | [`InterfaceOps::cameras`] and [`SpinApi::cameras`] return every camera; each handle is one `spinCameraListGet` |
//! | `Clear` (camera and interface lists) | nothing | lists are plain `Vec`s; dropping one is not an SDK call |
//! | QuickSpin access (`cam.TLDevice.X`) logs no `GetNode` | `GetNode` | TL nodes are reached through [`NodeMap::node`] |
//! | `entry` then `is_available` on the entry | `entry` then `access` | [`Node::enum_entry_int_value`] is `GetEntryByName` + `IsAvailable` + `GetValue` |
//!
//! Lookups that `SimpleCam` makes inside
//! [`spin_api::simple_cam::in_cached_pointer_lookup`] correspond to no PySpin
//! call (simple_pyspin caches node pointers at `init()`): they are neither
//! logged nor liveness-checked, so a dead camera fails at the access check,
//! exactly where Python fails.
//!
//! `part` is derived as in Python: `grab` for calls on a thread that has
//! called `GetNextImage` in the current phase, `teardown` for calls on the
//! driver thread (the one that set the phase, see [`OpLog::set_phase`]) after
//! the first `GetNextImage` of the phase, `setup` otherwise.
//!
//! # Handle counting
//!
//! Every [`ScriptedCamera`], [`ScriptedStream`], image and system reference is
//! counted ([`ScriptedRig::stats`], [`ScriptedRig::handle_balance`]), so tests
//! can assert that a flow leaves no handle behind. As in `fake_pyspin`,
//! `ReleaseInstance` does not itself fail while handles are outstanding.
//!
//! # Driving the fake
//!
//! ```no_run
//! use acquisition_core::scripted::{Scenario, ScriptedRig};
//! use spin_api::{Discover, SpinApi};
//!
//! let scenario = Scenario::from_yaml_file("fixtures/scenarios/clean-2cam.yaml").unwrap();
//! let rig = ScriptedRig::new(&scenario.rig).unwrap();
//! rig.oplog().set_phase("configure#0");
//! let spin = rig.system(); // System.GetInstance()
//! let cam = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, "24000001").unwrap();
//! assert!(cam.is_some());
//! rig.camera("24000002").unwrap().kill(); // a scripted intervention
//! ```
//!
//! Not modelled: PySpin's `InterfaceEventHandler` arrival/removal callbacks
//! (the Rust traits have no handler registration), and image formats other
//! than those of the fixture's `pixel_formats` table.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard, RwLock};
use serde_json::{json, Map, Value};

use pycompat::pyfloat::float_repr;
use pycompat::pyjson::PyValue;
use spin_api::policy::{PolicyTarget, SafetyPolicy};
use spin_api::simple_cam::{in_cached_pointer_lookup, swig_type_error};
use spin_api::surface::{self, Capability, PointerClass};
use spin_api::{
    AccessMode, Discover, DiscoverScope, GrabTimeout, ImageOps, ImageStatus, InterfaceOps,
    InterfaceType, LibraryVersion, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SpinApi,
    SpinError, SpinErrorCode, SpinResult, StreamOps,
};

// ---------------------------------------------------------------------------
// Errors of the fake itself
// ---------------------------------------------------------------------------

/// A scenario, rig or fixture is inconsistent: an authoring error, never a
/// camera error (`fake_pyspin.RigError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptedError(String);

impl ScriptedError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ScriptedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ScriptedError {}

/// Result alias for rig and fixture loading.
pub type ScriptedResult<T> = Result<T, ScriptedError>;

macro_rules! rig_err {
    ($($arg:tt)*) => { ScriptedError::new(format!($($arg)*)) };
}

// ---------------------------------------------------------------------------
// The pixel code
// ---------------------------------------------------------------------------

/// The `(serial, frame_id)` pixel block code carried by synthetic frames
/// (plan §6.5 item 5); a port of `oracle/pixel_code.py`, which is normative.
///
/// The block is the top-left 64x64 pixels: an 8x8 grid of 8x8-pixel cells,
/// one bit per cell, two grey levels. Cell `(row, col)` holds bit
/// `63 - (8 * row + col)` of a 64-bit word:
///
/// | bits | meaning |
/// |---|---|
/// | 63..32 | [`serial_code`] |
/// | 31..8 | `frame_id mod 2^24` |
/// | 7..0 | CRC-8 (polynomial 0x07, init 0) of the upper seven bytes |
///
/// An all-black placeholder decodes to the word 0, which [`decode`] reports
/// as "no code". Frames smaller than 64x64 carry no code.
pub mod pixel_code {
    /// Side of the code block in pixels.
    pub const BLOCK: usize = 64;
    /// Cells per side.
    pub const CELLS: usize = 8;
    /// Side of one cell in pixels.
    pub const CELL: usize = BLOCK / CELLS;
    /// Grey level of a 0 bit.
    pub const LOW: u8 = 48;
    /// Grey level of a 1 bit.
    pub const HIGH: u8 = 208;
    /// Decision threshold between [`LOW`] and [`HIGH`].
    pub const THRESHOLD: u32 = (LOW as u32 + HIGH as u32) / 2;
    /// Width of the frame-id field.
    pub const FRAME_ID_BITS: u32 = 24;
    /// Mask of the frame-id field.
    pub const FRAME_ID_MASK: u64 = (1 << FRAME_ID_BITS) - 1;

    /// A decoded block.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PixelCode {
        /// The 32-bit serial code.
        pub serial_code: u32,
        /// The frame id modulo 2^24.
        pub frame_id: u32,
    }

    /// CRC-32 (zlib, reflected polynomial 0xEDB88320).
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }

    /// The 32-bit code of a camera serial: the serial as a decimal integer
    /// when it consists of 1 to 10 ASCII digits and is below 2^32 (every FLIR
    /// serial is), otherwise the CRC-32 of its UTF-8 bytes.
    pub fn serial_code(serial: &str) -> u32 {
        if !serial.is_empty() && serial.len() <= 10 && serial.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(value) = serial.parse::<u64>() {
                if let Ok(code) = u32::try_from(value) {
                    return code;
                }
            }
        }
        crc32(serial.as_bytes())
    }

    /// CRC-8, polynomial x^8 + x^2 + x + 1 (0x07), initial value 0, no
    /// reflection.
    pub fn crc8(data: &[u8]) -> u8 {
        let mut crc = 0u8;
        for &byte in data {
            crc ^= byte;
            for _ in 0..8 {
                crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
            }
        }
        crc
    }

    /// The 64-bit word for `(serial, frame_id)`. A negative frame id is taken
    /// modulo 2^24, as Python's `&` does.
    pub fn encode_word(serial: &str, frame_id: i64) -> u64 {
        // Two's complement truncation equals Python's `frame_id & mask`.
        #[allow(clippy::cast_sign_loss)]
        let frame = (frame_id as u64) & FRAME_ID_MASK;
        let upper = (u64::from(serial_code(serial)) << FRAME_ID_BITS) | frame;
        (upper << 8) | u64::from(crc8(&upper.to_be_bytes()[1..]))
    }

    /// Write the block for `(serial, frame_id)` into the top-left corner of a
    /// single-channel 8-bit frame of `width` x `height` pixels with rows
    /// `stride` bytes apart. Returns `false`, leaving the frame untouched,
    /// when it is smaller than the block or `data` is too short.
    pub fn stamp(
        data: &mut [u8],
        width: usize,
        height: usize,
        stride: usize,
        serial: &str,
        frame_id: i64,
    ) -> bool {
        if width < BLOCK || height < BLOCK || stride < width {
            return false;
        }
        if data.len() < (BLOCK - 1) * stride + BLOCK {
            return false;
        }
        let word = encode_word(serial, frame_id);
        for row in 0..CELLS {
            let mut line = [0u8; BLOCK];
            for col in 0..CELLS {
                let bit = (word >> (63 - (CELLS * row + col))) & 1;
                let level = if bit == 1 { HIGH } else { LOW };
                line[col * CELL..(col + 1) * CELL].fill(level);
            }
            for y in row * CELL..(row + 1) * CELL {
                data[y * stride..y * stride + BLOCK].copy_from_slice(&line);
            }
        }
        true
    }

    /// Read the raw 64-bit word from an 8-bit frame with `channels`
    /// interleaved channels (1 for raw or grey, 3 for colour). Only the centre
    /// 4x4 pixels of each cell are read, averaged over the channels, against
    /// the mid threshold. `None` if the frame is smaller than the block.
    pub fn read_word(
        data: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        channels: usize,
    ) -> Option<u64> {
        if channels == 0 || width < BLOCK || height < BLOCK || stride < width * channels {
            return None;
        }
        if data.len() < (BLOCK - 1) * stride + BLOCK * channels {
            return None;
        }
        let lo = (CELL - 4) / 2;
        let mut word = 0u64;
        for row in 0..CELLS {
            for col in 0..CELLS {
                let mut sum = 0u32;
                for y in row * CELL + lo..row * CELL + lo + 4 {
                    for x in col * CELL + lo..col * CELL + lo + 4 {
                        let at = y * stride + x * channels;
                        sum += data[at..at + channels].iter().map(|&p| u32::from(p)).sum::<u32>();
                    }
                }
                // mean > THRESHOLD, without the division.
                #[allow(clippy::cast_possible_truncation)]
                let samples = 16 * channels as u32;
                word = (word << 1) | u64::from(sum > THRESHOLD * samples);
            }
        }
        Some(word)
    }

    /// Split a raw word into its code. `None` for the word 0 (a black
    /// placeholder) and for a word whose CRC does not match.
    pub fn decode_word(word: u64) -> Option<PixelCode> {
        if word == 0 {
            return None;
        }
        let upper = word >> 8;
        #[allow(clippy::cast_possible_truncation)]
        let crc = word as u8;
        if crc8(&upper.to_be_bytes()[1..]) != crc {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        Some(PixelCode {
            serial_code: (upper >> FRAME_ID_BITS) as u32,
            frame_id: (upper & FRAME_ID_MASK) as u32,
        })
    }

    /// Decode a frame. `None` for a frame without a valid code, including
    /// black placeholders and frames smaller than the block.
    pub fn decode(
        data: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        channels: usize,
    ) -> Option<PixelCode> {
        decode_word(read_word(data, width, height, stride, channels)?)
    }

    /// `true` for an all-black block: the recorder's zero frame for a skipped
    /// frame id.
    pub fn is_placeholder(
        data: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        channels: usize,
    ) -> bool {
        if read_word(data, width, height, stride, channels) != Some(0) {
            return false;
        }
        (0..BLOCK).all(|y| data[y * stride..y * stride + BLOCK * channels].iter().all(|&p| p <= 16))
    }
}

// ---------------------------------------------------------------------------
// The nodemap fixture
// ---------------------------------------------------------------------------

/// The five nodemaps of the fixture, under `fake_pyspin`'s names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MapKind {
    Camera,
    TlDevice,
    TlStream,
    TlInterface,
    TlSystem,
}

impl MapKind {
    const ALL: [Self; 5] =
        [Self::Camera, Self::TlDevice, Self::TlStream, Self::TlInterface, Self::TlSystem];

    /// The name in the fixture and in the node-op log.
    const fn name(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::TlDevice => "tl_device",
            Self::TlStream => "tl_stream",
            Self::TlInterface => "tl_interface",
            Self::TlSystem => "tl_system",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    const fn node_map_kind(self) -> NodeMapKind {
        match self {
            Self::Camera => NodeMapKind::Camera,
            Self::TlDevice => NodeMapKind::TlDevice,
            Self::TlStream => NodeMapKind::TlStream,
            Self::TlInterface => NodeMapKind::IfaceTl,
            Self::TlSystem => NodeMapKind::SystemTl,
        }
    }

    const fn from_node_map_kind(kind: NodeMapKind) -> Self {
        match kind {
            NodeMapKind::Camera => Self::Camera,
            NodeMapKind::TlDevice => Self::TlDevice,
            NodeMapKind::TlStream => Self::TlStream,
            NodeMapKind::IfaceTl => Self::TlInterface,
            NodeMapKind::SystemTl => Self::TlSystem,
        }
    }
}

/// The name of `kind` in the node-op log: `fake_pyspin`'s map names
/// (`camera`, `tl_device`, `tl_stream`, `tl_interface`, `tl_system`), which
/// differ from [`NodeMapKind::as_str`] for the last two.
pub const fn log_map_name(kind: NodeMapKind) -> &'static str {
    MapKind::from_node_map_kind(kind).name()
}

/// A value computed by the device model instead of stored (`dynamic` in the
/// fixture).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dynamic {
    Serial,
    Ip,
    Mac,
    Temperature,
    WidthMax,
    HeightMax,
    TimestampLatched,
    PtpOffsetLatched,
    TransferQueueOverflow,
    StreamDropped,
    ChunkFrameId,
    ChunkSerialLength,
    ChunkSerialData,
    InterfaceId,
}

impl Dynamic {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "serial" => Self::Serial,
            "ip" => Self::Ip,
            "mac" => Self::Mac,
            "temperature" => Self::Temperature,
            "width_max" => Self::WidthMax,
            "height_max" => Self::HeightMax,
            "timestamp_latched" => Self::TimestampLatched,
            "ptp_offset_latched" => Self::PtpOffsetLatched,
            "transfer_queue_overflow" => Self::TransferQueueOverflow,
            "stream_dropped" => Self::StreamDropped,
            "chunk_frame_id" => Self::ChunkFrameId,
            "chunk_serial_length" => Self::ChunkSerialLength,
            "chunk_serial_data" => Self::ChunkSerialData,
            "interface_id" => Self::InterfaceId,
            _ => return None,
        })
    }

    /// Whether a node of `kind` may use this behaviour.
    fn allowed_in(self, kind: MapKind) -> bool {
        match self {
            Self::InterfaceId => kind == MapKind::TlInterface,
            _ => matches!(kind, MapKind::Camera | MapKind::TlDevice | MapKind::TlStream),
        }
    }
}

/// A side effect of a write or command (`effect` in the fixture).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    Binning,
    TimestampLatch,
    PtpLatch,
    UserSetLoad,
    DeviceReset,
    ForceIp,
    ActionCommand,
}

impl Effect {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "binning" => Self::Binning,
            "timestamp_latch" => Self::TimestampLatch,
            "ptp_latch" => Self::PtpLatch,
            "user_set_load" => Self::UserSetLoad,
            "device_reset" => Self::DeviceReset,
            "force_ip" => Self::ForceIp,
            "action_command" => Self::ActionCommand,
            _ => return None,
        })
    }

    fn allowed_in(self, kind: MapKind) -> bool {
        match self {
            Self::ActionCommand => kind == MapKind::TlInterface,
            _ => matches!(kind, MapKind::Camera | MapKind::TlDevice | MapKind::TlStream),
        }
    }
}

/// One node of a nodemap fixture.
#[derive(Debug, Clone)]
struct NodeSpec {
    name: String,
    ty: InterfaceType,
    access_idle: AccessMode,
    access_streaming: AccessMode,
    default: Option<NodeValue>,
    /// Enumeration entries `(symbol, integer value)` in fixture order.
    entries: Vec<(String, i64)>,
    /// Limits as written in the fixture (their JSON type decides how they
    /// print in an out-of-range message).
    min: Option<Value>,
    max: Option<Value>,
    /// Index of the node whose value is this node's maximum.
    max_node: Option<usize>,
    /// Index of the selector node this node's value is keyed on.
    selected_by: Option<usize>,
    persistent: bool,
    dynamic: Option<Dynamic>,
    effect: Option<Effect>,
}

impl NodeSpec {
    fn has_value(&self) -> bool {
        !matches!(self.ty, InterfaceType::Command | InterfaceType::Category)
    }
}

#[derive(Debug, Default)]
struct MapSpec {
    nodes: Vec<NodeSpec>,
    index: HashMap<String, usize>,
}

#[derive(Debug, Clone, Copy)]
struct PixelFormatInfo {
    channels: usize,
    bytes_per_sample: usize,
}

/// A nodemap fixture, `fixtures/nodemap/<model>.json` (`schema: mct-nodemap`).
#[derive(Debug)]
pub struct NodemapFixture {
    model: String,
    provenance: String,
    /// Error name -> `(code, message template)`.
    errors: HashMap<String, (i32, String)>,
    image_status: HashMap<i64, String>,
    pixel_formats: HashMap<String, PixelFormatInfo>,
    maps: [MapSpec; 5],
}

fn parse_access(text: &str, node: &str) -> ScriptedResult<AccessMode> {
    Ok(match text {
        "NI" => AccessMode::NI,
        "NA" => AccessMode::NA,
        "WO" => AccessMode::WO,
        "RO" => AccessMode::RO,
        "RW" => AccessMode::RW,
        other => return Err(rig_err!("node {node}: unknown access mode {other:?}")),
    })
}

fn access_name(mode: AccessMode) -> &'static str {
    match mode {
        AccessMode::NI => "NI",
        AccessMode::NA => "NA",
        AccessMode::WO => "WO",
        AccessMode::RO => "RO",
        AccessMode::RW => "RW",
    }
}

fn parse_access_name(text: &str) -> Option<AccessMode> {
    parse_access(text, "").ok()
}

fn parse_node_type(text: &str, node: &str) -> ScriptedResult<InterfaceType> {
    Ok(match text {
        "integer" => InterfaceType::Integer,
        "float" => InterfaceType::Float,
        "boolean" => InterfaceType::Boolean,
        "string" => InterfaceType::String,
        "enumeration" => InterfaceType::Enumeration,
        "command" => InterfaceType::Command,
        "category" => InterfaceType::Category,
        other => return Err(rig_err!("node {node}: unknown node type {other:?}")),
    })
}

/// Convert a JSON value to the value type of a node of type `ty`.
fn typed_value(ty: InterfaceType, raw: &Value, what: &str) -> ScriptedResult<NodeValue> {
    let converted = match ty {
        InterfaceType::Integer => raw.as_i64().filter(|_| !raw.is_f64()).map(NodeValue::Int),
        InterfaceType::Float => raw.as_f64().map(NodeValue::Float),
        InterfaceType::Boolean => raw.as_bool().map(NodeValue::Bool),
        InterfaceType::String | InterfaceType::Enumeration => {
            raw.as_str().map(|s| NodeValue::Str(s.to_owned()))
        }
        _ => None,
    };
    converted.ok_or_else(|| rig_err!("{what}: {raw} is not a valid value for a {ty:?} node"))
}

impl NodemapFixture {
    /// Parse a fixture document.
    pub fn from_json(document: &Value) -> ScriptedResult<Self> {
        if document.get("schema").and_then(Value::as_str) != Some("mct-nodemap") {
            return Err(rig_err!("not a nodemap fixture (schema is not 'mct-nodemap')"));
        }
        let provenance = document
            .get("provenance")
            .and_then(Value::as_str)
            .ok_or_else(|| rig_err!("the nodemap fixture has no provenance"))?
            .to_owned();
        let model = document.get("model").and_then(Value::as_str).unwrap_or("").to_owned();

        let mut errors = HashMap::new();
        if let Some(table) = document.get("errors").and_then(Value::as_object) {
            for (name, entry) in table {
                let Some(entry) = entry.as_object() else { continue }; // "_comment"
                let code = entry
                    .get("code")
                    .and_then(Value::as_i64)
                    .and_then(|c| i32::try_from(c).ok())
                    .ok_or_else(|| rig_err!("error {name}: no integer code"))?;
                let message = entry
                    .get("message")
                    .and_then(Value::as_str)
                    .ok_or_else(|| rig_err!("error {name}: no message"))?;
                errors.insert(name.clone(), (code, message.to_owned()));
            }
        }

        let mut image_status = HashMap::new();
        if let Some(table) = document.get("image_status").and_then(Value::as_object) {
            for (key, text) in table {
                if let (Ok(status), Some(text)) = (key.parse::<i64>(), text.as_str()) {
                    image_status.insert(status, text.to_owned());
                }
            }
        }

        let mut pixel_formats = HashMap::new();
        if let Some(table) = document.get("pixel_formats").and_then(Value::as_object) {
            for (name, info) in table {
                let Some(info) = info.as_object() else { continue };
                let channels = info.get("channels").and_then(Value::as_u64).unwrap_or(1);
                let bytes_per_sample = match info.get("dtype").and_then(Value::as_str).unwrap_or("uint8") {
                    "uint8" => 1,
                    "uint16" => 2,
                    other => return Err(rig_err!("pixel format {name}: unsupported dtype {other:?}")),
                };
                let channels = usize::try_from(channels)
                    .ok()
                    .filter(|c| (1..=4).contains(c))
                    .ok_or_else(|| rig_err!("pixel format {name}: bad channel count"))?;
                pixel_formats.insert(name.clone(), PixelFormatInfo { channels, bytes_per_sample });
            }
        }

        let maps_doc = document
            .get("maps")
            .and_then(Value::as_object)
            .ok_or_else(|| rig_err!("the nodemap fixture has no 'maps'"))?;
        let mut maps: [MapSpec; 5] = Default::default();
        for kind in MapKind::ALL {
            let nodes = maps_doc
                .get(kind.name())
                .and_then(|m| m.get("nodes"))
                .and_then(Value::as_array)
                .ok_or_else(|| rig_err!("the nodemap fixture has no map '{}'", kind.name()))?;
            maps[kind.index()] = Self::parse_map(kind, nodes)?;
        }
        Ok(Self { model, provenance, errors, image_status, pixel_formats, maps })
    }

    fn parse_map(kind: MapKind, raw_nodes: &[Value]) -> ScriptedResult<MapSpec> {
        let mut index = HashMap::new();
        for (i, raw) in raw_nodes.iter().enumerate() {
            let name = raw
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| rig_err!("{}: node {i} has no name", kind.name()))?;
            if index.insert(name.to_owned(), i).is_some() {
                return Err(rig_err!("{}: duplicate node {name}", kind.name()));
            }
        }
        let reference = |raw: &Value, key: &str, name: &str| -> ScriptedResult<Option<usize>> {
            match raw.get(key).and_then(Value::as_str) {
                None => Ok(None),
                Some(target) => index
                    .get(target)
                    .copied()
                    .map(Some)
                    .ok_or_else(|| rig_err!("node {name}: {key} names unknown node {target}")),
            }
        };
        let mut nodes = Vec::with_capacity(raw_nodes.len());
        for raw in raw_nodes {
            let name = raw["name"].as_str().unwrap_or_default().to_owned();
            let ty = parse_node_type(
                raw.get("type").and_then(Value::as_str).unwrap_or_default(),
                &name,
            )?;
            let (access_idle, access_streaming) = match raw.get("access") {
                Some(Value::String(mode)) => {
                    let mode = parse_access(mode, &name)?;
                    (mode, mode)
                }
                Some(Value::Object(by_state)) => {
                    let get = |state: &str| -> ScriptedResult<AccessMode> {
                        let text = by_state
                            .get(state)
                            .and_then(Value::as_str)
                            .ok_or_else(|| rig_err!("node {name}: no access mode for '{state}'"))?;
                        parse_access(text, &name)
                    };
                    (get("idle")?, get("streaming")?)
                }
                _ => return Err(rig_err!("node {name}: no access mode")),
            };
            let default = match raw.get("value") {
                Some(value) if !value.is_null() => {
                    Some(typed_value(ty, value, &format!("node {name} default"))?)
                }
                _ => None,
            };
            let mut entries = Vec::new();
            if let Some(list) = raw.get("entries").and_then(Value::as_array) {
                for entry in list {
                    let symbol = entry.get("name").and_then(Value::as_str);
                    let value = entry.get("value").and_then(Value::as_i64);
                    match (symbol, value) {
                        (Some(symbol), Some(value)) => entries.push((symbol.to_owned(), value)),
                        _ => return Err(rig_err!("node {name}: malformed enumeration entry {entry}")),
                    }
                }
            }
            let dynamic = match raw.get("dynamic").and_then(Value::as_str) {
                None => None,
                Some(text) => Some(
                    Dynamic::parse(text)
                        .filter(|d| d.allowed_in(kind))
                        .ok_or_else(|| rig_err!("node {name}: no behaviour '{text}' for a {} node", kind.name()))?,
                ),
            };
            let effect = match raw.get("effect").and_then(Value::as_str) {
                None => None,
                Some(text) => Some(
                    Effect::parse(text)
                        .filter(|e| e.allowed_in(kind))
                        .ok_or_else(|| rig_err!("node {name}: no effect '{text}' for a {} node", kind.name()))?,
                ),
            };
            let spec = NodeSpec {
                ty,
                access_idle,
                access_streaming,
                default,
                entries,
                min: raw.get("min").filter(|v| !v.is_null()).cloned(),
                max: raw.get("max").filter(|v| !v.is_null()).cloned(),
                max_node: reference(raw, "max_node", &name)?,
                selected_by: reference(raw, "selected_by", &name)?,
                persistent: raw.get("persistent").and_then(Value::as_bool).unwrap_or(false),
                dynamic,
                effect,
                name,
            };
            if spec.has_value() && spec.default.is_none() {
                return Err(rig_err!("node {}: a {:?} node needs a default value", spec.name, spec.ty));
            }
            nodes.push(spec);
        }
        for spec in &nodes {
            if let Some(selector) = spec.selected_by {
                if nodes[selector].ty != InterfaceType::Enumeration {
                    return Err(rig_err!("node {}: its selector is not an enumeration", spec.name));
                }
            }
        }
        Ok(MapSpec { nodes, index })
    }

    /// Load `<dir>/<model>.json`.
    pub fn load(dir: &Path, model: &str) -> ScriptedResult<Self> {
        let path = if Path::new(model).is_absolute() {
            PathBuf::from(model)
        } else {
            dir.join(format!("{model}.json"))
        };
        let text = std::fs::read_to_string(&path)
            .map_err(|e| rig_err!("cannot read nodemap fixture {}: {e}", path.display()))?;
        let document: Value = serde_json::from_str(&text)
            .map_err(|e| rig_err!("nodemap fixture {} is not JSON: {e}", path.display()))?;
        Self::from_json(&document).map_err(|e| rig_err!("{}: {e}", path.display()))
    }

    /// The fixture's `model` string.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The fixture's `provenance` (`synthetic`, or `hw:<model>:<serial-hash>`).
    pub fn provenance(&self) -> &str {
        &self.provenance
    }

    /// `(name, principal interface type)` of every node of the `kind` nodemap,
    /// in fixture order.
    pub fn nodes(&self, kind: NodeMapKind) -> Vec<(String, InterfaceType)> {
        self.map(MapKind::from_node_map_kind(kind)).nodes.iter().map(|n| (n.name.clone(), n.ty)).collect()
    }

    fn map(&self, kind: MapKind) -> &MapSpec {
        &self.maps[kind.index()]
    }

    /// The `SpinnakerException` for an entry of the fixture's `errors` table,
    /// with `{field}` placeholders filled in.
    fn error(&self, name: &str, fields: &[(&str, String)]) -> SpinError {
        match self.errors.get(name) {
            Some((code, template)) => {
                let mut message = template.clone();
                for (field, text) in fields {
                    message = message.replace(&format!("{{{field}}}"), text);
                }
                SpinError::spinnaker(SpinErrorCode(*code), message)
            }
            // An error the fixture does not name: the generic SDK error.
            None => surface::fallback_error(SpinErrorCode::ERROR),
        }
    }

    fn has_error(&self, name: &str) -> bool {
        self.errors.contains_key(name)
    }
}

/// The default fixture directory: `rust_acquisition/fixtures/nodemap` of the
/// source tree this crate was built from.
pub fn default_nodemap_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/nodemap")
}

// ---------------------------------------------------------------------------
// The rig description (the `rig` section of a scenario)
// ---------------------------------------------------------------------------

/// `rig.pacing.mode`: when frames become available (never what they contain).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PacingMode {
    /// Frame `n` is available `(n - 1) / rate` after the stream starts.
    #[default]
    Realtime,
    /// Frames are available immediately.
    Unpaced,
}

/// `rig.pacing`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PacingSpec {
    pub mode: PacingMode,
    /// Pacing rate; default: the camera's `AcquisitionFrameRate`.
    pub rate_hz: Option<f64>,
    /// Delay between the start trigger and frame 1, in seconds.
    pub start_delay_s: f64,
}

/// `rig.clock`: the virtual device clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockSpec {
    /// The value `TimestampLatch` stores.
    pub device_time_ns: i64,
    /// Added after every latch.
    pub advance_per_latch_ns: i64,
}

impl Default for ClockSpec {
    fn default() -> Self {
        Self { device_time_ns: 1_000_000_000_000, advance_per_latch_ns: 0 }
    }
}

/// `rig.interfaces[]`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InterfaceSpec {
    /// Interface id; default `fake-iface-<index>`.
    pub id: Option<String>,
    /// Nodemap fixture; default `rig.nodemap`.
    pub model: Option<String>,
    /// Initial values of TL-interface nodes.
    pub nodes: Vec<(String, Value)>,
}

/// `rig.cameras[].state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitialState {
    #[default]
    Present,
    /// Not enumerated until restored.
    Absent,
    /// Enumerated, but every access fails.
    Dead,
}

/// `rig.cameras[].dead_mode`: how a dead camera fails access checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeadMode {
    /// Access checks report `NA`, so `SimpleCam` raises `CameraError`.
    #[default]
    Unreadable,
    /// Access checks fail with `[-1002]`.
    Raise,
}

/// `rig.cameras[].serial_data`: the default `ChunkSerialData` per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SerialDataMode {
    /// Empty.
    #[default]
    None,
    /// The 5-byte, 7-bits-per-byte little-endian frame counter the trigger
    /// box sends.
    Counter7,
}

/// Which acquisitions (1-based `BeginAcquisition` count) an event applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquisitionSelector {
    Nth(u64),
    All,
}

/// What a frame-script event does.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameEventKind {
    /// Sensor frames `frame ... frame + count - 1` are never delivered.
    Drop { count: i64 },
    /// The frame is delivered with `IsIncomplete()` true.
    Incomplete { status: i32 },
    /// `GetNextImage` fails `times` times when this frame is due (`-1`: every
    /// call from now on), then delivers it.
    Error { error: String, code: Option<i32>, message: Option<String>, times: i64, dead: bool },
    /// From this frame on the camera is dead.
    Disconnect,
    /// This frame and all later ones become available `seconds` later.
    Stall { seconds: f64 },
    /// From this frame on `GetNextImage` blocks until the acquisition ends.
    Silent,
    /// From this frame on frame ids continue from `value`.
    FrameId { value: i64 },
    /// From this frame on timestamps are shifted by `delta_ns`.
    TimestampShift { delta_ns: i64 },
    /// This frame's timestamp is exactly `value`.
    Timestamp { value: i64 },
    /// `ChunkSerialData` for this frame (one `char` per scripted byte).
    SerialData { text: String },
    /// Reading the pixel data of this frame fails.
    BadArray,
}

/// One event of a camera's frame script (`rig.cameras[].events[]`).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameEvent {
    /// Sensor frame number, 1-based per acquisition.
    pub frame: i64,
    pub acquisition: AcquisitionSelector,
    pub kind: FrameEventKind,
}

/// One scripted camera (`rig.cameras[]`).
#[derive(Debug, Clone, PartialEq)]
pub struct CameraSpec {
    pub serial: String,
    /// Index into `rig.interfaces`.
    pub interface: usize,
    pub model: Option<String>,
    pub state: InitialState,
    pub dead_mode: DeadMode,
    /// `(width, height)`.
    pub sensor: Option<(i64, i64)>,
    pub pixel_format: Option<String>,
    pub frame_rate: Option<f64>,
    /// Initial values of camera-nodemap nodes.
    pub nodes: Vec<(String, Value)>,
    pub tl_device_nodes: Vec<(String, Value)>,
    pub tl_stream_nodes: Vec<(String, Value)>,
    pub ip: Option<String>,
    pub mac: Option<String>,
    pub first_frame_id: i64,
    pub timestamp_offset_ns: i64,
    pub timestamp_jitter_ns: Vec<i64>,
    pub chunk_frame_id_offset: i64,
    pub serial_data: SerialDataMode,
    pub serial_counter_start: i64,
    /// `GevIEEE1588OffsetFromMasterLatched` per latch; the last repeats.
    pub ptp_offsets_ns: Vec<i64>,
    /// `DeviceTemperature` per read; the last repeats.
    pub temperatures_c: Vec<f64>,
    /// `TransferQueueOverflowCount` per read; the last repeats.
    pub transfer_queue_overflow: Vec<i64>,
    /// `StreamDroppedFrameCount` per read; the last repeats.
    pub stream_dropped: Vec<i64>,
    pub events: Vec<FrameEvent>,
}

impl CameraSpec {
    /// A present camera with the fixture's defaults.
    pub fn new(serial: impl Into<String>) -> Self {
        Self {
            serial: serial.into(),
            interface: 0,
            model: None,
            state: InitialState::Present,
            dead_mode: DeadMode::Unreadable,
            sensor: None,
            pixel_format: None,
            frame_rate: None,
            nodes: Vec::new(),
            tl_device_nodes: Vec::new(),
            tl_stream_nodes: Vec::new(),
            ip: None,
            mac: None,
            first_frame_id: 1,
            timestamp_offset_ns: 0,
            timestamp_jitter_ns: Vec::new(),
            chunk_frame_id_offset: 0,
            serial_data: SerialDataMode::None,
            serial_counter_start: 0,
            ptp_offsets_ns: Vec::new(),
            temperatures_c: Vec::new(),
            transfer_queue_overflow: Vec::new(),
            stream_dropped: Vec::new(),
            events: Vec::new(),
        }
    }
}

/// The scripted hardware: the `rig` section of a scenario.
#[derive(Debug, Clone, PartialEq)]
pub struct RigSpec {
    /// Default nodemap fixture name.
    pub nodemap: String,
    /// Interfaces in enumeration order; empty means one `fake-iface-0`.
    pub interfaces: Vec<InterfaceSpec>,
    /// Cameras in enumeration (index) order.
    pub cameras: Vec<CameraSpec>,
    pub clock: ClockSpec,
    pub pacing: PacingSpec,
}

impl Default for RigSpec {
    fn default() -> Self {
        Self {
            nodemap: "synthetic_bfs".to_owned(),
            interfaces: Vec::new(),
            cameras: Vec::new(),
            clock: ClockSpec::default(),
            pacing: PacingSpec::default(),
        }
    }
}

/// Field-by-field reader of a JSON object that rejects unknown keys, so a
/// misspelt scenario key is an error instead of a silently ignored script.
struct Fields<'a> {
    what: String,
    object: &'a Map<String, Value>,
    seen: HashSet<&'static str>,
}

impl<'a> Fields<'a> {
    fn new(what: impl Into<String>, value: &'a Value) -> ScriptedResult<Self> {
        let what = what.into();
        let object = value.as_object().ok_or_else(|| rig_err!("{what}: expected a mapping, got {value}"))?;
        Ok(Self { what, object, seen: HashSet::new() })
    }

    fn get(&mut self, key: &'static str) -> Option<&'a Value> {
        self.seen.insert(key);
        self.object.get(key).filter(|v| !v.is_null())
    }

    fn bad(&self, key: &str, expected: &str, value: &Value) -> ScriptedError {
        rig_err!("{}.{key}: expected {expected}, got {value}", self.what)
    }

    fn int(&mut self, key: &'static str) -> ScriptedResult<Option<i64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_i64().filter(|_| !v.is_f64()).map(Some).ok_or_else(|| self.bad(key, "an integer", v)),
        }
    }

    fn num(&mut self, key: &'static str) -> ScriptedResult<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| self.bad(key, "a number", v)),
        }
    }

    fn boolean(&mut self, key: &'static str) -> ScriptedResult<Option<bool>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_bool().map(Some).ok_or_else(|| self.bad(key, "a boolean", v)),
        }
    }

    fn string(&mut self, key: &'static str) -> ScriptedResult<Option<String>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v.as_str().map(|s| Some(s.to_owned())).ok_or_else(|| self.bad(key, "a string", v)),
        }
    }

    /// A list of integers; a bare integer is a one-element list (Python's
    /// `_scripted` accepts both).
    fn int_list(&mut self, key: &'static str) -> ScriptedResult<Vec<i64>> {
        match self.get(key) {
            None => Ok(Vec::new()),
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| v.as_i64().filter(|_| !v.is_f64()).ok_or_else(|| self.bad(key, "integers", v)))
                .collect(),
            Some(v) => v.as_i64().filter(|_| !v.is_f64()).map(|x| vec![x]).ok_or_else(|| self.bad(key, "a list of integers", v)),
        }
    }

    fn num_list(&mut self, key: &'static str) -> ScriptedResult<Vec<f64>> {
        match self.get(key) {
            None => Ok(Vec::new()),
            Some(Value::Array(items)) => {
                items.iter().map(|v| v.as_f64().ok_or_else(|| self.bad(key, "numbers", v))).collect()
            }
            Some(v) => v.as_f64().map(|x| vec![x]).ok_or_else(|| self.bad(key, "a list of numbers", v)),
        }
    }

    /// A `{node name: value}` mapping, in document order.
    fn node_values(&mut self, key: &'static str) -> ScriptedResult<Vec<(String, Value)>> {
        match self.get(key) {
            None => Ok(Vec::new()),
            Some(Value::Object(map)) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            Some(v) => Err(self.bad(key, "a mapping of node values", v)),
        }
    }

    fn finish(self) -> ScriptedResult<()> {
        let mut unknown: Vec<&str> =
            self.object.keys().map(String::as_str).filter(|k| !self.seen.contains(k)).collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            unknown.sort_unstable();
            Err(rig_err!("{}: unknown key(s) {unknown:?}", self.what))
        }
    }
}

fn to_i32(value: i64, what: &str) -> ScriptedResult<i32> {
    i32::try_from(value).map_err(|_| rig_err!("{what}: {value} does not fit a 32-bit integer"))
}

impl FrameEvent {
    fn from_json(what: &str, value: &Value) -> ScriptedResult<Self> {
        let mut f = Fields::new(what, value)?;
        let kind_name = f.string("kind")?.ok_or_else(|| rig_err!("{what}: an event needs a 'kind'"))?;
        let frame = f.int("frame")?.ok_or_else(|| rig_err!("{what}: an event needs a 'frame'"))?;
        let acquisition = match f.get("acquisition") {
            None => AcquisitionSelector::Nth(1),
            Some(Value::String(s)) if s == "all" => AcquisitionSelector::All,
            Some(v) => AcquisitionSelector::Nth(
                v.as_u64().ok_or_else(|| rig_err!("{what}.acquisition: expected a positive integer or 'all', got {v}"))?,
            ),
        };
        let kind = match kind_name.as_str() {
            "drop" => FrameEventKind::Drop { count: f.int("count")?.unwrap_or(1) },
            "incomplete" => FrameEventKind::Incomplete {
                status: to_i32(f.int("status")?.unwrap_or(9), what)?,
            },
            "error" => FrameEventKind::Error {
                error: f.string("error")?.unwrap_or_else(|| "generic".to_owned()),
                code: f.int("code")?.map(|c| to_i32(c, what)).transpose()?,
                message: f.string("message")?,
                times: f.int("times")?.unwrap_or(1),
                dead: f.boolean("dead")?.unwrap_or(false),
            },
            "disconnect" => FrameEventKind::Disconnect,
            "stall" => FrameEventKind::Stall {
                seconds: f.num("seconds")?.ok_or_else(|| rig_err!("{what}: a stall needs 'seconds'"))?,
            },
            "silent" => FrameEventKind::Silent,
            "frame_id" => FrameEventKind::FrameId {
                value: f.int("value")?.ok_or_else(|| rig_err!("{what}: frame_id needs 'value'"))?,
            },
            "timestamp_shift" => FrameEventKind::TimestampShift {
                delta_ns: f.int("delta_ns")?.ok_or_else(|| rig_err!("{what}: timestamp_shift needs 'delta_ns'"))?,
            },
            "timestamp" => FrameEventKind::Timestamp {
                value: f.int("value")?.ok_or_else(|| rig_err!("{what}: timestamp needs 'value'"))?,
            },
            "serial_data" => {
                let hex_text = f.string("hex")?;
                let text = f.string("text")?;
                let text = match hex_text {
                    // Each byte becomes one character (latin-1), so NUL and
                    // bytes >= 0x80 can be scripted.
                    Some(h) => hex::decode(&h)
                        .map_err(|e| rig_err!("{what}.hex: {e}"))?
                        .into_iter()
                        .map(char::from)
                        .collect(),
                    None => text.unwrap_or_default(),
                };
                FrameEventKind::SerialData { text }
            }
            "bad_array" => FrameEventKind::BadArray,
            other => return Err(rig_err!("{what}: unknown event kind {other:?}")),
        };
        f.finish()?;
        Ok(Self { frame, acquisition, kind })
    }
}

impl CameraSpec {
    fn from_json(index: usize, value: &Value) -> ScriptedResult<Self> {
        let what = format!("rig.cameras[{index}]");
        let mut f = Fields::new(what.clone(), value)?;
        let serial = match f.get("serial") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) if n.is_u64() => n.to_string(),
            Some(other) => return Err(rig_err!("{what}.serial: expected a string, got {other}")),
            None => return Err(rig_err!("{what}: a camera needs a 'serial'")),
        };
        let mut spec = Self::new(serial);
        if let Some(i) = f.int("interface")? {
            spec.interface = usize::try_from(i).map_err(|_| rig_err!("{what}.interface: negative"))?;
        }
        spec.model = f.string("model")?;
        spec.state = match f.string("state")?.as_deref() {
            None | Some("present") => InitialState::Present,
            Some("absent") => InitialState::Absent,
            Some("dead") => InitialState::Dead,
            Some(other) => return Err(rig_err!("{what}.state: unknown state {other:?}")),
        };
        spec.dead_mode = match f.string("dead_mode")?.as_deref() {
            None | Some("unreadable") => DeadMode::Unreadable,
            Some("raise") => DeadMode::Raise,
            Some(_) => return Err(rig_err!("cam:{}: dead_mode must be 'unreadable' or 'raise'", spec.serial)),
        };
        if let Some(sensor) = f.get("sensor") {
            let mut s = Fields::new(format!("{what}.sensor"), sensor)?;
            let width = s.int("width")?.ok_or_else(|| rig_err!("{what}.sensor: no width"))?;
            let height = s.int("height")?.ok_or_else(|| rig_err!("{what}.sensor: no height"))?;
            s.finish()?;
            spec.sensor = Some((width, height));
        }
        spec.pixel_format = f.string("pixel_format")?;
        spec.frame_rate = f.num("frame_rate")?;
        spec.nodes = f.node_values("nodes")?;
        spec.tl_device_nodes = f.node_values("tl_device_nodes")?;
        spec.tl_stream_nodes = f.node_values("tl_stream_nodes")?;
        spec.ip = f.string("ip")?;
        spec.mac = f.string("mac")?;
        spec.first_frame_id = f.int("first_frame_id")?.unwrap_or(1);
        spec.timestamp_offset_ns = f.int("timestamp_offset_ns")?.unwrap_or(0);
        spec.timestamp_jitter_ns = f.int_list("timestamp_jitter_ns")?;
        spec.chunk_frame_id_offset = f.int("chunk_frame_id_offset")?.unwrap_or(0);
        spec.serial_data = match f.string("serial_data")?.as_deref() {
            None | Some("none") => SerialDataMode::None,
            Some("counter7") => SerialDataMode::Counter7,
            Some(other) => return Err(rig_err!("cam:{}: unknown serial_data mode {other:?}", spec.serial)),
        };
        spec.serial_counter_start = f.int("serial_counter_start")?.unwrap_or(0);
        spec.ptp_offsets_ns = f.int_list("ptp_offsets_ns")?;
        spec.temperatures_c = f.num_list("temperatures_c")?;
        spec.transfer_queue_overflow = f.int_list("transfer_queue_overflow")?;
        spec.stream_dropped = f.int_list("stream_dropped")?;
        if let Some(events) = f.get("events") {
            let list = events.as_array().ok_or_else(|| rig_err!("{what}.events: expected a list"))?;
            for (i, event) in list.iter().enumerate() {
                spec.events.push(FrameEvent::from_json(&format!("{what}.events[{i}]"), event)?);
            }
        }
        f.finish()?;
        Ok(spec)
    }
}

impl RigSpec {
    /// Parse the `rig` mapping of a scenario (as JSON). Unknown keys are
    /// errors.
    pub fn from_json(value: &Value) -> ScriptedResult<Self> {
        let mut f = Fields::new("rig", value)?;
        let mut rig = Self::default();
        if let Some(model) = f.string("nodemap")? {
            rig.nodemap = model;
        }
        if let Some(interfaces) = f.get("interfaces") {
            let list = interfaces.as_array().ok_or_else(|| rig_err!("rig.interfaces: expected a list"))?;
            for (i, raw) in list.iter().enumerate() {
                let mut g = Fields::new(format!("rig.interfaces[{i}]"), raw)?;
                let spec = InterfaceSpec {
                    id: g.string("id")?,
                    model: g.string("model")?,
                    nodes: g.node_values("nodes")?,
                };
                g.finish()?;
                rig.interfaces.push(spec);
            }
        }
        if let Some(cameras) = f.get("cameras") {
            let list = cameras.as_array().ok_or_else(|| rig_err!("rig.cameras: expected a list"))?;
            for (i, raw) in list.iter().enumerate() {
                rig.cameras.push(CameraSpec::from_json(i, raw)?);
            }
        }
        if let Some(clock) = f.get("clock") {
            let mut g = Fields::new("rig.clock", clock)?;
            if let Some(v) = g.int("device_time_ns")? {
                rig.clock.device_time_ns = v;
            }
            if let Some(v) = g.int("advance_per_latch_ns")? {
                rig.clock.advance_per_latch_ns = v;
            }
            g.finish()?;
        }
        if let Some(pacing) = f.get("pacing") {
            let mut g = Fields::new("rig.pacing", pacing)?;
            rig.pacing.mode = match g.string("mode")?.as_deref() {
                None | Some("realtime") => PacingMode::Realtime,
                Some("unpaced") => PacingMode::Unpaced,
                Some(other) => return Err(rig_err!("rig.pacing.mode: unknown mode {other:?}")),
            };
            rig.pacing.rate_hz = g.num("rate_hz")?.filter(|r| *r != 0.0);
            rig.pacing.start_delay_s = g.num("start_delay_s")?.unwrap_or(0.0);
            g.finish()?;
        }
        f.finish()?;
        Ok(rig)
    }
}

/// A scenario file: the rig, plus the whole document for the driver (config,
/// steps, faults), which this module does not interpret.
#[derive(Debug, Clone, PartialEq)]
pub struct Scenario {
    pub name: String,
    pub description: String,
    /// Real-time deadline of a scenario run in seconds (default 120).
    pub deadline_s: f64,
    /// The scripted hardware.
    pub rig: RigSpec,
    /// `steps`, uninterpreted. The fake-level steps (`kill_camera`,
    /// `remove_camera`, `restore_camera`) can be applied with
    /// [`ScriptedRig::apply_intervention`].
    pub steps: Vec<Value>,
    /// The whole scenario as JSON. Integer mapping keys (camera serials under
    /// `config.camera-info`) are rendered as decimal strings.
    pub document: Value,
}

/// Convert a `yaml.safe_load` result to JSON.
fn py_to_json(value: &PyValue, path: &str) -> ScriptedResult<Value> {
    Ok(match value {
        PyValue::None => Value::Null,
        PyValue::Bool(b) => Value::Bool(*b),
        PyValue::Int(i) => match (i.to_i64(), i.to_u64()) {
            (Some(v), _) => Value::from(v),
            (None, Some(v)) => Value::from(v),
            _ => return Err(rig_err!("{path}: integer {i} does not fit 64 bits")),
        },
        PyValue::Float(x) => serde_json::Number::from_f64(*x)
            .map(Value::Number)
            .ok_or_else(|| rig_err!("{path}: non-finite number"))?,
        PyValue::Str(s) => Value::String(
            s.as_str().ok_or_else(|| rig_err!("{path}: string is not valid Unicode"))?.to_owned(),
        ),
        PyValue::List(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(i, item)| py_to_json(item, &format!("{path}[{i}]")))
                .collect::<ScriptedResult<_>>()?,
        ),
        PyValue::Dict(pairs) => {
            let mut map = Map::new();
            for (key, item) in pairs {
                let key = match key {
                    PyValue::Str(s) => s
                        .as_str()
                        .ok_or_else(|| rig_err!("{path}: key is not valid Unicode"))?
                        .to_owned(),
                    PyValue::Int(i) => i.to_string(),
                    other => return Err(rig_err!("{path}: unsupported mapping key of type {}", other.type_name())),
                };
                let item = py_to_json(item, &format!("{path}.{key}"))?;
                map.insert(key, item);
            }
            Value::Object(map)
        }
    })
}

impl Scenario {
    /// Parse a scenario from its JSON form (for example
    /// `fixtures/engine/<name>/scenario.json`, the scenario as the oracle ran
    /// it).
    pub fn from_json(document: Value) -> ScriptedResult<Self> {
        let object = document.as_object().ok_or_else(|| rig_err!("a scenario is a mapping"))?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| rig_err!("a scenario needs a 'name'"))?
            .to_owned();
        let description = object.get("description").and_then(Value::as_str).unwrap_or("").to_owned();
        let deadline_s = match object.get("deadline_s") {
            None | Some(Value::Null) => 120.0,
            Some(v) => v.as_f64().ok_or_else(|| rig_err!("deadline_s: expected a number, got {v}"))?,
        };
        let rig = RigSpec::from_json(object.get("rig").ok_or_else(|| rig_err!("scenario {name}: no 'rig'"))?)
            .map_err(|e| rig_err!("scenario {name}: {e}"))?;
        let steps = match object.get("steps") {
            Some(Value::Array(steps)) => steps.clone(),
            None | Some(Value::Null) => Vec::new(),
            Some(other) => return Err(rig_err!("scenario {name}: steps: expected a list, got {other}")),
        };
        Ok(Self { name, description, deadline_s, rig, steps, document })
    }

    /// Parse a scenario YAML document with `yaml.safe_load` semantics
    /// (`pycompat::yaml`).
    pub fn from_yaml_str(text: &str) -> ScriptedResult<Self> {
        let loaded = pycompat::yaml::load_str(text).map_err(|e| rig_err!("scenario YAML: {e}"))?;
        Self::from_json(py_to_json(&loaded, "scenario")?)
    }

    /// Read and parse a scenario YAML file.
    pub fn from_yaml_file(path: impl AsRef<Path>) -> ScriptedResult<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| rig_err!("cannot read scenario {}: {e}", path.display()))?;
        Self::from_yaml_str(&text).map_err(|e| rig_err!("{}: {e}", path.display()))
    }
}

// ---------------------------------------------------------------------------
// The node-op log
// ---------------------------------------------------------------------------

/// A value in a node-op log entry.
#[derive(Debug, Clone, PartialEq)]
pub enum OpValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl OpValue {
    /// The value as JSON, typed as Python's `json.dumps` types it.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Bool(v) => Value::Bool(*v),
            Self::Int(v) => Value::from(*v),
            Self::Float(v) => serde_json::Number::from_f64(*v).map_or(Value::Null, Value::Number),
            Self::Str(v) => Value::String(v.clone()),
        }
    }
}

impl From<&NodeValue> for OpValue {
    fn from(value: &NodeValue) -> Self {
        match value {
            NodeValue::Int(v) => Self::Int(*v),
            NodeValue::Float(v) => Self::Float(*v),
            NodeValue::Bool(v) => Self::Bool(*v),
            NodeValue::Str(v) => Self::Str(v.clone()),
        }
    }
}

/// Where in a phase a call was made (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    Setup,
    Grab,
    Teardown,
}

impl Part {
    /// The name in the log.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Grab => "grab",
            Self::Teardown => "teardown",
        }
    }
}

/// The op name of an access-mode read ([`Node::access_mode`]): the Rust
/// counterpart of `fake_pyspin`'s `is_available`/`is_readable`/`is_writable`.
pub const OP_ACCESS: &str = "access";

/// One entry of the node-op log, in `fake_pyspin`'s format.
#[derive(Debug, Clone, PartialEq)]
pub struct OpEntry {
    /// Position in the global log.
    pub seq: u64,
    /// Ordinal of the calling thread, in order of first appearance in this
    /// log (diagnostic only).
    pub thread: u32,
    /// `system`, `iface:<id>` or `cam:<serial>`.
    pub scope: Arc<str>,
    /// `camera`, `tl_device`, `tl_stream`, `tl_interface` or `tl_system`;
    /// absent for handle-level calls.
    pub map: Option<&'static str>,
    pub op: &'static str,
    pub node: Option<String>,
    pub value: Option<OpValue>,
    /// Call arguments (discovery flags, serial, index), in order.
    pub args: Vec<(&'static str, OpValue)>,
    /// `str(exception)` when the call failed.
    pub error: Option<String>,
    /// The label set by the driver ([`OpLog::set_phase`]).
    pub phase: Arc<str>,
    pub part: Part,
}

impl OpEntry {
    /// The entry as a JSON object with `fake_pyspin`'s keys, in its order;
    /// absent fields are omitted.
    pub fn to_json(&self) -> Value {
        let mut entry = Map::new();
        entry.insert("seq".to_owned(), json!(self.seq));
        entry.insert("thread".to_owned(), json!(self.thread));
        entry.insert("scope".to_owned(), json!(&*self.scope));
        if let Some(map) = self.map {
            entry.insert("map".to_owned(), json!(map));
        }
        entry.insert("op".to_owned(), json!(self.op));
        if let Some(node) = &self.node {
            entry.insert("node".to_owned(), json!(node));
        }
        if let Some(value) = &self.value {
            entry.insert("value".to_owned(), value.to_json());
        }
        if !self.args.is_empty() {
            let args: Map<String, Value> =
                self.args.iter().map(|(k, v)| ((*k).to_owned(), v.to_json())).collect();
            entry.insert("args".to_owned(), Value::Object(args));
        }
        if let Some(error) = &self.error {
            entry.insert("error".to_owned(), json!(error));
        }
        entry.insert("phase".to_owned(), json!(&*self.phase));
        entry.insert("part".to_owned(), json!(self.part.as_str()));
        Value::Object(entry)
    }

    /// `true` for a successful node or nodemap lookup (`GetNodeMap`,
    /// `GetNode` that found its node): entries a comparison may have to skip
    /// where Python reached the node through a cached or QuickSpin pointer.
    pub fn is_successful_lookup(&self) -> bool {
        self.error.is_none()
            && match self.op {
                "GetNodeMap" => true,
                "GetNode" => self.value == Some(OpValue::Bool(true)),
                _ => false,
            }
    }
}

/// The fields of an entry that a comparison with the oracle uses: everything
/// except `seq` and `thread`.
const COMPARED_KEYS: [&str; 8] = ["scope", "map", "op", "node", "value", "args", "error", "phase"];

fn oracle_predicate(op: &str) -> Option<fn(AccessMode) -> bool> {
    match op {
        "is_available" => Some(AccessMode::is_available),
        "is_readable" => Some(AccessMode::is_readable),
        "is_writable" => Some(AccessMode::is_writable),
        "is_implemented" => Some(AccessMode::is_implemented),
        _ => None,
    }
}

fn same_place(rust: &Value, oracle: &Value) -> bool {
    ["scope", "map", "node", "phase", "part"].iter().all(|k| rust.get(*k) == oracle.get(*k))
}

/// One Rust `access` entry against one oracle `is_*` entry.
fn access_matches(rust: &Value, oracle: &Value) -> Result<(), String> {
    let describe = || format!("rust {rust} vs oracle {oracle}");
    if !same_place(rust, oracle) {
        return Err(format!("access check of another node or phase: {}", describe()));
    }
    let predicate = oracle
        .get("op")
        .and_then(Value::as_str)
        .and_then(oracle_predicate)
        .ok_or_else(|| format!("expected an access check: {}", describe()))?;
    match (oracle.get("error"), rust.get("error")) {
        (Some(want), Some(got)) if want == got => Ok(()),
        (None, None) => {
            let mode = rust
                .get("value")
                .and_then(Value::as_str)
                .and_then(parse_access_name)
                .ok_or_else(|| format!("access entry without a mode: {}", describe()))?;
            if oracle.get("value") == Some(&Value::Bool(predicate(mode))) {
                Ok(())
            } else {
                Err(format!("access mode disagrees with the oracle's result: {}", describe()))
            }
        }
        _ => Err(format!("access check error differs: {}", describe())),
    }
}

/// Compare a Rust node-op log (entries as [`OpEntry::to_json`] gives them)
/// with an oracle log (`fake_pyspin` entries as JSON, for example the lines
/// of `fixtures/engine/<scenario>/nodeops/<serial>.cst.jsonl`).
///
/// Entries are compared in order on `scope`, `map`, `op`, `node`, `value`,
/// `args`, `error`, `phase` and `part`; `seq` and `thread` are ignored. The
/// one structural difference is the access check: a run of consecutive Rust
/// `access` entries of one node matches a run of consecutive oracle
/// `is_available`/`is_readable`/`is_writable` entries of that node when both
/// runs are non-empty and every oracle result equals the predicate applied to
/// the Rust mode (pairwise when the runs have equal length, otherwise all
/// Rust entries of the run must be identical). A failed check matches on the
/// error text.
///
/// Returns the first difference as text.
pub fn diff_oracle_log(rust: &[Value], oracle: &[Value]) -> Result<(), String> {
    let is_access = |e: &Value| e.get("op").and_then(Value::as_str) == Some(OP_ACCESS);
    let is_check =
        |e: &Value| e.get("op").and_then(Value::as_str).and_then(oracle_predicate).is_some();
    let (mut i, mut j) = (0, 0);
    while i < rust.len() && j < oracle.len() {
        if is_access(&rust[i]) {
            let mut i_end = i + 1;
            while i_end < rust.len() && is_access(&rust[i_end]) && same_place(&rust[i_end], &rust[i]) {
                i_end += 1;
            }
            let mut j_end = j;
            while j_end < oracle.len() && is_check(&oracle[j_end]) && same_place(&rust[i], &oracle[j_end]) {
                j_end += 1;
            }
            if j_end == j {
                return Err(format!(
                    "entry {i}/{j}: rust made an access check where the oracle did not: rust {} vs oracle {}",
                    rust[i], oracle[j]
                ));
            }
            let (rust_run, oracle_run) = (&rust[i..i_end], &oracle[j..j_end]);
            if rust_run.len() == oracle_run.len() {
                for (r, o) in rust_run.iter().zip(oracle_run) {
                    access_matches(r, o).map_err(|e| format!("entry {i}/{j}: {e}"))?;
                }
            } else {
                let uniform = rust_run
                    .iter()
                    .all(|r| r.get("value") == rust_run[0].get("value") && r.get("error") == rust_run[0].get("error"));
                if !uniform {
                    return Err(format!(
                        "entry {i}/{j}: {} rust access checks with differing results against {} oracle checks",
                        rust_run.len(),
                        oracle_run.len()
                    ));
                }
                for o in oracle_run {
                    access_matches(&rust_run[0], o).map_err(|e| format!("entry {i}/{j}: {e}"))?;
                }
            }
            i = i_end;
            j = j_end;
            continue;
        }
        let (r, o) = (&rust[i], &oracle[j]);
        for key in COMPARED_KEYS.iter().chain(std::iter::once(&"part")) {
            if r.get(*key) != o.get(*key) {
                return Err(format!("entry {i}/{j}: '{key}' differs: rust {r} vs oracle {o}"));
            }
        }
        i += 1;
        j += 1;
    }
    if i < rust.len() {
        return Err(format!("rust has {} extra entries, first: {}", rust.len() - i, rust[i]));
    }
    if j < oracle.len() {
        return Err(format!("the oracle has {} more entries, first: {}", oracle.len() - j, oracle[j]));
    }
    Ok(())
}

/// What a log call records, before the log adds `seq`, `thread`, `phase` and
/// `part`.
#[derive(Debug, Default)]
struct Rec {
    op: &'static str,
    map: Option<MapKind>,
    node: Option<String>,
    value: Option<OpValue>,
    args: Vec<(&'static str, OpValue)>,
    error: Option<String>,
}

impl Rec {
    fn op(op: &'static str) -> Self {
        Self { op, ..Self::default() }
    }

    fn node(op: &'static str, map: MapKind, node: &str) -> Self {
        Self { op, map: Some(map), node: Some(node.to_owned()), ..Self::default() }
    }

    fn value(mut self, value: impl Into<Option<OpValue>>) -> Self {
        self.value = value.into();
        self
    }

    fn arg(mut self, key: &'static str, value: OpValue) -> Self {
        self.args.push((key, value));
        self
    }

    fn outcome<T>(mut self, result: &SpinResult<T>) -> Self {
        if let Err(error) = result {
            self.error = Some(error.to_string());
        }
        self
    }
}

#[derive(Debug)]
struct LogState {
    entries: Vec<OpEntry>,
    enabled: bool,
    phase: Arc<str>,
    /// The thread that set the phase: Python's main thread.
    driver: Option<ThreadId>,
    grab_seen: bool,
    grab_threads: HashSet<ThreadId>,
    threads: HashMap<ThreadId, u32>,
    seq: u64,
}

impl LogState {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            enabled: true,
            phase: Arc::from("init"),
            driver: None,
            grab_seen: false,
            grab_threads: HashSet::new(),
            threads: HashMap::new(),
            seq: 0,
        }
    }

    fn add(&mut self, scope: &Arc<str>, rec: Rec) {
        let thread_id = std::thread::current().id();
        if rec.op == "GetNextImage" {
            self.grab_seen = true;
            self.grab_threads.insert(thread_id);
        }
        if !self.enabled {
            return;
        }
        let part = if self.grab_threads.contains(&thread_id) {
            Part::Grab
        } else if self.grab_seen && self.driver.is_none_or(|driver| driver == thread_id) {
            Part::Teardown
        } else {
            Part::Setup
        };
        let next = u32::try_from(self.threads.len()).unwrap_or(u32::MAX);
        let thread = *self.threads.entry(thread_id).or_insert(next);
        self.entries.push(OpEntry {
            seq: self.seq,
            thread,
            scope: Arc::clone(scope),
            map: rec.map.map(MapKind::name),
            op: rec.op,
            node: rec.node,
            value: rec.value,
            args: rec.args,
            error: rec.error,
            phase: Arc::clone(&self.phase),
            part,
        });
        self.seq += 1;
    }
}

/// The rig's node-op log (`fake_pyspin.control.oplog`). Cheap to clone.
#[derive(Clone)]
pub struct OpLog {
    world: Arc<World>,
}

impl fmt::Debug for OpLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpLog").field("len", &self.len()).finish()
    }
}

impl OpLog {
    /// Set the phase label of the entries that follow (for example
    /// `start#2`), forget which threads grabbed in the previous phase, and
    /// make the calling thread the driver thread: the one whose calls after
    /// the phase's first `GetNextImage` are `teardown` (Python's main thread).
    pub fn set_phase(&self, label: &str) {
        let mut state = self.world.state.lock();
        state.log.phase = Arc::from(label);
        state.log.grab_seen = false;
        state.log.grab_threads.clear();
        state.log.driver = Some(std::thread::current().id());
    }

    /// The current phase label (`init` until the driver sets one).
    pub fn phase(&self) -> String {
        self.world.state.lock().log.phase.to_string()
    }

    /// Make the calling thread the driver thread without changing the phase
    /// (for an engine whose control thread is not the thread that labels the
    /// phases).
    pub fn adopt_driver_thread(&self) {
        self.world.state.lock().log.driver = Some(std::thread::current().id());
    }

    /// Turn recording on or off (long soak runs). `part` tracking continues
    /// while recording is off.
    pub fn set_enabled(&self, enabled: bool) {
        self.world.state.lock().log.enabled = enabled;
    }

    /// Number of entries recorded so far.
    pub fn len(&self) -> usize {
        self.world.state.lock().log.entries.len()
    }

    /// `true` if nothing has been recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A copy of the whole log.
    pub fn snapshot(&self) -> Vec<OpEntry> {
        self.world.state.lock().log.entries.clone()
    }

    /// A copy of the entries from position `start` on (a position previously
    /// returned by [`OpLog::len`]).
    pub fn since(&self, start: usize) -> Vec<OpEntry> {
        let state = self.world.state.lock();
        state.log.entries.get(start..).map(<[OpEntry]>::to_vec).unwrap_or_default()
    }

    /// The per-camera sub-log: the entries with scope `cam:<serial>`.
    pub fn per_camera(&self, serial: &str) -> Vec<OpEntry> {
        let scope = format!("cam:{serial}");
        let state = self.world.state.lock();
        state.log.entries.iter().filter(|e| *e.scope == *scope).cloned().collect()
    }

    /// Remove and return every entry (sequence numbers keep counting).
    pub fn take(&self) -> Vec<OpEntry> {
        std::mem::take(&mut self.world.state.lock().log.entries)
    }
}

// ---------------------------------------------------------------------------
// The scripted world
// ---------------------------------------------------------------------------

/// Who owns a nodemap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Owner {
    System,
    Iface(usize),
    Cam(usize),
}

/// A stored value: plain, or one per entry of the node's selector.
#[derive(Debug, Clone)]
enum Stored {
    Plain(NodeValue),
    PerSelector(Vec<(String, NodeValue)>),
}

/// Values of one nodemap of one device (`fake_pyspin._NodeMapState`).
#[derive(Debug)]
struct MapState {
    kind: MapKind,
    fixture: Arc<NodemapFixture>,
    /// Initial values from the rig, by node index.
    overrides: HashMap<usize, NodeValue>,
    values: Vec<Option<Stored>>,
}

impl MapState {
    fn new(
        kind: MapKind,
        fixture: &Arc<NodemapFixture>,
        overrides: &[(String, Value)],
        typed_overrides: Vec<(&str, NodeValue)>,
    ) -> ScriptedResult<Self> {
        let spec = fixture.map(kind);
        let mut by_index = HashMap::new();
        let mut unknown = Vec::new();
        for (name, raw) in overrides {
            match spec.index.get(name) {
                Some(&idx) => {
                    let node = &spec.nodes[idx];
                    if !node.has_value() {
                        return Err(rig_err!("node override {name}: a {:?} node has no value", node.ty));
                    }
                    by_index.insert(idx, typed_value(node.ty, raw, &format!("node override {name}"))?);
                }
                None => unknown.push(name.clone()),
            }
        }
        if !unknown.is_empty() {
            return Err(rig_err!("node overrides name unknown {} nodes: {unknown:?}", kind.name()));
        }
        // `setdefault` semantics: an explicit node override wins.
        for (name, value) in typed_overrides {
            let idx = *spec
                .index
                .get(name)
                .ok_or_else(|| rig_err!("node overrides name unknown {} nodes: [{name:?}]", kind.name()))?;
            by_index.entry(idx).or_insert(value);
        }
        let mut state = Self {
            kind,
            fixture: Arc::clone(fixture),
            overrides: by_index,
            values: vec![None; spec.nodes.len()],
        };
        state.reset(true);
        Ok(state)
    }

    fn specs(&self) -> &MapSpec {
        self.fixture.map(self.kind)
    }

    fn default(&self, idx: usize) -> Option<Stored> {
        let specs = self.specs();
        let spec = &specs.nodes[idx];
        if !spec.has_value() {
            return None;
        }
        let value = self.overrides.get(&idx).cloned().or_else(|| spec.default.clone())?;
        Some(match spec.selected_by {
            Some(selector) => Stored::PerSelector(
                specs.nodes[selector].entries.iter().map(|(symbol, _)| (symbol.clone(), value.clone())).collect(),
            ),
            None => Stored::Plain(value),
        })
    }

    /// `_NodeMapState.reset`: defaults for every node, keeping persistent
    /// values unless asked to include them.
    fn reset(&mut self, include_persistent: bool) {
        for idx in 0..self.values.len() {
            let spec = &self.specs().nodes[idx];
            if !spec.has_value() {
                continue;
            }
            if spec.persistent && !include_persistent && self.values[idx].is_some() {
                continue;
            }
            self.values[idx] = self.default(idx);
        }
    }

    fn selector_symbol(&self, selector: usize) -> Option<&str> {
        match self.values[selector].as_ref()? {
            Stored::Plain(NodeValue::Str(symbol)) => Some(symbol),
            _ => None,
        }
    }

    /// The stored value (never a dynamic one).
    fn stored(&self, idx: usize) -> Option<NodeValue> {
        match self.values[idx].as_ref()? {
            Stored::Plain(value) => Some(value.clone()),
            Stored::PerSelector(by_entry) => {
                let symbol = self.selector_symbol(self.specs().nodes[idx].selected_by?)?;
                by_entry.iter().find(|(s, _)| s == symbol).map(|(_, v)| v.clone())
            }
        }
    }

    fn stored_by_name(&self, name: &str) -> Option<NodeValue> {
        self.stored(*self.specs().index.get(name)?)
    }

    fn int(&self, name: &str) -> i64 {
        self.stored_by_name(name).and_then(|v| v.as_int()).unwrap_or(0)
    }

    fn text(&self, name: &str) -> String {
        match self.stored_by_name(name) {
            Some(NodeValue::Str(s)) => s,
            _ => String::new(),
        }
    }

    fn put(&mut self, idx: usize, value: NodeValue) {
        let selector = self.specs().nodes[idx].selected_by;
        match selector {
            Some(selector) => {
                let symbol = self.selector_symbol(selector).map(str::to_owned);
                if let (Some(symbol), Some(Stored::PerSelector(by_entry))) = (symbol, self.values[idx].as_mut()) {
                    match by_entry.iter_mut().find(|(s, _)| *s == symbol) {
                        Some(slot) => slot.1 = value,
                        None => by_entry.push((symbol, value)),
                    }
                }
            }
            None => self.values[idx] = Some(Stored::Plain(value)),
        }
    }

    fn put_by_name(&mut self, name: &str, value: NodeValue) {
        if let Some(&idx) = self.specs().index.get(name) {
            self.put(idx, value);
        }
    }
}

/// A frame-script event with its per-acquisition state.
#[derive(Debug, Clone)]
struct LiveEvent {
    frame: i64,
    kind: FrameEventKind,
    /// Remaining failures of an `error` event (`-1`: unlimited).
    left: i64,
}

/// State of one acquisition of one camera (`fake_pyspin._Stream`).
#[derive(Debug)]
struct StreamState {
    started: bool,
    wall_start: Instant,
    start_ns: i64,
    /// Next sensor frame number (1-based).
    next_frame: i64,
    events: Vec<LiveEvent>,
}

impl StreamState {
    fn new(spec: &CameraSpec, ordinal: u64) -> Self {
        let mut events: Vec<LiveEvent> = spec
            .events
            .iter()
            .filter(|e| match e.acquisition {
                AcquisitionSelector::All => true,
                AcquisitionSelector::Nth(n) => n == ordinal,
            })
            .map(|e| LiveEvent {
                frame: e.frame,
                kind: e.kind.clone(),
                left: match &e.kind {
                    FrameEventKind::Error { times, .. } => *times,
                    _ => 0,
                },
            })
            .collect();
        events.sort_by_key(|e| e.frame); // stable, as Python's sorted()
        Self { started: false, wall_start: Instant::now(), start_ns: 0, next_frame: 1, events }
    }
}

/// Everything about one scripted camera that outlives its handles
/// (`fake_pyspin._CameraState`).
#[derive(Debug)]
struct CamState {
    spec: CameraSpec,
    scope: Arc<str>,
    fixture: Arc<NodemapFixture>,
    present: bool,
    dead: bool,
    initialized: bool,
    streaming: bool,
    stream: Option<StreamState>,
    acquisitions: u64,
    images_in_use: i64,
    grabbed: u64,
    latched_timestamp: i64,
    latched_ptp_offset: i64,
    cursor: HashMap<&'static str, usize>,
    last_chunk_frame_id: i64,
    last_chunk_serial: String,
    ip: String,
    mac: String,
    /// `camera`, `tl_device`, `tl_stream`.
    maps: [MapState; 3],
    handles: usize,
    handles_created: u64,
    streams: usize,
    grab_waiters: usize,
}

#[derive(Debug)]
struct IfaceState {
    id: String,
    scope: Arc<str>,
    cameras: Vec<usize>,
    /// What the last updating enumeration saw.
    visible: Vec<usize>,
    map: MapState,
}

#[derive(Debug)]
struct State {
    log: LogState,
    default_fixture: Arc<NodemapFixture>,
    system_scope: Arc<str>,
    system_refs: i64,
    system_map: MapState,
    ifaces: Vec<IfaceState>,
    cams: Vec<CamState>,
    pacing: PacingSpec,
    stall_scale: f64,
    device_time_ns: i64,
    advance_per_latch_ns: i64,
}

fn ipv4_to_int(ip: &str) -> ScriptedResult<i64> {
    let parts: Vec<i64> = ip.split('.').filter_map(|p| p.parse::<u8>().ok().map(i64::from)).collect();
    if parts.len() != 4 || ip.split('.').count() != 4 {
        return Err(rig_err!("invalid IPv4 address {ip:?}"));
    }
    Ok((parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3])
}

fn int_to_ipv4(value: i64) -> String {
    format!("{}.{}.{}.{}", (value >> 24) & 255, (value >> 16) & 255, (value >> 8) & 255, value & 255)
}

fn mac_to_int(mac: &str) -> ScriptedResult<i64> {
    let digits: String = mac.chars().filter(|c| *c != ':' && *c != '-').collect();
    i64::from_str_radix(&digits, 16).map_err(|_| rig_err!("invalid MAC address {mac:?}"))
}

/// Python's `str.format` rendering of a limit as the fixture wrote it.
fn py_limit(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::Number(n)) if n.is_f64() => float_repr(n.as_f64().unwrap_or(f64::NAN)),
        Some(other) => other.to_string(),
    }
}

/// Python's `str()` of a written value inside an error text.
fn py_str(value: &NodeValue) -> String {
    match value {
        NodeValue::Int(v) => v.to_string(),
        NodeValue::Float(v) => float_repr(*v),
        NodeValue::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
        NodeValue::Str(v) => v.clone(),
    }
}

/// `fake_pyspin._to_string`.
fn value_to_string(value: &NodeValue) -> String {
    match value {
        NodeValue::Bool(v) => if *v { "1" } else { "0" }.to_owned(),
        other => py_str(other),
    }
}

impl State {
    fn scope(&self, owner: Owner) -> Arc<str> {
        match owner {
            Owner::System => Arc::clone(&self.system_scope),
            Owner::Iface(i) => Arc::clone(&self.ifaces[i].scope),
            Owner::Cam(i) => Arc::clone(&self.cams[i].scope),
        }
    }

    fn log(&mut self, owner: Owner, rec: Rec) {
        let scope = self.scope(owner);
        self.log.add(&scope, rec);
    }

    /// An entry of the default fixture's error table (`_World.error`).
    fn error(&self, name: &str, fields: &[(&str, String)]) -> SpinError {
        self.default_fixture.error(name, fields)
    }

    fn map(&self, owner: Owner, kind: MapKind) -> &MapState {
        match owner {
            Owner::System => &self.system_map,
            Owner::Iface(i) => &self.ifaces[i].map,
            Owner::Cam(i) => &self.cams[i].maps[kind.index().min(2)],
        }
    }

    fn map_mut(&mut self, owner: Owner, kind: MapKind) -> &mut MapState {
        match owner {
            Owner::System => &mut self.system_map,
            Owner::Iface(i) => &mut self.ifaces[i].map,
            Owner::Cam(i) => &mut self.cams[i].maps[kind.index().min(2)],
        }
    }

    fn check_alive(&self, owner: Owner) -> SpinResult<()> {
        match owner {
            Owner::Cam(i) if self.cams[i].dead => Err(self.error("camera_dead", &[])),
            _ => Ok(()),
        }
    }

    fn check_map(&self, owner: Owner, kind: MapKind) -> SpinResult<()> {
        match owner {
            Owner::Cam(i) if kind == MapKind::Camera && !self.cams[i].initialized => {
                Err(self.error("not_initialized", &[]))
            }
            _ => Ok(()),
        }
    }

    /// `_access_mode`: the mode forced by the device state, else the spec's
    /// mode for the acquisition state.
    fn access(&self, owner: Owner, kind: MapKind, spec: &NodeSpec) -> SpinResult<AccessMode> {
        let streaming = match owner {
            Owner::Cam(i) => {
                let cam = &self.cams[i];
                if cam.dead {
                    return match cam.spec.dead_mode {
                        DeadMode::Raise => Err(self.error("camera_dead", &[])),
                        DeadMode::Unreadable => Ok(AccessMode::NA),
                    };
                }
                if kind == MapKind::Camera && !cam.initialized {
                    return Ok(AccessMode::NA);
                }
                cam.streaming
            }
            _ => false,
        };
        Ok(if streaming { spec.access_streaming } else { spec.access_idle })
    }

    /// `_scripted`: the next value of a scripted per-read list; the last
    /// repeats.
    fn scripted<T: Copy>(cursor: &mut HashMap<&'static str, usize>, key: &'static str, values: &[T], advance: bool) -> Option<T> {
        if values.is_empty() {
            return None;
        }
        let position = cursor.get(key).copied().unwrap_or(0);
        if advance {
            cursor.insert(key, position + 1);
        }
        Some(values[position.min(values.len() - 1)])
    }

    /// `_NodeMapState.get`: the dynamic or stored value.
    fn get(&mut self, owner: Owner, kind: MapKind, idx: usize) -> NodeValue {
        let fixture = Arc::clone(&self.map(owner, kind).fixture);
        let spec = &fixture.map(kind).nodes[idx];
        let stored = |state: &Self| {
            state.map(owner, kind).stored(idx).or_else(|| spec.default.clone()).unwrap_or(NodeValue::Int(0))
        };
        let Some(dynamic) = spec.dynamic else {
            return stored(self);
        };
        match (owner, dynamic) {
            (Owner::Iface(i), Dynamic::InterfaceId) => NodeValue::Str(self.ifaces[i].id.clone()),
            (Owner::Cam(i), dynamic) => {
                let fallback = stored(self);
                let cam = &mut self.cams[i];
                match dynamic {
                    Dynamic::Serial => NodeValue::Str(cam.spec.serial.clone()),
                    Dynamic::Ip => NodeValue::Int(ipv4_to_int(&cam.ip).unwrap_or(0)),
                    Dynamic::Mac => NodeValue::Int(mac_to_int(&cam.mac).unwrap_or(0)),
                    Dynamic::Temperature => {
                        match Self::scripted(&mut cam.cursor, "temperatures_c", &cam.spec.temperatures_c, true) {
                            Some(t) => NodeValue::Float(t),
                            None => fallback,
                        }
                    }
                    Dynamic::WidthMax => {
                        let map = &cam.maps[0];
                        NodeValue::Int(map.int("SensorWidth").div_euclid(map.int("BinningHorizontal").max(1)))
                    }
                    Dynamic::HeightMax => {
                        let map = &cam.maps[0];
                        NodeValue::Int(map.int("SensorHeight").div_euclid(map.int("BinningVertical").max(1)))
                    }
                    Dynamic::TimestampLatched => NodeValue::Int(cam.latched_timestamp),
                    Dynamic::PtpOffsetLatched => NodeValue::Int(cam.latched_ptp_offset),
                    Dynamic::TransferQueueOverflow => NodeValue::Int(
                        Self::scripted(&mut cam.cursor, "transfer_queue_overflow", &cam.spec.transfer_queue_overflow, true)
                            .unwrap_or(0),
                    ),
                    Dynamic::StreamDropped => NodeValue::Int(
                        Self::scripted(&mut cam.cursor, "stream_dropped", &cam.spec.stream_dropped, true).unwrap_or(0),
                    ),
                    Dynamic::ChunkFrameId => NodeValue::Int(cam.last_chunk_frame_id),
                    Dynamic::ChunkSerialLength => {
                        NodeValue::Int(i64::try_from(cam.last_chunk_serial.chars().count()).unwrap_or(i64::MAX))
                    }
                    Dynamic::ChunkSerialData => NodeValue::Str(cam.last_chunk_serial.clone()),
                    Dynamic::InterfaceId => fallback,
                }
            }
            // The fixture loader only admits behaviours their map can serve.
            _ => stored(self),
        }
    }

    fn device_time(&mut self, advance: bool) -> i64 {
        let value = self.device_time_ns;
        if advance {
            self.device_time_ns += self.advance_per_latch_ns;
        }
        value
    }

    fn waits_for_action(&self, cam: usize) -> bool {
        let map = &self.cams[cam].maps[0];
        map.text("TriggerMode") == "On"
            && map.text("TriggerSelector") == "AcquisitionStart"
            && map.text("TriggerSource") == "Action0"
    }

    /// Start the frame clock (`BeginAcquisition` for a free-running camera,
    /// or the action command).
    fn start_stream(&mut self, world: &World, cam: usize, start_ns: i64) {
        let delay = (self.pacing.start_delay_s * self.stall_scale).max(0.0);
        if let Some(stream) = self.cams[cam].stream.as_mut() {
            if stream.started {
                return;
            }
            stream.started = true;
            stream.start_ns = start_ns;
            stream.wall_start = Instant::now() + Duration::from_secs_f64(delay);
            world.conds[cam].notify_all();
        }
    }

    /// A device behaviour triggered by a write or a command.
    fn effect(&mut self, world: &World, owner: Owner, effect: Effect) {
        match (owner, effect) {
            (Owner::Iface(i), Effect::ActionCommand) => {
                let values = &self.ifaces[i].map;
                let (device_key, group_key, group_mask, action_time) = (
                    values.int("GevActionDeviceKey"),
                    values.int("GevActionGroupKey"),
                    values.int("GevActionGroupMask"),
                    values.int("GevActionTime"),
                );
                for cam in self.ifaces[i].cameras.clone() {
                    let state = &self.cams[cam];
                    let keys = &state.maps[0];
                    if state.streaming
                        && !state.dead
                        && self.waits_for_action(cam)
                        && keys.int("ActionDeviceKey") == device_key
                        && keys.int("ActionGroupKey") == group_key
                        && keys.int("ActionGroupMask") & group_mask != 0
                    {
                        self.start_stream(world, cam, action_time);
                    }
                }
            }
            (Owner::Cam(i), Effect::Binning) => {
                let width_max = self.get_by_name(owner, MapKind::Camera, "WidthMax");
                let height_max = self.get_by_name(owner, MapKind::Camera, "HeightMax");
                let map = &mut self.cams[i].maps[0];
                let width = map.int("Width").min(width_max);
                let height = map.int("Height").min(height_max);
                map.put_by_name("Width", NodeValue::Int(width));
                map.put_by_name("Height", NodeValue::Int(height));
            }
            (Owner::Cam(i), Effect::TimestampLatch) => {
                self.cams[i].latched_timestamp = self.device_time(true);
            }
            (Owner::Cam(i), Effect::PtpLatch) => {
                let cam = &mut self.cams[i];
                cam.latched_ptp_offset =
                    Self::scripted(&mut cam.cursor, "ptp_offsets_ns", &cam.spec.ptp_offsets_ns, true).unwrap_or(0);
            }
            (Owner::Cam(i), Effect::UserSetLoad | Effect::DeviceReset) => self.cams[i].maps[0].reset(false),
            (Owner::Cam(i), Effect::ForceIp) => {
                let cam = &mut self.cams[i];
                cam.ip = int_to_ipv4(cam.maps[1].int("GevDeviceForceIPAddress"));
            }
            // The fixture loader only admits effects their map can serve.
            _ => {}
        }
    }

    fn get_by_name(&mut self, owner: Owner, kind: MapKind, name: &str) -> i64 {
        let idx = self.map(owner, kind).specs().index.get(name).copied();
        idx.and_then(|idx| self.get(owner, kind, idx).as_int()).unwrap_or(0)
    }

    /// `_require`: liveness, then the access mode must allow the operation.
    fn require(&self, owner: Owner, kind: MapKind, spec: &NodeSpec, write: bool, denied: &str) -> SpinResult<()> {
        self.check_alive(owner)?;
        let mode = self.access(owner, kind, spec)?;
        if if write { mode.is_writable() } else { mode.is_readable() } {
            Ok(())
        } else {
            Err(self.error(denied, &[("node", spec.name.clone())]))
        }
    }

    /// `_BasePtr._read`.
    fn read(&mut self, owner: Owner, kind: MapKind, idx: usize) -> SpinResult<NodeValue> {
        let fixture = Arc::clone(&self.map(owner, kind).fixture);
        let spec = &fixture.map(kind).nodes[idx];
        let result = self.require(owner, kind, spec, false, "not_readable").map(|()| self.get(owner, kind, idx));
        let rec = Rec::node("read", kind, &spec.name).outcome(&result);
        let rec = match &result {
            Ok(value) => rec.value(OpValue::from(value)),
            Err(_) => rec,
        };
        self.log(owner, rec);
        result
    }

    /// `_coerce`: validate and convert a written value as the SWIG wrapper
    /// and GenApi would.
    fn coerce(&mut self, owner: Owner, kind: MapKind, spec: &NodeSpec, value: &NodeValue) -> SpinResult<NodeValue> {
        let name = &spec.name;
        let out_of_range = |state: &Self, shown: String, lo: Option<&Value>, hi: Option<&Value>| {
            state.error(
                "out_of_range",
                &[("node", name.clone()), ("value", shown), ("min", py_limit(lo)), ("max", py_limit(hi))],
            )
        };
        match spec.ty {
            InterfaceType::Integer => {
                let v = match value {
                    NodeValue::Int(v) => *v,
                    NodeValue::Bool(b) => i64::from(*b),
                    _ => return Err(swig_type_error(PointerClass::CIntegerPtr)),
                };
                let hi = match spec.max_node {
                    Some(node) => self.get(owner, kind, node).as_int().map(Value::from),
                    None => spec.max.clone(),
                };
                let below = spec.min.as_ref().and_then(Value::as_i64).is_some_and(|lo| v < lo);
                let above = hi.as_ref().and_then(Value::as_i64).is_some_and(|hi| v > hi);
                if below || above {
                    return Err(out_of_range(self, v.to_string(), spec.min.as_ref(), hi.as_ref()));
                }
                Ok(NodeValue::Int(v))
            }
            InterfaceType::Float => {
                #[allow(clippy::cast_precision_loss)]
                let v = match value {
                    NodeValue::Float(v) => *v,
                    NodeValue::Int(v) => *v as f64,
                    _ => return Err(swig_type_error(PointerClass::CFloatPtr)),
                };
                let below = spec.min.as_ref().and_then(Value::as_f64).is_some_and(|lo| v < lo);
                let above = spec.max.as_ref().and_then(Value::as_f64).is_some_and(|hi| v > hi);
                if below || above {
                    return Err(out_of_range(self, float_repr(v), spec.min.as_ref(), spec.max.as_ref()));
                }
                Ok(NodeValue::Float(v))
            }
            InterfaceType::Boolean => match value {
                NodeValue::Bool(v) => Ok(NodeValue::Bool(*v)),
                NodeValue::Int(v) => Ok(NodeValue::Bool(*v != 0)),
                _ => Err(swig_type_error(PointerClass::CBooleanPtr)),
            },
            InterfaceType::String => match value {
                NodeValue::Str(v) => Ok(NodeValue::Str(v.clone())),
                _ => Err(swig_type_error(PointerClass::CStringPtr)),
            },
            InterfaceType::Enumeration => match value {
                NodeValue::Str(symbol) => {
                    if spec.entries.iter().any(|(entry, _)| entry == symbol) {
                        Ok(NodeValue::Str(symbol.clone()))
                    } else {
                        Err(self.error("invalid_enum_entry", &[("node", name.clone()), ("value", symbol.clone())]))
                    }
                }
                _ => Err(swig_type_error(PointerClass::CEnumerationPtr)),
            },
            _ => Err(self.error("invalid_value", &[("node", name.clone()), ("value", py_str(value))])),
        }
    }

    /// `_BasePtr._write`: access check, conversion, store, effect, log.
    fn write(
        &mut self,
        world: &World,
        owner: Owner,
        kind: MapKind,
        idx: usize,
        value: &NodeValue,
        op: &'static str,
    ) -> SpinResult<()> {
        let fixture = Arc::clone(&self.map(owner, kind).fixture);
        let spec = &fixture.map(kind).nodes[idx];
        let checked = self
            .require(owner, kind, spec, true, "access_denied")
            .and_then(|()| self.coerce(owner, kind, spec, value));
        match checked {
            Ok(converted) => {
                self.map_mut(owner, kind).put(idx, converted.clone());
                if let Some(effect) = spec.effect {
                    self.effect(world, owner, effect);
                }
                self.log(owner, Rec::node(op, kind, &spec.name).value(OpValue::from(&converted)));
                Ok(())
            }
            Err(error) => {
                let rec = Rec::node(op, kind, &spec.name).value(OpValue::from(value));
                self.log(owner, Rec { error: Some(error.to_string()), ..rec });
                Err(error)
            }
        }
    }

    /// `CCommandPtr.Execute`.
    fn execute(&mut self, world: &World, owner: Owner, kind: MapKind, idx: usize) -> SpinResult<()> {
        let fixture = Arc::clone(&self.map(owner, kind).fixture);
        let spec = &fixture.map(kind).nodes[idx];
        let result = self.require(owner, kind, spec, true, "access_denied");
        if result.is_ok() {
            if let Some(effect) = spec.effect {
                self.effect(world, owner, effect);
            }
        }
        self.log(owner, Rec::node("exec", kind, &spec.name).outcome(&result));
        result
    }

    /// An updating enumeration of one interface; returns whether the camera
    /// set changed.
    fn refresh(&mut self, iface: usize) -> bool {
        let now: Vec<usize> =
            self.ifaces[iface].cameras.iter().copied().filter(|&c| self.cams[c].present).collect();
        let changed = now != self.ifaces[iface].visible;
        self.ifaces[iface].visible = now;
        changed
    }

    fn die(&mut self, world: &World, cam: usize) {
        self.cams[cam].dead = true;
        world.conds[cam].notify_all();
    }

    /// The error that ends a wait in `GetNextImage`, if any.
    fn abort_error(&self, cam: usize) -> Option<SpinError> {
        let state = &self.cams[cam];
        if state.dead {
            Some(self.error("camera_dead", &[]))
        } else if !state.streaming || state.stream.is_none() {
            Some(self.error("stream_aborted", &[]))
        } else {
            None
        }
    }

    fn frame_period(&self, cam: usize) -> f64 {
        if self.pacing.mode == PacingMode::Unpaced {
            return 0.0;
        }
        let rate = self.pacing.rate_hz.unwrap_or_else(|| self.frame_rate(cam));
        if rate > 0.0 {
            1.0 / rate
        } else {
            0.0
        }
    }

    fn frame_rate(&self, cam: usize) -> f64 {
        match self.cams[cam].maps[0].stored_by_name("AcquisitionFrameRate") {
            Some(NodeValue::Float(rate)) => rate,
            #[allow(clippy::cast_precision_loss)]
            Some(NodeValue::Int(rate)) => rate as f64,
            _ => 0.0,
        }
    }
}

/// What a wait inside `GetNextImage` waits for.
#[derive(Debug, Clone, Copy)]
enum WaitFor {
    /// The stream's frame clock has started (the action command).
    Started,
    /// A point in wall time.
    Until(Instant),
    /// Nothing: only an abort or the grab timeout ends the wait.
    Abort,
}

/// The fields of a delivered frame.
#[derive(Debug, Clone)]
struct FrameMeta {
    frame_id: i64,
    timestamp: i64,
    chunk_frame_id: i64,
    status: i32,
    bad_array: bool,
    width: usize,
    height: usize,
    channels: usize,
    bytes_per_sample: usize,
}

/// A function called with the camera serial at the start of every
/// `GetNextImage` ([`ScriptedRig::set_on_get_image`]).
pub type GetImageHook = Arc<dyn Fn(&str) + Send + Sync>;

/// The rig: interfaces, cameras, the virtual device clock and the node-op log
/// (`fake_pyspin._World`).
struct World {
    state: Mutex<State>,
    /// One condition per camera, always used with `state`.
    conds: Vec<Condvar>,
    policy: Arc<SafetyPolicy>,
    serials: Vec<String>,
    index: HashMap<String, usize>,
    hook: RwLock<Option<GetImageHook>>,
    stalls: CallStalls,
}

/// Test-only stalls of handle-level calls ([`ScriptedRig::set_call_stall`]).
#[derive(Default)]
struct CallStalls {
    /// `false` until the first stall is set: the calls of a rig that never
    /// stalls read this flag and nothing else.
    armed: std::sync::atomic::AtomicBool,
    /// How long each call of an operation waits before it runs.
    wait: RwLock<HashMap<String, Duration>>,
    /// Calls of each operation that are inside their wait right now.
    waiting: Mutex<HashMap<&'static str, usize>>,
}

impl CallStalls {
    /// Wait as scripted for `op`, holding no rig lock.
    fn stall(&self, op: &'static str) {
        if !self.armed.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Some(wait) = self.wait.read().get(op).copied() else {
            return;
        };
        *self.waiting.lock().entry(op).or_insert(0) += 1;
        std::thread::sleep(wait);
        if let Some(count) = self.waiting.lock().get_mut(op) {
            *count = count.saturating_sub(1);
        }
    }
}

impl World {
    /// `_CameraState._wait`: wait, holding the state lock, for `what`. Fails
    /// with the scripted error when the camera dies or the stream ends while
    /// waiting, and with `grab_timeout` when a finite timeout expires.
    fn wait(
        &self,
        guard: &mut MutexGuard<'_, State>,
        cam: usize,
        deadline: Option<Instant>,
        what: WaitFor,
    ) -> SpinResult<()> {
        loop {
            if let Some(error) = guard.abort_error(cam) {
                return Err(error);
            }
            let until = match what {
                WaitFor::Started => {
                    if guard.cams[cam].stream.as_ref().is_some_and(|s| s.started) {
                        return Ok(());
                    }
                    None
                }
                WaitFor::Until(at) => Some(at),
                WaitFor::Abort => None,
            };
            let now = Instant::now();
            if until.is_some_and(|at| now >= at) {
                return Ok(());
            }
            if deadline.is_some_and(|at| now >= at) {
                return Err(guard.error("grab_timeout", &[]));
            }
            let limit = match (until, deadline) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            guard.cams[cam].grab_waiters += 1;
            match limit {
                Some(at) => {
                    self.conds[cam].wait_until(guard, at);
                }
                None => self.conds[cam].wait(guard),
            }
            guard.cams[cam].grab_waiters -= 1;
        }
    }

    /// `_CameraState.next_image`: the scripted `GetNextImage`.
    fn next_frame(
        &self,
        guard: &mut MutexGuard<'_, State>,
        cam: usize,
        deadline: Option<Instant>,
    ) -> SpinResult<FrameMeta> {
        {
            let state = &guard.cams[cam];
            if state.dead {
                return Err(guard.error("camera_dead", &[]));
            }
            if !state.streaming || state.stream.is_none() {
                return Err(guard.error("not_streaming", &[]));
            }
        }
        if !guard.cams[cam].stream.as_ref().is_some_and(|s| s.started) {
            self.wait(guard, cam, deadline, WaitFor::Started)?;
        }
        let gone = |state: &State| state.error("stream_aborted", &[]);
        let frame = loop {
            let stream = guard.cams[cam].stream.as_ref().ok_or_else(|| gone(guard))?;
            let frame = stream.next_frame;
            let skip_to = stream
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    FrameEventKind::Drop { count } if e.frame <= frame && frame < e.frame + count => {
                        Some(e.frame + count)
                    }
                    _ => None,
                })
                .max();
            if let Some(next) = skip_to {
                if let Some(stream) = guard.cams[cam].stream.as_mut() {
                    stream.next_frame = next;
                }
                continue;
            }
            let upto = |kind: fn(&FrameEventKind) -> bool| {
                stream.events.iter().any(|e| e.frame <= frame && kind(&e.kind))
            };
            if upto(|k| matches!(k, FrameEventKind::Disconnect)) {
                guard.die(self, cam);
                return Err(guard.error("camera_dead", &[]));
            }
            if upto(|k| matches!(k, FrameEventKind::Silent)) {
                // Until EndAcquisition, DeInit, death or the grab timeout.
                self.wait(guard, cam, deadline, WaitFor::Abort)?;
            }
            let stream = guard.cams[cam].stream.as_ref().ok_or_else(|| gone(guard))?;
            let stall: f64 = stream
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    FrameEventKind::Stall { seconds } if e.frame <= frame => Some(seconds),
                    _ => None,
                })
                .sum();
            #[allow(clippy::cast_precision_loss)]
            let offset = (frame - 1) as f64 * guard.frame_period(cam) + stall * guard.stall_scale;
            let due = stream.wall_start + Duration::from_secs_f64(offset.max(0.0));
            self.wait(guard, cam, deadline, WaitFor::Until(due))?;

            let mut failure = None;
            if let Some(stream) = guard.cams[cam].stream.as_mut() {
                for event in stream.events.iter_mut().filter(|e| e.frame == frame) {
                    if let FrameEventKind::Error { error, code, message, dead, .. } = &event.kind {
                        if event.left != 0 {
                            if event.left > 0 {
                                event.left -= 1;
                            }
                            failure = Some((error.clone(), *code, message.clone(), *dead));
                            break;
                        }
                    }
                }
            }
            if let Some((name, code, message, dead)) = failure {
                if dead {
                    guard.die(self, cam);
                }
                let base = guard.error(&name, &[]);
                let (base_code, base_message) = match base {
                    SpinError::Spinnaker { code, message } => (code, message),
                    other => (SpinErrorCode::ERROR, other.to_string()),
                };
                return Err(SpinError::spinnaker(
                    code.map_or(base_code, SpinErrorCode),
                    message.unwrap_or(base_message),
                ));
            }
            break frame;
        };

        let period_ns = {
            let rate = guard.frame_rate(cam);
            // Python: int(round(1e9 / rate)), rounding half to even.
            #[allow(clippy::cast_possible_truncation)]
            if rate > 0.0 { (1e9 / rate).round_ties_even() as i64 } else { 0 }
        };
        let state = &mut guard.cams[cam];
        let fixture = Arc::clone(&state.fixture);
        let spec = &state.spec;
        let stream = state.stream.as_mut().ok_or_else(|| surface::fallback_error(SpinErrorCode::ABORT))?;
        let last = |pick: fn(&FrameEventKind) -> Option<i64>, exact: bool| {
            stream
                .events
                .iter()
                .filter(|e| if exact { e.frame == frame } else { e.frame <= frame })
                .filter_map(|e| pick(&e.kind).map(|v| (e.frame, v)))
                .next_back()
        };
        let frame_id = match last(|k| if let FrameEventKind::FrameId { value } = k { Some(*value) } else { None }, false) {
            Some((at, value)) => value + (frame - at),
            None => spec.first_frame_id + frame - 1,
        };
        let timestamp = match last(|k| if let FrameEventKind::Timestamp { value } = k { Some(*value) } else { None }, true) {
            Some((_, value)) => value,
            None => {
                let shift: i64 = stream
                    .events
                    .iter()
                    .filter_map(|e| match e.kind {
                        FrameEventKind::TimestampShift { delta_ns } if e.frame <= frame => Some(delta_ns),
                        _ => None,
                    })
                    .sum();
                let jitter = if spec.timestamp_jitter_ns.is_empty() {
                    0
                } else {
                    let n = i64::try_from(spec.timestamp_jitter_ns.len()).unwrap_or(1);
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    spec.timestamp_jitter_ns[(frame - 1).rem_euclid(n) as usize]
                };
                stream.start_ns + (frame - 1) * period_ns + spec.timestamp_offset_ns + shift + jitter
            }
        };
        let serial_data = stream
            .events
            .iter()
            .filter(|e| e.frame == frame)
            .filter_map(|e| if let FrameEventKind::SerialData { text } = &e.kind { Some(text.clone()) } else { None })
            .next_back()
            .unwrap_or_else(|| match spec.serial_data {
                SerialDataMode::None => String::new(),
                SerialDataMode::Counter7 => {
                    let count = spec.serial_counter_start + frame - 1;
                    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                    (0..5).map(|i| char::from(((count >> (7 * i)) & 0x7F) as u8)).collect()
                }
            });
        let status = stream
            .events
            .iter()
            .filter(|e| e.frame == frame)
            .filter_map(|e| if let FrameEventKind::Incomplete { status } = e.kind { Some(status) } else { None })
            .next_back()
            .unwrap_or(0);
        let bad_array =
            stream.events.iter().any(|e| e.frame == frame && matches!(e.kind, FrameEventKind::BadArray));
        let chunk_frame_id = frame_id + spec.chunk_frame_id_offset;
        stream.next_frame = frame + 1;

        let map = &state.maps[0];
        let format = fixture.pixel_formats.get(&map.text("PixelFormat")).copied();
        let meta = FrameMeta {
            frame_id,
            timestamp,
            chunk_frame_id,
            status,
            bad_array,
            width: usize::try_from(map.int("Width")).unwrap_or(0),
            height: usize::try_from(map.int("Height")).unwrap_or(0),
            channels: format.map_or(1, |f| f.channels),
            bytes_per_sample: format.map_or(1, |f| f.bytes_per_sample),
        };
        state.grabbed += 1;
        state.images_in_use += 1;
        state.last_chunk_frame_id = chunk_frame_id;
        state.last_chunk_serial = serial_data;
        Ok(meta)
    }
}

/// Render a frame as `fake_pyspin` does: a flat grey background that varies
/// with the frame id, plus the pixel code on single-channel 8-bit frames.
fn render(buffer: &mut Vec<u8>, serial: &str, meta: &FrameMeta) {
    let level = u8::try_from(64 + (meta.frame_id * 7).rem_euclid(64)).unwrap_or(64);
    let samples = meta.width * meta.height * meta.channels;
    buffer.clear();
    if meta.bytes_per_sample == 2 {
        // numpy's native uint16: little-endian.
        buffer.resize(samples * 2, 0);
        for pair in buffer.as_chunks_mut::<2>().0 {
            pair[0] = level;
        }
    } else {
        buffer.resize(samples, level);
        if meta.channels == 1 {
            pixel_code::stamp(buffer, meta.width, meta.height, meta.width, serial, meta.frame_id);
        }
    }
}

// ---------------------------------------------------------------------------
// The driver's handle on the fake
// ---------------------------------------------------------------------------

/// Options of a [`ScriptedRig`] that are not part of the scenario.
#[derive(Debug, Clone)]
pub struct RigOptions {
    /// Where `<model>.json` nodemap fixtures are read from.
    pub nodemap_dir: PathBuf,
    /// Replace the scenario's `rig.pacing` (for example
    /// [`PacingMode::Unpaced`] to replay a scenario without waiting).
    pub pacing: Option<PacingSpec>,
    /// Factor applied to every `stall` event's seconds and to
    /// `start_delay_s`. 1.0 runs the script in real time; 0.0 removes the
    /// waits. Frame contents never depend on it.
    pub stall_scale: f64,
}

impl Default for RigOptions {
    fn default() -> Self {
        Self { nodemap_dir: default_nodemap_dir(), pacing: None, stall_scale: 1.0 }
    }
}

impl RigOptions {
    /// Options for a replay that must not wait: unpaced frames, no stalls.
    pub fn unpaced() -> Self {
        Self {
            pacing: Some(PacingSpec { mode: PacingMode::Unpaced, rate_hz: None, start_delay_s: 0.0 }),
            stall_scale: 0.0,
            ..Self::default()
        }
    }
}

/// Counters of one camera (`fake_pyspin.control.stats()` plus handle counts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraStats {
    pub initialized: bool,
    pub streaming: bool,
    pub dead: bool,
    pub present: bool,
    /// `BeginAcquisition` calls that succeeded.
    pub acquisitions: u64,
    /// Images delivered by `GetNextImage`.
    pub grabbed: u64,
    /// Images delivered and not yet released.
    pub images_in_use: i64,
    /// Live [`ScriptedCamera`] handles.
    pub handles: usize,
    /// [`ScriptedCamera`] handles ever created.
    pub handles_created: u64,
    /// Live [`ScriptedStream`] handles.
    pub streams: usize,
    /// `GetNextImage` calls currently blocked waiting.
    pub grab_waiters: usize,
}

/// The sum of everything a finished flow must have given back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HandleBalance {
    /// Live camera handles over all cameras.
    pub camera_handles: usize,
    /// Live stream handles over all cameras.
    pub stream_handles: usize,
    /// Unreleased images over all cameras.
    pub images_in_use: i64,
    /// System references (`GetInstance` minus `ReleaseInstance`).
    pub system_refs: i64,
}

impl HandleBalance {
    /// `true` when nothing is outstanding.
    pub fn is_zero(&self) -> bool {
        *self == Self::default()
    }
}

/// The driver-side handle on the scripted world (`fake_pyspin.control`).
/// Cheap to clone; all clones share one world.
#[derive(Clone)]
pub struct ScriptedRig {
    world: Arc<World>,
}

impl fmt::Debug for ScriptedRig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedRig").field("serials", &self.world.serials).finish_non_exhaustive()
    }
}

impl ScriptedRig {
    /// Build the world for a rig description, reading nodemap fixtures from
    /// [`default_nodemap_dir`].
    pub fn new(rig: &RigSpec) -> ScriptedResult<Self> {
        Self::with_options(rig, &RigOptions::default())
    }

    /// Build the world for a rig description.
    pub fn with_options(rig: &RigSpec, options: &RigOptions) -> ScriptedResult<Self> {
        let mut fixtures: HashMap<String, Arc<NodemapFixture>> = HashMap::new();
        let mut fixture = |model: &str| -> ScriptedResult<Arc<NodemapFixture>> {
            if let Some(found) = fixtures.get(model) {
                return Ok(Arc::clone(found));
            }
            let loaded = Arc::new(NodemapFixture::load(&options.nodemap_dir, model)?);
            fixtures.insert(model.to_owned(), Arc::clone(&loaded));
            Ok(loaded)
        };
        let default_fixture = fixture(&rig.nodemap)?;
        for name in ["camera_dead", "stream_aborted", "grab_timeout", "not_streaming", "not_initialized"] {
            if !default_fixture.has_error(name) {
                return Err(rig_err!("nodemap fixture {}: no error named {name:?}", rig.nodemap));
            }
        }

        let default_iface = [InterfaceSpec { id: Some("fake-iface-0".to_owned()), ..InterfaceSpec::default() }];
        let iface_specs: &[InterfaceSpec] =
            if rig.interfaces.is_empty() { &default_iface } else { &rig.interfaces };
        let mut ifaces = Vec::with_capacity(iface_specs.len());
        for (index, spec) in iface_specs.iter().enumerate() {
            let id = spec.id.clone().unwrap_or_else(|| format!("fake-iface-{index}"));
            let fx = fixture(spec.model.as_deref().unwrap_or(&rig.nodemap))?;
            ifaces.push(IfaceState {
                scope: Arc::from(format!("iface:{id}")),
                id,
                cameras: Vec::new(),
                visible: Vec::new(),
                map: MapState::new(MapKind::TlInterface, &fx, &spec.nodes, Vec::new())?,
            });
        }

        let mut cams = Vec::with_capacity(rig.cameras.len());
        let mut index_of = HashMap::new();
        for (index, spec) in rig.cameras.iter().enumerate() {
            if spec.interface >= ifaces.len() {
                return Err(rig_err!("camera {}: no interface {}", spec.serial, spec.interface));
            }
            if index_of.insert(spec.serial.clone(), index).is_some() {
                return Err(rig_err!("duplicate camera serial {}", spec.serial));
            }
            let fx = fixture(spec.model.as_deref().unwrap_or(&rig.nodemap))?;
            let mut derived: Vec<(&str, NodeValue)> = Vec::new();
            if let Some((width, height)) = spec.sensor {
                derived.push(("SensorWidth", NodeValue::Int(width)));
                derived.push(("SensorHeight", NodeValue::Int(height)));
                derived.push(("Width", NodeValue::Int(width)));
                derived.push(("Height", NodeValue::Int(height)));
            }
            if let Some(format) = &spec.pixel_format {
                derived.push(("PixelFormat", NodeValue::Str(format.clone())));
            }
            if let Some(rate) = spec.frame_rate {
                derived.push(("AcquisitionFrameRate", NodeValue::Float(rate)));
                derived.push(("AcquisitionResultingFrameRate", NodeValue::Float(rate)));
            }
            let ip = spec.ip.clone().unwrap_or_else(|| format!("192.168.1.{}", 10 + index));
            ipv4_to_int(&ip).map_err(|e| rig_err!("cam:{}: {e}", spec.serial))?;
            let mac = spec.mac.clone().unwrap_or_else(|| {
                format!("00:11:1c:{:02x}:{:02x}:{:02x}", (index >> 16) & 255, (index >> 8) & 255, index & 255)
            });
            mac_to_int(&mac).map_err(|e| rig_err!("cam:{}: {e}", spec.serial))?;
            for event in &spec.events {
                if let FrameEventKind::Error { error, .. } = &event.kind {
                    if !default_fixture.has_error(error) {
                        return Err(rig_err!(
                            "cam:{}: unknown error name {error:?} (see the nodemap fixture's 'errors')",
                            spec.serial
                        ));
                    }
                }
            }
            let maps = [
                MapState::new(MapKind::Camera, &fx, &spec.nodes, derived)?,
                MapState::new(MapKind::TlDevice, &fx, &spec.tl_device_nodes, Vec::new())?,
                MapState::new(MapKind::TlStream, &fx, &spec.tl_stream_nodes, Vec::new())?,
            ];
            ifaces[spec.interface].cameras.push(index);
            cams.push(CamState {
                scope: Arc::from(format!("cam:{}", spec.serial)),
                fixture: fx,
                present: spec.state != InitialState::Absent,
                dead: spec.state == InitialState::Dead,
                initialized: false,
                streaming: false,
                stream: None,
                acquisitions: 0,
                images_in_use: 0,
                grabbed: 0,
                latched_timestamp: 0,
                latched_ptp_offset: 0,
                cursor: HashMap::new(),
                last_chunk_frame_id: 0,
                last_chunk_serial: String::new(),
                ip,
                mac,
                maps,
                handles: 0,
                handles_created: 0,
                streams: 0,
                grab_waiters: 0,
                spec: spec.clone(),
            });
        }

        let mut state = State {
            log: LogState::new(),
            system_scope: Arc::from("system"),
            system_refs: 0,
            system_map: MapState::new(MapKind::TlSystem, &default_fixture, &[], Vec::new())?,
            default_fixture,
            ifaces,
            cams,
            pacing: options.pacing.unwrap_or(rig.pacing),
            stall_scale: options.stall_scale,
            device_time_ns: rig.clock.device_time_ns,
            advance_per_latch_ns: rig.clock.advance_per_latch_ns,
        };
        for iface in 0..state.ifaces.len() {
            state.refresh(iface); // what a previous enumeration would have seen
        }
        let conds = (0..state.cams.len()).map(|_| Condvar::new()).collect();
        Ok(Self {
            world: Arc::new(World {
                state: Mutex::new(state),
                conds,
                policy: Arc::new(SafetyPolicy::parity()),
                serials: rig.cameras.iter().map(|c| c.serial.clone()).collect(),
                index: index_of,
                hook: RwLock::new(None),
                stalls: CallStalls::default(),
            }),
        })
    }

    /// Build the world of a scenario file.
    pub fn from_scenario_file(path: impl AsRef<Path>) -> ScriptedResult<Self> {
        Self::new(&Scenario::from_yaml_file(path)?.rig)
    }

    /// `PySpin.System.GetInstance()`: a new reference to the system
    /// singleton, logged as `GetInstance` with the reference count.
    pub fn system(&self) -> ScriptedSpin {
        let mut state = self.world.state.lock();
        state.system_refs += 1;
        let refs = state.system_refs;
        state.log(Owner::System, Rec::op("GetInstance").value(OpValue::Int(refs)));
        ScriptedSpin { world: Arc::clone(&self.world) }
    }

    /// The node-op log.
    pub fn oplog(&self) -> OpLog {
        OpLog { world: Arc::clone(&self.world) }
    }

    /// The safety policy every operation is checked against: always
    /// [`SafetyPolicy::parity`]. The maintenance flows enter their activity
    /// guards on it.
    pub fn policy(&self) -> &Arc<SafetyPolicy> {
        &self.world.policy
    }

    /// The serials of the rig's cameras, in rig order.
    pub fn serials(&self) -> &[String] {
        &self.world.serials
    }

    /// The scripted-intervention handle of one camera.
    pub fn camera(&self, serial: &str) -> ScriptedResult<CameraControl> {
        match self.world.index.get(serial) {
            Some(&cam) => Ok(CameraControl { world: Arc::clone(&self.world), cam }),
            None => Err(rig_err!("no camera {serial} in the rig")),
        }
    }

    /// Apply a fake-level scenario step or `during` action (`kill_camera`,
    /// `remove_camera`, `restore_camera`, each with `serial`). Returns
    /// `Ok(false)` for any other `op`, which is the driver's to perform.
    pub fn apply_intervention(&self, action: &Value) -> ScriptedResult<bool> {
        let op = action.get("op").and_then(Value::as_str).unwrap_or("");
        if !matches!(op, "kill_camera" | "remove_camera" | "restore_camera") {
            return Ok(false);
        }
        let serial = match action.get("serial") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => return Err(rig_err!("{op}: no 'serial'")),
        };
        let camera = self.camera(&serial)?;
        match op {
            "kill_camera" => camera.kill(),
            "remove_camera" => camera.remove(),
            _ => camera.restore(),
        }
        Ok(true)
    }

    /// Set the function called with the camera serial at the start of every
    /// `GetNextImage`, on the grabbing thread (`control.on_get_image`; the
    /// trace recorder uses it for the thread map).
    pub fn set_on_get_image(&self, hook: Option<GetImageHook>) {
        *self.world.hook.write() = hook;
    }

    /// Test hook: make every later call of the handle-level operation `op`
    /// (`"Init"`, `"DeInit"`, `"BeginAcquisition"`, `"EndAcquisition"`,
    /// `"GetNodeMap"`) on any camera wait `stall` before it runs, as a slow
    /// camera would; `None` removes the stall. The wait happens on the
    /// calling thread before the call takes the rig's lock, so the rest of
    /// the rig stays usable, and it changes neither the call's result nor
    /// the node-op log. No scenario sets a stall.
    pub fn set_call_stall(&self, op: &str, stall: Option<Duration>) {
        let stalls = &self.world.stalls;
        let mut wait = stalls.wait.write();
        match stall {
            Some(stall) => {
                wait.insert(op.to_owned(), stall);
                stalls.armed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            None => {
                wait.remove(op);
            }
        }
    }

    /// Test hook: the number of calls of `op` that are inside the wait of
    /// [`ScriptedRig::set_call_stall`] right now.
    pub fn calls_stalled(&self, op: &str) -> usize {
        self.world.stalls.waiting.lock().get(op).copied().unwrap_or(0)
    }

    /// Per-camera counters, by serial.
    pub fn stats(&self) -> BTreeMap<String, CameraStats> {
        let state = self.world.state.lock();
        state
            .cams
            .iter()
            .map(|cam| {
                (
                    cam.spec.serial.clone(),
                    CameraStats {
                        initialized: cam.initialized,
                        streaming: cam.streaming,
                        dead: cam.dead,
                        present: cam.present,
                        acquisitions: cam.acquisitions,
                        grabbed: cam.grabbed,
                        images_in_use: cam.images_in_use,
                        handles: cam.handles,
                        handles_created: cam.handles_created,
                        streams: cam.streams,
                        grab_waiters: cam.grab_waiters,
                    },
                )
            })
            .collect()
    }

    /// System references outstanding (`GetInstance` minus `ReleaseInstance`).
    pub fn system_refs(&self) -> i64 {
        self.world.state.lock().system_refs
    }

    /// Everything outstanding: zero after a flow that released what it took.
    pub fn handle_balance(&self) -> HandleBalance {
        let state = self.world.state.lock();
        HandleBalance {
            camera_handles: state.cams.iter().map(|c| c.handles).sum(),
            stream_handles: state.cams.iter().map(|c| c.streams).sum(),
            images_in_use: state.cams.iter().map(|c| c.images_in_use).sum(),
            system_refs: state.system_refs,
        }
    }
}

/// Scripted interventions on one camera (`control.camera(serial)`).
#[derive(Clone)]
pub struct CameraControl {
    world: Arc<World>,
    cam: usize,
}

impl fmt::Debug for CameraControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CameraControl").field("serial", &self.world.serials[self.cam]).finish()
    }
}

impl CameraControl {
    /// The handle goes dead (cable pulled): every later access fails. The
    /// camera stays enumerated.
    pub fn kill(&self) {
        let mut state = self.world.state.lock();
        state.die(&self.world, self.cam);
    }

    /// Unplug: a dead handle, and absent from the next *updating*
    /// enumeration.
    pub fn remove(&self) {
        let mut state = self.world.state.lock();
        state.cams[self.cam].present = false;
        state.die(&self.world, self.cam);
    }

    /// Plug back in. Visible again after an updating enumeration; `Init`
    /// revives it with power-up defaults.
    pub fn restore(&self) {
        self.world.state.lock().cams[self.cam].present = true;
    }

    /// The camera's current IPv4 address (changed by `GevDeviceForceIP`).
    pub fn ip(&self) -> String {
        self.world.state.lock().cams[self.cam].ip.clone()
    }
}

// ---------------------------------------------------------------------------
// The SpinApi implementation
// ---------------------------------------------------------------------------

/// The scripted system handle (`SystemPtr`): one reference obtained with
/// [`ScriptedRig::system`]. Dropping it does **not** release the reference;
/// call [`SpinApi::release_instance`], as the recorder calls
/// `ReleaseInstance()`.
pub struct ScriptedSpin {
    world: Arc<World>,
}

impl fmt::Debug for ScriptedSpin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedSpin").finish_non_exhaustive()
    }
}

fn invalid_parameter(what: &str) -> SpinError {
    SpinError::spinnaker(SpinErrorCode::INVALID_PARAMETER, what)
}

fn discover_rec(discover: Discover) -> Rec {
    let event = spin_api::discovery::DiscoverEvent::from(discover);
    Rec::op(spin_api::discovery::OP)
        .arg("kind", OpValue::Str(event.kind.to_owned()))
        .arg("update_ifaces", OpValue::Int(i64::from(event.update_ifaces)))
        .arg("update_cams", OpValue::Int(i64::from(event.update_cams)))
}

impl World {
    /// A new camera handle (counted).
    fn handle(self: &Arc<Self>, state: &mut State, cam: usize) -> ScriptedCamera {
        state.cams[cam].handles += 1;
        state.cams[cam].handles_created += 1;
        ScriptedCamera { world: Arc::clone(self), cam }
    }

    /// Handles for a camera list, each logged as `GetByIndex`.
    fn list_handles(self: &Arc<Self>, state: &mut State, cams: &[usize]) -> Vec<ScriptedCamera> {
        cams.iter()
            .enumerate()
            .map(|(index, &cam)| {
                let index = i64::try_from(index).unwrap_or(i64::MAX);
                state.log(Owner::Cam(cam), Rec::op("GetByIndex").arg("index", OpValue::Int(index)));
                self.handle(state, cam)
            })
            .collect()
    }
}

impl ScriptedSpin {
    /// `SystemPtr._live`: every call on a released system fails with
    /// `[-1002]`, logged under `op`.
    fn live(&self, state: &mut State, op: &'static str) -> SpinResult<()> {
        if state.system_refs <= 0 {
            let error =
                SpinError::spinnaker(SpinErrorCode::NOT_INITIALIZED, "System instance has been released.");
            state.log(Owner::System, Rec { error: Some(error.to_string()), ..Rec::op(op) });
            return Err(error);
        }
        Ok(())
    }

    /// One system-scope discovery: the policy check, the `discover` event,
    /// the refresh of every interface when updating. Returns the cameras now
    /// visible, in list order.
    fn discover(&self, state: &mut State, discover: Discover) -> SpinResult<Vec<usize>> {
        spin_api::discovery::validate_for(discover, DiscoverScope::System)
            .map_err(|reason| invalid_parameter(&reason))?;
        self.world.policy.check_discover(discover)?;
        self.live(state, spin_api::discovery::OP)?;
        state.log(Owner::System, discover_rec(discover));
        let mut cameras = Vec::new();
        for iface in 0..state.ifaces.len() {
            if discover.update_cameras {
                state.refresh(iface);
            }
            cameras.extend_from_slice(&state.ifaces[iface].visible);
        }
        Ok(cameras)
    }

    /// The rig this system belongs to.
    pub fn rig(&self) -> ScriptedRig {
        ScriptedRig { world: Arc::clone(&self.world) }
    }
}

impl SpinApi for ScriptedSpin {
    type Camera = ScriptedCamera;
    type Interface = ScriptedInterface;
    type NodeMap<'a> = ScriptedNodeMap<'a>;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        Ok(LibraryVersion { major: 4, minor: 2, kind: 0, build: 46 })
    }

    fn interfaces(&self) -> SpinResult<Vec<ScriptedInterface>> {
        let mut state = self.world.state.lock();
        self.live(&mut state, "GetInterfaces")?;
        state.log(Owner::System, Rec::op("GetInterfaces").arg("update_ifaces", OpValue::Int(1)));
        Ok((0..state.ifaces.len())
            .map(|iface| ScriptedInterface { world: Arc::clone(&self.world), iface })
            .collect())
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<ScriptedCamera>> {
        let mut state = self.world.state.lock();
        let cameras = self.discover(&mut state, discover)?;
        Ok(self.world.list_handles(&mut state, &cameras))
    }

    fn camera_by_serial(&self, discover: Discover, serial: &str) -> SpinResult<Option<ScriptedCamera>> {
        let mut state = self.world.state.lock();
        let cameras = self.discover(&mut state, discover)?;
        let serial_arg = OpValue::Str(serial.to_owned());
        match cameras.into_iter().find(|&cam| state.cams[cam].spec.serial == serial) {
            Some(cam) => {
                state.log(Owner::Cam(cam), Rec::op("GetBySerial").arg("serial", serial_arg));
                Ok(Some(self.world.handle(&mut state, cam)))
            }
            None => {
                let rec = Rec::op("GetBySerial").arg("serial", serial_arg).value(OpValue::Bool(false));
                state.log(Owner::System, rec);
                Ok(None)
            }
        }
    }

    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<ScriptedCamera>> {
        let mut state = self.world.state.lock();
        let cameras = self.discover(&mut state, discover)?;
        let index_arg = OpValue::Int(i64::try_from(index).unwrap_or(i64::MAX));
        match cameras.get(index) {
            Some(&cam) => {
                state.log(Owner::Cam(cam), Rec::op("GetByIndex").arg("index", index_arg));
                Ok(Some(self.world.handle(&mut state, cam)))
            }
            None => {
                let error = invalid_parameter(&format!("Index {index} is out of range."));
                let rec = Rec::op("GetByIndex").arg("index", index_arg);
                state.log(Owner::System, Rec { error: Some(error.to_string()), ..rec });
                Ok(None)
            }
        }
    }

    fn tl_node_map(&self) -> SpinResult<ScriptedNodeMap<'_>> {
        let mut state = self.world.state.lock();
        self.live(&mut state, "GetTLNodeMap")?;
        Ok(ScriptedNodeMap { world: &self.world, owner: Owner::System, kind: MapKind::TlSystem })
    }

    fn release_instance(&self) -> SpinResult<()> {
        let mut state = self.world.state.lock();
        self.live(&mut state, "ReleaseInstance")?;
        state.system_refs -= 1;
        let remaining = state.system_refs;
        state.log(Owner::System, Rec::op("ReleaseInstance").value(OpValue::Int(remaining)));
        Ok(())
    }
}

/// A scripted network interface (`InterfacePtr`).
pub struct ScriptedInterface {
    world: Arc<World>,
    iface: usize,
}

impl fmt::Debug for ScriptedInterface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedInterface").field("index", &self.iface).finish()
    }
}

impl ScriptedInterface {
    /// The interface id (`InterfaceID`), without a node access.
    pub fn id(&self) -> String {
        self.world.state.lock().ifaces[self.iface].id.clone()
    }
}

impl InterfaceOps for ScriptedInterface {
    type Camera = ScriptedCamera;
    type NodeMap<'a> = ScriptedNodeMap<'a>;

    fn update_cameras(&mut self) -> SpinResult<bool> {
        self.world.policy.check_discover(Discover::interface(true))?;
        let mut state = self.world.state.lock();
        let changed = state.refresh(self.iface);
        state.log(Owner::Iface(self.iface), Rec::op("UpdateCameras").value(OpValue::Bool(changed)));
        Ok(changed)
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<ScriptedCamera>> {
        spin_api::discovery::validate_for(discover, DiscoverScope::Interface)
            .map_err(|reason| invalid_parameter(&reason))?;
        self.world.policy.check_discover(discover)?;
        let mut state = self.world.state.lock();
        state.log(Owner::Iface(self.iface), discover_rec(discover));
        if discover.update_cameras {
            state.refresh(self.iface);
        }
        let visible = state.ifaces[self.iface].visible.clone();
        Ok(self.world.list_handles(&mut state, &visible))
    }

    fn is_in_use(&self) -> SpinResult<bool> {
        let mut state = self.world.state.lock();
        state.log(Owner::Iface(self.iface), Rec::op("IsCameraInUse").value(OpValue::Bool(false)));
        Ok(false)
    }

    fn tl_node_map(&self) -> SpinResult<ScriptedNodeMap<'_>> {
        Ok(ScriptedNodeMap { world: &self.world, owner: Owner::Iface(self.iface), kind: MapKind::TlInterface })
    }
}

/// A scripted camera handle (`CameraPtr`). Several handles may refer to one
/// camera; each is counted until dropped. Dropping never calls `DeInit` or
/// `EndAcquisition`.
pub struct ScriptedCamera {
    world: Arc<World>,
    cam: usize,
}

impl fmt::Debug for ScriptedCamera {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedCamera").field("serial", &self.world.serials[self.cam]).finish()
    }
}

impl Drop for ScriptedCamera {
    fn drop(&mut self) {
        let mut state = self.world.state.lock();
        let cam = &mut state.cams[self.cam];
        cam.handles = cam.handles.saturating_sub(1);
    }
}

impl ScriptedCamera {
    /// The camera's serial, without a node access (`GetUniqueID()`: readable
    /// even for a camera that has since been unplugged).
    pub fn serial(&self) -> &str {
        &self.world.serials[self.cam]
    }

    /// Run a handle-level call: log it with its outcome (`CameraPtr._call`).
    fn call(
        &self,
        op: &'static str,
        map: Option<MapKind>,
        body: impl FnOnce(&mut State, &World, usize) -> SpinResult<()>,
    ) -> SpinResult<()> {
        self.world.stalls.stall(op);
        let mut state = self.world.state.lock();
        let result = body(&mut state, &self.world, self.cam);
        state.log(Owner::Cam(self.cam), Rec { map, ..Rec::op(op) }.outcome(&result));
        result
    }
}

impl RawCamera for ScriptedCamera {
    type NodeMap<'a> = ScriptedNodeMap<'a>;
    type Stream = ScriptedStream;

    fn is_valid(&self) -> bool {
        let mut state = self.world.state.lock();
        state.log(Owner::Cam(self.cam), Rec::op("IsValid").value(OpValue::Bool(true)));
        true
    }

    fn is_initialized(&self) -> SpinResult<bool> {
        Ok(self.world.state.lock().cams[self.cam].initialized)
    }

    fn is_streaming(&self) -> SpinResult<bool> {
        Ok(self.world.state.lock().cams[self.cam].streaming)
    }

    fn init(&mut self) -> SpinResult<()> {
        self.world.policy.check_init(self.serial())?;
        self.call("Init", None, |state, _world, cam| {
            if !state.cams[cam].present {
                return Err(state.error("camera_dead", &[]));
            }
            let camera = &mut state.cams[cam];
            if camera.dead {
                // A camera that was unplugged and came back powers up with
                // defaults.
                camera.dead = false;
                camera.streaming = false;
                camera.stream = None;
                camera.maps[0].reset(false);
            }
            camera.initialized = true;
            Ok(())
        })
    }

    fn deinit(&mut self) -> SpinResult<()> {
        self.call("DeInit", None, |state, world, cam| {
            state.check_alive(Owner::Cam(cam))?;
            let camera = &mut state.cams[cam];
            camera.streaming = false;
            camera.initialized = false;
            world.conds[cam].notify_all();
            Ok(())
        })
    }

    fn begin_acquisition(&mut self) -> SpinResult<()> {
        self.call("BeginAcquisition", None, |state, world, cam| {
            state.check_alive(Owner::Cam(cam))?;
            if !state.cams[cam].initialized {
                return Err(state.error("not_initialized", &[]));
            }
            if state.cams[cam].streaming {
                return Err(SpinError::spinnaker(SpinErrorCode::NOT_IMPLEMENTED, "Camera is already streaming."));
            }
            let camera = &mut state.cams[cam];
            camera.acquisitions += 1;
            camera.stream = Some(StreamState::new(&camera.spec, camera.acquisitions));
            camera.streaming = true;
            if !state.waits_for_action(cam) {
                let now = state.device_time(false);
                state.start_stream(world, cam, now);
            }
            Ok(())
        })
    }

    fn end_acquisition(&mut self) -> SpinResult<()> {
        self.call("EndAcquisition", None, |state, world, cam| {
            state.check_alive(Owner::Cam(cam))?;
            if !state.cams[cam].streaming {
                return Err(state.error("not_streaming", &[]));
            }
            state.cams[cam].streaming = false;
            world.conds[cam].notify_all();
            Ok(())
        })
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<ScriptedNodeMap<'_>> {
        let map = ScriptedNodeMap {
            world: &self.world,
            owner: Owner::Cam(self.cam),
            kind: MapKind::from_node_map_kind(kind),
        };
        match kind {
            NodeMapKind::Camera => {
                // simple_pyspin reaches its nodes through pointers cached at
                // init(): inside that scope this is no PySpin call.
                if !in_cached_pointer_lookup() {
                    self.call("GetNodeMap", Some(MapKind::Camera), |state, _world, cam| {
                        state.check_alive(Owner::Cam(cam))?;
                        state.check_map(Owner::Cam(cam), MapKind::Camera)
                    })?;
                }
                Ok(map)
            }
            // GetTLDeviceNodeMap / GetTLStreamNodeMap: no Init needed, and
            // not logged by fake_pyspin.
            NodeMapKind::TlDevice | NodeMapKind::TlStream => Ok(map),
            NodeMapKind::IfaceTl | NodeMapKind::SystemTl => {
                Err(invalid_parameter(&format!("a camera has no {kind} nodemap")))
            }
        }
    }

    fn stream(&self) -> SpinResult<ScriptedStream> {
        self.world.state.lock().cams[self.cam].streams += 1;
        Ok(ScriptedStream { world: Arc::clone(&self.world), cam: self.cam, buffer: Vec::new() })
    }
}

/// A nodemap of a scripted camera, interface or system.
pub struct ScriptedNodeMap<'a> {
    world: &'a Arc<World>,
    owner: Owner,
    kind: MapKind,
}

impl fmt::Debug for ScriptedNodeMap<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedNodeMap").field("owner", &self.owner).field("kind", &self.kind).finish()
    }
}

impl NodeMap for ScriptedNodeMap<'_> {
    type Node<'a>
        = ScriptedNode<'a>
    where
        Self: 'a;

    fn kind(&self) -> NodeMapKind {
        self.kind.node_map_kind()
    }

    fn node(&self, name: &str) -> SpinResult<Option<ScriptedNode<'_>>> {
        let mut state = self.world.state.lock();
        let fixture = Arc::clone(&state.map(self.owner, self.kind).fixture);
        let found = fixture.map(self.kind).index.get(name).copied();
        if !in_cached_pointer_lookup() {
            let result = state.check_alive(self.owner).and_then(|()| state.check_map(self.owner, self.kind));
            let rec = Rec::node("GetNode", self.kind, name).outcome(&result);
            let rec = if result.is_ok() { rec.value(OpValue::Bool(found.is_some())) } else { rec };
            state.log(self.owner, rec);
            result?;
        }
        Ok(found.map(|idx| ScriptedNode {
            world: self.world,
            owner: self.owner,
            kind: self.kind,
            idx,
            name: name.to_owned(),
            ty: fixture.map(self.kind).nodes[idx].ty,
        }))
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        let mut state = self.world.state.lock();
        let fixture = Arc::clone(&state.map(self.owner, self.kind).fixture);
        let nodes = &fixture.map(self.kind).nodes;
        let result = state.check_alive(self.owner).and_then(|()| state.check_map(self.owner, self.kind));
        let rec = Rec { map: Some(self.kind), ..Rec::op("GetNodes") }.outcome(&result);
        let count = i64::try_from(nodes.len()).unwrap_or(i64::MAX);
        let rec = if result.is_ok() { rec.value(OpValue::Int(count)) } else { rec };
        state.log(self.owner, rec);
        result?;
        Ok(nodes.iter().map(|n| (n.name.clone(), n.ty)).collect())
    }
}

/// One node of a scripted nodemap.
pub struct ScriptedNode<'a> {
    world: &'a Arc<World>,
    owner: Owner,
    kind: MapKind,
    idx: usize,
    name: String,
    ty: InterfaceType,
}

impl fmt::Debug for ScriptedNode<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedNode").field("map", &self.kind.name()).field("name", &self.name).finish()
    }
}

impl ScriptedNode<'_> {
    /// Run `f` with the policy target of this node's nodemap.
    fn with_target<T>(&self, f: impl FnOnce(&SafetyPolicy, PolicyTarget<'_>) -> SpinResult<T>) -> SpinResult<T> {
        let policy = &self.world.policy;
        match self.owner {
            Owner::Cam(cam) => {
                f(policy, PolicyTarget::camera(self.kind.node_map_kind(), &self.world.serials[cam]))
            }
            Owner::Iface(_) => f(policy, PolicyTarget::interface()),
            Owner::System => f(policy, PolicyTarget::system()),
        }
    }

    fn write(&self, value: &NodeValue, op: &'static str) -> SpinResult<()> {
        self.world.state.lock().write(self.world, self.owner, self.kind, self.idx, value, op)
    }
}

impl Node for ScriptedNode<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn interface_type(&self) -> InterfaceType {
        self.ty
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        let mut state = self.world.state.lock();
        let fixture = Arc::clone(&state.map(self.owner, self.kind).fixture);
        let result = state.access(self.owner, self.kind, &fixture.map(self.kind).nodes[self.idx]);
        let rec = Rec::node(OP_ACCESS, self.kind, &self.name).outcome(&result);
        let rec = match &result {
            Ok(mode) => rec.value(OpValue::Str(access_name(*mode).to_owned())),
            Err(_) => rec,
        };
        state.log(self.owner, rec);
        result
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        surface::require(self.ty, Capability::GetValue)?;
        self.world.state.lock().read(self.owner, self.kind, self.idx)
    }

    fn set_value(&self, value: &NodeValue, _verify: bool) -> SpinResult<()> {
        surface::require(self.ty, Capability::SetValue)?;
        let value = self.with_target(|policy, target| policy.check_write(target, &self.name, value))?;
        self.write(&value, "write")
    }

    fn int_max(&self) -> SpinResult<i64> {
        if self.ty != InterfaceType::Integer {
            return Err(SpinError::Attribute(format!(
                "'{}' object has no attribute 'GetMax'",
                PointerClass::for_interface_type(self.ty).name()
            )));
        }
        let mut state = self.world.state.lock();
        let fixture = Arc::clone(&state.map(self.owner, self.kind).fixture);
        let spec = &fixture.map(self.kind).nodes[self.idx];
        Ok(match spec.max_node {
            Some(node) => state.get(self.owner, self.kind, node).as_int().unwrap_or(i64::MAX),
            None => spec.max.as_ref().and_then(Value::as_i64).unwrap_or(i64::MAX),
        })
    }

    fn to_string_value(&self) -> SpinResult<String> {
        surface::require(self.ty, Capability::ToString)?;
        if self.ty == InterfaceType::Command {
            return Ok("0".to_owned());
        }
        let value = self.world.state.lock().read(self.owner, self.kind, self.idx)?;
        Ok(value_to_string(&value))
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        surface::require(self.ty, Capability::FromString)?;
        if self.ty == InterfaceType::Command {
            return self.execute();
        }
        // `_from_string`: the text converted to the node's type.
        let invalid = || {
            self.world.state.lock().error("invalid_value", &[("node", self.name.clone()), ("value", text.to_owned())])
        };
        let value = match self.ty {
            InterfaceType::Integer => NodeValue::Int(text.trim().parse().map_err(|_| invalid())?),
            InterfaceType::Float => NodeValue::Float(text.trim().parse().map_err(|_| invalid())?),
            InterfaceType::Boolean => {
                NodeValue::Bool(matches!(text.trim().to_lowercase().as_str(), "1" | "true"))
            }
            _ => NodeValue::Str(text.to_owned()),
        };
        // The policy sees what FromString was given: the text.
        self.with_target(|policy, target| policy.check_write(target, &self.name, &NodeValue::Str(text.to_owned())))?;
        self.write(&value, "write")
    }

    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>> {
        surface::require(self.ty, Capability::GetEntryByName)?;
        let mut state = self.world.state.lock();
        let fixture = Arc::clone(&state.map(self.owner, self.kind).fixture);
        let spec = &fixture.map(self.kind).nodes[self.idx];
        let rec = Rec::node("entry", self.kind, &self.name).value(OpValue::Str(symbol.to_owned()));
        if let Err(error) = state.check_alive(self.owner) {
            state.log(self.owner, Rec { error: Some(error.to_string()), ..rec });
            return Err(error);
        }
        let Some(&(_, value)) = spec.entries.iter().find(|(entry, _)| entry == symbol) else {
            state.log(self.owner, Rec { error: Some("no such entry".to_owned()), ..rec });
            return Ok(None);
        };
        state.log(self.owner, rec);
        // `IsAvailable(entry)`: an access-mode read through the entry.
        let access = state.access(self.owner, self.kind, spec);
        let rec = Rec::node(OP_ACCESS, self.kind, &self.name).outcome(&access);
        let rec = match &access {
            Ok(mode) => rec.value(OpValue::Str(access_name(*mode).to_owned())),
            Err(_) => rec,
        };
        state.log(self.owner, rec);
        Ok(access?.is_available().then_some(value))
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        surface::require(self.ty, Capability::SetIntValue)?;
        self.with_target(|policy, target| policy.check_write(target, &self.name, &NodeValue::Int(value)))?;
        let mut state = self.world.state.lock();
        let fixture = Arc::clone(&state.map(self.owner, self.kind).fixture);
        let spec = &fixture.map(self.kind).nodes[self.idx];
        match spec.entries.iter().find(|(_, v)| *v == value) {
            Some((symbol, _)) => {
                state.write(self.world, self.owner, self.kind, self.idx, &NodeValue::Str(symbol.clone()), "write_int")
            }
            None => {
                let error =
                    state.error("invalid_enum_entry", &[("node", self.name.clone()), ("value", value.to_string())]);
                let rec = Rec::node("write_int", self.kind, &self.name).value(OpValue::Int(value));
                state.log(self.owner, Rec { error: Some(error.to_string()), ..rec });
                Err(error)
            }
        }
    }

    fn execute(&self) -> SpinResult<()> {
        surface::require(self.ty, Capability::Execute)?;
        self.with_target(|policy, target| policy.check_execute(target, &self.name))?;
        self.world.state.lock().execute(self.world, self.owner, self.kind, self.idx)
    }
}

/// The image stream of a scripted camera, for that camera's grab thread.
pub struct ScriptedStream {
    world: Arc<World>,
    cam: usize,
    /// The pixel buffer, reused for every frame.
    buffer: Vec<u8>,
}

impl fmt::Debug for ScriptedStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedStream").field("serial", &self.world.serials[self.cam]).finish()
    }
}

impl Drop for ScriptedStream {
    fn drop(&mut self) {
        let mut state = self.world.state.lock();
        let cam = &mut state.cams[self.cam];
        cam.streams = cam.streams.saturating_sub(1);
    }
}

impl StreamOps for ScriptedStream {
    type Image<'a> = ScriptedImage<'a>;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<ScriptedImage<'_>> {
        let hook = self.world.hook.read().clone();
        if let Some(hook) = hook {
            hook(&self.world.serials[self.cam]);
        }
        let deadline = match timeout {
            GrabTimeout::Infinite => None,
            // The SDK takes whole milliseconds.
            GrabTimeout::After(wait) => {
                Some(Instant::now() + Duration::from_millis(u64::try_from(wait.as_millis()).unwrap_or(u64::MAX)))
            }
        };
        let mut state = self.world.state.lock();
        let result = self.world.next_frame(&mut state, self.cam, deadline);
        let rec = Rec::op("GetNextImage").outcome(&result);
        let rec = match &result {
            Ok(meta) => rec.value(OpValue::Int(meta.frame_id)),
            Err(_) => rec,
        };
        state.log(Owner::Cam(self.cam), rec);
        drop(state);
        let meta = result?;
        if !meta.bad_array {
            render(&mut self.buffer, &self.world.serials[self.cam], &meta);
        }
        Ok(ScriptedImage { stream: self, meta, released: false })
    }
}

/// One grabbed scripted image. It borrows its stream, whose buffer holds the
/// pixels.
pub struct ScriptedImage<'a> {
    stream: &'a ScriptedStream,
    meta: FrameMeta,
    released: bool,
}

impl fmt::Debug for ScriptedImage<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedImage").field("frame_id", &self.meta.frame_id).finish()
    }
}

impl ScriptedImage<'_> {
    /// `Release()`: return the buffer and log the call, once.
    fn release_once(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let mut state = self.stream.world.state.lock();
        state.cams[self.stream.cam].images_in_use -= 1;
        state.log(Owner::Cam(self.stream.cam), Rec::op("Release").value(OpValue::Int(self.meta.frame_id)));
    }

    /// Number of interleaved channels of the pixel data.
    pub fn channels(&self) -> usize {
        self.meta.channels
    }
}

impl Drop for ScriptedImage<'_> {
    fn drop(&mut self) {
        // Dropping an image returns the buffer, as a real backend does.
        self.release_once();
    }
}

fn dimension(value: usize) -> SpinResult<u32> {
    u32::try_from(value).map_err(|_| surface::fallback_error(SpinErrorCode::INVALID_VALUE))
}

impl ImageOps for ScriptedImage<'_> {
    fn is_incomplete(&self) -> SpinResult<bool> {
        Ok(self.meta.status != 0)
    }

    fn status(&self) -> SpinResult<ImageStatus> {
        Ok(ImageStatus(self.meta.status))
    }

    fn status_description(&self, status: ImageStatus) -> String {
        let state = self.stream.world.state.lock();
        match state.default_fixture.image_status.get(&i64::from(status.0)) {
            Some(text) => text.clone(),
            None => format!("Unknown image status {}.", status.0),
        }
    }

    fn timestamp(&self) -> SpinResult<u64> {
        // Two's complement, as the SDK's uint64 would carry a scripted
        // negative value.
        #[allow(clippy::cast_sign_loss)]
        Ok(self.meta.timestamp as u64)
    }

    fn frame_id(&self) -> SpinResult<u64> {
        #[allow(clippy::cast_sign_loss)]
        Ok(self.meta.frame_id as u64)
    }

    fn chunk_frame_id(&self) -> SpinResult<i64> {
        let mut state = self.stream.world.state.lock();
        let rec = Rec { node: Some("FrameID".to_owned()), ..Rec::op("chunk_read") };
        state.log(Owner::Cam(self.stream.cam), rec.value(OpValue::Int(self.meta.chunk_frame_id)));
        Ok(self.meta.chunk_frame_id)
    }

    fn width(&self) -> SpinResult<u32> {
        dimension(self.meta.width)
    }

    fn height(&self) -> SpinResult<u32> {
        dimension(self.meta.height)
    }

    fn stride(&self) -> SpinResult<u32> {
        dimension(self.meta.width * self.meta.channels * self.meta.bytes_per_sample)
    }

    fn data(&self) -> SpinResult<&[u8]> {
        if self.meta.bad_array {
            // GetNDArray() raises for this frame (the recorder's bad-frame path).
            return Err(self.stream.world.state.lock().error("generic", &[]));
        }
        Ok(&self.stream.buffer)
    }

    fn release(mut self) -> SpinResult<()> {
        self.release_once();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc8_and_words_have_the_documented_layout() {
        assert_eq!(pixel_code::crc8(&[]), 0);
        // CRC-8/SMBUS check value.
        assert_eq!(pixel_code::crc8(b"123456789"), 0xF4);
        let word = pixel_code::encode_word("24000001", 1);
        assert_eq!(word >> 32, 24_000_001);
        assert_eq!((word >> 8) & pixel_code::FRAME_ID_MASK, 1);
        let code = pixel_code::decode_word(word).expect("valid word");
        assert_eq!((code.serial_code, code.frame_id), (24_000_001, 1));
        assert_eq!(pixel_code::decode_word(0), None);
        assert_eq!(pixel_code::decode_word(word ^ 1), None);
    }

    #[test]
    fn serial_codes() {
        assert_eq!(pixel_code::serial_code("4294967295"), u32::MAX);
        assert_eq!(pixel_code::serial_code("0"), 0);
        // zlib.crc32(b"TF47"), zlib.crc32(b"4294967296"), zlib.crc32(b"")
        assert_eq!(pixel_code::serial_code(""), 0);
        assert_ne!(pixel_code::serial_code("4294967296"), 0);
        assert_ne!(pixel_code::serial_code("TF47"), 0);
    }

    #[test]
    fn stamp_round_trips_and_refuses_small_frames() {
        let (width, height) = (128usize, 96usize);
        let mut frame = vec![90u8; width * height];
        assert!(pixel_code::stamp(&mut frame, width, height, width, "TF47", 77));
        let code = pixel_code::decode(&frame, width, height, width, 1).expect("code");
        assert_eq!(code.serial_code, pixel_code::serial_code("TF47"));
        assert_eq!(code.frame_id, 77);
        assert!(!pixel_code::is_placeholder(&frame, width, height, width, 1));
        let black = vec![0u8; width * height];
        assert_eq!(pixel_code::decode(&black, width, height, width, 1), None);
        assert!(pixel_code::is_placeholder(&black, width, height, width, 1));
        let mut small = vec![0u8; 32 * 32];
        assert!(!pixel_code::stamp(&mut small, 32, 32, 32, "1", 1));
        assert!(small.iter().all(|&p| p == 0));
    }

    #[test]
    fn access_runs_match_oracle_checks() {
        let rust = |value: &str| {
            json!({"scope": "cam:1", "map": "camera", "op": "access", "node": "Gain", "value": value,
                   "phase": "p", "part": "setup"})
        };
        let oracle = |op: &str, value: bool| {
            json!({"scope": "cam:1", "map": "camera", "op": op, "node": "Gain", "value": value,
                   "phase": "p", "part": "setup"})
        };
        // One Rust access for two Python checks.
        assert_eq!(
            diff_oracle_log(&[rust("RW")], &[oracle("is_available", true), oracle("is_writable", true)]),
            Ok(())
        );
        assert_eq!(diff_oracle_log(&[rust("RO")], &[oracle("is_readable", true)]), Ok(()));
        assert!(diff_oracle_log(&[rust("RO")], &[oracle("is_writable", true)]).is_err());
        assert!(diff_oracle_log(&[rust("NA")], &[oracle("is_available", true)]).is_err());
        assert!(diff_oracle_log(&[rust("RW")], &[]).is_err());
        assert!(diff_oracle_log(&[], &[oracle("is_readable", true)]).is_err());
        // Pairwise when the runs have equal length.
        assert_eq!(
            diff_oracle_log(&[rust("RW"), rust("NA")], &[oracle("is_readable", true), oracle("is_readable", false)]),
            Ok(())
        );
        // Any other field difference is reported.
        let mut other = oracle("is_readable", true);
        other["phase"] = json!("q");
        assert!(diff_oracle_log(&[rust("RW")], &[other]).is_err());
    }

    #[test]
    fn address_helpers() {
        assert_eq!(ipv4_to_int("192.168.1.10"), Ok(0xC0A8_010A));
        assert_eq!(int_to_ipv4(0xC0A8_010A), "192.168.1.10");
        assert!(ipv4_to_int("192.168.1").is_err());
        assert!(ipv4_to_int("192.168.1.256").is_err());
        assert_eq!(mac_to_int("00:11:1c:00:00:01"), Ok(0x0011_1C00_0001));
    }

    #[test]
    fn a_call_stall_delays_the_call_and_changes_nothing_else() {
        let spec = RigSpec::from_json(&json!({"cameras": [
            {"serial": "24000001", "sensor": {"width": 128, "height": 96}},
        ]}))
        .expect("rig spec");
        let run = |stall: Option<Duration>| {
            let rig = ScriptedRig::with_options(&spec, &RigOptions::unpaced()).expect("rig");
            rig.set_call_stall("Init", stall);
            let system = rig.system();
            let mut camera =
                system.camera_by_serial(Discover::PYSPIN_SYSTEM, "24000001").expect("discovery").expect("present");
            let watcher = rig.clone();
            let started = Instant::now();
            let seen = std::thread::scope(|scope| {
                let init = scope.spawn(|| camera.init());
                let mut seen = 0;
                while !init.is_finished() {
                    // The rig answers while the call waits.
                    seen = seen.max(watcher.calls_stalled("Init"));
                    assert_eq!(watcher.stats().len(), 1);
                    std::thread::sleep(Duration::from_millis(2));
                }
                init.join().expect("init thread").expect("Init");
                seen
            });
            let took = started.elapsed();
            assert_eq!(rig.calls_stalled("Init"), 0);
            assert!(rig.stats()["24000001"].initialized);
            // A stall that is removed no longer applies.
            rig.set_call_stall("Init", None);
            let again = Instant::now();
            camera.init().expect("second Init");
            assert!(again.elapsed() < Duration::from_millis(100));
            let ops: Vec<String> = rig.oplog().snapshot().iter().map(|e| e.op.to_owned()).collect();
            drop(camera);
            drop(system);
            (took, seen, ops)
        };
        let (plain, seen_plain, ops_plain) = run(None);
        let (stalled, seen_stalled, ops_stalled) = run(Some(Duration::from_millis(200)));
        assert!(plain < Duration::from_millis(100), "{plain:?}");
        assert_eq!(seen_plain, 0);
        assert!(stalled >= Duration::from_millis(200), "{stalled:?}");
        assert_eq!(seen_stalled, 1);
        assert_eq!(ops_plain, ops_stalled);
        assert!(ops_stalled.iter().any(|op| op == "Init"));
    }
}
