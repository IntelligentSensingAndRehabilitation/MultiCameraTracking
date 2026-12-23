//! Configuration: the camera config YAML and the per-host settings.
//!
//! Two unrelated files are read here.
//!
//! # Camera config (parity with Python)
//!
//! [`CameraConfig`] is `FlirRecorder.camera_config`: the YAML under
//! `/configs` as `yaml.safe_load` returns it, after the operator's excluded
//! cameras are removed (`fra:1139-1160`, B-7). It replaces the scaffold's
//! `serde_yaml` structs (plan §4.1): the value is kept as a
//! [`pycompat::pyjson::PyValue`] tree so that key order, integer camera keys
//! and every scalar survive into the hash and the sidecar unchanged.
//!
//! * The exclusion happens **before** hashing (K16), inside
//!   [`CameraConfig::load_bytes`]; [`CameraConfig::hash`] therefore always
//!   hashes what Python hashes.
//! * [`CameraConfig::settings`] is the parse of B-11 (`fra:1204-1236`): the
//!   same lookups in the same order, with Python's exception class and text
//!   when a key is missing or has the wrong shape ([`ConfigError`]).
//! * The YAML loader fails closed on scalars PyYAML would convert in a
//!   YAML-1.1-specific way (plan §7.4). Such a file is one Python accepts and
//!   this server refuses; [`ConfigError`]'s text tells the operator to quote
//!   the value.
//!
//! # Host config (Rust only)
//!
//! [`HostConfig`] holds the per-host settings the plan introduces: encoder
//! backend and codec with their measured capacities (§6.4), the buffer mode
//! (§4.4) and the v1 queue parameters (QA §4.14). No Python counterpart
//! exists, and none of these values reaches the sidecar, the records or
//! SQLite. The mechanisms §14 defers have reserved keys that are refused with
//! a clear message, so a later pass can add them without changing the file
//! format.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use encoder::capacity::{CpuCapacity, Host, NvencCapacity, DEFAULT_HEADROOM};
use encoder::sink::{Codec, EncoderSetting};
use pycompat::config_hash::{self, CAMERA_INFO_KEY};
use pycompat::pyjson::{DumpError, PyInt, PyValue};
use pycompat::yaml::{self, YamlError, YamlErrorKind};
use rand::RngCore;

use crate::types::BufferMode;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why a camera config could not be loaded or used. Each variant is the
/// Python exception raised at the same statement; `Display` is `str(exc)`
/// (CPython 3.10 wording) except where noted.
#[derive(Debug)]
pub enum ConfigError {
    /// `open(config_file)` failed. `Display` follows `OSError.__str__`:
    /// `[Errno 2] No such file or directory: '/configs/x.yaml'`.
    Io {
        /// The file that was opened.
        path: PathBuf,
        /// The operating-system error.
        source: io::Error,
    },
    /// The file is not a YAML document this loader accepts. When
    /// [`YamlError::is_fail_closed`] is true, PyYAML would have accepted it;
    /// the text then says how to rewrite the scalar. Rust-only text.
    Yaml {
        /// The file, when the document came from one.
        path: Option<PathBuf>,
        /// The loader's error, with its position.
        error: YamlError,
    },
    /// `KeyError`; the payload is `repr(key)`, which is what `str(KeyError)`
    /// prints (`'acquisition-settings'`, `23336090`).
    Key(String),
    /// `TypeError`, e.g. `'NoneType' object is not subscriptable` for an
    /// empty file.
    Type(String),
    /// `AttributeError`, e.g. `'list' object has no attribute 'keys'`.
    Attribute(String),
    /// `IndexError` (`camera-info` is a list and the serial is not an index).
    Index(String),
    /// `ValueError` (`int(serial)` of a non-numeric serial).
    Value(String),
    /// `json.dumps(config, sort_keys=True)` failed inside `get_config_hash`.
    Hash(DumpError),
    /// `assert num_cams is not None` on the no-config path.
    NumCamsRequired,
}

impl ConfigError {
    /// The class name of the Python exception, or `None` when Python would
    /// not have raised (a YAML document refused by the fail-closed policy,
    /// or a NaN mapping key in the hash).
    #[must_use]
    pub fn python_exception(&self) -> Option<&'static str> {
        match self {
            ConfigError::Io { source, .. } => Some(match source.raw_os_error() {
                Some(libc::ENOENT) => "FileNotFoundError",
                Some(libc::EACCES | libc::EPERM) => "PermissionError",
                Some(libc::EISDIR) => "IsADirectoryError",
                Some(libc::ENOTDIR) => "NotADirectoryError",
                _ => "OSError",
            }),
            ConfigError::Yaml { error, .. } => match error.kind() {
                YamlErrorKind::Decode => Some("UnicodeDecodeError"),
                YamlErrorKind::Syntax => Some("YAMLError"),
                YamlErrorKind::AmbiguousScalar | YamlErrorKind::Unsupported => None,
            },
            ConfigError::Key(_) => Some("KeyError"),
            ConfigError::Type(_) => Some("TypeError"),
            ConfigError::Attribute(_) => Some("AttributeError"),
            ConfigError::Index(_) => Some("IndexError"),
            ConfigError::Value(_) => Some("ValueError"),
            ConfigError::Hash(error) => error.python_exception(),
            ConfigError::NumCamsRequired => Some("AssertionError"),
        }
    }

    /// Whether this is a config Python accepts and this server refuses
    /// (plan §7.4 "fails closed").
    #[must_use]
    pub fn is_fail_closed(&self) -> bool {
        matches!(self, ConfigError::Yaml { error, .. } if error.is_fail_closed())
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io { path, source } => {
                write_os_error(f, source)?;
                write!(f, ": '{}'", path.display())
            }
            ConfigError::Yaml { path, error } => {
                let name = path
                    .as_ref()
                    .map_or_else(|| "camera config".to_owned(), |p| p.display().to_string());
                if error.is_fail_closed() {
                    write!(
                        f,
                        "{name}: {error}. This server does not guess at YAML 1.1 forms that \
                         Python would convert (yes/no/on/off, octal, hex, sexagesimal, \
                         timestamps): quote the value to keep it as text, or write the number \
                         in plain decimal."
                    )
                } else {
                    write!(f, "{name}: {error}")
                }
            }
            ConfigError::Key(text)
            | ConfigError::Type(text)
            | ConfigError::Attribute(text)
            | ConfigError::Index(text)
            | ConfigError::Value(text) => f.write_str(text),
            ConfigError::Hash(error) => fmt::Display::fmt(error, f),
            ConfigError::NumCamsRequired => {
                f.write_str("Must provide number of cameras if no config file is provided")
            }
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ConfigError::Io { source, .. } => Some(source),
            ConfigError::Yaml { error, .. } => Some(error),
            ConfigError::Hash(error) => Some(error),
            _ => None,
        }
    }
}

impl From<DumpError> for ConfigError {
    fn from(error: DumpError) -> Self {
        ConfigError::Hash(error)
    }
}

/// `[Errno N] strerror`, the head of `OSError.__str__`.
fn write_os_error(f: &mut fmt::Formatter<'_>, error: &io::Error) -> fmt::Result {
    match error.raw_os_error() {
        Some(errno) => {
            // std prints "strerror (os error N)"; Python prints the strerror.
            let text = io::Error::from_raw_os_error(errno).to_string();
            let strerror = text.rsplit_once(" (os error").map_or(text.as_str(), |(head, _)| head);
            write!(f, "[Errno {errno}] {strerror}")
        }
        None => fmt::Display::fmt(error, f),
    }
}

// ---------------------------------------------------------------------------
// Python object-protocol helpers
// ---------------------------------------------------------------------------

/// `container[key]` for a string key, with Python's exception.
pub(crate) fn py_getitem<'a>(container: &'a PyValue, key: &str) -> Result<&'a PyValue, ConfigError> {
    match container {
        PyValue::Dict(_) => container
            .get(key)
            .ok_or_else(|| ConfigError::Key(format!("'{key}'"))),
        PyValue::List(_) => Err(ConfigError::Type(
            "list indices must be integers or slices, not str".to_owned(),
        )),
        PyValue::Str(_) => Err(ConfigError::Type("string indices must be integers".to_owned())),
        other => Err(not_subscriptable(other)),
    }
}

fn not_subscriptable(value: &PyValue) -> ConfigError {
    ConfigError::Type(format!("'{}' object is not subscriptable", value.type_name()))
}

/// The `AttributeError` of calling a dict method on something else.
fn no_attribute(value: &PyValue, method: &str) -> ConfigError {
    ConfigError::Attribute(format!(
        "'{}' object has no attribute '{method}'",
        value.type_name()
    ))
}

/// Python `value == n` for an integer `n` (`60 == 60.0`; a `bool` is an int:
/// `True == 1`).
fn py_eq_int(value: &PyValue, n: i64) -> bool {
    match value {
        PyValue::Int(int) => int.to_i64() == Some(n),
        #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
        PyValue::Float(float) => *float == n as f64,
        PyValue::Bool(flag) => i64::from(*flag) == n,
        _ => false,
    }
}

/// Python `value == text` for a `str`.
fn py_eq_str(value: &PyValue, text: &str) -> bool {
    value.as_str() == Some(text)
}

/// Python `int(text)` for a camera serial: optional surrounding whitespace
/// and sign, ASCII digits, single `_` between digits.
fn py_int(text: &str) -> Result<PyInt, ConfigError> {
    let invalid = || {
        ConfigError::Value(format!(
            "invalid literal for int() with base 10: '{text}'"
        ))
    };
    let trimmed = text.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c));
    let (negative, digits) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let well_formed = !digits.is_empty()
        && digits.split('_').all(|group| !group.is_empty() && group.bytes().all(|b| b.is_ascii_digit()));
    if !well_formed {
        return Err(invalid());
    }
    let mut plain: String = if negative { "-".to_owned() } else { String::new() };
    plain.extend(digits.chars().filter(|c| *c != '_'));
    PyInt::parse_decimal(&plain).ok_or_else(invalid)
}

// ---------------------------------------------------------------------------
// Camera config
// ---------------------------------------------------------------------------

/// `FlirRecorder.camera_config`: the loaded YAML after exclusion, or `{}` on
/// the no-config path.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraConfig {
    value: PyValue,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self::no_config()
    }
}

impl CameraConfig {
    /// The no-config path: `self.camera_config = {}`.
    #[must_use]
    pub fn no_config() -> Self {
        Self { value: PyValue::Dict(Vec::new()) }
    }

    /// Wrap an already loaded value without applying any exclusion.
    #[must_use]
    pub fn from_value(value: PyValue) -> Self {
        Self { value }
    }

    /// `yaml.safe_load` of the file content, then the exclusion step of
    /// `configure_cameras` (B-7, K16):
    ///
    /// ```python
    /// if self.excluded_serials:
    ///     self.camera_config["camera-info"] = {
    ///         k: v for k, v in self.camera_config["camera-info"].items()
    ///         if str(k) not in self.excluded_serials}
    /// requested_cameras = list(self.camera_config["camera-info"].keys())
    /// ```
    ///
    /// Keys are compared as `str(k)`, so the integer key `23336090` is removed
    /// by `"23336090"`; a serial that is not in the file changes nothing.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Yaml`] for a document the loader rejects or refuses;
    /// [`ConfigError::Type`], [`ConfigError::Key`] or
    /// [`ConfigError::Attribute`] when the document has no `camera-info`
    /// mapping (Python raises at the statements above).
    pub fn load_bytes<S: AsRef<str>>(bytes: &[u8], excluded: &[S]) -> Result<Self, ConfigError> {
        let mut value =
            yaml::load_bytes(bytes).map_err(|error| ConfigError::Yaml { path: None, error })?;
        let camera_info = py_getitem(&value, CAMERA_INFO_KEY)?;
        if camera_info.as_dict().is_none() {
            let method = if excluded.is_empty() { "keys" } else { "items" };
            return Err(no_attribute(camera_info, method));
        }
        if !excluded.is_empty() {
            // Cannot fail: `camera-info` was just checked to be a mapping.
            config_hash::exclude_cameras(&mut value, excluded)
                .map_err(|error| ConfigError::Attribute(error.to_string()))?;
        }
        Ok(Self { value })
    }

    /// [`CameraConfig::load_bytes`] on the content of `path`
    /// (`open(config_file, "r")`).
    ///
    /// # Errors
    ///
    /// [`ConfigError::Io`] when the file cannot be read; otherwise as
    /// [`CameraConfig::load_bytes`], with the path attached to YAML errors.
    pub fn load_file<S: AsRef<str>>(path: &Path, excluded: &[S]) -> Result<Self, ConfigError> {
        let bytes = std::fs::read(path)
            .map_err(|source| ConfigError::Io { path: path.to_owned(), source })?;
        Self::load_bytes(&bytes, excluded).map_err(|error| match error {
            ConfigError::Yaml { error, .. } => {
                ConfigError::Yaml { path: Some(path.to_owned()), error }
            }
            other => other,
        })
    }

    /// `if self.camera_config:` - false for the no-config `{}`.
    #[must_use]
    pub fn is_configured(&self) -> bool {
        self.value.is_truthy()
    }

    /// The config value (what `print(self.camera_config)` shows and what is
    /// hashed).
    #[must_use]
    pub fn value(&self) -> &PyValue {
        &self.value
    }

    /// `list(self.camera_config["camera-info"].keys())`: the camera keys as
    /// the YAML holds them (integers in every production config), in file
    /// order. Empty on the no-config path.
    #[must_use]
    pub fn requested_cameras(&self) -> Vec<PyValue> {
        self.value
            .get(CAMERA_INFO_KEY)
            .and_then(PyValue::as_dict)
            .map(|pairs| pairs.iter().map(|(key, _)| key.clone()).collect())
            .unwrap_or_default()
    }

    /// `[str(c) for c in requested_cameras]`: the serials passed to
    /// `GetBySerial`, in file order.
    #[must_use]
    pub fn requested_serials(&self) -> Vec<String> {
        config_hash::camera_serials(&self.value)
    }

    /// `get_config_hash(self.camera_config)` with `_config_hash_salt == salt`
    /// (B-4). Callers follow Python and do not hash on the no-config path
    /// (the sidecar's hash is `null` there).
    ///
    /// # Errors
    ///
    /// [`ConfigError::Hash`] when the config cannot be dumped with sorted
    /// keys (`TypeError` in Python for mixed `int` and `str` keys).
    pub fn hash(&self, salt: &str) -> Result<String, ConfigError> {
        Ok(config_hash::config_hash(&self.value, salt)?)
    }

    /// The parse of B-11 (`fra:1204-1236`): the acquisition settings of this
    /// config, or Python's defaults on the no-config path.
    ///
    /// # Errors
    ///
    /// In Python's order: a missing `acquisition-settings`, `exposure_time`,
    /// `frame_rate`, `gpio-settings` or `chunk_data` is [`ConfigError::Key`];
    /// a section of the wrong shape is [`ConfigError::Type`]; a
    /// `gpio-settings` that is not a mapping is [`ConfigError::Attribute`].
    pub fn settings(&self) -> Result<AcquisitionSettings, ConfigError> {
        if !self.is_configured() {
            return Ok(AcquisitionSettings::no_config());
        }
        let config = &self.value;
        let acquisition = |key: &str| py_getitem(py_getitem(config, "acquisition-settings")?, key);
        let exposure_time = acquisition("exposure_time")?.clone();
        let frame_rate = acquisition("frame_rate")?.clone();
        let gpio_settings = py_getitem(config, "gpio-settings")?.clone();
        let chunk_data = acquisition("chunk_data")?.clone();
        let camera_info = py_getitem(config, CAMERA_INFO_KEY)?.clone();
        AcquisitionSettings::derive(exposure_time, frame_rate, gpio_settings, chunk_data, camera_info)
    }
}

/// What `configure_cameras` extracts from the config (B-11), with the two
/// derived values `serial_enabled` and `binning`.
///
/// The values keep their YAML type: Python passes them to the camera nodes as
/// they are (`exposure_time` may be an int or a float).
#[derive(Debug, Clone, PartialEq)]
pub struct AcquisitionSettings {
    /// `acquisition-settings.exposure_time` (microseconds); 15000 by default.
    pub exposure_time: PyValue,
    /// `acquisition-settings.frame_rate`; 30 by default. Never written to a
    /// camera: it only selects the binning and bounds the encoder demand.
    pub frame_rate: PyValue,
    /// `gpio-settings`; `{line0: Off, line2: Off, line3: Off}` by default.
    pub gpio_settings: PyValue,
    /// `acquisition-settings.chunk_data`; `[]` by default.
    pub chunk_data: PyValue,
    /// `camera-info` after exclusion; `{}` by default.
    pub camera_info: PyValue,
    /// `gpio_settings.get("line3") == "SerialOn"`.
    pub serial_enabled: bool,
    /// `2 if frame_rate == 60 else 1`.
    pub binning: i64,
}

impl AcquisitionSettings {
    /// The defaults of the no-config path (`fra:1217-1223`).
    #[must_use]
    pub fn no_config() -> Self {
        Self {
            exposure_time: PyValue::from(15_000_i64),
            frame_rate: PyValue::from(30_i64),
            gpio_settings: PyValue::dict([("line0", "Off"), ("line2", "Off"), ("line3", "Off")]),
            chunk_data: PyValue::List(Vec::new()),
            camera_info: PyValue::Dict(Vec::new()),
            serial_enabled: false,
            binning: 1,
        }
    }

    fn derive(
        exposure_time: PyValue,
        frame_rate: PyValue,
        gpio_settings: PyValue,
        chunk_data: PyValue,
        camera_info: PyValue,
    ) -> Result<Self, ConfigError> {
        // self.serial_enabled = self.gpio_settings.get("line3") == "SerialOn"
        if gpio_settings.as_dict().is_none() {
            return Err(no_attribute(&gpio_settings, "get"));
        }
        let serial_enabled = gpio_settings.get("line3").is_some_and(|v| py_eq_str(v, "SerialOn"));
        let binning = if py_eq_int(&frame_rate, 60) { 2 } else { 1 };
        Ok(Self {
            exposure_time,
            frame_rate,
            gpio_settings,
            chunk_data,
            camera_info,
            serial_enabled,
            binning,
        })
    }

    /// `if self.chunk_data:` - whether any chunk variable is requested.
    #[must_use]
    pub fn chunk_enabled(&self) -> bool {
        self.chunk_data.is_truthy()
    }

    /// `gpio_settings.get(line)`, e.g. `gpio_line("line2")`.
    #[must_use]
    pub fn gpio_line(&self, line: &str) -> Option<&PyValue> {
        self.gpio_settings.get(line)
    }

    /// The YAML `frame_rate` as a float, for the encoder demand of the
    /// capacity check (plan §6.4). `None` when it is not a number.
    #[must_use]
    pub fn frame_rate_f64(&self) -> Option<f64> {
        match &self.frame_rate {
            #[allow(clippy::cast_precision_loss)]
            PyValue::Int(int) => int.to_i64().map(|n| n as f64),
            PyValue::Float(float) => Some(*float),
            _ => None,
        }
    }

    /// Whether `init_camera` flips this camera's image (B-13 step 6,
    /// `fra:404-411`):
    ///
    /// ```python
    /// if camera_info:
    ///     if "flip_image" in camera_info[int(serial)]:
    ///         flip_image = camera_info[int(serial)]["flip_image"]
    ///         if flip_image: ...
    /// ```
    ///
    /// The lookup uses the **integer** serial, so a config whose camera keys
    /// are quoted strings raises `KeyError` here, as in Python.
    ///
    /// # Errors
    ///
    /// [`ConfigError::Value`] for a non-numeric serial; [`ConfigError::Key`]
    /// when the camera is not in `camera-info`; [`ConfigError::Type`] or
    /// [`ConfigError::Index`] when `camera-info` or the camera's entry has a
    /// shape Python cannot index that way.
    pub fn flip_image(&self, serial: &str) -> Result<bool, ConfigError> {
        if !self.camera_info.is_truthy() {
            return Ok(false);
        }
        let key = py_int(serial)?;
        let entry = match &self.camera_info {
            PyValue::Dict(_) => self
                .camera_info
                .get_key(&PyValue::Int(key.clone()))
                .ok_or_else(|| ConfigError::Key(key.to_string()))?,
            PyValue::List(items) => index_sequence(items.len(), &key)
                .map(|i| &items[i])
                .ok_or_else(|| ConfigError::Index("list index out of range".to_owned()))?,
            // A one-character string never contains "flip_image".
            PyValue::Str(text) => {
                return index_sequence(text.len(), &key)
                    .map(|_| false)
                    .ok_or_else(|| ConfigError::Index("string index out of range".to_owned()));
            }
            other => return Err(not_subscriptable(other)),
        };
        // "flip_image" in entry
        let present = match entry {
            PyValue::Dict(_) => entry.get("flip_image").is_some(),
            PyValue::List(items) => items.iter().any(|item| py_eq_str(item, "flip_image")),
            PyValue::Str(text) => text.to_string_lossy().contains("flip_image"),
            other => {
                return Err(ConfigError::Type(format!(
                    "argument of type '{}' is not iterable",
                    other.type_name()
                )))
            }
        };
        if !present {
            return Ok(false);
        }
        Ok(py_getitem(entry, "flip_image")?.is_truthy())
    }
}

/// Python sequence indexing: a negative index counts from the end.
fn index_sequence(len: usize, index: &PyInt) -> Option<usize> {
    let index = index.to_i64()?;
    let len = i64::try_from(len).ok()?;
    let position = if index < 0 { index + len } else { index };
    if (0..len).contains(&position) {
        usize::try_from(position).ok()
    } else {
        None
    }
}

/// `secrets.token_hex(8)`: a fresh `_config_hash_salt` for
/// `bump_config_hash` (B-4), 16 lower-case hex characters from the operating
/// system's random source.
#[must_use]
pub fn new_salt() -> String {
    let mut bytes = [0_u8; 8];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    hex::encode(bytes)
}

// ---------------------------------------------------------------------------
// Host config
// ---------------------------------------------------------------------------

/// `preview.max_fps` (D24).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PreviewMaxFps {
    /// Not set: [`HostConfig::PREVIEW_FPS_LARGE_RIG`] for rigs with at least
    /// [`HostConfig::PREVIEW_LARGE_RIG_CAMERAS`] cameras, otherwise no cap.
    #[default]
    Auto,
    /// `preview.max_fps: unlimited`: never capped.
    Unlimited,
    /// A cap in frames per second for every rig.
    Fps(f64),
}

/// `encoder.cpu_capacity_fps.*`: measured aggregate CPU encode rates in
/// 2048×1536-equivalent frames per second (gate G1x). `None` is "not
/// measured on this host", which the capacity check treats as zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CpuCapacityFps {
    /// libx265. Also settable as `encoder.x265_capacity_fps`.
    pub h265: Option<f64>,
    /// libx264.
    pub h264: Option<f64>,
    /// libavcodec `mpeg4`.
    pub mp4v: Option<f64>,
}

impl CpuCapacityFps {
    /// The configured capacity for one codec.
    #[must_use]
    pub fn for_codec(&self, codec: Codec) -> Option<f64> {
        match codec {
            Codec::H265 => self.h265,
            Codec::H264 => self.h264,
            Codec::Mp4v => self.mp4v,
        }
    }
}

/// What the startup NVENC probe found (plan §6.4 `auto`), for
/// [`HostConfig::encoder_host`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NvencProbe {
    /// GPU indices on which a session opened.
    pub usable_gpus: Vec<u32>,
    /// Sessions lost to an earlier failure and not yet reclaimed.
    pub leaked_sessions: u32,
}

/// The per-host settings (Rust only). Defaults are the production defaults of
/// plan §6.4 and QA §4.14.
///
/// # File format
///
/// A YAML mapping, read with the same strict loader as the camera configs.
/// Keys are the dotted names used throughout the plan; nested mappings are
/// equivalent to dotted keys:
///
/// ```yaml
/// encoder: auto                    # auto | nvenc | cpu   (x265 = cpu)
/// codec: h265                      # h265 | h264 | mp4v
/// encoder.nvenc_session_budget: 7
/// encoder.nvenc_fps_per_gpu: 400
/// encoder.cpu_capacity_fps:
///   h265: 238
///   h264: 472
/// buffers.mode: production         # parity | production
/// preview.max_fps: 15
/// ```
///
/// Because `encoder` is both a setting and a prefix, a nested `encoder:`
/// mapping spells the backend as `backend` (`encoder: {backend: auto, ...}`).
/// Unknown keys are errors, so a misspelt key cannot silently keep a default.
#[derive(Debug, Clone, PartialEq)]
pub struct HostConfig {
    /// `encoder`: the encoder backend.
    pub encoder: EncoderSetting,
    /// `codec`: never switched automatically.
    pub codec: Codec,
    /// `encoder.nvenc_session_budget`: NVENC sessions this process may hold
    /// (gate G1). 0 until measured, which makes `auto` a CPU-only host.
    pub nvenc_session_budget: u32,
    /// `encoder.nvenc_fps_per_gpu`: 2048×1536-equivalent fps one NVENC engine
    /// sustains with all its sessions concurrent (gate G1).
    pub nvenc_fps_per_gpu: Option<f64>,
    /// `encoder.cpu_capacity_fps.*`.
    pub cpu_capacity_fps: CpuCapacityFps,
    /// `encoder.nvenc_preset`: `p1`..`p7`. Deprecated pre-SDK-10 names
    /// (`hq`, `ll`, `slow`, ...) are refused, since newer drivers reject them.
    pub nvenc_preset: String,
    /// `encoder.headroom`: demand × headroom must fit the capacity.
    pub headroom: f64,
    /// `buffers.mode`.
    pub buffers_mode: BufferMode,
    /// `buffers.slack_seconds`: the per-lane arena reservation in seconds of
    /// frames (QA §3.6).
    pub buffers_slack_seconds: f64,
    /// `overflow.hysteresis_s`: the wall-time bound of a `drop_as_gap`
    /// refusal run (L3, QA §4.7).
    pub overflow_hysteresis_s: f64,
    /// `stop_liveness_s` (DV25).
    pub stop_liveness_s: f64,
    /// `meta_capacity_s`: production metadata-channel capacity (DV26).
    pub meta_capacity_s: f64,
    /// `packet_ring_s`: seconds of compressed packets between encode and mux.
    pub packet_ring_s: f64,
    /// `shutdown.max_drain_s` (plan §4.6).
    pub shutdown_max_drain_s: f64,
    /// `prefault_wait_s` (QA §4.12).
    pub prefault_wait_s: f64,
    /// `preview.max_fps`.
    pub preview_max_fps: PreviewMaxFps,
    /// `disk.bytes_per_frame_estimate`: written by gate G2; sizes the packet
    /// ring and the low-disk warning.
    pub disk_bytes_per_frame_estimate: Option<u64>,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            encoder: EncoderSetting::default(),
            codec: Codec::default(),
            nvenc_session_budget: 0,
            nvenc_fps_per_gpu: None,
            cpu_capacity_fps: CpuCapacityFps::default(),
            nvenc_preset: "p3".to_owned(),
            headroom: DEFAULT_HEADROOM,
            buffers_mode: BufferMode::default(),
            buffers_slack_seconds: 10.0,
            overflow_hysteresis_s: 2.0,
            stop_liveness_s: 5.0,
            meta_capacity_s: 3600.0,
            packet_ring_s: 180.0,
            shutdown_max_drain_s: 120.0,
            prefault_wait_s: 10.0,
            preview_max_fps: PreviewMaxFps::default(),
            disk_bytes_per_frame_estimate: None,
        }
    }
}

/// Keys of mechanisms plan §14 defers. They are recognized so that the error
/// says why, and so that a later pass can accept them without a format change.
const DEFERRED_KEYS: &[&str] = &[
    "overflow.lag_max_s",
    "placeholder_gap_max_s",
    "lane.wedge_s",
    "mux.io_stall_warn_s",
    "stream.buffer_count_s",
    "encoder.cpuset",
];

/// Why a host config was refused.
#[derive(Debug)]
pub enum HostConfigError {
    /// The file could not be read.
    Io {
        /// The file.
        path: PathBuf,
        /// The operating-system error.
        source: io::Error,
    },
    /// The file is not a YAML document the strict loader accepts.
    Yaml(YamlError),
    /// The document is not a mapping, or a mapping key is not a string.
    NotAMapping(String),
    /// A key this version does not know.
    UnknownKey(String),
    /// A key of a mechanism that is deferred in v1 (plan §14).
    Deferred(String),
    /// The same setting was given twice (a dotted key and its nested or
    /// alias form).
    Duplicate(String),
    /// A value of the wrong type or outside its range.
    Invalid {
        /// The dotted key.
        key: String,
        /// What is wrong, and what is accepted.
        reason: String,
    },
    /// `encoder: nvenc` with `codec: mp4v`: NVENC has no MPEG-4 Part 2
    /// encoder (plan §6.4, a startup error).
    NvencCannotEncodeMp4v,
}

impl fmt::Display for HostConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HostConfigError::Io { path, source } => {
                write!(f, "cannot read host config {}: {source}", path.display())
            }
            HostConfigError::Yaml(error) => write!(f, "host config: {error}"),
            HostConfigError::NotAMapping(what) => {
                write!(f, "host config: {what} must be a mapping with string keys")
            }
            HostConfigError::UnknownKey(key) => write!(f, "host config: unknown key `{key}`"),
            HostConfigError::Deferred(key) => write!(
                f,
                "host config: `{key}` belongs to a mechanism that is not built in this version"
            ),
            HostConfigError::Duplicate(key) => {
                write!(f, "host config: `{key}` is set more than once")
            }
            HostConfigError::Invalid { key, reason } => write!(f, "host config: `{key}` {reason}"),
            HostConfigError::NvencCannotEncodeMp4v => f.write_str(
                "host config: encoder=nvenc cannot be combined with codec=mp4v \
                 (NVENC has no MPEG-4 Part 2 encoder); use encoder: cpu or auto",
            ),
        }
    }
}

impl std::error::Error for HostConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HostConfigError::Io { source, .. } => Some(source),
            HostConfigError::Yaml(error) => Some(error),
            _ => None,
        }
    }
}

fn invalid(key: &str, reason: impl Into<String>) -> HostConfigError {
    HostConfigError::Invalid { key: key.to_owned(), reason: reason.into() }
}

/// A finite number (`int` or `float`, not `bool`).
fn number(key: &str, value: &PyValue) -> Result<f64, HostConfigError> {
    let number = match value {
        #[allow(clippy::cast_precision_loss)]
        PyValue::Int(int) => int.to_i64().map(|n| n as f64),
        PyValue::Float(float) => Some(*float),
        _ => None,
    };
    number
        .filter(|n| n.is_finite())
        .ok_or_else(|| invalid(key, format!("must be a finite number, not {}", describe(value))))
}

fn positive(key: &str, value: &PyValue) -> Result<f64, HostConfigError> {
    let number = number(key, value)?;
    if number > 0.0 {
        Ok(number)
    } else {
        Err(invalid(key, format!("must be greater than 0, not {}", describe(value))))
    }
}

fn non_negative(key: &str, value: &PyValue) -> Result<f64, HostConfigError> {
    let number = number(key, value)?;
    if number >= 0.0 {
        Ok(number)
    } else {
        Err(invalid(key, format!("must not be negative, not {}", describe(value))))
    }
}

fn text<'a>(key: &str, value: &'a PyValue, accepted: &str) -> Result<&'a str, HostConfigError> {
    value
        .as_str()
        .ok_or_else(|| invalid(key, format!("must be one of {accepted}, not {}", describe(value))))
}

/// A value for an error message.
fn describe(value: &PyValue) -> String {
    match value.py_str() {
        Some(text) if value.as_str().is_some() => format!("`{}`", text.to_string_lossy()),
        Some(text) => format!("{} `{}`", value.type_name(), text.to_string_lossy()),
        None => format!("a {}", value.type_name()),
    }
}

/// Flatten nested mappings into dotted keys, in document order.
fn flatten<'a>(
    prefix: &str,
    value: &'a PyValue,
    out: &mut Vec<(String, &'a PyValue)>,
) -> Result<(), HostConfigError> {
    let what = || if prefix.is_empty() { "the document".to_owned() } else { format!("`{prefix}`") };
    let pairs = value.as_dict().ok_or_else(|| HostConfigError::NotAMapping(what()))?;
    for (key, item) in pairs {
        let key = key.as_str().ok_or_else(|| HostConfigError::NotAMapping(what()))?;
        let dotted = if prefix.is_empty() { key.to_owned() } else { format!("{prefix}.{key}") };
        if item.as_dict().is_some() {
            flatten(&dotted, item, out)?;
        } else {
            out.push((dotted, item));
        }
    }
    Ok(())
}

impl HostConfig {
    /// The default preview cap of a large rig, in frames per second (D24).
    pub const PREVIEW_FPS_LARGE_RIG: f64 = 15.0;
    /// The camera count from which the default preview cap applies (D24).
    pub const PREVIEW_LARGE_RIG_CAMERAS: usize = 10;

    /// The settings every equivalence run uses: the defaults with
    /// `buffers.mode = parity` and the CPU encoder (plan §8 L-C, §6.4 "CI and
    /// every pre-NVENC test").
    #[must_use]
    pub fn parity() -> Self {
        Self {
            encoder: EncoderSetting::Cpu,
            buffers_mode: BufferMode::Parity,
            ..Self::default()
        }
    }

    /// Read the host config from a file.
    ///
    /// # Errors
    ///
    /// [`HostConfigError::Io`] when the file cannot be read; otherwise as
    /// [`HostConfig::from_yaml_bytes`].
    pub fn from_file(path: &Path) -> Result<Self, HostConfigError> {
        let bytes = std::fs::read(path)
            .map_err(|source| HostConfigError::Io { path: path.to_owned(), source })?;
        Self::from_yaml_bytes(&bytes)
    }

    /// Parse a host config document. An empty document gives the defaults.
    ///
    /// # Errors
    ///
    /// [`HostConfigError`] for anything that is not a known key with a valid
    /// value; nothing is defaulted silently.
    pub fn from_yaml_bytes(bytes: &[u8]) -> Result<Self, HostConfigError> {
        let document = yaml::load_bytes(bytes).map_err(HostConfigError::Yaml)?;
        let mut config = Self::default();
        if document.is_none() {
            return Ok(config);
        }
        let mut entries = Vec::new();
        flatten("", &document, &mut entries)?;

        let mut seen: Vec<&'static str> = Vec::new();
        for (key, value) in entries {
            let canonical = config.apply(&key, value)?;
            if seen.contains(&canonical) {
                return Err(HostConfigError::Duplicate(canonical.to_owned()));
            }
            seen.push(canonical);
        }
        config.validate()?;
        Ok(config)
    }

    /// Set one dotted key. Returns the canonical name of the setting, so
    /// aliases of one setting are detected as duplicates.
    fn apply(&mut self, key: &str, value: &PyValue) -> Result<&'static str, HostConfigError> {
        const ENCODERS: &str = "auto, nvenc, cpu";
        const CODECS: &str = "h265, h264, mp4v";
        const MODES: &str = "parity, production";
        Ok(match key {
            "encoder" | "encoder.backend" => {
                let name = text(key, value, ENCODERS)?;
                // Round 3 of the plan spelled the CPU backend `x265`.
                let canonical = if name == "x265" { "cpu" } else { name };
                // VAAPI is an `rs_engine` option; the server has no setting for it yet.
                let setting = EncoderSetting::parse(canonical).filter(|s| *s != EncoderSetting::Vaapi);
                self.encoder = setting.ok_or_else(|| {
                    invalid(key, format!("must be one of {ENCODERS}, not `{name}`"))
                })?;
                "encoder"
            }
            "codec" => {
                let name = text(key, value, CODECS)?;
                self.codec = Codec::parse(name)
                    .ok_or_else(|| invalid(key, format!("must be one of {CODECS}, not `{name}`")))?;
                "codec"
            }
            "encoder.nvenc_session_budget" => {
                self.nvenc_session_budget = value
                    .as_i64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| {
                        invalid(key, format!("must be a whole number of sessions, not {}", describe(value)))
                    })?;
                "encoder.nvenc_session_budget"
            }
            "encoder.nvenc_fps_per_gpu" => {
                self.nvenc_fps_per_gpu = Some(non_negative(key, value)?);
                "encoder.nvenc_fps_per_gpu"
            }
            "encoder.x265_capacity_fps" | "encoder.cpu_capacity_fps.h265" => {
                self.cpu_capacity_fps.h265 = Some(non_negative(key, value)?);
                "encoder.cpu_capacity_fps.h265"
            }
            "encoder.cpu_capacity_fps.h264" => {
                self.cpu_capacity_fps.h264 = Some(non_negative(key, value)?);
                "encoder.cpu_capacity_fps.h264"
            }
            "encoder.cpu_capacity_fps.mp4v" => {
                self.cpu_capacity_fps.mp4v = Some(non_negative(key, value)?);
                "encoder.cpu_capacity_fps.mp4v"
            }
            "encoder.nvenc_preset" => {
                let name = text(key, value, "p1 .. p7")?;
                encoder::mkv_nvenc::validate_nvenc_preset(name).map_err(|e| invalid(key, e))?;
                self.nvenc_preset = name.to_owned();
                "encoder.nvenc_preset"
            }
            "encoder.headroom" => {
                let headroom = number(key, value)?;
                if headroom < 1.0 {
                    return Err(invalid(key, format!("must be at least 1.0, not {}", describe(value))));
                }
                self.headroom = headroom;
                "encoder.headroom"
            }
            "buffers.mode" => {
                let name = text(key, value, MODES)?;
                self.buffers_mode = BufferMode::parse(name)
                    .ok_or_else(|| invalid(key, format!("must be one of {MODES}, not `{name}`")))?;
                "buffers.mode"
            }
            "buffers.slack_seconds" => {
                self.buffers_slack_seconds = positive(key, value)?;
                "buffers.slack_seconds"
            }
            "overflow.hysteresis_s" => {
                self.overflow_hysteresis_s = positive(key, value)?;
                "overflow.hysteresis_s"
            }
            "stop_liveness_s" => {
                self.stop_liveness_s = positive(key, value)?;
                "stop_liveness_s"
            }
            "meta_capacity_s" => {
                self.meta_capacity_s = positive(key, value)?;
                "meta_capacity_s"
            }
            "packet_ring_s" => {
                self.packet_ring_s = positive(key, value)?;
                "packet_ring_s"
            }
            "shutdown.max_drain_s" => {
                self.shutdown_max_drain_s = positive(key, value)?;
                "shutdown.max_drain_s"
            }
            "prefault_wait_s" => {
                self.prefault_wait_s = positive(key, value)?;
                "prefault_wait_s"
            }
            "preview.max_fps" => {
                self.preview_max_fps = if value.as_str() == Some("unlimited") {
                    PreviewMaxFps::Unlimited
                } else if value.as_str().is_some() {
                    return Err(invalid(
                        key,
                        format!("must be a number greater than 0 or `unlimited`, not {}", describe(value)),
                    ));
                } else {
                    PreviewMaxFps::Fps(positive(key, value)?)
                };
                "preview.max_fps"
            }
            "disk.bytes_per_frame_estimate" => {
                self.disk_bytes_per_frame_estimate = Some(
                    value
                        .as_i64()
                        .and_then(|n| u64::try_from(n).ok())
                        .filter(|n| *n > 0)
                        .ok_or_else(|| {
                            invalid(key, format!("must be a whole number of bytes greater than 0, not {}", describe(value)))
                        })?,
                );
                "disk.bytes_per_frame_estimate"
            }
            "encoder.max_x265_cameras" => {
                return Err(invalid(
                    key,
                    "was replaced by the capacity check; set encoder.cpu_capacity_fps.* instead",
                ))
            }
            other if DEFERRED_KEYS.contains(&other) => {
                return Err(HostConfigError::Deferred(other.to_owned()))
            }
            other => return Err(HostConfigError::UnknownKey(other.to_owned())),
        })
    }

    /// Cross-field rules that hold for every source of a `HostConfig`.
    ///
    /// # Errors
    ///
    /// [`HostConfigError::NvencCannotEncodeMp4v`].
    pub fn validate(&self) -> Result<(), HostConfigError> {
        if self.encoder == EncoderSetting::Nvenc && !self.codec.nvenc_capable() {
            return Err(HostConfigError::NvencCannotEncodeMp4v);
        }
        Ok(())
    }

    /// The preview frame-rate cap for a rig of `n_cameras` (D24); `None` is
    /// no cap.
    #[must_use]
    pub fn preview_fps_cap(&self, n_cameras: usize) -> Option<f64> {
        match self.preview_max_fps {
            PreviewMaxFps::Fps(fps) => Some(fps),
            PreviewMaxFps::Unlimited => None,
            PreviewMaxFps::Auto => (n_cameras >= Self::PREVIEW_LARGE_RIG_CAMERAS)
                .then_some(Self::PREVIEW_FPS_LARGE_RIG),
        }
    }

    /// The capacity keys of the selected encoder and codec that have no
    /// measured value on this host, for the operator message that accompanies
    /// a capacity refusal.
    #[must_use]
    pub fn unmeasured_capacity_keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        if self.encoder != EncoderSetting::Nvenc && self.cpu_capacity_fps.for_codec(self.codec).is_none() {
            keys.push(format!("encoder.cpu_capacity_fps.{}", self.codec.as_str()));
        }
        if self.encoder != EncoderSetting::Cpu && self.nvenc_session_budget > 0 && self.nvenc_fps_per_gpu.is_none() {
            keys.push("encoder.nvenc_fps_per_gpu".to_owned());
        }
        keys
    }

    /// The `encoder::capacity::Host` the configure-time capacity check takes
    /// (plan §6.4). `probe` is the result of the startup NVENC probe; pass
    /// `None` when it failed, was not run (`encoder: cpu`) or the build has
    /// no NVENC (pending EXT-4). Unmeasured capacities count as zero, so an
    /// unconfigured host refuses rigs instead of dropping frames.
    #[must_use]
    pub fn encoder_host(&self, probe: Option<&NvencProbe>) -> Host {
        let nvenc = match (self.encoder, probe) {
            (EncoderSetting::Cpu, _) | (_, None) => None,
            (_, Some(probe)) => Some(NvencCapacity {
                usable_gpus: probe.usable_gpus.clone(),
                session_budget: self.nvenc_session_budget,
                leaked_sessions: probe.leaked_sessions,
                fps_per_gpu: self.nvenc_fps_per_gpu.unwrap_or(0.0),
            }),
        };
        Host {
            encoder: self.encoder,
            codec: self.codec,
            nvenc,
            vaapi_fps: None,
            cpu: CpuCapacity {
                h265: self.cpu_capacity_fps.h265.unwrap_or(0.0),
                h264: self.cpu_capacity_fps.h264.unwrap_or(0.0),
                mp4v: self.cpu_capacity_fps.mp4v.unwrap_or(0.0),
            },
            headroom: self.headroom,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = "\
camera-info:
  23336090:
    lens_info: F1.4/6mm
  23106548:
    lens_info: F1.4/6mm
    flip_image: true
  23336091:
    lens_info: F1.4/6mm
    flip_image: false
acquisition-type: max-frame
acquisition-settings:
  exposure_time: 15000
  frame_rate: 30
  video_segment_len: 1000
  chunk_data: ['FrameID', 'SerialData']
gpio-settings:
  line0: 'Off'
  line2: 3V3_Enable
  line3: SerialOn
meta-info:
  system: Test
";

    const NONE: &[&str] = &[];

    #[test]
    fn exclusion_happens_before_the_hash() {
        let full = CameraConfig::load_bytes(CONFIG.as_bytes(), NONE).unwrap();
        let reduced = CameraConfig::load_bytes(CONFIG.as_bytes(), &["23106548"]).unwrap();
        assert_eq!(full.requested_serials(), ["23336090", "23106548", "23336091"]);
        assert_eq!(reduced.requested_serials(), ["23336090", "23336091"]);
        assert_eq!(reduced.requested_cameras()[1], PyValue::from(23_336_091_i64));
        assert_ne!(full.hash("").unwrap(), reduced.hash("").unwrap());

        // The reduced config hashes like a file that never had the camera.
        let without = CONFIG.replace("  23106548:\n    lens_info: F1.4/6mm\n    flip_image: true\n", "");
        let never = CameraConfig::load_bytes(without.as_bytes(), NONE).unwrap();
        assert_eq!(reduced.hash("").unwrap(), never.hash("").unwrap());
        assert_eq!(reduced, never);

        // An unknown serial changes nothing; the salt changes the hash.
        let unknown = CameraConfig::load_bytes(CONFIG.as_bytes(), &["99999999"]).unwrap();
        assert_eq!(unknown.hash("").unwrap(), full.hash("").unwrap());
        assert_ne!(full.hash("0f1e2d3c4b5a6978").unwrap(), full.hash("").unwrap());
        assert_eq!(full.hash("").unwrap().len(), 10);
    }

    #[test]
    fn settings_follow_b11() {
        let config = CameraConfig::load_bytes(CONFIG.as_bytes(), NONE).unwrap();
        let settings = config.settings().unwrap();
        assert_eq!(settings.exposure_time, PyValue::from(15_000_i64));
        assert_eq!(settings.frame_rate_f64(), Some(30.0));
        assert_eq!(settings.binning, 1);
        assert!(settings.serial_enabled);
        assert!(settings.chunk_enabled());
        assert_eq!(settings.gpio_line("line2").and_then(PyValue::as_str), Some("3V3_Enable"));
        assert_eq!(settings.gpio_line("line1"), None);
        assert!(!settings.flip_image("23336090").unwrap());
        assert!(settings.flip_image("23106548").unwrap());
        assert!(!settings.flip_image("23336091").unwrap());
        let missing = settings.flip_image("11111111").unwrap_err();
        assert_eq!((missing.python_exception(), missing.to_string().as_str()), (Some("KeyError"), "11111111"));

        for (rate, binning) in [("60", 2), ("60.0", 2), ("59.94", 1), ("'60'", 1), ("120", 1)] {
            let text = CONFIG.replace("frame_rate: 30", &format!("frame_rate: {rate}"));
            let settings = CameraConfig::load_bytes(text.as_bytes(), NONE).unwrap().settings().unwrap();
            assert_eq!(settings.binning, binning, "frame_rate: {rate}");
        }
    }

    #[test]
    fn flip_image_on_shapes_only_python_code_can_build() {
        // `load_bytes` only yields a mapping for `camera-info`; these shapes
        // follow Python's indexing rules for a hand-built settings value.
        let with = |camera_info: PyValue| AcquisitionSettings { camera_info, ..AcquisitionSettings::no_config() };
        let list = with(PyValue::List(vec![PyValue::dict([("flip_image", true)]), PyValue::from("x")]));
        assert!(list.flip_image("0").unwrap());
        assert!(list.flip_image("-2").unwrap());
        assert!(!list.flip_image("1").unwrap());
        let error = list.flip_image("2").unwrap_err();
        assert_eq!((error.python_exception(), error.to_string().as_str()), (Some("IndexError"), "list index out of range"));
        let string = with(PyValue::from("ab"));
        assert!(!string.flip_image("1").unwrap());
        assert_eq!(string.flip_image("5").unwrap_err().to_string(), "string index out of range");
        let number = with(PyValue::from(5_i64));
        assert_eq!(number.flip_image("1").unwrap_err().to_string(), "'int' object is not subscriptable");
    }

    #[test]
    fn no_config_defaults() {
        let config = CameraConfig::no_config();
        assert!(!config.is_configured());
        assert!(config.requested_cameras().is_empty());
        let settings = config.settings().unwrap();
        assert_eq!(settings, AcquisitionSettings::no_config());
        assert_eq!(settings.gpio_line("line3").and_then(PyValue::as_str), Some("Off"));
        assert!(!settings.chunk_enabled());
        assert!(!settings.flip_image("not a number").unwrap());
        assert_eq!(
            ConfigError::NumCamsRequired.to_string(),
            "Must provide number of cameras if no config file is provided"
        );
    }

    #[test]
    fn python_errors_for_malformed_documents() {
        let error = |text: &str, excluded: &[&str]| {
            let error = CameraConfig::load_bytes(text.as_bytes(), excluded).unwrap_err();
            (error.python_exception().unwrap(), error.to_string())
        };
        assert_eq!(error("", NONE), ("TypeError", "'NoneType' object is not subscriptable".into()));
        assert_eq!(error("- a\n", NONE), ("TypeError", "list indices must be integers or slices, not str".into()));
        assert_eq!(error("text\n", NONE), ("TypeError", "string indices must be integers".into()));
        assert_eq!(error("meta-info: x\n", NONE), ("KeyError", "'camera-info'".into()));
        assert_eq!(error("camera-info: [1]\n", NONE), ("AttributeError", "'list' object has no attribute 'keys'".into()));
        assert_eq!(error("camera-info: [1]\n", &["1"]), ("AttributeError", "'list' object has no attribute 'items'".into()));
        assert_eq!(error("camera-info: {1: [\n", NONE).0, "YAMLError");

        let settings = |text: &str| {
            let error = CameraConfig::load_bytes(text.as_bytes(), NONE).unwrap().settings().unwrap_err();
            (error.python_exception().unwrap(), error.to_string())
        };
        assert_eq!(settings("camera-info: {1: {}}\n"), ("KeyError", "'acquisition-settings'".into()));
        assert_eq!(
            settings("camera-info: {1: {}}\nacquisition-settings: {exposure_time: 1, frame_rate: 30}\n"),
            ("KeyError", "'gpio-settings'".into())
        );
        assert_eq!(
            settings("camera-info: {1: {}}\nacquisition-settings: {exposure_time: 1, frame_rate: 30, chunk_data: []}\ngpio-settings:\n"),
            ("AttributeError", "'NoneType' object has no attribute 'get'".into())
        );
    }

    #[test]
    fn ambiguous_yaml_is_refused_with_a_remedy() {
        let text = CONFIG.replace("line0: 'Off'", "line0: Off");
        let error = CameraConfig::load_bytes(text.as_bytes(), NONE).unwrap_err();
        assert!(error.is_fail_closed());
        assert_eq!(error.python_exception(), None);
        let message = error.to_string();
        assert!(message.contains("quote the value"), "{message}");
        assert!(message.starts_with("camera config: "), "{message}");
    }

    #[test]
    fn file_errors_read_like_python() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope.yaml");
        let error = CameraConfig::load_file(&missing, NONE).unwrap_err();
        assert_eq!(error.python_exception(), Some("FileNotFoundError"));
        assert_eq!(
            error.to_string(),
            format!("[Errno 2] No such file or directory: '{}'", missing.display())
        );
        let error = CameraConfig::load_file(dir.path(), NONE).unwrap_err();
        assert_eq!(error.python_exception(), Some("IsADirectoryError"));

        let path = dir.path().join("rig.yaml");
        std::fs::write(&path, CONFIG).unwrap();
        let loaded = CameraConfig::load_file(&path, &["23336091"]).unwrap();
        assert_eq!(loaded.requested_serials(), ["23336090", "23106548"]);

        std::fs::write(&path, "camera-info: {1: yes}\n").unwrap();
        let error = CameraConfig::load_file(&path, NONE).unwrap_err();
        assert!(error.to_string().starts_with(&format!("{}: ", path.display())), "{error}");
    }

    #[test]
    fn salts_are_16_hex_characters() {
        let (a, b) = (new_salt(), new_salt());
        assert_eq!(a.len(), 16);
        assert!(a.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
        assert_ne!(a, b);
    }

    #[test]
    fn py_int_accepts_what_python_accepts() {
        assert_eq!(py_int(" 23336090\n").unwrap().to_i64(), Some(23_336_090));
        assert_eq!(py_int("+1_000").unwrap().to_i64(), Some(1000));
        assert_eq!(py_int("-7").unwrap().to_i64(), Some(-7));
        for bad in ["", "abc", "1__0", "_1", "1_", "1.0", "+", "0x10"] {
            let error = py_int(bad).unwrap_err();
            assert_eq!(error.to_string(), format!("invalid literal for int() with base 10: '{bad}'"));
        }
    }

    #[test]
    fn host_defaults_are_the_plan_defaults() {
        let host = HostConfig::default();
        assert_eq!(host.encoder, EncoderSetting::Auto);
        assert_eq!(host.codec, Codec::H265);
        assert_eq!(host.buffers_mode, BufferMode::Production);
        assert_eq!(host.headroom, 1.3);
        assert_eq!(host.buffers_slack_seconds, 10.0);
        assert_eq!(host.overflow_hysteresis_s, 2.0);
        assert_eq!(host.stop_liveness_s, 5.0);
        assert_eq!(host.meta_capacity_s, 3600.0);
        assert_eq!(host.packet_ring_s, 180.0);
        assert_eq!(host.shutdown_max_drain_s, 120.0);
        assert_eq!(host.preview_fps_cap(9), None);
        assert_eq!(host.preview_fps_cap(10), Some(15.0));
        assert_eq!(HostConfig::from_yaml_bytes(b"").unwrap(), host);
        assert_eq!(HostConfig::from_yaml_bytes(b"# nothing set\n").unwrap(), host);

        let parity = HostConfig::parity();
        assert_eq!(parity.buffers_mode, BufferMode::Parity);
        assert_eq!(parity.encoder, EncoderSetting::Cpu);
    }

    #[test]
    fn host_config_reads_dotted_and_nested_keys() {
        let dotted = b"\
encoder: auto
codec: h264
encoder.nvenc_session_budget: 7
encoder.nvenc_fps_per_gpu: 400
encoder.x265_capacity_fps: 238
encoder.cpu_capacity_fps.h264: 472.5
encoder.headroom: 1.5
buffers.mode: parity
buffers.slack_seconds: 12
overflow.hysteresis_s: 1.5
stop_liveness_s: 4
meta_capacity_s: 1800
packet_ring_s: 90
shutdown.max_drain_s: 60
prefault_wait_s: 5
preview.max_fps: 20
disk.bytes_per_frame_estimate: 21000
";
        let nested = b"\
codec: h264
encoder:
  backend: auto
  nvenc_session_budget: 7
  nvenc_fps_per_gpu: 400
  cpu_capacity_fps: {h265: 238, h264: 472.5}
  headroom: 1.5
buffers: {mode: parity, slack_seconds: 12}
overflow: {hysteresis_s: 1.5}
stop_liveness_s: 4
meta_capacity_s: 1800
packet_ring_s: 90
shutdown: {max_drain_s: 60}
prefault_wait_s: 5
preview: {max_fps: 20}
disk: {bytes_per_frame_estimate: 21000}
";
        let host = HostConfig::from_yaml_bytes(dotted).unwrap();
        assert_eq!(host, HostConfig::from_yaml_bytes(nested).unwrap());
        assert_eq!(host.codec, Codec::H264);
        assert_eq!(host.nvenc_session_budget, 7);
        assert_eq!(host.cpu_capacity_fps, CpuCapacityFps { h265: Some(238.0), h264: Some(472.5), mp4v: None });
        assert_eq!(host.buffers_mode, BufferMode::Parity);
        assert_eq!(host.preview_fps_cap(2), Some(20.0));
        assert_eq!(host.disk_bytes_per_frame_estimate, Some(21_000));
        assert!(host.unmeasured_capacity_keys().is_empty());

        let unlimited = HostConfig::from_yaml_bytes(b"preview.max_fps: unlimited\n").unwrap();
        assert_eq!(unlimited.preview_fps_cap(12), None);
        // The round-3 spelling of the CPU backend.
        let x265 = HostConfig::from_yaml_bytes(b"encoder: x265\n").unwrap();
        assert_eq!(x265.encoder, EncoderSetting::Cpu);
    }

    #[test]
    fn host_config_refuses_what_it_does_not_understand() {
        let error = |text: &str| HostConfig::from_yaml_bytes(text.as_bytes()).unwrap_err().to_string();
        assert_eq!(error("encodr: auto\n"), "host config: unknown key `encodr`");
        assert_eq!(error("buffers: {mod: parity}\n"), "host config: unknown key `buffers.mod`");
        assert_eq!(error("encoder: gpu\n"), "host config: `encoder` must be one of auto, nvenc, cpu, not `gpu`");
        assert_eq!(error("codec: 265\n"), "host config: `codec` must be one of h265, h264, mp4v, not int `265`");
        assert_eq!(error("buffers.mode: Parity\n"), "host config: `buffers.mode` must be one of parity, production, not `Parity`");
        assert_eq!(error("encoder.headroom: 0.9\n"), "host config: `encoder.headroom` must be at least 1.0, not float `0.9`");
        assert_eq!(error("stop_liveness_s: 0\n"), "host config: `stop_liveness_s` must be greater than 0, not int `0`");
        assert_eq!(error("meta_capacity_s: .inf\n"), "host config: `meta_capacity_s` must be a finite number, not float `inf`");
        assert_eq!(error("encoder.nvenc_session_budget: -1\n"), "host config: `encoder.nvenc_session_budget` must be a whole number of sessions, not int `-1`");
        assert_eq!(error("encoder.nvenc_session_budget: true\n"), "host config: `encoder.nvenc_session_budget` must be a whole number of sessions, not bool `True`");
        let legacy = error("encoder.nvenc_preset: hq\n");
        assert!(legacy.starts_with("host config: `encoder.nvenc_preset`") && legacy.contains("deprecated"), "{legacy}");
        assert!(error("encoder.nvenc_preset: p9\n").contains("is not one of p1"));
        assert_eq!(HostConfig::from_yaml_bytes(b"encoder.nvenc_preset: p3\n").unwrap().nvenc_preset, "p3");
        assert_eq!(HostConfig::default().nvenc_preset, "p3");
        assert_eq!(error("preview.max_fps: fast\n"), "host config: `preview.max_fps` must be a number greater than 0 or `unlimited`, not `fast`");
        assert_eq!(error("- encoder\n"), "host config: the document must be a mapping with string keys");
        assert_eq!(error("1: 2\n"), "host config: the document must be a mapping with string keys");
        assert_eq!(
            error("encoder.x265_capacity_fps: 238\nencoder.cpu_capacity_fps.h265: 240\n"),
            "host config: `encoder.cpu_capacity_fps.h265` is set more than once"
        );
        assert_eq!(
            error("encoder: nvenc\ncodec: mp4v\n"),
            "host config: encoder=nvenc cannot be combined with codec=mp4v (NVENC has no MPEG-4 Part 2 encoder); use encoder: cpu or auto"
        );
        // Deferred mechanisms (plan §14) have reserved keys.
        for key in DEFERRED_KEYS {
            assert_eq!(
                error(&format!("{key}: 1\n")),
                format!("host config: `{key}` belongs to a mechanism that is not built in this version")
            );
        }
        assert!(error("encoder.max_x265_cameras: 4\n").contains("replaced by the capacity check"));
        // The strict loader refuses YAML 1.1 booleans here too.
        assert!(matches!(
            HostConfig::from_yaml_bytes(b"buffers.mode: on\n"),
            Err(HostConfigError::Yaml(e)) if e.is_fail_closed()
        ));
    }

    #[test]
    fn encoder_host_carries_capacities_into_the_check() {
        let host = HostConfig::from_yaml_bytes(
            b"encoder.nvenc_session_budget: 7\nencoder.nvenc_fps_per_gpu: 400\nencoder.cpu_capacity_fps.h265: 238\n",
        )
        .unwrap();
        // No probe result (EXT-4 pending, or the probe failed): CPU only.
        let cpu_only = host.encoder_host(None);
        assert_eq!(cpu_only.nvenc, None);
        assert_eq!(cpu_only.cpu, CpuCapacity { h265: 238.0, h264: 0.0, mp4v: 0.0 });
        assert_eq!(cpu_only.headroom, 1.3);

        let probe = NvencProbe { usable_gpus: vec![0, 1], leaked_sessions: 1 };
        let hybrid = host.encoder_host(Some(&probe));
        assert_eq!(
            hybrid.nvenc,
            Some(NvencCapacity { usable_gpus: vec![0, 1], session_budget: 7, leaked_sessions: 1, fps_per_gpu: 400.0 })
        );

        let forced_cpu = HostConfig { encoder: EncoderSetting::Cpu, ..host.clone() };
        assert_eq!(forced_cpu.encoder_host(Some(&probe)).nvenc, None);

        // Nothing measured: the check sees zero capacity and names the keys.
        let fresh = HostConfig::default();
        assert_eq!(fresh.encoder_host(None).cpu, CpuCapacity { h265: 0.0, h264: 0.0, mp4v: 0.0 });
        assert_eq!(fresh.unmeasured_capacity_keys(), ["encoder.cpu_capacity_fps.h265"]);
        let unmeasured_nvenc = HostConfig { encoder: EncoderSetting::Nvenc, nvenc_session_budget: 8, ..fresh };
        assert_eq!(unmeasured_nvenc.unmeasured_capacity_keys(), ["encoder.nvenc_fps_per_gpu"]);
    }
}
