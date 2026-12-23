//! `_prepare_config_metadata` (`fra:1332-1369`, plan §7.4) and
//! `get_system_info` (`fra:992-1018`, B-5).
//!
//! [`prepare_config_metadata`] builds the part of `config_metadata` that is
//! fixed when a trial starts. Its keys, their order and their values equal
//! the dict Python builds, in both branches:
//!
//! | Config | Keys, in insertion order |
//! |---|---|
//! | loaded | `meta_info`, `camera_info`, `camera_config_hash`, `acquisition_type`, `video_segment_len`, `system_info`, `chunk_data`, `serial_enabled` |
//! | none | `meta_info`, `camera_info`, `exposure_times`, `frame_rate_requested`, `camera_config_hash`, `acquisition_type`, `video_segment_len`, `system_info`, `chunk_data`, `serial_enabled` |
//!
//! The function also yields the two values Python stores on the recorder as
//! a side effect, `acquisition_type` and `video_segment_len`: with
//! `acquisition-type: continuous` the segment length comes from the YAML and
//! `max_frames` is ignored; otherwise it is `max_frames`.
//!
//! # What is not here
//!
//! `start_acquisition` attaches the **live** entries afterwards
//! (`frame_skip_events`, `ptp_jump_events`, `camera_error_counters`, the
//! start and end readings; K8, Appendix A.1). Those belong to the engine and
//! the sidecar writer, which share them by reference; this module only
//! produces the static prefix.
//!
//! # Quirks kept
//!
//! * A loaded config reports `acquisition_type` exactly as the YAML spells it
//!   (`max-frame` in production configs), while the no-config branch reports
//!   `max_frames`. Only the exact string `continuous` selects continuous
//!   acquisition.
//! * The no-config key is `frame_rate_requested` (singular); the sidecar's
//!   `frame_rates_requested` comes from the per-row metadata, not from here.
//! * A config without `acquisition-type` or `meta-info` raises `KeyError`
//!   here, at the start of the first trial, not at configure.

use std::fmt;
use std::path::Path;

use pycompat::config_hash::CAMERA_INFO_KEY;
use pycompat::pyjson::PyValue;

use crate::config::{py_getitem, AcquisitionSettings, CameraConfig, ConfigError};

/// `acquisition_type` of the no-config branch.
pub const ACQUISITION_TYPE_NO_CONFIG: &str = "max_frames";

/// The `acquisition-type` value that selects continuous acquisition.
pub const ACQUISITION_TYPE_CONTINUOUS: &str = "continuous";

/// `meta_info` of the no-config branch.
pub const META_INFO_NO_CONFIG: &str = "No Config";

/// The hard-coded exposure time of the no-config branch (K2).
pub const NO_CONFIG_EXPOSURE_TIME: i64 = 15_000;

/// The hard-coded frame rate of the no-config branch (K2).
pub const NO_CONFIG_FRAME_RATE: i64 = 30;

/// `processor` when reading `/proc/cpuinfo` raised (B-5).
pub const CPU_INFO_UNAVAILABLE: &str = "CPU information not available for this system";

/// The file `get_detailed_processor_info` reads.
pub const PROC_CPUINFO: &str = "/proc/cpuinfo";

/// `io.TextIOWrapper`'s decode chunk, in bytes.
const TEXT_CHUNK: usize = 8192;

// ---------------------------------------------------------------------------
// get_system_info
// ---------------------------------------------------------------------------

/// What Python's `platform` module reports: the fields of `uname(2)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Platform {
    /// `platform.system()`, e.g. `Linux`.
    pub system: String,
    /// `platform.node()`: the host name.
    pub node: String,
    /// `platform.release()`: the kernel release.
    pub release: String,
    /// `platform.version()`: the kernel build string.
    pub version: String,
    /// `platform.machine()`, e.g. `x86_64`.
    pub machine: String,
}

impl Platform {
    /// The running host, from `uname(2)` as `os.uname()` reads it. Fields
    /// are empty if the call fails (as `platform.uname()` leaves them).
    /// Bytes that are not UTF-8 are replaced; Python would keep them as
    /// surrogate escapes, which no real kernel string contains.
    #[must_use]
    pub fn current() -> Self {
        // SAFETY: `utsname` is plain old data, so the zeroed value is valid.
        let mut raw: libc::utsname = unsafe { std::mem::zeroed() };
        // SAFETY: `raw` is a valid, writable `utsname`; `uname` only writes
        // NUL-terminated strings into its fixed-size fields.
        if unsafe { libc::uname(&mut raw) } != 0 {
            return Self::default();
        }
        let field = |chars: &[libc::c_char]| {
            let bytes: Vec<u8> = chars
                .iter()
                .take_while(|c| **c != 0)
                .map(|c| c.to_ne_bytes()[0])
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        Self {
            system: field(&raw.sysname),
            node: field(&raw.nodename),
            release: field(&raw.release),
            version: field(&raw.version),
            machine: field(&raw.machine),
        }
    }
}

/// `FlirRecorder.get_system_info()`: the sidecar's `system_info`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SystemInfo {
    /// `platform.system()`.
    pub system: String,
    /// `platform.node()`.
    pub hostname: String,
    /// `platform.release()`.
    pub release: String,
    /// `platform.version()`.
    pub version: String,
    /// `platform.machine()`.
    pub architecture: String,
    /// `get_detailed_processor_info()`.
    pub processor: String,
}

impl SystemInfo {
    /// The running host: `uname(2)` and `/proc/cpuinfo`.
    #[must_use]
    pub fn current() -> Self {
        Self::from_parts(Platform::current(), std::fs::read(Path::new(PROC_CPUINFO)).ok().as_deref())
    }

    /// `get_system_info` from scripted inputs. `cpuinfo` is the content of
    /// `/proc/cpuinfo`, or `None` when opening or reading it failed.
    #[must_use]
    pub fn from_parts(platform: Platform, cpuinfo: Option<&[u8]>) -> Self {
        Self {
            system: platform.system,
            hostname: platform.node,
            release: platform.release,
            version: platform.version,
            architecture: platform.machine,
            processor: detailed_processor_info(cpuinfo),
        }
    }

    /// The dict in Python's key order: `system`, `hostname`, `release`,
    /// `version`, `architecture`, `processor`.
    #[must_use]
    pub fn to_pyvalue(&self) -> PyValue {
        PyValue::dict([
            ("system", self.system.as_str()),
            ("hostname", self.hostname.as_str()),
            ("release", self.release.as_str()),
            ("version", self.version.as_str()),
            ("architecture", self.architecture.as_str()),
            ("processor", self.processor.as_str()),
        ])
    }
}

/// `str.isspace()` for the characters `str.strip()` removes: Unicode white
/// space plus the four ASCII separators U+001C to U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `get_detailed_processor_info()` (`fra:992-1004`):
///
/// ```python
/// cpu_info = ""
/// try:
///     with open("/proc/cpuinfo", "r") as f:
///         for line in f:
///             if "model name" in line:
///                 cpu_info = line.split(":")[1].strip()
///                 break
/// except:
///     cpu_info = "CPU information not available for this system"
/// ```
///
/// The result is the text between the first and second `:` of the first line
/// that *contains* `model name`, stripped; `""` when there is no such line;
/// [`CPU_INFO_UNAVAILABLE`] when anything raises: the file cannot be read
/// (`None`), that line has no `:`, or a decode error is hit first.
///
/// Python reads text in UTF-8 with universal newlines and decodes in chunks
/// of 8192 bytes, so an invalid byte raises only if its chunk is decoded
/// before the matching line is complete. That model is reproduced here; the
/// real file is ASCII.
#[must_use]
pub fn detailed_processor_info(cpuinfo: Option<&[u8]>) -> String {
    let Some(bytes) = cpuinfo else {
        return CPU_INFO_UNAVAILABLE.to_owned();
    };
    // The text Python has decoded before a decode error is raised, and
    // whether the end of the file is reached without one.
    let (text, complete) = match std::str::from_utf8(bytes) {
        Ok(text) => (text, true),
        Err(error) => {
            let reached = match error.error_len() {
                // An invalid byte: every chunk before its chunk was decoded.
                Some(_) => error.valid_up_to() / TEXT_CHUNK * TEXT_CHUNK,
                // A sequence cut off by the end of the file raises at EOF.
                None => error.valid_up_to(),
            };
            let decoded = match std::str::from_utf8(&bytes[..reached]) {
                Ok(text) => text,
                // A chunk boundary inside a character: it is still pending.
                Err(inner) => std::str::from_utf8(&bytes[..inner.valid_up_to()]).unwrap_or(""),
            };
            (decoded, false)
        }
    };

    let mut rest = text;
    while !rest.is_empty() {
        // Universal newlines: "\n", "\r\n" and "\r" all end a line.
        let (line, next, terminated) = match rest.find(['\n', '\r']) {
            Some(end) => {
                let is_cr = rest.as_bytes()[end] == b'\r';
                if is_cr && end + 1 == rest.len() && !complete {
                    // A trailing "\r" stays pending until the next chunk,
                    // whose decoding raises.
                    (&rest[..end], "", false)
                } else if is_cr && rest.as_bytes().get(end + 1) == Some(&b'\n') {
                    (&rest[..end], &rest[end + 2..], true)
                } else {
                    (&rest[..end], &rest[end + 1..], true)
                }
            }
            None => (rest, "", false),
        };
        if !terminated && !complete {
            // The line is not complete before the decode error.
            return CPU_INFO_UNAVAILABLE.to_owned();
        }
        if line.contains("model name") {
            return match line.split(':').nth(1) {
                Some(value) => value.trim_matches(py_isspace).to_owned(),
                // IndexError inside the try block.
                None => CPU_INFO_UNAVAILABLE.to_owned(),
            };
        }
        rest = next;
    }
    if complete {
        String::new()
    } else {
        CPU_INFO_UNAVAILABLE.to_owned()
    }
}

// ---------------------------------------------------------------------------
// _prepare_config_metadata
// ---------------------------------------------------------------------------

/// Why the segment length of a trial is unusable.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentLenError {
    /// The value found in `acquisition-settings.video_segment_len`.
    pub value: PyValue,
}

impl fmt::Display for SegmentLenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = self
            .value
            .py_str()
            .map_or_else(|| format!("a {}", self.value.type_name()), |s| s.to_string_lossy());
        write!(
            f,
            "acquisition-settings.video_segment_len must be a whole number of frames, \
             not {} ({shown})",
            self.value.type_name()
        )
    }
}

impl std::error::Error for SegmentLenError {}

/// The inputs of `_prepare_config_metadata`: its argument and the recorder
/// state it reads.
#[derive(Debug, Clone)]
pub struct MetadataInputs<'a> {
    /// `self.camera_config`.
    pub config: &'a CameraConfig,
    /// `self._config_hash_salt` (`""` when no rig bump happened).
    pub salt: &'a str,
    /// The `max_frames` argument of `start_acquisition`.
    pub max_frames: i64,
    /// `[c.DeviceSerialNumber for c in self.cams]`: the open cameras in
    /// sorted order. Read only on the no-config path.
    pub cam_serials: &'a [String],
    /// `self.chunk_data`, as configure stored it.
    pub chunk_data: &'a PyValue,
    /// `self.serial_enabled`, as configure stored it.
    pub serial_enabled: bool,
    /// `self.get_system_info()`.
    pub system_info: SystemInfo,
}

impl<'a> MetadataInputs<'a> {
    /// The inputs as the engine has them after configure.
    #[must_use]
    pub fn new(
        config: &'a CameraConfig,
        settings: &'a AcquisitionSettings,
        salt: &'a str,
        max_frames: i64,
        cam_serials: &'a [String],
        system_info: SystemInfo,
    ) -> Self {
        Self {
            config,
            salt,
            max_frames,
            cam_serials,
            chunk_data: &settings.chunk_data,
            serial_enabled: settings.serial_enabled,
            system_info,
        }
    }
}

/// The dict `_prepare_config_metadata` returns: the static part of
/// `config_metadata`.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigMetadata {
    /// The YAML `meta-info`, or `"No Config"`.
    pub meta_info: PyValue,
    /// The YAML `camera-info` after exclusion (integer keys), or the list of
    /// camera serials on the no-config path.
    pub camera_info: PyValue,
    /// `[15000] * N`; present only on the no-config path.
    pub exposure_times: Option<Vec<i64>>,
    /// `[30] * N`; present only on the no-config path.
    pub frame_rate_requested: Option<Vec<i64>>,
    /// `get_config_hash(camera_config)`; `None` (JSON `null`) with no config.
    pub camera_config_hash: Option<String>,
    /// The YAML `acquisition-type` as written, or `"max_frames"` with no
    /// config. Also stored by Python as `self.acquisition_type`.
    pub acquisition_type: PyValue,
    /// The YAML `acquisition-settings.video_segment_len` for a continuous
    /// config, otherwise `max_frames`. Also `self.video_segment_len`.
    pub video_segment_len: PyValue,
    /// `get_system_info()`.
    pub system_info: SystemInfo,
    /// `self.chunk_data`.
    pub chunk_data: PyValue,
    /// `self.serial_enabled`.
    pub serial_enabled: bool,
}

impl ConfigMetadata {
    /// `self.acquisition_type == "continuous"`.
    #[must_use]
    pub fn is_continuous(&self) -> bool {
        self.acquisition_type.as_str() == Some(ACQUISITION_TYPE_CONTINUOUS)
    }

    /// `self.video_segment_len` as the frame count the engine uses for the
    /// queue bounds, the rollover test and [`crate::naming::update_filename`].
    ///
    /// # Errors
    ///
    /// [`SegmentLenError`] when a continuous config gives something other
    /// than an integer. Python would carry such a value into its queues and
    /// modulo arithmetic; this engine refuses it at the start of the trial.
    pub fn segment_len(&self) -> Result<i64, SegmentLenError> {
        self.video_segment_len
            .as_i64()
            .ok_or_else(|| SegmentLenError { value: self.video_segment_len.clone() })
    }

    /// The dict keys in Python's insertion order.
    #[must_use]
    pub fn keys(&self) -> Vec<&'static str> {
        let mut keys = vec!["meta_info", "camera_info"];
        if self.exposure_times.is_some() {
            keys.push("exposure_times");
        }
        if self.frame_rate_requested.is_some() {
            keys.push("frame_rate_requested");
        }
        keys.extend([
            "camera_config_hash",
            "acquisition_type",
            "video_segment_len",
            "system_info",
            "chunk_data",
            "serial_enabled",
        ]);
        keys
    }

    /// The dict itself, with its entries in Python's insertion order.
    #[must_use]
    pub fn to_pyvalue(&self) -> PyValue {
        let mut pairs: Vec<(PyValue, PyValue)> = Vec::with_capacity(10);
        let mut put = |key: &str, value: PyValue| pairs.push((PyValue::from(key), value));
        put("meta_info", self.meta_info.clone());
        put("camera_info", self.camera_info.clone());
        if let Some(values) = &self.exposure_times {
            put("exposure_times", PyValue::from(values.clone()));
        }
        if let Some(values) = &self.frame_rate_requested {
            put("frame_rate_requested", PyValue::from(values.clone()));
        }
        put("camera_config_hash", PyValue::from(self.camera_config_hash.clone()));
        put("acquisition_type", self.acquisition_type.clone());
        put("video_segment_len", self.video_segment_len.clone());
        put("system_info", self.system_info.to_pyvalue());
        put("chunk_data", self.chunk_data.clone());
        put("serial_enabled", PyValue::from(self.serial_enabled));
        PyValue::Dict(pairs)
    }
}

/// `FlirRecorder._prepare_config_metadata(max_frames)`.
///
/// The lookups happen in Python's order, so the first missing key is the one
/// reported: `acquisition-type`, then (continuous only)
/// `acquisition-settings` and `video_segment_len`, then `meta-info`,
/// `camera-info`, and the hash.
///
/// # Errors
///
/// [`ConfigError::Key`] / [`ConfigError::Type`] for a config without those
/// entries, and [`ConfigError::Hash`] when the config cannot be hashed.
pub fn prepare_config_metadata(inputs: MetadataInputs<'_>) -> Result<ConfigMetadata, ConfigError> {
    let MetadataInputs {
        config,
        salt,
        max_frames,
        cam_serials,
        chunk_data,
        serial_enabled,
        system_info,
    } = inputs;

    if !config.is_configured() {
        let count = cam_serials.len();
        return Ok(ConfigMetadata {
            meta_info: PyValue::from(META_INFO_NO_CONFIG),
            camera_info: PyValue::list(cam_serials.iter().map(String::as_str)),
            exposure_times: Some(vec![NO_CONFIG_EXPOSURE_TIME; count]),
            frame_rate_requested: Some(vec![NO_CONFIG_FRAME_RATE; count]),
            camera_config_hash: None,
            acquisition_type: PyValue::from(ACQUISITION_TYPE_NO_CONFIG),
            video_segment_len: PyValue::from(max_frames),
            system_info,
            chunk_data: chunk_data.clone(),
            serial_enabled,
        });
    }

    let value = config.value();
    let acquisition_type = py_getitem(value, "acquisition-type")?.clone();
    let video_segment_len = if acquisition_type.as_str() == Some(ACQUISITION_TYPE_CONTINUOUS) {
        py_getitem(py_getitem(value, "acquisition-settings")?, "video_segment_len")?.clone()
    } else {
        PyValue::from(max_frames)
    };
    let meta_info = py_getitem(value, "meta-info")?.clone();
    let camera_info = py_getitem(value, CAMERA_INFO_KEY)?.clone();
    let camera_config_hash = config.hash(salt)?;

    Ok(ConfigMetadata {
        meta_info,
        camera_info,
        exposure_times: None,
        frame_rate_requested: None,
        camera_config_hash: Some(camera_config_hash),
        acquisition_type,
        video_segment_len,
        system_info,
        chunk_data: chunk_data.clone(),
        serial_enabled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: &[&str] = &[];

    fn config(acquisition_type: &str) -> CameraConfig {
        let text = format!(
            "camera-info:\n  21990101: {{lens_info: F1.4/6mm}}\n  21990118: {{lens_info: F1.4/6mm}}\n\
             acquisition-type: {acquisition_type}\n\
             acquisition-settings: {{exposure_time: 15000, frame_rate: 30, video_segment_len: 150, chunk_data: [FrameID]}}\n\
             gpio-settings: {{line0: 'Off', line2: 'Off', line3: 'Off'}}\n\
             meta-info: {{system: Test}}\n"
        );
        CameraConfig::load_bytes(text.as_bytes(), NONE).unwrap()
    }

    fn prepare(config: &CameraConfig, max_frames: i64, serials: &[String]) -> Result<ConfigMetadata, ConfigError> {
        let settings = config.settings().unwrap();
        prepare_config_metadata(MetadataInputs::new(config, &settings, "", max_frames, serials, SystemInfo::default()))
    }

    const CONFIG_KEYS: [&str; 8] = [
        "meta_info", "camera_info", "camera_config_hash", "acquisition_type",
        "video_segment_len", "system_info", "chunk_data", "serial_enabled",
    ];

    fn dict_keys(value: &PyValue) -> Vec<String> {
        value.as_dict().unwrap().iter().map(|(k, _)| k.as_str().unwrap().to_owned()).collect()
    }

    #[test]
    fn max_frame_config_uses_max_frames() {
        let config = config("max-frame");
        let meta = prepare(&config, 77, &[]).unwrap();
        assert_eq!(meta.keys(), CONFIG_KEYS);
        assert_eq!(dict_keys(&meta.to_pyvalue()), CONFIG_KEYS);
        assert!(!meta.is_continuous());
        assert_eq!(meta.acquisition_type, PyValue::from("max-frame"));
        assert_eq!(meta.segment_len(), Ok(77));
        assert_eq!(meta.camera_config_hash, Some(config.hash("").unwrap()));
        assert_eq!(meta.chunk_data, PyValue::list(["FrameID"]));
        // camera_info keeps the integer keys of the YAML.
        let cameras = meta.camera_info.as_dict().unwrap();
        assert_eq!(cameras[0].0, PyValue::from(21_990_101_i64));
    }

    #[test]
    fn continuous_config_uses_the_yaml_segment_length() {
        let meta = prepare(&config("continuous"), 77, &[]).unwrap();
        assert_eq!(meta.keys(), CONFIG_KEYS);
        assert!(meta.is_continuous());
        assert_eq!(meta.segment_len(), Ok(150));
        // Only the exact string selects continuous acquisition.
        assert_eq!(prepare(&config("Continuous"), 77, &[]).unwrap().segment_len(), Ok(77));
    }

    #[test]
    fn no_config_branch() {
        let serials = ["21990101".to_owned(), "21990118".to_owned(), "21990135".to_owned()];
        let meta = prepare(&CameraConfig::no_config(), 5, &serials).unwrap();
        assert_eq!(
            meta.keys(),
            [
                "meta_info", "camera_info", "exposure_times", "frame_rate_requested",
                "camera_config_hash", "acquisition_type", "video_segment_len", "system_info",
                "chunk_data", "serial_enabled",
            ]
        );
        assert_eq!(dict_keys(&meta.to_pyvalue()), meta.keys());
        assert_eq!(meta.meta_info, PyValue::from("No Config"));
        assert_eq!(meta.camera_info, PyValue::list(["21990101", "21990118", "21990135"]));
        assert_eq!(meta.exposure_times, Some(vec![15_000; 3]));
        assert_eq!(meta.frame_rate_requested, Some(vec![30; 3]));
        assert_eq!(meta.camera_config_hash, None);
        assert_eq!(meta.to_pyvalue().get("camera_config_hash"), Some(&PyValue::None));
        assert_eq!(meta.acquisition_type, PyValue::from("max_frames"));
        assert_eq!(meta.segment_len(), Ok(5));
        assert_eq!(meta.chunk_data, PyValue::List(Vec::new()));
        assert!(!meta.serial_enabled);
    }

    #[test]
    fn the_salt_reaches_the_hash() {
        let config = config("max-frame");
        let settings = config.settings().unwrap();
        let with_salt = prepare_config_metadata(MetadataInputs::new(
            &config, &settings, "9f3c1a7be2d40586", 10, &[], SystemInfo::default(),
        ))
        .unwrap();
        assert_eq!(with_salt.camera_config_hash, Some(config.hash("9f3c1a7be2d40586").unwrap()));
        assert_ne!(with_salt.camera_config_hash, Some(config.hash("").unwrap()));
    }

    #[test]
    fn missing_keys_raise_in_python_order() {
        let error = |text: &str| {
            let config = CameraConfig::load_bytes(text.as_bytes(), NONE).unwrap();
            let error = prepare_config_metadata(MetadataInputs {
                config: &config,
                salt: "",
                max_frames: 10,
                cam_serials: &[],
                chunk_data: &PyValue::List(Vec::new()),
                serial_enabled: false,
                system_info: SystemInfo::default(),
            })
            .unwrap_err();
            (error.python_exception().unwrap(), error.to_string())
        };
        // 39 of the 55 production configs have no acquisition-type.
        assert_eq!(error("camera-info: {1: {}}\nmeta-info: x\n"), ("KeyError", "'acquisition-type'".into()));
        assert_eq!(error("camera-info: {1: {}}\nacquisition-type: continuous\n"), ("KeyError", "'acquisition-settings'".into()));
        assert_eq!(
            error("camera-info: {1: {}}\nacquisition-type: continuous\nacquisition-settings: {frame_rate: 30}\n"),
            ("KeyError", "'video_segment_len'".into())
        );
        assert_eq!(
            error("camera-info: {1: {}}\nacquisition-type: continuous\nacquisition-settings:\n"),
            ("TypeError", "'NoneType' object is not subscriptable".into())
        );
        assert_eq!(error("camera-info: {1: {}}\nacquisition-type: max-frame\n"), ("KeyError", "'meta-info'".into()));
        assert_eq!(
            error("camera-info: {1: {}, a: {}}\nacquisition-type: max-frame\nmeta-info: x\n"),
            ("TypeError", "'<' not supported between instances of 'str' and 'int'".into())
        );
    }

    #[test]
    fn a_non_integer_segment_length_is_refused() {
        let text = "camera-info: {1: {}}\nacquisition-type: continuous\nacquisition-settings: {video_segment_len: 1.5}\nmeta-info: x\n";
        let config = CameraConfig::load_bytes(text.as_bytes(), NONE).unwrap();
        let meta = prepare_config_metadata(MetadataInputs {
            config: &config,
            salt: "",
            max_frames: 10,
            cam_serials: &[],
            chunk_data: &PyValue::List(Vec::new()),
            serial_enabled: false,
            system_info: SystemInfo::default(),
        })
        .unwrap();
        // The dict still carries the YAML value, as Python's does.
        assert_eq!(meta.video_segment_len, PyValue::from(1.5));
        assert_eq!(
            meta.segment_len().unwrap_err().to_string(),
            "acquisition-settings.video_segment_len must be a whole number of frames, not float (1.5)"
        );
    }

    #[test]
    fn processor_line_rules() {
        let info = |text: &str| detailed_processor_info(Some(text.as_bytes()));
        assert_eq!(info("processor\t: 0\nmodel name\t: Fast CPU @ 3.0GHz\nmodel name\t: Other\n"), "Fast CPU @ 3.0GHz");
        assert_eq!(info("model name\t: Vendor: Model\n"), "Vendor");
        assert_eq!(info("flags\t: fpu model name vme\n"), "fpu model name vme");
        assert_eq!(info("x model name y\n"), CPU_INFO_UNAVAILABLE);
        assert_eq!(info("Hardware\t: BCM2835\n"), "");
        assert_eq!(info(""), "");
        assert_eq!(info("a\r\nmodel name: CR LF\r\n"), "CR LF");
        assert_eq!(info("a\rmodel name: CR\rb"), "CR");
        assert_eq!(info("model name: no newline"), "no newline");
        assert_eq!(info("model name:\u{1f} sep \u{a0}\n"), "sep");
        assert_eq!(detailed_processor_info(None), CPU_INFO_UNAVAILABLE);
    }

    #[test]
    fn decode_errors_follow_the_chunk_model() {
        // An invalid byte in the first chunk raises before any line is read.
        assert_eq!(detailed_processor_info(Some(b"vendor\t: \xff\nmodel name\t: X\n")), CPU_INFO_UNAVAILABLE);
        assert_eq!(detailed_processor_info(Some(b"model name\t: X\n\xff")), CPU_INFO_UNAVAILABLE);
        // An invalid byte in a later chunk is never decoded.
        let mut late = b"model name\t: Early\n".to_vec();
        late.resize(TEXT_CHUNK, b'\n');
        late.push(0xff);
        assert_eq!(detailed_processor_info(Some(&late)), "Early");
        // ... unless the matching line is not complete before that chunk.
        let mut split = vec![b'\n'; TEXT_CHUNK - 5];
        split.extend_from_slice(b"model name: X\n\xff");
        assert_eq!(detailed_processor_info(Some(&split)), CPU_INFO_UNAVAILABLE);
        // No match before the error: the loop reaches the failing chunk.
        let mut none = vec![b'\n'; TEXT_CHUNK];
        none.push(0xff);
        assert_eq!(detailed_processor_info(Some(&none)), CPU_INFO_UNAVAILABLE);
        // A character cut off by the end of the file raises at EOF.
        assert_eq!(detailed_processor_info(Some(b"model name: X\n\xe2\x9c")), "X");
        assert_eq!(detailed_processor_info(Some(b"model name: X\xe2\x9c")), CPU_INFO_UNAVAILABLE);
    }

    #[test]
    fn current_host_is_readable() {
        let info = SystemInfo::current();
        assert_eq!(info.system, "Linux");
        assert!(!info.release.is_empty());
        assert!(!info.architecture.is_empty());
        assert_eq!(dict_keys(&info.to_pyvalue()), ["system", "hostname", "release", "version", "architecture", "processor"]);
    }
}
