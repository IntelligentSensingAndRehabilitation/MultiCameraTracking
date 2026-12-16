//! `camera_config_hash` (plan §7.4, B-4) and the camera exclusion that
//! precedes it (K16).
//!
//! ```text
//! hash = sha256( json.dumps(config, sort_keys=True) [+ "\nsalt=" + salt] ).hexdigest()[:10]
//! ```
//!
//! The pre-image is the [`Profile::SIDECAR_SORTED`] dump of the parsed YAML:
//! integer camera serials sort numerically and are then written as strings.
//! The salt suffix is appended only when the salt is non-empty
//! (`bump_config_hash` sets it to `token_hex(8)`), and the text is hashed as
//! UTF-8.
//!
//! DataJoint keys calibrations by this value, so a single differing byte
//! orphans every recording of a session. [`config_hash`] therefore fails
//! rather than hash anything Python would not hash the same way.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::pyjson::{dumps, DumpError, Profile, PyValue};

/// Length of the hash Python keeps (`hash_len=10` hex characters).
pub const HASH_LEN: usize = 10;

/// The key of the camera mapping in a config.
pub const CAMERA_INFO_KEY: &str = "camera-info";

/// The exact text that is hashed: `json.dumps(config, sort_keys=True)`,
/// followed by `"\nsalt=" + salt` when `salt` is not empty.
///
/// # Errors
///
/// [`DumpError`] when the config cannot be dumped with sorted keys (mixed
/// `int` and `str` keys in one mapping raise `TypeError` in Python too).
pub fn hash_preimage(config: &PyValue, salt: &str) -> Result<String, DumpError> {
    let mut text = dumps(config, &Profile::SIDECAR_SORTED)?;
    if !salt.is_empty() {
        text.push_str("\nsalt=");
        text.push_str(salt);
    }
    Ok(text)
}

/// `FlirRecorder.get_config_hash(config)` with `_config_hash_salt == salt`:
/// the first [`HASH_LEN`] hex characters of the SHA-256 of [`hash_preimage`].
///
/// # Errors
///
/// See [`hash_preimage`].
pub fn config_hash(config: &PyValue, salt: &str) -> Result<String, DumpError> {
    let preimage = hash_preimage(config, salt)?;
    let digest = Sha256::digest(preimage.as_bytes());
    let mut text = hex::encode(digest);
    text.truncate(HASH_LEN);
    Ok(text)
}

/// Why [`exclude_cameras`] failed. Python raises at the same place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExcludeError {
    /// The config is not a mapping (`TypeError` in Python) or has no
    /// `camera-info` key (`KeyError`).
    MissingCameraInfo,
    /// `camera-info` is not a mapping (`AttributeError`: no `.items()`).
    CameraInfoNotMapping(&'static str),
}

impl ExcludeError {
    /// The class name of the Python exception.
    #[must_use]
    pub fn python_exception(&self) -> &'static str {
        match self {
            ExcludeError::MissingCameraInfo => "KeyError",
            ExcludeError::CameraInfoNotMapping(_) => "AttributeError",
        }
    }
}

impl fmt::Display for ExcludeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExcludeError::MissingCameraInfo => write!(f, "'{CAMERA_INFO_KEY}'"),
            ExcludeError::CameraInfoNotMapping(name) => {
                write!(f, "'{name}' object has no attribute 'items'")
            }
        }
    }
}

impl std::error::Error for ExcludeError {}

/// Removes operator-excluded cameras from `config["camera-info"]`, keeping
/// the order of the rest (K16):
///
/// ```python
/// config["camera-info"] = {k: v for k, v in config["camera-info"].items()
///                          if str(k) not in excluded_serials}
/// ```
///
/// Keys are compared as `str(k)`, so the integer key `23336090` is excluded
/// by the string `"23336090"`. A serial that is not in the config changes
/// nothing. The engine calls this only when the exclusion set is not empty,
/// and hashes the config afterwards.
///
/// # Errors
///
/// [`ExcludeError`] when the config has no `camera-info` mapping.
pub fn exclude_cameras<S: AsRef<str>>(config: &mut PyValue, excluded: &[S]) -> Result<(), ExcludeError> {
    let camera_info = config
        .get_mut(CAMERA_INFO_KEY)
        .ok_or(ExcludeError::MissingCameraInfo)?;
    let PyValue::Dict(pairs) = camera_info else {
        return Err(ExcludeError::CameraInfoNotMapping(camera_info.type_name()));
    };
    pairs.retain(|(key, _)| {
        // A key is always a scalar in a loaded config; an unhashable key
        // cannot exist in a Python dict.
        key.py_str().is_none_or(|text| {
            !excluded
                .iter()
                .any(|serial| text.as_str() == Some(serial.as_ref()))
        })
    });
    Ok(())
}

/// `[str(k) for k in config["camera-info"]]`: the camera serials of a config
/// as strings, in YAML order. Empty when there is no `camera-info` mapping.
#[must_use]
pub fn camera_serials(config: &PyValue) -> Vec<String> {
    config
        .get(CAMERA_INFO_KEY)
        .and_then(PyValue::as_dict)
        .map(|pairs| {
            pairs
                .iter()
                .filter_map(|(key, _)| key.py_str())
                .map(|text| text.to_string_lossy())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> PyValue {
        PyValue::dict([
            (
                "camera-info",
                PyValue::Dict(vec![
                    (23336090.into(), PyValue::dict([("lens_info", "F1.4/6mm")])),
                    (9.into(), PyValue::dict([("lens_info", "x")])),
                ]),
            ),
            ("acquisition-type", "max-frame".into()),
        ])
    }

    #[test]
    fn preimage_sorts_and_appends_salt() {
        let config = sample();
        let plain = hash_preimage(&config, "").unwrap();
        assert_eq!(
            plain,
            r#"{"acquisition-type": "max-frame", "camera-info": {"9": {"lens_info": "x"}, "23336090": {"lens_info": "F1.4/6mm"}}}"#
        );
        assert_eq!(hash_preimage(&config, "ab").unwrap(), format!("{plain}\nsalt=ab"));
        let hash = config_hash(&config, "").unwrap();
        assert_eq!(hash.len(), HASH_LEN);
        assert_ne!(hash, config_hash(&config, "ab").unwrap());
    }

    #[test]
    fn exclusion_compares_str_of_key() {
        let mut config = sample();
        exclude_cameras(&mut config, &["9", "unknown"]).unwrap();
        assert_eq!(camera_serials(&config), vec!["23336090".to_owned()]);
        let mut empty = PyValue::dict([("x", 1)]);
        assert_eq!(
            exclude_cameras(&mut empty, &["9"]),
            Err(ExcludeError::MissingCameraInfo)
        );
        let mut wrong = PyValue::dict([("camera-info", PyValue::list([1]))]);
        assert_eq!(
            exclude_cameras(&mut wrong, &["9"]).unwrap_err().python_exception(),
            "AttributeError"
        );
    }
}
