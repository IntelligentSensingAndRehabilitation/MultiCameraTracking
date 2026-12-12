//! Per-camera status reads (WP24): `get_camera_status` (B-57) and the three
//! guarded helpers `_read_ptp_offsets`, `_read_camera_temperatures` and
//! `_read_camera_stats` (`fra:1286-1330`, `fra:1448-1496`).
//!
//! Every function takes the open cameras in `self.cams` order and performs
//! exactly the attribute accesses Python performs, in the same order, so the
//! node-op sub-log of a status poll, a trial start and a teardown equals the
//! oracle's. Nothing here blocks or sleeps.
//!
//! The helpers are generic over [`SimpleCamOps`]: they run on scripted
//! cameras in the replay tests and on real cameras through `acquisition-hw`.

use pycompat::pyjson::PyValue;
use spin_api::{NodeValue, SimpleCamOps, SpinError, SpinResult};

use crate::diag::{DiagnosticsOnce, UNKNOWN_SERIAL};
use crate::engine_handle::CameraStatus;
use crate::errors;

/// The node every helper identifies a camera by.
pub const SERIAL_NODE: &str = "DeviceSerialNumber";

/// The two stream counters `_read_camera_stats` reads, in Python's order.
/// `StreamDroppedFrameCount` is not a camera-nodemap attribute on the
/// supported models, so its read fails and the key is absent (K14).
pub const STREAM_STAT_NODES: [&str; 2] = ["StreamDroppedFrameCount", "TransferQueueOverflowCount"];

/// A value read as the wrong GenICam type. Python would carry the value on;
/// the typed Rust results cannot, so the read counts as failed.
fn wrong_type(name: &str, value: &NodeValue) -> SpinError {
    SpinError::Camera(format!("Camera property '{name}' has unexpected value {value:?}"))
}

/// `c.<name>` as a string (`DeviceSerialNumber`, `PixelFormat`).
pub fn read_str<C: SimpleCamOps>(cam: &C, name: &str) -> SpinResult<String> {
    match cam.get(name)? {
        NodeValue::Str(text) => Ok(text),
        other => Err(wrong_type(name, &other)),
    }
}

/// `c.<name>` as an integer. A boolean reads as 0 or 1, as in Python.
pub fn read_int<C: SimpleCamOps>(cam: &C, name: &str) -> SpinResult<i64> {
    match cam.get(name)? {
        NodeValue::Int(value) => Ok(value),
        NodeValue::Bool(value) => Ok(i64::from(value)),
        other => Err(wrong_type(name, &other)),
    }
}

/// `float(c.<name>)`.
pub fn read_float<C: SimpleCamOps>(cam: &C, name: &str) -> SpinResult<f64> {
    match cam.get(name)? {
        NodeValue::Float(value) => Ok(value),
        // `float(int)`; exact below 2^53, which every such node is.
        #[allow(clippy::cast_precision_loss)]
        NodeValue::Int(value) => Ok(value as f64),
        other => Err(wrong_type(name, &other)),
    }
}

/// `c.DeviceSerialNumber`.
pub fn read_serial<C: SimpleCamOps>(cam: &C) -> SpinResult<String> {
    read_str(cam, SERIAL_NODE)
}

/// `_read_ptp_offsets`: `{serial: GevIEEE1588OffsetFromMasterLatched}` after
/// a `GevIEEE1588DataSetLatch()`, for every camera that answers. A camera
/// whose handle is dead is skipped.
pub fn read_ptp_offsets<C: SimpleCamOps>(cams: &mut [C]) -> Vec<(String, i64)> {
    let mut offsets = Vec::with_capacity(cams.len());
    for cam in cams {
        let read = (|| -> SpinResult<(String, i64)> {
            let serial = read_serial(cam)?;
            cam.call("GevIEEE1588DataSetLatch")?;
            Ok((serial, read_int(cam, "GevIEEE1588OffsetFromMasterLatched")?))
        })();
        if let Ok(entry) = read {
            insert(&mut offsets, entry);
        }
    }
    offsets
}

/// `_read_camera_temperatures`: `{serial: float(DeviceTemperature)}` for
/// every camera that answers.
pub fn read_camera_temperatures<C: SimpleCamOps>(cams: &[C]) -> Vec<(String, f64)> {
    let mut temperatures = Vec::with_capacity(cams.len());
    for cam in cams {
        let read = (|| -> SpinResult<(String, f64)> {
            let serial = read_serial(cam)?;
            Ok((serial, read_float(cam, "DeviceTemperature")?))
        })();
        if let Ok(entry) = read {
            insert(&mut temperatures, entry);
        }
    }
    temperatures
}

/// One camera's stream counters: the readable ones of [`STREAM_STAT_NODES`].
pub type StreamStats = Vec<(&'static str, i64)>;

/// `_read_camera_stats`: `{serial: {attr: value}}`. A camera whose serial
/// cannot be read is skipped; a counter that cannot be read is absent.
pub fn read_camera_stats<C: SimpleCamOps>(cams: &[C]) -> Vec<(String, StreamStats)> {
    let mut stats = Vec::with_capacity(cams.len());
    for cam in cams {
        let Ok(serial) = read_serial(cam) else { continue };
        let mut cam_stats = StreamStats::new();
        for attr in STREAM_STAT_NODES {
            if let Ok(value) = read_int(cam, attr) {
                cam_stats.push((attr, value));
            }
        }
        insert(&mut stats, (serial, cam_stats));
    }
    stats
}

/// `dict[key] = value`: a repeated key keeps its position and takes the new
/// value.
fn insert<V>(dict: &mut Vec<(String, V)>, entry: (String, V)) {
    match dict.iter_mut().find(|(key, _)| *key == entry.0) {
        Some(slot) => slot.1 = entry.1,
        None => dict.push(entry),
    }
}

/// `camera_stream_stats` (teardown, `fra:2174-2183`): for every serial of
/// `cam_serials`, the end counters minus the baseline (a counter missing
/// from the baseline counts as 0; a camera missing at the end gives `{}`).
pub fn stream_stats_delta(
    cam_serials: &[String],
    baseline: &[(String, StreamStats)],
    end: &[(String, StreamStats)],
) -> PyValue {
    let find = |stats: &[(String, StreamStats)], serial: &str| -> StreamStats {
        stats.iter().find(|(s, _)| s == serial).map(|(_, v)| v.clone()).unwrap_or_default()
    };
    let mut out: Vec<(PyValue, PyValue)> = Vec::with_capacity(cam_serials.len());
    for serial in cam_serials {
        let start = find(baseline, serial);
        let delta: Vec<(PyValue, PyValue)> = find(end, serial)
            .into_iter()
            .map(|(attr, end_value)| {
                let start_value = start.iter().find(|(a, _)| *a == attr).map_or(0, |(_, v)| *v);
                (PyValue::str(attr), PyValue::from(end_value.wrapping_sub(start_value)))
            })
            .collect();
        let value = PyValue::Dict(delta);
        match out.iter_mut().find(|(key, _)| key.as_str() == Some(serial.as_str())) {
            Some(slot) => slot.1 = value,
            None => out.push((PyValue::str(serial.as_str()), value)),
        }
    }
    PyValue::Dict(out)
}

/// `{serial: offset}` as the sidecar value (`ptp_offset_start` / `_end`).
pub fn offsets_to_py(offsets: &[(String, i64)]) -> PyValue {
    PyValue::Dict(offsets.iter().map(|(s, v)| (PyValue::str(s.as_str()), PyValue::from(*v))).collect())
}

/// `{serial: temperature}` as the sidecar value.
pub fn temperatures_to_py(temperatures: &[(String, f64)]) -> PyValue {
    PyValue::Dict(temperatures.iter().map(|(s, v)| (PyValue::str(s.as_str()), PyValue::from(*v))).collect())
}

/// `get_camera_status` (B-57).
///
/// First pass: per camera, `DeviceSerialNumber`, `PixelFormat`,
/// `BinningHorizontal`, `BinningVertical`, `Width`, `Height`; a camera that
/// fails any of them fires `camera_status_unreadable` once (serial `"?"`) and
/// is left out. Second pass: per camera, `GevIEEE1588DataSetLatch()`,
/// `GevIEEE1588OffsetFromMasterLatched`, `DeviceSerialNumber`; a failure
/// leaves that camera's `SyncOffset` at 0. The result is sorted by serial.
pub fn get_camera_status<C: SimpleCamOps>(
    cams: &mut [C],
    diagnostics: &DiagnosticsOnce,
) -> Vec<CameraStatus> {
    let mut status: Vec<CameraStatus> = Vec::with_capacity(cams.len());
    for cam in cams.iter() {
        let read = (|| -> SpinResult<CameraStatus> {
            Ok(CameraStatus {
                serial_number: read_serial(cam)?,
                status: "Initialized".to_owned(),
                pixel_format: read_str(cam, "PixelFormat")?,
                binning_horizontal: read_int(cam, "BinningHorizontal")?,
                binning_vertical: read_int(cam, "BinningVertical")?,
                width: read_int(cam, "Width")?,
                height: read_int(cam, "Height")?,
                sync_offset: 0.0,
            })
        })();
        match read {
            Ok(entry) => status.push(entry),
            Err(error) => {
                diagnostics
                    .fire(UNKNOWN_SERIAL, errors::camera_status_unreadable(&error.to_string()));
            }
        }
    }

    for cam in cams.iter_mut() {
        let read = (|| -> SpinResult<(i64, String)> {
            cam.call("GevIEEE1588DataSetLatch")?;
            let offset = read_int(cam, "GevIEEE1588OffsetFromMasterLatched")?;
            Ok((offset, read_serial(cam)?))
        })();
        let Ok((offset, serial)) = read else { continue };
        for entry in status.iter_mut().filter(|entry| entry.serial_number == serial) {
            // Offsets are nanoseconds, far below 2^53.
            #[allow(clippy::cast_precision_loss)]
            {
                entry.sync_offset = offset as f64;
            }
        }
    }

    // `list.sort` is stable, as is `sort_by`.
    status.sort_by(|a, b| a.serial_number.cmp(&b.serial_number));
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(serial: &str, values: &[(&'static str, i64)]) -> (String, StreamStats) {
        (serial.to_owned(), values.to_vec())
    }

    #[test]
    fn stream_stats_delta_follows_python() {
        let serials = vec!["1".to_owned(), "2".to_owned(), "3".to_owned()];
        let baseline = vec![stats("1", &[("TransferQueueOverflowCount", 4)])];
        let end = vec![
            stats("1", &[("TransferQueueOverflowCount", 7)]),
            // Not in the baseline: start counts as 0.
            stats("2", &[("TransferQueueOverflowCount", 2)]),
        ];
        let delta = stream_stats_delta(&serials, &baseline, &end);
        let one = |n: i64| {
            PyValue::Dict(vec![(PyValue::str("TransferQueueOverflowCount"), PyValue::from(n))])
        };
        assert_eq!(
            delta,
            PyValue::Dict(vec![
                (PyValue::str("1"), one(3)),
                (PyValue::str("2"), one(2)),
                // Dead at the end: an empty dict, as in Python.
                (PyValue::str("3"), PyValue::Dict(Vec::new())),
            ])
        );
    }

    #[test]
    fn repeated_keys_keep_their_first_position() {
        let mut dict = vec![("a".to_owned(), 1), ("b".to_owned(), 2)];
        insert(&mut dict, ("a".to_owned(), 5));
        assert_eq!(dict, vec![("a".to_owned(), 5), ("b".to_owned(), 2)]);
    }
}
