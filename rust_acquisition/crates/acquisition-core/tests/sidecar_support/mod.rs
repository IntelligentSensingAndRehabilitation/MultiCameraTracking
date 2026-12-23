//! Shared driver for the sidecar-writer golden tests (work package WP13).
//!
//! A case directory (`fixtures/sidecar/README.md`) holds
//!
//! * `case.json`: the writer's input as the Python oracle saw it: the initial
//!   `config_metadata`, then the items of the JSON queue interleaved with the
//!   mutations other threads made to the live dict;
//! * `files/<base>.json`: the bytes the oracle's `write_metadata_queue` wrote;
//! * `expected.json`: outcome, per-file SHA-256 and live view, the records.
//!
//! [`run_case`] feeds the events, in order, to the Rust [`Writer`] and
//! compares everything. The same driver serves the committed B2 matrix and
//! the reconstructed production corpus. The corpus is PHI, so no message
//! built here contains file content, a file name or a path below the case
//! directory: values are named by key and position only.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::console::CaptureConsole;
use acquisition_core::sched::{CamIdx, ErrorCounters, JsonItem, LateKey, LiveConfig, RecordCounts};
use acquisition_core::sidecar::{
    late_key_name, FrameSkipEvent, JumpDirection, LiveState, PtpJumpEvent, SidecarConfig, Writer,
    WriterSched, K2_EXPOSURE_TIME, K2_FRAME_RATE, LATE_KEYS,
};
use acquisition_core::timespread::Timespread;
use acquisition_core::{SegTag, SerialMsg, SyncedRow};
use chrono::NaiveDateTime;
use parking_lot::Mutex;
use pycompat::pyjson::{self, PyInt, PyValue};
use sha2::{Digest, Sha256};

/// A check failed; the text is safe to print for a PHI case.
pub type Failure = String;

/// What a passing case exercised.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CaseReport {
    /// `ok`, or `raises` for Python's K37 outcome (DV1 on this side).
    pub python_outcome: String,
    /// Sidecar files compared byte for byte.
    pub files: usize,
    /// Rows fed to the writer.
    pub rows: usize,
    /// Bytes compared.
    pub bytes: u64,
    /// SHA-256 of each file this writer produced, in order.
    pub sha256: Vec<String>,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

// ---------------------------------------------------------------------------
// Fixture value access
// ---------------------------------------------------------------------------

fn load(path: &Path, what: &str) -> Result<PyValue, Failure> {
    let bytes = fs::read(path).map_err(|e| format!("{what}: cannot read ({})", e.kind()))?;
    pyjson::loads_bytes(&bytes).map_err(|e| format!("{what}: not JSON at offset {}", e.offset))
}

fn field<'a>(value: &'a PyValue, key: &str) -> Result<&'a PyValue, Failure> {
    value
        .get(key)
        .ok_or_else(|| format!("fixture: key `{key}` is missing"))
}

fn text<'a>(value: &'a PyValue, what: &str) -> Result<&'a str, Failure> {
    value
        .as_str()
        .ok_or_else(|| format!("fixture: `{what}` is not a string"))
}

fn int(value: &PyValue, what: &str) -> Result<i64, Failure> {
    match value {
        PyValue::Int(_) => value
            .as_i64()
            .ok_or_else(|| format!("fixture: `{what}` exceeds i64")),
        _ => Err(format!("fixture: `{what}` is not an integer")),
    }
}

fn unsigned(value: &PyValue, what: &str) -> Result<u64, Failure> {
    u64::try_from(int(value, what)?).map_err(|_| format!("fixture: `{what}` is negative"))
}

fn list<'a>(value: &'a PyValue, what: &str) -> Result<&'a [PyValue], Failure> {
    value
        .as_list()
        .ok_or_else(|| format!("fixture: `{what}` is not a list"))
}

fn dict<'a>(value: &'a PyValue, what: &str) -> Result<&'a [(PyValue, PyValue)], Failure> {
    value
        .as_dict()
        .ok_or_else(|| format!("fixture: `{what}` is not an object"))
}

fn ints(value: &PyValue, what: &str) -> Result<Vec<i64>, Failure> {
    list(value, what)?.iter().map(|v| int(v, what)).collect()
}

fn strings(value: &PyValue, what: &str) -> Result<Vec<String>, Failure> {
    list(value, what)?
        .iter()
        .map(|v| text(v, what).map(str::to_owned))
        .collect()
}

/// The single entry of a `{"$tag": ...}` wrapper (an informative `repr` may
/// follow).
fn wrapper<'a>(value: &'a PyValue, tag: &str) -> Option<&'a PyValue> {
    let entries = value.as_dict()?;
    let (key, inner) = entries.first()?;
    (key.as_str() == Some(tag) && entries[1..].iter().all(|(k, _)| k.as_str() == Some("repr")))
        .then_some(inner)
}

fn f64_bits(value: &PyValue, what: &str) -> Result<u64, Failure> {
    let hex_digits = wrapper(value, "$f64")
        .and_then(PyValue::as_str)
        .ok_or_else(|| format!("fixture: `{what}` is not a `$f64` value"))?;
    u64::from_str_radix(hex_digits, 16)
        .map_err(|_| format!("fixture: `{what}` has bad `$f64` bits"))
}

fn datetime(value: &PyValue, what: &str) -> Result<NaiveDateTime, Failure> {
    let stamp = wrapper(value, "$datetime")
        .and_then(PyValue::as_str)
        .ok_or_else(|| format!("fixture: `{what}` is not a `$datetime` value"))?;
    NaiveDateTime::parse_from_str(stamp, "%Y-%m-%dT%H:%M:%S%.f")
        .map_err(|_| format!("fixture: `{what}` is not an ISO datetime"))
}

/// Decode the fixture value encoding (`fixtures/sidecar/README.md`, "Value
/// encoding") into the Python value it stands for.
fn decode(value: &PyValue, what: &str) -> Result<PyValue, Failure> {
    if wrapper(value, "$f64").is_some() {
        return Ok(PyValue::Float(f64::from_bits(f64_bits(value, what)?)));
    }
    if let Some(inner) = wrapper(value, "$intkeys") {
        let entries = dict(inner, what)?
            .iter()
            .map(|(key, item)| {
                let key = key
                    .as_str()
                    .and_then(PyInt::parse_decimal)
                    .ok_or_else(|| format!("fixture: `{what}` has a non-integer `$intkeys` key"))?;
                Ok((PyValue::Int(key), decode(item, what)?))
            })
            .collect::<Result<_, Failure>>()?;
        return Ok(PyValue::Dict(entries));
    }
    if wrapper(value, "$datetime").is_some() {
        return Err(format!(
            "fixture: `{what}` holds a datetime where JSON data is expected"
        ));
    }
    Ok(match value {
        PyValue::List(items) => PyValue::List(
            items
                .iter()
                .map(|v| decode(v, what))
                .collect::<Result<_, _>>()?,
        ),
        PyValue::Dict(entries) => PyValue::Dict(
            entries
                .iter()
                .map(|(k, v)| Ok((k.clone(), decode(v, what)?)))
                .collect::<Result<_, Failure>>()?,
        ),
        other => other.clone(),
    })
}

/// The entries of a dict whose keys must be exactly `keys`, in order.
fn ordered<'a>(value: &'a PyValue, keys: &[&str], what: &str) -> Result<Vec<&'a PyValue>, Failure> {
    let entries = dict(value, what)?;
    let same = entries.len() == keys.len()
        && entries
            .iter()
            .zip(keys)
            .all(|((k, _), want)| k.as_str() == Some(*want));
    if !same {
        return Err(format!(
            "fixture: `{what}` does not have exactly the keys {keys:?} in order"
        ));
    }
    Ok(entries.iter().map(|(_, v)| v).collect())
}

fn serial_refs(serials: &[String]) -> Vec<&str> {
    serials.iter().map(String::as_str).collect()
}

const COUNTER_KEYS: [&str; 6] = [
    "incomplete_frames",
    "exceptions",
    "image_none",
    "bad_frames",
    "total_acquired",
    "frame_id_gaps",
];

fn counters(value: &PyValue, what: &str) -> Result<ErrorCounters, Failure> {
    let v = ordered(value, &COUNTER_KEYS, what)?;
    Ok(ErrorCounters {
        incomplete_frames: unsigned(v[0], what)?,
        exceptions: unsigned(v[1], what)?,
        image_none: unsigned(v[2], what)?,
        bad_frames: unsigned(v[3], what)?,
        total_acquired: unsigned(v[4], what)?,
        frame_id_gaps: unsigned(v[5], what)?,
    })
}

fn counters_by_camera(
    value: &PyValue,
    serials: &[String],
    what: &str,
) -> Result<Vec<ErrorCounters>, Failure> {
    ordered(value, &serial_refs(serials), what)?
        .into_iter()
        .map(|v| counters(v, what))
        .collect()
}

fn cam_index(serial: &PyValue, serials: &[String], what: &str) -> Result<CamIdx, Failure> {
    let serial = text(serial, what)?;
    let index = serials
        .iter()
        .position(|s| s == serial)
        .ok_or_else(|| format!("fixture: `{what}` names a camera outside cam_serials"))?;
    Ok(CamIdx(index as u16))
}

fn skip_event(value: &PyValue, serials: &[String]) -> Result<FrameSkipEvent, Failure> {
    let what = "frame_skip_events[]";
    let keys = [
        "frame_idx",
        "camera_serial",
        "expected_frame_id",
        "actual_frame_id",
        "gap_size",
        "recovered",
    ];
    let v = ordered(value, &keys, what)?;
    Ok(FrameSkipEvent {
        frame_idx: int(v[0], what)?,
        cam: cam_index(v[1], serials, what)?,
        expected_frame_id: int(v[2], what)?,
        actual_frame_id: int(v[3], what)?,
        gap_size: int(v[4], what)?,
        recovered: v[5].as_bool().ok_or("fixture: `recovered` is not a bool")?,
    })
}

fn jump_event(value: &PyValue, serials: &[String]) -> Result<PtpJumpEvent, Failure> {
    let what = "ptp_jump_events[]";
    let v = ordered(
        value,
        &["camera_serial", "frame_idx", "jump_ms", "direction"],
        what,
    )?;
    Ok(PtpJumpEvent {
        cam: cam_index(v[0], serials, what)?,
        frame_idx: int(v[1], what)?,
        jump_ms: f64::from_bits(f64_bits(v[2], "jump_ms")?),
        direction: match text(v[3], what)? {
            "forward" => JumpDirection::Forward,
            "backward" => JumpDirection::Backward,
            _ => return Err("fixture: unknown PTP jump direction".into()),
        },
    })
}

fn late_key(name: &str) -> Option<LateKey> {
    LATE_KEYS
        .into_iter()
        .find(|key| late_key_name(*key) == name)
}

// ---------------------------------------------------------------------------
// The live `config_metadata` of a case
// ---------------------------------------------------------------------------

#[derive(Default)]
struct LiveInner {
    counters: Vec<ErrorCounters>,
    skips: Vec<FrameSkipEvent>,
    jumps: Vec<PtpJumpEvent>,
    late: BTreeMap<LateKey, PyValue>,
}

/// Python's shared dict, changed by the case's `mutate` events.
struct CaseLive {
    serials: Vec<String>,
    inner: Mutex<LiveInner>,
}

impl CaseLive {
    /// Apply the `ops` of one `mutate` event.
    fn mutate(&self, ops: &PyValue) -> Result<(), Failure> {
        let mut live = self.inner.lock();
        for op in list(ops, "ops")? {
            let kind = text(field(op, "op")?, "op")?;
            let path = list(field(op, "path")?, "path")?;
            let root = text(
                path.first().ok_or("fixture: empty mutation path")?,
                "path[0]",
            )?;
            match (kind, root, path.len()) {
                ("add", "camera_error_counters", 3) => {
                    let cam = cam_index(&path[1], &self.serials, "path[1]")?.index();
                    let delta = unsigned(field(op, "delta")?, "delta")?;
                    let c = &mut live.counters[cam];
                    let slot = match text(&path[2], "path[2]")? {
                        "incomplete_frames" => &mut c.incomplete_frames,
                        "exceptions" => &mut c.exceptions,
                        "image_none" => &mut c.image_none,
                        "bad_frames" => &mut c.bad_frames,
                        "total_acquired" => &mut c.total_acquired,
                        "frame_id_gaps" => &mut c.frame_id_gaps,
                        _ => return Err("fixture: unknown error counter".into()),
                    };
                    *slot += delta;
                }
                ("append", "frame_skip_events", 1) => {
                    let event = skip_event(field(op, "value")?, &self.serials)?;
                    live.skips.push(event);
                }
                ("append", "ptp_jump_events", 1) => {
                    let event = jump_event(field(op, "value")?, &self.serials)?;
                    live.jumps.push(event);
                }
                ("set", name, 1) => {
                    let key = late_key(name)
                        .ok_or_else(|| format!("fixture: `set` of unsupported key `{name}`"))?;
                    live.late.insert(key, decode(field(op, "value")?, name)?);
                }
                _ => {
                    return Err(format!(
                        "fixture: unsupported mutation `{kind}` of `{root}`"
                    ))
                }
            }
        }
        Ok(())
    }
}

impl LiveState for CaseLive {
    fn error_counters(&self, out: &mut [ErrorCounters]) {
        out.copy_from_slice(&self.inner.lock().counters);
    }

    fn frame_skip_events_since(&self, start: usize, out: &mut Vec<FrameSkipEvent>) {
        out.extend_from_slice(&self.inner.lock().skips[start..]);
    }

    fn ptp_jump_events_since(&self, start: usize, out: &mut Vec<PtpJumpEvent>) {
        out.extend_from_slice(&self.inner.lock().jumps[start..]);
    }

    fn late_value(&self, key: LateKey) -> Option<PyValue> {
        self.inner.lock().late.get(&key).cloned()
    }
}

/// The scheduling seam of a case: a live run (every observation is what the
/// writer just read), which records the observations and applies the
/// `after_dump` mutations between a file's dump and its record.
struct CaseSched<'a> {
    live: &'a CaseLive,
    after_dump: BTreeMap<u32, Vec<&'a PyValue>>,
    live_configs: Mutex<Vec<(u32, LiveConfig)>>,
    record_counts: Mutex<Vec<(u32, RecordCounts)>>,
    failure: Mutex<Option<Failure>>,
}

impl WriterSched for CaseSched<'_> {
    fn json_get(&self, _timeout: Duration) -> Option<JsonItem> {
        // The driver pushes rows itself, so that it can apply the mutations
        // between two `get()`s.
        None
    }

    fn live_config(&self, file_index: u32, live: LiveConfig) -> LiveConfig {
        self.live_configs.lock().push((file_index, live.clone()));
        for ops in self.after_dump.get(&file_index).into_iter().flatten() {
            if let Err(failure) = self.live.mutate(ops) {
                self.failure.lock().get_or_insert(failure);
            }
        }
        live
    }

    fn record_counts(&self, file_index: u32, live: RecordCounts) -> RecordCounts {
        self.record_counts.lock().push((file_index, live));
        live
    }
}

// ---------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------

/// Python's `frame_metadata` keys, in insertion order (optional ones marked).
const ROW_KEYS: [(&str, bool); 16] = [
    ("real_times", false),
    ("local_times", false),
    ("timestamps", false),
    ("frame_id", false),
    ("camera_serials", false),
    ("exposure_times", false),
    ("frame_rates_requested", false),
    ("frame_rates_binning", false),
    ("frame_id_abs", true),
    ("chunk_serial_data", true),
    ("serial_msg", true),
    ("sync_wait_cycles", true),
    ("sync_bottleneck_cameras", true),
    ("queue_depths", true),
    ("frame_id_cross_delta", true),
    ("base_filename", false),
];

struct RowContext<'a> {
    config: &'a SidecarConfig,
    /// Segment names by tag; the row's `base_filename` is appended when new.
    names: &'a Mutex<Vec<String>>,
}

/// One `json_get` item as the aligner's [`SyncedRow`], and whether it carries
/// the diagnostics values.
fn synced_row(item: &PyValue, ctx: &RowContext<'_>) -> Result<(SyncedRow, bool), Failure> {
    let config = ctx.config;
    let serials = &config.cam_serials;
    let n = serials.len();

    // Exactly the known keys, in Python's order.
    let entries = dict(item, "row")?;
    let mut known = ROW_KEYS.iter();
    for (key, _) in entries {
        let key = key.as_str().ok_or("fixture: a row key is not a string")?;
        if !known.any(|(name, _)| *name == key) {
            return Err(format!("fixture: unexpected or misplaced row key `{key}`"));
        }
    }
    if let Some((name, _)) = ROW_KEYS
        .iter()
        .find(|(name, optional)| !optional && item.get(name).is_none())
    {
        return Err(format!("fixture: row key `{name}` is missing"));
    }

    let per_camera = |key: &str| -> Result<Vec<i64>, Failure> {
        let values = ints(field(item, key)?, key)?;
        if values.len() != n {
            return Err(format!(
                "fixture: row `{key}` does not have one value per camera"
            ));
        }
        Ok(values)
    };
    let optional = |key: &str| item.get(key).map(|_| per_camera(key)).transpose();

    // The writer takes these four from its configuration; the fixture rows
    // must agree with it, or the configuration model would hide a difference.
    if strings(field(item, "camera_serials")?, "camera_serials")? != *serials {
        return Err("fixture: a row's `camera_serials` differs from cam_serials".into());
    }
    if ints(field(item, "exposure_times")?, "exposure_times")? != config.exposure_times
        || ints(
            field(item, "frame_rates_requested")?,
            "frame_rates_requested",
        )? != config.frame_rates_requested
        || ints(field(item, "frame_rates_binning")?, "frame_rates_binning")?
            != config.frame_rates_binning
    {
        return Err("fixture: a row's exposure or frame-rate lists changed within the case".into());
    }

    let real_time = NaiveDateTime::parse_from_str(
        text(field(item, "real_times")?, "real_times")?,
        "%Y-%m-%d %H:%M:%S%.3f",
    )
    .map_err(|_| "fixture: `real_times` is not `%Y-%m-%d %H:%M:%S.mmm`".to_owned())?;

    let serial_msgs = item
        .get("serial_msg")
        .map(|value| {
            list(value, "serial_msg")?
                .iter()
                .map(|msg| match msg {
                    PyValue::List(items) if items.is_empty() => Ok(SerialMsg::EMPTY),
                    PyValue::Str(_) => msg
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .and_then(SerialMsg::new)
                        .ok_or_else(|| "fixture: a serial message does not fit SerialMsg".into()),
                    _ => Err("fixture: `serial_msg` holds neither a string nor []".to_owned()),
                })
                .collect::<Result<Vec<_>, Failure>>()
        })
        .transpose()?;

    let diagnostics = item.get("sync_wait_cycles").is_some();
    let (mut wait, mut bottleneck, mut depths, mut delta) = (0, Vec::new(), vec![0; n], vec![0; n]);
    if diagnostics {
        wait = unsigned(field(item, "sync_wait_cycles")?, "sync_wait_cycles")?;
        bottleneck = list(
            field(item, "sync_bottleneck_cameras")?,
            "sync_bottleneck_cameras",
        )?
        .iter()
        .map(|s| cam_index(s, serials, "sync_bottleneck_cameras").map(|cam| cam.0))
        .collect::<Result<_, _>>()?;
        let refs = serial_refs(serials);
        depths = ordered(field(item, "queue_depths")?, &refs, "queue_depths")?
            .into_iter()
            .map(|v| unsigned(v, "queue_depths"))
            .collect::<Result<_, _>>()?;
        delta = ordered(
            field(item, "frame_id_cross_delta")?,
            &refs,
            "frame_id_cross_delta",
        )?
        .into_iter()
        .map(|v| int(v, "frame_id_cross_delta"))
        .collect::<Result<_, _>>()?;
    } else if [
        "sync_bottleneck_cameras",
        "queue_depths",
        "frame_id_cross_delta",
    ]
    .iter()
    .any(|key| item.get(key).is_some())
    {
        return Err("fixture: a row has diagnostics values but no `sync_wait_cycles`".into());
    }

    let base = text(field(item, "base_filename")?, "base_filename")?;
    let seg_tag = {
        let mut names = ctx.names.lock();
        let index = match names.iter().position(|name| name == base) {
            Some(index) => index,
            None => {
                names.push(base.to_owned());
                names.len() - 1
            }
        };
        SegTag(index as u32)
    };

    let row = SyncedRow {
        real_time,
        local_time: datetime(field(item, "local_times")?, "local_times")?,
        timestamps: per_camera("timestamps")?,
        frame_ids: per_camera("frame_id")?,
        frame_ids_abs: optional("frame_id_abs")?,
        chunk_serial_data: optional("chunk_serial_data")?,
        serial_msgs,
        skipped: vec![false; n],
        sync_wait_cycles: wait,
        sync_bottleneck_cameras: bottleneck,
        queue_depths: depths,
        frame_id_cross_delta: delta,
        seg_tag,
    };
    Ok((row, diagnostics))
}

// ---------------------------------------------------------------------------
// The case
// ---------------------------------------------------------------------------

/// `config_metadata` keys the Python writer never reads.
const UNREAD_KEYS: [&str; 4] = [
    "acquisition_type",
    "video_segment_len",
    "exposure_times",
    "frame_rate_requested",
];

fn build_config(case: &PyValue, out_dir: &Path) -> Result<(SidecarConfig, Arc<CaseLive>), Failure> {
    let serials = strings(field(case, "cam_serials")?, "cam_serials")?;
    let n = serials.len();
    let meta = field(case, "config_metadata")?;

    // The K2 row constants come from the first row (and every row is checked
    // against them); a case without rows has nothing to write.
    let first_row = list(field(case, "events")?, "events")?
        .iter()
        .filter(|e| e.get("kind").and_then(PyValue::as_str) == Some("json_get"))
        .filter_map(|e| e.get("item"))
        .find(|item| !item.is_none());
    let row_list = |key: &str, default: i64| match first_row {
        Some(row) => ints(field(row, key)?, key),
        None => Ok(vec![default; n]),
    };

    let mut config = SidecarConfig {
        json_file: text(field(case, "json_file")?, "json_file")?.to_owned(),
        base_dir: Some(out_dir.to_owned()),
        cam_serials: serials.clone(),
        chunk_data: field(meta, "chunk_data")?.is_truthy(),
        serial_enabled: meta.get("serial_enabled").is_some_and(PyValue::is_truthy),
        camera_config_hash: match field(meta, "camera_config_hash")? {
            PyValue::None => None,
            hash => Some(text(hash, "camera_config_hash")?.to_owned()),
        },
        camera_info: decode(field(meta, "camera_info")?, "camera_info")?,
        meta_info: decode(field(meta, "meta_info")?, "meta_info")?,
        system_info: decode(field(meta, "system_info")?, "system_info")?,
        exposure_times: row_list("exposure_times", K2_EXPOSURE_TIME)?,
        frame_rates_requested: row_list("frame_rates_requested", K2_FRAME_RATE)?,
        frame_rates_binning: row_list("frame_rates_binning", K2_FRAME_RATE)?,
        ptp_offset_start: None,
        camera_temperature_start: None,
    };

    let mut live = LiveInner::default();
    let mut seen = Vec::new();
    for (key, value) in dict(meta, "config_metadata")? {
        let key = key
            .as_str()
            .ok_or("fixture: a config_metadata key is not a string")?;
        seen.push(key);
        match key {
            "meta_info" | "camera_info" | "camera_config_hash" | "system_info" | "chunk_data"
            | "serial_enabled" => {}
            "ptp_offset_start" => config.ptp_offset_start = Some(decode(value, key)?),
            "camera_temperature_start" => {
                config.camera_temperature_start = Some(decode(value, key)?);
            }
            "camera_error_counters" => live.counters = counters_by_camera(value, &serials, key)?,
            "frame_skip_events" => {
                live.skips = list(value, key)?
                    .iter()
                    .map(|e| skip_event(e, &serials))
                    .collect::<Result<_, _>>()?;
            }
            "ptp_jump_events" => {
                live.jumps = list(value, key)?
                    .iter()
                    .map(|e| jump_event(e, &serials))
                    .collect::<Result<_, _>>()?;
            }
            other => match late_key(other) {
                Some(late) => {
                    live.late.insert(late, decode(value, other)?);
                }
                None if UNREAD_KEYS.contains(&other) => {}
                None => return Err(format!("fixture: unknown config_metadata key `{other}`")),
            },
        }
    }
    // Appendix A.1: these three are in every file, so the writer does not
    // model their absence.
    for required in [
        "camera_error_counters",
        "frame_skip_events",
        "ptp_jump_events",
    ] {
        if !seen.contains(&required) {
            return Err(format!("fixture: config_metadata has no `{required}`"));
        }
    }
    Ok((
        config,
        Arc::new(CaseLive {
            serials,
            inner: Mutex::new(live),
        }),
    ))
}

fn first_difference(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()))
}

fn expected_live_config(value: &PyValue, serials: &[String]) -> Result<(u32, LiveConfig), Failure> {
    let what = "live_config";
    let present = strings(field(value, "present")?, what)?
        .iter()
        .map(|name| late_key(name).ok_or_else(|| "fixture: unknown late key".to_owned()))
        .collect::<Result<_, _>>()?;
    Ok((
        unsigned(field(value, "file_index")?, what)? as u32,
        LiveConfig {
            present,
            frame_skip_events: unsigned(field(value, "frame_skip_events")?, what)?,
            ptp_jump_events: unsigned(field(value, "ptp_jump_events")?, what)?,
            camera_error_counters: counters_by_camera(
                field(value, "camera_error_counters")?,
                serials,
                what,
            )?,
        },
    ))
}

/// Run one case directory through the Rust writer and compare everything the
/// oracle recorded: file set, bytes, SHA-256, the live view of each file
/// (K8), the records and the console text.
pub fn run_case(case_dir: &Path) -> Result<CaseReport, Failure> {
    let case = load(&case_dir.join("case.json"), "case.json")?;
    let expected = load(&case_dir.join("expected.json"), "expected.json")?;
    if text(field(&case, "schema")?, "schema")? != "mct-sidecar-case"
        || int(field(&case, "version")?, "version")? != 1
        || text(field(&expected, "schema")?, "schema")? != "mct-sidecar-expected"
        || int(field(&expected, "version")?, "version")? != 1
    {
        return Err("fixture: unsupported case or expected schema".into());
    }

    let out =
        tempfile::tempdir().map_err(|e| format!("cannot create a temp dir ({})", e.kind()))?;
    let (config, live) = build_config(&case, out.path())?;
    let serials = config.cam_serials.clone();
    let names = Arc::new(Mutex::new(vec![config.json_file.clone()]));
    let console = Arc::new(CaptureConsole::new());

    // Split the events: `after_dump` mutations are applied by the seam, the
    // rest is the writer's input in order.
    let events = list(field(&case, "events")?, "events")?;
    let mut after_dump: BTreeMap<u32, Vec<&PyValue>> = BTreeMap::new();
    let mut stream = Vec::new();
    for event in events {
        let kind = text(field(event, "kind")?, "kind")?;
        match (kind, event.get("at").and_then(PyValue::as_str)) {
            ("json_get", _) => stream.push(event),
            ("mutate", Some("before_get")) => stream.push(event),
            ("mutate", Some("after_dump")) => {
                let index = unsigned(field(event, "file_index")?, "file_index")? as u32;
                after_dump
                    .entry(index)
                    .or_default()
                    .push(field(event, "ops")?);
            }
            _ => return Err(format!("fixture: unknown event kind `{kind}`")),
        }
    }
    let sched = CaseSched {
        live: &live,
        after_dump,
        live_configs: Mutex::default(),
        record_counts: Mutex::default(),
        failure: Mutex::default(),
    };

    let lookup = {
        let names = names.clone();
        move |seg: SegTag| names.lock().get(seg.0 as usize).cloned()
    };
    let mut writer = Writer::new(
        config.clone(),
        Arc::new(lookup),
        live.clone(),
        console.clone(),
    );
    let ctx = RowContext {
        config: &config,
        names: &names,
    };
    let mut rows = 0;
    let mut ended = false;
    for event in stream {
        if ended {
            return Err("fixture: events after the end marker".into());
        }
        if text(field(event, "kind")?, "kind")? == "mutate" {
            live.mutate(field(event, "ops")?)?;
            continue;
        }
        let item = field(event, "item")?;
        if item.is_none() {
            ended = true;
            continue;
        }
        let (row, diagnostics) = synced_row(item, &ctx)?;
        rows += 1;
        if diagnostics {
            writer.push_row(&sched, &row);
        } else {
            writer.push_row_without_diagnostics(&sched, &row);
        }
    }
    if !ended {
        return Err("fixture: the case has no end marker".into());
    }
    let outcome = writer.finish(&sched);
    if let Some(failure) = sched.failure.lock().take() {
        return Err(failure);
    }

    // ----- the outcome -----
    let python_outcome = text(field(&expected, "outcome")?, "outcome")?.to_owned();
    let expected_files = list(field(&expected, "files")?, "files")?;
    let expected_records = list(field(&expected, "records")?, "records")?;
    if let Some(error) = &outcome.error {
        return Err(format!(
            "the writer failed with {}",
            error.python_exception_type()
        ));
    }
    if outcome.rows != rows as u64 || outcome.rows_discarded != 0 || outcome.truncated {
        return Err("the writer did not account for every row".into());
    }
    match python_outcome.as_str() {
        "ok" => {}
        "raises" => {
            // K37: Python's writer dies with `UnboundLocalError` and
            // `json_queue.join()` hangs. DV1: no file, no record, no error.
            let exception = text(field(&expected, "exception")?, "exception")?;
            if exception != "UnboundLocalError" || rows != 0 {
                return Err(format!(
                    "Python raises {exception} with {rows} rows: only the zero-row K37 case has a \
                     Rust expectation (DV1)"
                ));
            }
            if !expected_files.is_empty() || !expected_records.is_empty() {
                return Err("fixture: the K37 case lists files or records".into());
            }
        }
        other => return Err(format!("fixture: unknown outcome `{other}`")),
    }

    // ----- files -----
    let mut on_disk: Vec<String> = fs::read_dir(out.path())
        .map_err(|e| format!("cannot list the output dir ({})", e.kind()))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect();
    on_disk.sort();
    if on_disk.len() != expected_files.len() || outcome.files.len() != expected_files.len() {
        return Err(format!(
            "{} files written ({} on disk), the oracle wrote {}",
            outcome.files.len(),
            on_disk.len(),
            expected_files.len()
        ));
    }
    let observed_configs = sched.live_configs.lock().clone();
    let mut report = CaseReport {
        python_outcome,
        rows,
        ..CaseReport::default()
    };
    for (k, (want, got)) in expected_files.iter().zip(&outcome.files).enumerate() {
        let filename = text(field(want, "filename")?, "filename")?;
        if got.record.filename != filename {
            return Err(format!("file {k}: the file name differs"));
        }
        if !on_disk.contains(&format!("{filename}.json")) {
            return Err(format!("file {k}: not in the output directory"));
        }
        let mine =
            fs::read(&got.path).map_err(|e| format!("file {k}: unreadable ({})", e.kind()))?;
        let golden = fs::read(case_dir.join(text(field(want, "path")?, "path")?))
            .map_err(|e| format!("file {k}: golden unreadable ({})", e.kind()))?;
        if mine != golden {
            return Err(format!(
                "file {k}: bytes differ from the golden at offset {} (lengths {} and {})",
                first_difference(&mine, &golden),
                mine.len(),
                golden.len()
            ));
        }
        let digest = sha256_hex(&mine);
        if digest != text(field(want, "sha256")?, "sha256")?
            || mine.len() as u64 != unsigned(field(want, "size")?, "size")?
        {
            return Err(format!(
                "file {k}: SHA-256 or size differs from expected.json"
            ));
        }
        if got.rows as u64 != unsigned(field(want, "rows")?, "rows")? {
            return Err(format!("file {k}: row count differs"));
        }
        let live_view = expected_live_config(field(want, "live_config")?, &serials)?;
        if observed_configs.get(k) != Some(&live_view) {
            return Err(format!(
                "file {k}: the live view (K8) differs from the oracle's"
            ));
        }
        report.files += 1;
        report.bytes += mine.len() as u64;
        report.sha256.push(digest);
    }

    // ----- records -----
    if expected_records.len() != outcome.files.len() {
        return Err("the number of records differs".into());
    }
    let observed_counts = sched.record_counts.lock().clone();
    for (k, (want, got)) in expected_records.iter().zip(&outcome.files).enumerate() {
        let record = &got.record;
        if record.filename != text(field(want, "filename")?, "filename")? {
            return Err(format!("record {k}: filename differs"));
        }
        let spread = field(want, "timestamp_spread")?;
        let want_spread = match text(
            field(want, "timestamp_spread_type")?,
            "timestamp_spread_type",
        )? {
            // Python's NaN/inf branch returns the integer -1.
            "int" if int(spread, "timestamp_spread")? == -1 => None,
            "float" => Some(f64_bits(spread, "timestamp_spread")?),
            _ => return Err("fixture: unknown timestamp_spread encoding".into()),
        };
        let same_spread = match (got.timespread, want_spread) {
            (Timespread::Invalid, None) => record.timestamp_spread.to_bits() == (-1f64).to_bits(),
            (Timespread::Ms(ms), Some(bits)) => {
                ms.to_bits() == bits && record.timestamp_spread.to_bits() == bits
            }
            _ => false,
        };
        if !same_spread {
            return Err(format!(
                "record {k}: timestamp_spread differs (bits or int/float type)"
            ));
        }
        if record.recording_timestamp
            != datetime(field(want, "recording_timestamp")?, "recording_timestamp")?
        {
            return Err(format!("record {k}: recording_timestamp differs"));
        }
        if record.duration.to_bits() != f64_bits(field(want, "duration")?, "duration")? {
            return Err(format!("record {k}: duration bits differ"));
        }
        let skip_count = int(field(want, "frame_skip_count")?, "frame_skip_count")?;
        if record.frame_skip_count != skip_count
            || observed_counts.get(k).map(|(_, c)| c.frame_skip_events) != Some(skip_count as u64)
        {
            return Err(format!("record {k}: frame_skip_count differs"));
        }
    }

    // ----- console -----
    let stdout = console.stdout();
    if sha256_hex(stdout.as_bytes()) != text(field(&expected, "stdout_sha256")?, "stdout_sha256")? {
        return Err("the console text differs from the oracle's stdout".into());
    }
    let stdout_file = case_dir.join("stdout.txt");
    if stdout_file.exists() && fs::read(&stdout_file).ok().as_deref() != Some(stdout.as_bytes()) {
        return Err("the console text differs from stdout.txt".into());
    }

    Ok(report)
}
