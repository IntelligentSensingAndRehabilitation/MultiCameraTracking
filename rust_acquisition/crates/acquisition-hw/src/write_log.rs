//! The Rust write log (`rs_engine --write-log`): every policy-relevant action
//! of the `spinnaker` wrapper, as JSON lines in the format
//! `harness/write_log_diff.py` reads (H1's primary criterion).
//!
//! One object per line, mirroring `spinnaker::system::WrapperEvent` in the
//! form `hwprobe` uses, plus the phase:
//!
//! ```json
//! {"seq": 12, "op": "write", "kind": "camera", "serial": "24000001",
//!  "target": "ExposureTime", "value": 15000.0, "phase": "configure"}
//! ```
//!
//! The lines of the file also carry `"t_ns"`, the host `CLOCK_MONOTONIC` time of the report (the
//! clock of the Python log's `t_ns`); it is not compared.
//!
//! `op` is `discover`, `update_cameras`, `init`, `write`, `execute` or
//! `denied`, plus the stream markers `begin_acquisition` / `end_acquisition`
//! that the gated camera adds (`write_log_diff.markers`). The H1 phases are
//! `configure`, `start` and `run`; everything `rs_engine` does around the
//! engine (the restore, a status read) is logged under another phase and is
//! therefore not compared with Python.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::{json, Value};
use spin_api::{discovery, DiscoverScope, NodeMapKind, NodeValue};
use spinnaker::system::{EventSink, WrapperEvent};

/// A [`NodeValue`] as a JSON value (a non-finite float as its text).
pub fn value_json(value: &NodeValue) -> Value {
    match value {
        NodeValue::Int(v) => json!(v),
        NodeValue::Float(v) if v.is_finite() => json!(v),
        NodeValue::Float(v) => json!(v.to_string()),
        NodeValue::Bool(v) => json!(v),
        NodeValue::Str(v) => json!(v),
    }
}

/// One line of the write log.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// Position in the log, from 0.
    pub seq: usize,
    /// See the module docs.
    pub op: &'static str,
    /// The nodemap kind the event is filed under.
    pub kind: NodeMapKind,
    /// The owning camera, for camera-owned nodemaps and markers.
    pub serial: Option<String>,
    /// Node name, discovery descriptor or refused target.
    pub target: String,
    /// The value written; the refused operation for `denied`.
    pub value: Option<Value>,
    /// The phase that was current when the event was reported.
    pub phase: String,
}

impl Entry {
    /// The JSON line of this entry (without the newline).
    pub fn to_json(&self) -> Value {
        let mut object = json!({
            "seq": self.seq,
            "op": self.op,
            "kind": self.kind.as_str(),
            "serial": self.serial,
            "target": self.target,
            "phase": self.phase,
        });
        if let (Some(value), Some(map)) = (&self.value, object.as_object_mut()) {
            map.insert("value".to_owned(), value.clone());
        }
        object
    }
}

/// Host `CLOCK_MONOTONIC` in nanoseconds: the clock of `time.monotonic_ns()`, which stamps the
/// Python write log (`pyspin_guard`), so the two logs of one host can be laid on one time axis.
fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid, writable timespec and CLOCK_MONOTONIC is a clock every Linux has.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    u64::try_from(ts.tv_sec).unwrap_or(0) * 1_000_000_000 + u64::try_from(ts.tv_nsec).unwrap_or(0)
}

/// The line of `entry` in the file: [`Entry::to_json`] plus `t_ns`, the host monotonic time at which
/// the event was reported. `t_ns` is in the file only (not part of [`Entry`], so in-memory logs still
/// compare equal) and `write_log_diff` does not read it. It exists to time the start sequence
/// (`TimestampLatch` .. `ActionCommand` .. the first `GevIEEE1588DataSetLatch`) against Python's
/// (hardware H3, 2026-12-09: a ~58 ns lower `ptp_offset_start` on `cams[0]` in the Rust arms could not
/// be explained without it).
fn file_line(entry: &Entry, t_ns: u64) -> Value {
    let mut line = entry.to_json();
    if let Some(map) = line.as_object_mut() {
        map.insert("t_ns".to_owned(), json!(t_ns));
    }
    line
}

struct Inner {
    entries: Vec<Entry>,
    phase: String,
    /// The phase that follows the next `ActionCommand` execute.
    after_action: Option<String>,
    file: Option<BufWriter<File>>,
    /// The first error of the file, kept for the report.
    io_error: Option<String>,
}

/// The write log of one process: in memory, and optionally appended to a
/// JSONL file line by line (flushed per line, so an aborted run keeps it).
pub struct WriteLog {
    inner: Mutex<Inner>,
}

impl std::fmt::Debug for WriteLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock();
        f.debug_struct("WriteLog")
            .field("entries", &inner.entries.len())
            .field("phase", &inner.phase)
            .finish_non_exhaustive()
    }
}

impl WriteLog {
    fn with_file(file: Option<BufWriter<File>>) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                entries: Vec::new(),
                phase: "construct".to_owned(),
                after_action: None,
                file,
                io_error: None,
            }),
        })
    }

    /// A log kept in memory only.
    pub fn in_memory() -> Arc<Self> {
        Self::with_file(None)
    }

    /// A log that is also written to `path` (created or truncated).
    ///
    /// # Errors
    ///
    /// The error of creating the file.
    pub fn to_file(path: &Path) -> std::io::Result<Arc<Self>> {
        Ok(Self::with_file(Some(BufWriter::new(File::create(path)?))))
    }

    /// Label this thread's following entries with `phase`, whatever the global phase is, until the
    /// returned guard is dropped. Used for per-camera restores, which run concurrently: a global phase
    /// switch by one camera's restore must not relabel another camera's restore writes (hardware H1,
    /// 2026-12-09: the second camera's last selector restores were logged under "close").
    pub fn thread_phase(&self, phase: &str) -> ThreadPhaseGuard {
        let previous = THREAD_PHASE.with(|p| p.borrow_mut().replace(phase.to_owned()));
        ThreadPhaseGuard { previous }
    }

    /// Set the phase of the following entries and return the previous one.
    pub fn set_phase(&self, phase: &str) -> String {
        std::mem::replace(&mut self.inner.lock().phase, phase.to_owned())
    }

    /// Set the phase and, with `after_action`, the phase that replaces it
    /// once the next `ActionCommand` has been executed: `start` ends with the
    /// scheduled action command and `run` follows, as in
    /// `harness/run_python_engine.py`.
    pub fn set_phase_then(&self, phase: &str, after_action: Option<&str>) {
        let mut inner = self.inner.lock();
        inner.phase = phase.to_owned();
        inner.after_action = after_action.map(str::to_owned);
    }

    /// The current phase.
    pub fn phase(&self) -> String {
        self.inner.lock().phase.clone()
    }

    fn push(
        &self,
        op: &'static str,
        kind: NodeMapKind,
        serial: Option<String>,
        target: String,
        value: Option<Value>,
    ) {
        let mut inner = self.inner.lock();
        let phase = THREAD_PHASE.with(|p| p.borrow().clone()).unwrap_or_else(|| inner.phase.clone());
        let entry = Entry { seq: inner.entries.len(), op, kind, serial, target, value, phase };
        if let Some(file) = inner.file.as_mut() {
            let written = writeln!(file, "{}", file_line(&entry, monotonic_ns())).and_then(|()| file.flush());
            if let Err(error) = written {
                inner.io_error.get_or_insert_with(|| error.to_string());
                inner.file = None;
            }
        }
        inner.entries.push(entry);
    }

    /// Append one wrapper event.
    pub fn record(&self, event: &WrapperEvent) {
        match event {
            WrapperEvent::Discover(discover) => {
                let kind = match discover.scope {
                    DiscoverScope::System => NodeMapKind::SystemTl,
                    DiscoverScope::Interface => NodeMapKind::IfaceTl,
                };
                self.push("discover", kind, None, discovery::event_text(*discover), None);
            }
            WrapperEvent::UpdateCameras => {
                self.push("update_cameras", NodeMapKind::IfaceTl, None, "UpdateCameras".to_owned(), None);
            }
            WrapperEvent::Init { serial } => {
                self.push("init", NodeMapKind::Camera, serial.clone(), "Init".to_owned(), None);
            }
            WrapperEvent::Write { kind, serial, node, value } => {
                self.push("write", *kind, serial.clone(), node.clone(), Some(value_json(value)));
            }
            WrapperEvent::Execute { kind, serial, node } => {
                self.push("execute", *kind, serial.clone(), node.clone(), None);
                if node == "ActionCommand" {
                    let mut inner = self.inner.lock();
                    if let Some(next) = inner.after_action.take() {
                        inner.phase = next;
                    }
                }
            }
            WrapperEvent::Denied { op, kind, serial, target } => {
                self.push("denied", *kind, serial.clone(), target.clone(), Some(json!(op.as_str())));
            }
        }
    }

    /// Append a stream marker (`begin_acquisition` / `end_acquisition`).
    pub fn marker(&self, op: &'static str, serial: &str) {
        self.push(op, NodeMapKind::Camera, Some(serial.to_owned()), op.to_owned(), None);
    }

    /// The sink to hand to `System::open_with`.
    pub fn sink(self: &Arc<Self>) -> EventSink {
        let log = Arc::clone(self);
        Arc::new(move |event| log.record(event))
    }

    /// Every entry so far, in order.
    pub fn entries(&self) -> Vec<Entry> {
        self.inner.lock().entries.clone()
    }

    /// The number of entries with this `op`.
    pub fn count(&self, op: &str) -> usize {
        self.inner.lock().entries.iter().filter(|e| e.op == op).count()
    }

    /// The error that ended the file output, if any.
    pub fn io_error(&self) -> Option<String> {
        self.inner.lock().io_error.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spin_api::{Discover, PolicyOp};

    #[test]
    fn entries_follow_the_write_log_diff_contract() {
        let log = WriteLog::in_memory();
        log.record(&WrapperEvent::Discover(Discover::PYSPIN_SYSTEM));
        log.set_phase("configure");
        log.record(&WrapperEvent::Init { serial: Some("1".into()) });
        log.record(&WrapperEvent::Write {
            kind: NodeMapKind::Camera,
            serial: Some("1".into()),
            node: "ExposureTime".into(),
            value: NodeValue::Float(15000.0),
        });
        log.record(&WrapperEvent::Execute {
            kind: NodeMapKind::IfaceTl,
            serial: None,
            node: "ActionCommand".into(),
        });
        log.record(&WrapperEvent::Denied {
            op: PolicyOp::Execute,
            kind: NodeMapKind::Camera,
            serial: Some("1".into()),
            target: "DeviceReset".into(),
        });
        assert_eq!(log.set_phase("run"), "configure");
        log.marker("begin_acquisition", "1");
        log.set_phase_then("start", Some("run"));
        let action = WrapperEvent::Execute {
            kind: NodeMapKind::IfaceTl,
            serial: None,
            node: "ActionCommand".into(),
        };
        log.record(&action);
        assert_eq!(log.phase(), "run", "the action command ends the start phase");
        log.record(&action);
        assert_eq!(log.entries()[6].phase, "start");
        assert_eq!(log.entries()[7].phase, "run");

        let lines: Vec<Value> = log.entries().iter().map(Entry::to_json).collect();
        assert_eq!(lines[0]["op"], "discover");
        assert_eq!(lines[0]["kind"], "system_tl");
        assert_eq!(lines[0]["phase"], "construct");
        assert!(lines[0].get("value").is_none());
        assert_eq!(
            lines[2],
            json!({"seq": 2, "op": "write", "kind": "camera", "serial": "1",
                   "target": "ExposureTime", "value": 15000.0, "phase": "configure"})
        );
        assert_eq!(lines[3]["serial"], Value::Null);
        assert_eq!(lines[3]["kind"], "iface_tl");
        assert_eq!(lines[4]["value"], "execute");
        assert_eq!(lines[5]["op"], "begin_acquisition");
        assert_eq!(lines[5]["phase"], "run");
        assert_eq!(log.count("write"), 1);
    }

    #[test]
    fn the_file_holds_one_json_object_per_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rust_write_log.jsonl");
        let log = WriteLog::to_file(&path).unwrap();
        log.record(&WrapperEvent::UpdateCameras);
        log.record(&WrapperEvent::Write {
            kind: NodeMapKind::Camera,
            serial: Some("7".into()),
            node: "Gain".into(),
            value: NodeValue::Float(f64::NAN),
        });
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["op"], "update_cameras");
        assert_eq!(lines[1]["value"], "NaN");
        // The file lines carry the host monotonic time; the entries themselves do not.
        let (t0, t1) = (lines[0]["t_ns"].as_u64().unwrap(), lines[1]["t_ns"].as_u64().unwrap());
        assert!(t0 > 0 && t1 >= t0);
        assert!(log.entries()[0].to_json().get("t_ns").is_none());
        assert!(log.io_error().is_none());
    }
}

thread_local! {
    static THREAD_PHASE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Restores the thread's previous phase label when dropped (see [`WriteLog::thread_phase`]).
#[must_use]
pub struct ThreadPhaseGuard {
    previous: Option<String>,
}

impl Drop for ThreadPhaseGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        THREAD_PHASE.with(|p| *p.borrow_mut() = previous);
    }
}

#[cfg(test)]
mod thread_phase_tests {
    use super::*;

    #[test]
    fn a_thread_phase_survives_a_global_switch_from_another_thread() {
        let log = WriteLog::in_memory();
        log.set_phase("close");
        let (tx, rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let worker = {
            let log = std::sync::Arc::clone(&log);
            std::thread::spawn(move || {
                let _guard = log.thread_phase("restore");
                tx.send(()).unwrap();
                go_rx.recv().unwrap();
                log.push("write", NodeMapKind::Camera, Some("2".into()), "LineSelector".into(), None);
            })
        };
        rx.recv().unwrap();
        log.set_phase("close"); // another camera's restore finished and switched the global phase
        go_tx.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(log.entries().last().unwrap().phase, "restore");
        log.push("write", NodeMapKind::Camera, Some("1".into()), "X".into(), None);
        assert_eq!(log.entries().last().unwrap().phase, "close");
    }
}
