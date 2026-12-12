//! [`SystemMonitor`]: the background sampler of `system_monitor.py`.
//!
//! Three layers, from pure to threaded:
//!
//! * [`Sampler`] holds the delta baselines and builds one [`Snapshot`]
//!   (`SystemMonitor._take_snapshot`).
//! * [`run_loop`] is `SystemMonitor._loop`: one baseline read, then a snapshot
//!   after every full interval until the stop event is set.
//! * [`SystemMonitor`] runs the loop on a thread (`start`/`stop`/
//!   `get_snapshots`/`get_latest_snapshot`).
//!
//! An error from a sampling function ends the loop, as the uncaught exception
//! ends the Python thread: the snapshots taken so far stay available and no
//! further ones are taken (plan §7.9, K13).
//!
//! The supporting modules live here because the crate root is frozen:
//! [`fs`] (injectable filesystem), [`clock`] (injectable time), [`pyint`]
//! (Python `int`), [`pytext`] (Python `str`/`read_text` rules) and [`error`].

pub mod clock;
pub mod error;
pub mod fs;
pub mod pyint;
pub mod pytext;

use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use crate::cpu::{self, CpuTicks, CpuUtilization};
use crate::disk::{self, DiskSectors};
use crate::nic::{self, NicStats};

pub use clock::{HostClock, MonitorClock, StopEvent};
pub use error::SysmonError;
pub use fs::{Fs, RealFs};
pub use pyint::PyInt;

/// The interval the engine uses (`interval_s=10.0`).
pub const DEFAULT_INTERVAL_S: f64 = 10.0;

/// The constructor arguments of the Python `SystemMonitor`.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorConfig {
    /// The interface whose counters are read (see [`crate::detect`]).
    pub interface: String,
    /// The block device for the `disk` key; `None` or empty disables it. The
    /// backend never sets it.
    pub disk_device: Option<String>,
    /// Seconds between snapshots.
    pub interval_s: f64,
    /// Default `/sys/class/net`.
    pub sysfs_root: PathBuf,
    /// Default `/proc/stat`.
    pub proc_stat: PathBuf,
    /// Default `/proc/diskstats`.
    pub proc_diskstats: PathBuf,
}

impl MonitorConfig {
    /// The configuration the engine uses: `SystemMonitor(interface=iface,
    /// disk_device=None, interval_s=10.0)` on the host's sysfs and procfs.
    pub fn new(interface: impl Into<String>) -> Self {
        Self {
            interface: interface.into(),
            disk_device: None,
            interval_s: DEFAULT_INTERVAL_S,
            sysfs_root: nic::DEFAULT_SYSFS_ROOT.into(),
            proc_stat: cpu::DEFAULT_PROC_STAT.into(),
            proc_diskstats: disk::DEFAULT_PROC_DISKSTATS.into(),
        }
    }

    /// Python's `if self.disk_device:`.
    fn disk_device(&self) -> Option<&str> {
        self.disk_device
            .as_deref()
            .filter(|device| !device.is_empty())
    }
}

/// One element of the sidecar's `system_snapshots`.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    /// `time.monotonic()` when the snapshot was started: absolute
    /// `CLOCK_MONOTONIC` seconds, not relative to anything.
    pub wall_clock: f64,
    /// Present when at least one stat file was readable.
    pub nic: Option<NicStats>,
    /// Present when `/proc/stat` gave at least one counter and a baseline
    /// exists; with [`run_loop`] that includes the first snapshot.
    pub cpu: Option<CpuUtilization>,
    /// Present when a disk device is monitored and found. The inner `None` is
    /// Python's empty dict: the device was found now but not at the previous
    /// reading.
    pub disk: Option<Option<DiskSectors>>,
}

/// A JSON-shaped view of a snapshot that keeps Python's types and key order.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A Python `float`.
    Float(f64),
    /// A Python `int`.
    Int(PyInt),
    /// A Python `dict`, in insertion order.
    Dict(Vec<(&'static str, Value)>),
}

impl Snapshot {
    /// The snapshot as the dict Python builds, key for key and in the same
    /// order: `wall_clock`, then `nic`, `cpu` and `disk` when present.
    ///
    /// This is the single definition of the snapshot's wire shape. The crate
    /// formats no floats itself: the sidecar writer renders the tree with
    /// Python's `repr` rules (`pycompat::pyjson`).
    pub fn to_value(&self) -> Value {
        let mut items = vec![("wall_clock", Value::Float(self.wall_clock))];
        if let Some(nic) = &self.nic {
            items.push((
                "nic",
                Value::Dict(
                    nic.iter()
                        .map(|(k, v)| (k, Value::Int(v.clone())))
                        .collect(),
                ),
            ));
        }
        if let Some(cpu) = &self.cpu {
            items.push((
                "cpu",
                Value::Dict(vec![
                    ("cpu_percent", Value::Float(cpu.cpu_percent)),
                    ("iowait_percent", Value::Float(cpu.iowait_percent)),
                ]),
            ));
        }
        if let Some(disk) = &self.disk {
            let fields = disk.iter().flat_map(|sectors| {
                [
                    ("read_sectors", Value::Int(sectors.read_sectors.clone())),
                    ("write_sectors", Value::Int(sectors.write_sectors.clone())),
                ]
            });
            items.push(("disk", Value::Dict(fields.collect())));
        }
        Value::Dict(items)
    }
}

/// The state of `SystemMonitor._take_snapshot`: the configuration and the
/// previous CPU and disk readings.
pub struct Sampler {
    config: MonitorConfig,
    fs: Arc<dyn Fs>,
    /// `_prev_cpu`: `None` until the first read.
    prev_cpu: Option<CpuTicks>,
    /// `_prev_disk`: `None` until the first read; `Some(None)` is `{}`.
    prev_disk: Option<Option<DiskSectors>>,
}

impl Sampler {
    /// A sampler without baselines.
    pub fn new(config: MonitorConfig, fs: Arc<dyn Fs>) -> Self {
        Self {
            config,
            fs,
            prev_cpu: None,
            prev_disk: None,
        }
    }

    /// The configuration.
    pub fn config(&self) -> &MonitorConfig {
        &self.config
    }

    /// The first lines of `_loop`: reads the CPU (and disk) baselines, so that
    /// the first snapshot already has `cpu`.
    pub fn read_baseline(&mut self) -> Result<(), SysmonError> {
        self.prev_cpu = Some(cpu::read_cpu_ticks(&*self.fs, &self.config.proc_stat)?);
        if let Some(device) = self.config.disk_device() {
            self.prev_disk = Some(disk::read_diskstats(
                &*self.fs,
                device,
                &self.config.proc_diskstats,
            )?);
        }
        Ok(())
    }

    /// `_take_snapshot`, with `wall_clock` being the `time.monotonic()` value
    /// read just before. The readings happen in Python's order (NIC, CPU,
    /// disk), and a baseline is replaced as soon as its own reading succeeded.
    pub fn take_snapshot(&mut self, wall_clock: f64) -> Result<Snapshot, SysmonError> {
        let fs = &*self.fs;
        let mut snapshot = Snapshot {
            wall_clock,
            nic: None,
            cpu: None,
            disk: None,
        };

        let nic = nic::read_nic_stats(fs, &self.config.interface, &self.config.sysfs_root)?;
        if !nic.is_empty() {
            snapshot.nic = Some(nic);
        }

        let curr_cpu = cpu::read_cpu_ticks(fs, &self.config.proc_stat)?;
        if let (false, Some(prev)) = (curr_cpu.is_empty(), &self.prev_cpu) {
            snapshot.cpu = Some(cpu::compute_cpu_utilization(prev, &curr_cpu)?);
        }
        self.prev_cpu = Some(curr_cpu);

        if let Some(device) = self.config.disk_device() {
            let curr_disk = disk::read_diskstats(fs, device, &self.config.proc_diskstats)?;
            if let (Some(curr), Some(prev)) = (&curr_disk, &self.prev_disk) {
                snapshot.disk = Some(disk::compute_disk_delta(prev.as_ref(), Some(curr)));
            }
            self.prev_disk = Some(curr_disk);
        }

        Ok(snapshot)
    }
}

/// `SystemMonitor._loop`.
///
/// Reads the baselines, then repeats: wait `interval_s` on `clock`; if the stop
/// event was set, return; otherwise read `clock.monotonic()`, take a snapshot
/// and hand it to `on_snapshot`. Each wait starts when the previous snapshot is
/// finished, so the period is the interval plus the sampling time, as in
/// Python. The number of snapshots is the number of intervals that elapsed in
/// full before `stop`.
///
/// Returns the error that ended the loop early, if any. A failed baseline read
/// returns before the first wait.
pub fn run_loop(
    sampler: &mut Sampler,
    clock: &dyn MonitorClock,
    stop: &StopEvent,
    mut on_snapshot: impl FnMut(Snapshot),
) -> Result<(), SysmonError> {
    sampler.read_baseline()?;
    let interval_s = sampler.config.interval_s;
    while !clock.wait(stop, interval_s) {
        let wall_clock = clock.monotonic();
        on_snapshot(sampler.take_snapshot(wall_clock)?);
    }
    Ok(())
}

/// Why a monitor thread ended before `stop()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorFailure {
    /// The Python exception class the reference thread would have died with.
    pub python_exception: &'static str,
    /// The error text.
    pub message: String,
}

#[derive(Default)]
struct RunState {
    snapshots: Mutex<Vec<Snapshot>>,
    failure: Mutex<Option<MonitorFailure>>,
    stop: StopEvent,
    finished: Mutex<bool>,
    finished_changed: Condvar,
}

/// Background thread that samples system metrics at a fixed interval.
///
/// Start and stop it around a recording; the snapshots accumulate in memory
/// and are read with [`SystemMonitor::snapshots`] after stopping.
pub struct SystemMonitor {
    config: MonitorConfig,
    fs: Arc<dyn Fs>,
    clock: Arc<dyn MonitorClock>,
    /// The state of the current or last run; replaced by `start()`.
    run: Arc<RunState>,
    thread: Option<JoinHandle<()>>,
}

impl SystemMonitor {
    /// A stopped monitor on the host filesystem.
    pub fn new(config: MonitorConfig, clock: Arc<dyn MonitorClock>) -> Self {
        Self::with_fs(config, Arc::new(RealFs), clock)
    }

    /// A stopped monitor on an injected filesystem.
    pub fn with_fs(config: MonitorConfig, fs: Arc<dyn Fs>, clock: Arc<dyn MonitorClock>) -> Self {
        Self {
            config,
            fs,
            clock,
            run: Arc::default(),
            thread: None,
        }
    }

    /// The configuration.
    pub fn config(&self) -> &MonitorConfig {
        &self.config
    }

    /// Starts the thread (named `system_monitor`); does nothing if it is
    /// already started. Snapshots and the failure of an earlier run are
    /// discarded.
    ///
    /// Unlike Python, every run has its own snapshot list and stop event, so a
    /// thread that outlived the `stop()` timeout can neither add to the next
    /// run's snapshots nor be revived by it.
    pub fn start(&mut self) -> std::io::Result<()> {
        if self.thread.is_some() {
            return Ok(());
        }
        let run = Arc::new(RunState::default());
        let mut sampler = Sampler::new(self.config.clone(), Arc::clone(&self.fs));
        let clock = Arc::clone(&self.clock);
        let state = Arc::clone(&run);
        let thread = std::thread::Builder::new()
            .name("system_monitor".into())
            .spawn(move || {
                let result = run_loop(&mut sampler, &*clock, &state.stop, |snapshot| {
                    state.snapshots.lock().push(snapshot)
                });
                if let Err(err) = result {
                    // Python prints the traceback of the dying thread to stderr.
                    tracing::error!(
                        exception = err.python_exception(),
                        interface = %sampler.config.interface,
                        "system monitor stopped sampling: {err}"
                    );
                    *state.failure.lock() = Some(MonitorFailure {
                        python_exception: err.python_exception(),
                        message: err.to_string(),
                    });
                }
                *state.finished.lock() = true;
                state.finished_changed.notify_all();
            })?;
        self.run = run;
        self.thread = Some(thread);
        Ok(())
    }

    /// Sets the stop event and waits up to `interval_s + 2` seconds for the
    /// thread, as Python's `join(timeout=...)` does; does nothing if the
    /// monitor is not started. The wait normally ends at once: the thread only
    /// outlives it when a read of sysfs or procfs blocks, and it is then left
    /// behind (Python's thread is a daemon).
    pub fn stop(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
        self.run.stop.set();
        let timeout =
            Duration::try_from_secs_f64(self.config.interval_s + 2.0).unwrap_or(Duration::ZERO);
        let finished = {
            let mut finished = self.run.finished.lock();
            let _ = self
                .run
                .finished_changed
                .wait_while_for(&mut finished, |done| !*done, timeout);
            *finished
        };
        if finished {
            // The closure has run to its last statement; this cannot block.
            if thread.join().is_err() {
                tracing::error!("system monitor thread panicked");
            }
        } else {
            tracing::warn!(
                "system monitor thread did not stop within {timeout:?}; leaving it behind"
            );
        }
    }

    /// True between `start()` and `stop()`, whether or not the thread is still
    /// sampling.
    pub fn is_started(&self) -> bool {
        self.thread.is_some()
    }

    /// `get_snapshots()`: a copy of the snapshots of the current or last run.
    pub fn snapshots(&self) -> Vec<Snapshot> {
        self.run.snapshots.lock().clone()
    }

    /// `get_latest_snapshot()`.
    pub fn latest_snapshot(&self) -> Option<Snapshot> {
        self.run.snapshots.lock().last().cloned()
    }

    /// Why the thread of the current or last run stopped sampling on its own,
    /// if it did. Python has no such accessor (the exception only reaches
    /// stderr); the snapshots are unaffected by it.
    pub fn failure(&self) -> Option<MonitorFailure> {
        self.run.failure.lock().clone()
    }
}

impl Drop for SystemMonitor {
    /// Releases the thread without waiting for it.
    fn drop(&mut self) {
        self.run.stop.set();
    }
}
