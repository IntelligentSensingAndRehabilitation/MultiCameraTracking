//! `SystemMonitor` as a thread: the 10 s cadence on an injected clock,
//! `start`/`stop` semantics, and what remains after the thread dies.
//!
//! Nothing here sleeps for the cadence: time is a [`VirtualClock`] the test
//! advances. All files are scripted trees; the host's `/sys` and `/proc` are
//! not read.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use sysmon::monitor::fs::{MemFs, MemNode};
use sysmon::monitor::{
    HostClock, MonitorClock, MonitorConfig, StopEvent, SystemMonitor, DEFAULT_INTERVAL_S,
};

#[derive(Default)]
struct VirtualState {
    now: f64,
    /// Every `wait` timeout, in call order.
    waits: Vec<f64>,
}

/// A clock whose time only moves when the test says so.
struct VirtualClock {
    state: Mutex<VirtualState>,
    changed: Condvar,
}

impl VirtualClock {
    fn new(now: f64) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(VirtualState {
                now,
                waits: Vec::new(),
            }),
            changed: Condvar::new(),
        })
    }

    fn advance(&self, seconds: f64) {
        self.state.lock().now += seconds;
        self.changed.notify_all();
    }

    /// Blocks until the monitor thread has called `wait` `count` times, i.e.
    /// until it is parked in its `count`-th wait and everything before it
    /// (baseline read, earlier snapshots) is done.
    fn until_waits(&self, count: usize) {
        let mut state = self.state.lock();
        let timed_out = self.changed.wait_while_for(
            &mut state,
            |s| s.waits.len() < count,
            Duration::from_secs(30),
        );
        assert!(
            !timed_out.timed_out(),
            "the monitor never reached wait #{count} (it made {})",
            state.waits.len()
        );
    }

    fn waits(&self) -> Vec<f64> {
        self.state.lock().waits.clone()
    }
}

impl MonitorClock for VirtualClock {
    fn monotonic(&self) -> f64 {
        self.state.lock().now
    }

    fn wait(&self, stop: &StopEvent, timeout_s: f64) -> bool {
        let mut state = self.state.lock();
        let deadline = state.now + timeout_s;
        state.waits.push(timeout_s);
        self.changed.notify_all();
        loop {
            if stop.is_set() {
                return true;
            }
            if state.now >= deadline {
                return false;
            }
            // The stop event has its own condition variable, so poll it.
            self.changed.wait_for(&mut state, Duration::from_millis(2));
        }
    }
}

const STATS: &str = "/sys/class/net/enp6s0/statistics";

fn fixture_tree() -> Arc<MemFs> {
    let fs = MemFs::default();
    fs.set(
        "/sys/class/net/enp6s0/operstate",
        Some(MemNode::file("up\n")),
    );
    for (field, value) in [
        ("rx_dropped", "0\n"),
        ("rx_errors", "0\n"),
        ("rx_packets", "100\n"),
        ("tx_packets", "7\n"),
    ] {
        fs.set(format!("{STATS}/{field}"), Some(MemNode::file(value)));
    }
    fs.set("/proc/stat", Some(MemNode::file(&stat(100, 900, 0))));
    Arc::new(fs)
}

fn stat(user: u64, idle: u64, iowait: u64) -> String {
    format!("cpu  {user} 0 0 {idle} {iowait} 0 0 0 0 0\ncpu0 1 1 1 1 1 0 0 0 0 0\n")
}

fn monitor(fs: &Arc<MemFs>, clock: &Arc<VirtualClock>) -> SystemMonitor {
    let config = MonitorConfig::new("enp6s0");
    assert_eq!(config.interval_s, 10.0);
    assert_eq!(DEFAULT_INTERVAL_S, 10.0);
    SystemMonitor::with_fs(config, fs.clone(), clock.clone())
}

#[test]
fn ten_second_cadence_on_an_injected_clock() {
    let fs = fixture_tree();
    let clock = VirtualClock::new(1000.0);
    let mut monitor = monitor(&fs, &clock);
    monitor.start().unwrap();
    clock.until_waits(1); // baseline read done, first Event.wait(10.0) in progress
    assert!(monitor.snapshots().is_empty());
    assert!(monitor.latest_snapshot().is_none());

    // 9.5 s: not a full interval, nothing is sampled.
    fs.set("/proc/stat", Some(MemNode::file(&stat(150, 950, 0))));
    clock.advance(9.5);
    std::thread::sleep(Duration::from_millis(30));
    assert!(monitor.snapshots().is_empty());
    assert_eq!(clock.waits(), [10.0]);

    // 10 s: snapshot[0], with `cpu` against the baseline and the absolute clock.
    clock.advance(0.5);
    clock.until_waits(2);
    let snapshots = monitor.snapshots();
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].wall_clock, 1010.0);
    let cpu = snapshots[0].cpu.expect("cpu on snapshot[0]");
    assert_eq!((cpu.cpu_percent, cpu.iowait_percent), (50.0, 0.0));
    let nic = snapshots[0].nic.as_ref().expect("nic");
    let fields: Vec<(&str, u64)> = nic.iter().map(|(k, v)| (k, v.to_u64().unwrap())).collect();
    assert_eq!(
        fields,
        [
            ("rx_dropped", 0),
            ("rx_errors", 0),
            ("rx_packets", 100),
            ("tx_packets", 7)
        ]
    );

    // Each wait starts after the previous snapshot: a 25 s jump is one elapsed
    // interval (one snapshot, taken at the time it is noticed), not two.
    fs.set(format!("{STATS}/rx_dropped"), Some(MemNode::file("3\n")));
    clock.advance(25.0);
    clock.until_waits(3);
    assert_eq!(monitor.snapshots().len(), 2);
    assert_eq!(monitor.latest_snapshot().unwrap().wall_clock, 1035.0);
    assert_eq!(
        monitor
            .latest_snapshot()
            .unwrap()
            .nic
            .unwrap()
            .get("rx_dropped")
            .unwrap()
            .to_u64(),
        Some(3)
    );

    // Three more full intervals, one snapshot each, 10 s apart.
    for expected in [1045.0, 1055.0, 1065.0] {
        clock.advance(10.0);
        clock.until_waits(monitor.snapshots().len() + 2);
        assert_eq!(monitor.latest_snapshot().unwrap().wall_clock, expected);
    }
    assert_eq!(monitor.snapshots().len(), 5);

    // stop() in the middle of an interval: no partial-interval snapshot.
    clock.advance(9.0);
    monitor.stop();
    assert!(!monitor.is_started());
    assert_eq!(monitor.snapshots().len(), 5);
    assert_eq!(monitor.failure(), None);
    assert_eq!(clock.waits(), [10.0; 6]);
    assert_eq!(monitor.config().interface, "enp6s0");
}

#[test]
fn permission_error_kills_the_thread_and_keeps_the_snapshots() {
    let fs = fixture_tree();
    let clock = VirtualClock::new(50.0);
    let mut monitor = monitor(&fs, &clock);
    monitor.start().unwrap();
    clock.until_waits(1);
    clock.advance(10.0);
    clock.until_waits(2);
    assert_eq!(monitor.snapshots().len(), 1);

    // A value of `abc` is skipped (ValueError): sampling continues.
    fs.set(format!("{STATS}/rx_errors"), Some(MemNode::file("abc\n")));
    clock.advance(10.0);
    clock.until_waits(3);
    assert_eq!(monitor.snapshots().len(), 2);
    assert!(monitor
        .latest_snapshot()
        .unwrap()
        .nic
        .unwrap()
        .get("rx_errors")
        .is_none());
    assert_eq!(monitor.failure(), None);

    // EACCES on a stat file propagates: the thread dies during snapshot 3.
    fs.set(
        format!("{STATS}/rx_packets"),
        Some(MemNode::permission_error()),
    );
    clock.advance(10.0);
    for _ in 0..3000 {
        if monitor.failure().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let failure = monitor
        .failure()
        .expect("the monitor thread should have died");
    assert_eq!(failure.python_exception, "PermissionError");
    assert!(
        failure.message.contains("rx_packets"),
        "{}",
        failure.message
    );

    // No further snapshots, even after the file is readable again.
    fs.set(format!("{STATS}/rx_packets"), Some(MemNode::file("5\n")));
    clock.advance(100.0);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(monitor.snapshots().len(), 2);
    assert_eq!(clock.waits().len(), 3);

    // stop() and get_snapshots() still work on the dead thread.
    monitor.stop();
    assert_eq!(monitor.snapshots().len(), 2);
    assert_eq!(monitor.latest_snapshot().unwrap().wall_clock, 70.0);
}

#[test]
fn unreadable_proc_stat_at_start_gives_no_snapshots() {
    let fs = fixture_tree();
    fs.set("/proc/stat", None);
    let clock = VirtualClock::new(0.0);
    let mut monitor = monitor(&fs, &clock);
    monitor.start().unwrap();
    monitor.stop(); // joins the already dead thread
    assert_eq!(
        monitor
            .failure()
            .expect("baseline read failed")
            .python_exception,
        "FileNotFoundError"
    );
    assert!(monitor.snapshots().is_empty());
    assert!(
        clock.waits().is_empty(),
        "the loop must die before its first wait"
    );
}

#[test]
fn start_and_stop_are_idempotent_and_restart_clears() {
    let fs = fixture_tree();
    let clock = VirtualClock::new(0.0);
    let mut monitor = monitor(&fs, &clock);
    monitor.stop(); // not started: no-op
    monitor.start().unwrap();
    monitor.start().unwrap(); // already started: no second thread
    clock.until_waits(1);
    clock.advance(10.0);
    clock.until_waits(2);
    assert_eq!(clock.waits().len(), 2);
    monitor.stop();
    monitor.stop();
    assert_eq!(monitor.snapshots().len(), 1);

    // A new run starts from an empty list and a fresh baseline.
    fs.set("/proc/stat", Some(MemNode::file(&stat(200, 1000, 0))));
    monitor.start().unwrap();
    assert!(monitor.snapshots().is_empty());
    clock.until_waits(3);
    fs.set("/proc/stat", Some(MemNode::file(&stat(200, 1100, 0))));
    clock.advance(10.0);
    clock.until_waits(4);
    let snapshots = monitor.snapshots();
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].cpu.unwrap().cpu_percent, 0.0); // 100 idle ticks since the new baseline
    monitor.stop();
}

#[test]
fn disk_key_follows_python_when_a_device_is_given() {
    let fs = fixture_tree();
    let line =
        |read: u64, write: u64| format!("   8       0 sda 1 0 {read} 0 1 0 {write} 0 0 0 0\n");
    let clock = VirtualClock::new(0.0);
    let config = MonitorConfig {
        disk_device: Some("sda".into()),
        ..MonitorConfig::new("enp6s0")
    };
    let mut monitor = SystemMonitor::with_fs(config, fs.clone(), clock.clone());
    monitor.start().unwrap(); // baseline: /proc/diskstats missing -> {}
    clock.until_waits(1);

    clock.advance(10.0); // still missing: no `disk` key
    clock.until_waits(2);
    fs.set("/proc/diskstats", Some(MemNode::file(&line(100, 200))));
    clock.advance(10.0); // found now, `{}` before: `"disk": {}`
    clock.until_waits(3);
    fs.set("/proc/diskstats", Some(MemNode::file(&line(164, 712))));
    clock.advance(10.0); // found twice: deltas
    clock.until_waits(4);
    monitor.stop();

    let snapshots = monitor.snapshots();
    assert_eq!(snapshots[0].disk, None);
    assert_eq!(snapshots[1].disk, Some(None));
    let delta = snapshots[2].disk.clone().unwrap().unwrap();
    assert_eq!(
        (delta.read_sectors.to_u64(), delta.write_sectors.to_u64()),
        (Some(64), Some(512))
    );
    let sysmon::monitor::Value::Dict(items) = snapshots[2].to_value() else {
        panic!("a snapshot is a dict")
    };
    let keys: Vec<&str> = items.iter().map(|(key, _)| *key).collect();
    assert_eq!(keys, ["wall_clock", "nic", "cpu", "disk"]);
}

/// The production clock on real time, with a short interval and a real
/// directory: the thread samples and `stop()` returns promptly.
#[test]
fn host_clock_runs_on_real_time() {
    let dir = tempfile::tempdir().unwrap();
    let stats = dir.path().join("net/eth0/statistics");
    std::fs::create_dir_all(&stats).unwrap();
    std::fs::write(stats.join("rx_packets"), "11\n").unwrap();
    std::fs::write(dir.path().join("stat"), stat(1, 2, 3)).unwrap();

    let started = std::time::Instant::now();
    let base = Duration::new(123_456, 0);
    let clock = Arc::new(HostClock::new(move || base + started.elapsed()));
    let config = MonitorConfig {
        interval_s: 0.02,
        sysfs_root: dir.path().join("net"),
        proc_stat: dir.path().join("stat"),
        ..MonitorConfig::new("eth0")
    };
    let mut monitor = SystemMonitor::new(config, clock);
    monitor.start().unwrap();
    while monitor.snapshots().len() < 3 {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "no snapshots on real time"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let before_stop = std::time::Instant::now();
    monitor.stop();
    assert!(
        before_stop.elapsed() < Duration::from_secs(1),
        "stop() must not wait for the interval"
    );

    let snapshots = monitor.snapshots();
    assert!(snapshots
        .windows(2)
        .all(|pair| pair[1].wall_clock - pair[0].wall_clock >= 0.02));
    assert!(
        snapshots[0].wall_clock >= 123_456.02,
        "wall_clock is absolute, not relative to start"
    );
    assert_eq!(
        snapshots[0]
            .nic
            .as_ref()
            .unwrap()
            .get("rx_packets")
            .unwrap()
            .to_u64(),
        Some(11)
    );
    assert_eq!(snapshots[0].cpu.unwrap().cpu_percent, 0.0);
    assert_eq!(monitor.failure(), None);
}
