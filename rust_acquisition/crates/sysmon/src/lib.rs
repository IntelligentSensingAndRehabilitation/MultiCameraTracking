//! `sysmon`: port of `multi_camera/acquisition/diagnostics/system_monitor.py`
//! (plan §7.9), with injectable sysfs/procfs roots and an injected clock.
//!
//! Module stubs declared by WP00; implemented by WP15:
//!
//! * [`nic`] - `read_nic_stats` (swallows exactly `NotFound` and parse errors).
//! * [`cpu`] - `read_cpu_ticks`, `compute_cpu_utilization`.
//! * [`disk`] - `read_diskstats`, `compute_disk_delta`.
//! * [`detect`] - `detect_network_interface` (readdir order, K13).
//! * [`monitor`] - `SystemMonitor` (10 s cadence, snapshot key order).

pub mod cpu;
pub mod detect;
pub mod disk;
pub mod monitor;
pub mod nic;
