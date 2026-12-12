//! `health`: port of `multi_camera/acquisition/health.py` (plan §7.11): the
//! checks, the TTL cache and the idle poller. The `make health` CLI and host
//! remediation are out of scope (plan §1.2).
//!
//! Camera enumeration goes through `spin_api::SpinApi` (TL nodes, no `Init`).
//!
//! Module stubs declared by WP00; implemented by WP41:
//!
//! * [`models`] - `Finding`, the per-check status models, `HealthCheckReport`.
//! * [`config`] - `HealthConfig` from the environment.
//! * [`dhcp`], [`cameras`], [`host_network`], [`power`] - the four checks.
//! * [`run`] - `run_health_check` (parallel checks with per-check timeouts).
//! * [`cache`] - the TTL cache (concurrent callers share one result).
//! * [`poller`] - `HealthIdlePoller` and `severity_changed`.

pub mod cache;
pub mod cameras;
pub mod config;
pub mod dhcp;
pub mod host_network;
pub mod models;
pub mod poller;
pub mod power;
pub mod run;
