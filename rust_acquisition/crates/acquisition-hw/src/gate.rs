//! The allocation / window gate of `rs_engine` (plan §9.2).
//!
//! The decisions are not re-implemented in Rust: [`PythonGate`] runs
//! `rust_acquisition/harness/gate_helper.py` (compiled into the binary, so a
//! binary and its helper cannot drift apart), which calls the harness's own
//! `alloc`, `config_scan`, `netns_evidence`, `prod_endpoints` and `safety`
//! modules, so the Python reference engine and the Rust engine are gated by
//! one implementation. The helper never imports PySpin and makes no camera
//! traffic; it runs with `MCT_NO_HW=1` and `MCT_DATAJOINT=off`.
//!
//! A gate that cannot be evaluated (no Python, the harness missing, a helper
//! crash, unparsable output) is a **failed** gate.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use spin_api::policy::TestGrants;

use crate::spin_real::{HostEvidence, PacketSizeChange};

/// The helper script, passed to `python3 -c`.
pub const GATE_HELPER: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../harness/gate_helper.py"));

/// Which checks the helper runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateMode {
    /// Every check: a run start, and `--dry-run`.
    Start,
    /// The host evidence of the pre-Init gate.
    Init,
}

impl GateMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Init => "init",
        }
    }
}

/// One check of a gate run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    /// The check's name (`allocation-window`, `nic-idle`, ...).
    pub name: String,
    /// Whether it passed.
    pub ok: bool,
    /// `ok`, or why not.
    pub detail: String,
}

/// The result of one gate run.
#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    /// Every check ran and passed.
    pub ok: bool,
    /// The checks, in order.
    pub checks: Vec<Check>,
    /// The helper's JSON document (allocation summary, NIC link, rx rate).
    pub document: Value,
}

impl GateReport {
    /// A failed report with one check, for a gate that could not run.
    pub fn failed(name: &str, detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self {
            ok: false,
            checks: vec![Check { name: name.to_owned(), ok: false, detail: detail.clone() }],
            document: serde_json::json!({"ok": false, "checks": [{"name": name, "ok": false, "detail": detail}]}),
        }
    }

    /// Parse the helper's stdout. Anything that is not the expected document
    /// is a failed report.
    pub fn parse(stdout: &str) -> Self {
        let Some(line) = stdout.lines().rev().find(|l| !l.trim().is_empty()) else {
            return Self::failed("gate-helper", "the gate helper printed nothing");
        };
        let document: Value = match serde_json::from_str(line) {
            Ok(document) => document,
            Err(error) => return Self::failed("gate-helper", format!("unparsable gate output: {error}")),
        };
        let checks: Vec<Check> = document["checks"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|c| Check {
                name: c["name"].as_str().unwrap_or("?").to_owned(),
                ok: c["ok"] == Value::Bool(true),
                detail: c["detail"].as_str().unwrap_or("").to_owned(),
            })
            .collect();
        // Never trust the helper's own verdict alone.
        let ok = document["ok"] == Value::Bool(true) && !checks.is_empty() && checks.iter().all(|c| c.ok);
        Self { ok, checks, document }
    }

    /// The failed checks as one line each.
    pub fn failures(&self) -> Vec<String> {
        self.checks.iter().filter(|c| !c.ok).map(|c| format!("{}: {}", c.name, c.detail)).collect()
    }

    fn serial_set(&self, key: &str) -> BTreeSet<String> {
        self.document["allocation"][key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned).or_else(|| v.as_i64().map(|i| i.to_string())))
            .collect()
    }

    /// The allocated serials (empty if the allocation could not be loaded).
    pub fn serials(&self) -> BTreeSet<String> {
        self.serial_set("serials")
    }

    /// The test-mode grants of the allocation: the allowlist, `expendable`,
    /// `sacrificial_force_ip` and the GPIO grant (`allow_gpio` and
    /// `line2_free`, as `alloc.Allocation.gpio_serials`). Never
    /// `allow_destructive`.
    pub fn grants(&self) -> TestGrants {
        TestGrants {
            allowlist: self.serials(),
            expendable: self.serial_set("expendable"),
            sacrificial_force_ip: self.serial_set("sacrificial_force_ip"),
            gpio: self.serial_set("gpio_serials"),
            allow_destructive: false,
        }
    }

    /// `allow_packet_size_change` of the allocation.
    pub fn packet_size_change(&self) -> PacketSizeChange {
        let serials = self.serial_set("allow_packet_size_change");
        if serials.is_empty() {
            PacketSizeChange::Never
        } else {
            PacketSizeChange::Serials(serials)
        }
    }

    /// Whether the PTP gate may be opened at `now_epoch` (seconds), before
    /// the "no allowlisted camera read `Master`" rule that
    /// [`crate::spin_real::InitGate`] adds: the harness's own
    /// `safety.Safety.ptp_window_open()` said so, **and** the allocation says
    /// `allow_ptp_enable`, **and** its `production_idle_window` contains now
    /// (plan §9.3 PTP gate; all three, so a helper bug cannot open the gate).
    pub fn ptp_gate_open(&self, now_epoch: f64) -> bool {
        let allocation = &self.document["allocation"];
        let in_idle_window = allocation["idle_window_epoch"].as_array().is_some_and(|window| {
            match (window.first().and_then(Value::as_f64), window.get(1).and_then(Value::as_f64)) {
                (Some(start), Some(end)) => start <= now_epoch && now_epoch < end,
                _ => false,
            }
        });
        self.document["ptp_window_open"] == Value::Bool(true)
            && allocation["allow_ptp_enable"] == Value::Bool(true)
            && in_idle_window
    }

    /// The production-endpoint states the helper read (the poller's baseline).
    pub fn endpoints(&self) -> Value {
        match &self.document["endpoints"] {
            Value::Array(states) => Value::Array(states.clone()),
            _ => Value::Array(Vec::new()),
        }
    }

    /// The camera NIC's `rx_dropped` counter, as the helper read it.
    pub fn rx_dropped(&self) -> Option<i64> {
        self.document["rx_dropped"].as_i64()
    }

    /// The camera NIC's MTU, as the helper read it.
    pub fn nic_mtu(&self) -> Option<i64> {
        self.document["link"]["mtu"].as_i64()
    }

    /// The generated test config (`test-config` mode).
    pub fn test_config(&self) -> Option<PathBuf> {
        self.document["test_config"].as_str().map(PathBuf::from)
    }
}

/// Seconds since the Unix epoch.
pub fn now_epoch() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// What `rs_engine` asks of a gate. [`PythonGate`] is the only production
/// implementation; tests substitute fixed reports.
pub trait Gate: HostEvidence {
    /// Every check of a run start.
    fn start(&self) -> GateReport;
    /// Generate the test config of `base_config` into `out_dir`.
    fn generate_test_config(&self, base_config: &Path, out_dir: &Path) -> GateReport;
    /// A copy of the generated test config `test_config` with the SynthSpin
    /// lanes `serials` added to its `camera-info` (`--synth-lanes`, H4m);
    /// [`GateReport::test_config`] is the copy. A serial that is allocated,
    /// configured or named by a production config must be refused.
    fn synth_config(&self, test_config: &Path, serials: &[String]) -> GateReport;
    /// The camera-free abort conditions of plan §9.5, evaluated once.
    /// `baseline` is [`GateReport::endpoints`] of the start report.
    fn watch(&self, root: &Path, baseline: &Value) -> GateReport;
}

/// The gate, evaluated by the Python harness.
#[derive(Debug, Clone, PartialEq)]
pub struct PythonGate {
    /// The interpreter (`python3`).
    pub python: PathBuf,
    /// The repository root (the directory that contains `rust_acquisition/`).
    pub repo_root: PathBuf,
    /// `ALLOCATION.yaml`.
    pub allocation: PathBuf,
    /// The camera NIC.
    pub iface: String,
    /// The production config directory (`/configs`).
    pub configs_dir: PathBuf,
    /// How long the NIC rx rate is measured.
    pub rx_seconds: f64,
    /// `/proc`.
    pub proc_root: PathBuf,
    /// `/sys`.
    pub sys_root: PathBuf,
}

impl PythonGate {
    fn command(&self, mode: &str) -> Command {
        let mut command = Command::new(&self.python);
        let guards = self.repo_root.join("rust_acquisition/oracle/guards");
        let mut python_path = vec![self.repo_root.clone(), guards];
        if let Some(existing) = std::env::var_os("PYTHONPATH") {
            python_path.extend(std::env::split_paths(&existing));
        }
        command
            .arg("-c")
            .arg(GATE_HELPER)
            .arg(mode)
            .arg(&self.allocation)
            .arg(&self.iface)
            .arg(&self.configs_dir)
            .arg(self.rx_seconds.to_string())
            .arg(&self.proc_root)
            .arg(&self.sys_root)
            .env("MCT_NO_HW", "1")
            .env("MCT_DATAJOINT", "off");
        if let Ok(joined) = std::env::join_paths(python_path) {
            command.env("PYTHONPATH", joined);
        }
        command
    }

    fn finish(mut command: Command) -> GateReport {
        match command.output() {
            Ok(output) if output.status.success() => {
                GateReport::parse(&String::from_utf8_lossy(&output.stdout))
            }
            Ok(output) => GateReport::failed(
                "gate-helper",
                format!(
                    "the gate helper exited with {}: {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr).trim()
                ),
            ),
            Err(error) => GateReport::failed("gate-helper", format!("cannot run the gate helper: {error}")),
        }
    }

    /// Run the checks of `mode`.
    pub fn run(&self, mode: GateMode) -> GateReport {
        Self::finish(self.command(mode.as_str()))
    }

    /// Generate the test config of `base_config` into `out_dir`
    /// (`config_scan.write_test_config`: only allocated cameras; GPIO lines
    /// forced `Off` unless the allocation grants them).
    pub fn test_config(&self, base_config: &Path, out_dir: &Path) -> GateReport {
        let mut command = self.command("test-config");
        command.arg(base_config).arg(out_dir);
        Self::finish(command)
    }
}

impl Gate for PythonGate {
    fn start(&self) -> GateReport {
        self.run(GateMode::Start)
    }

    fn generate_test_config(&self, base_config: &Path, out_dir: &Path) -> GateReport {
        self.test_config(base_config, out_dir)
    }

    fn synth_config(&self, test_config: &Path, serials: &[String]) -> GateReport {
        let mut command = self.command("synth-config");
        command.arg(test_config).arg(Value::from(serials.to_vec()).to_string());
        Self::finish(command)
    }

    fn watch(&self, root: &Path, baseline: &Value) -> GateReport {
        let mut command = self.command("watch");
        command.arg(root).arg(baseline.to_string());
        Self::finish(command)
    }
}

impl HostEvidence for PythonGate {
    fn check(&self) -> Result<(), String> {
        let report = self.run(GateMode::Init);
        if report.ok {
            Ok(())
        } else {
            Err(report.failures().join("; "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"{"mode": "start", "ok": true, "checks": [{"name": "allocation-file", "ok": true, "detail": "ok"}, {"name": "nic-idle", "ok": true, "detail": "ok"}], "allocation": {"serials": ["24000001", "24000002"], "allow_ptp_enable": false, "gpio_serials": ["24000001"], "expendable": [], "sacrificial_force_ip": [], "allow_packet_size_change": ["24000002"], "idle_window_epoch": [100.0, 200.0]}, "link": {"mtu": 9000, "speed": 10000}, "test_config": null, "ptp_window_open": true, "rx_dropped": 7, "endpoints": [{"name": "lab", "current_config": ""}]}"#;

    #[test]
    fn a_passing_report_yields_grants_and_rules() {
        let report = GateReport::parse(&format!("some warning\n{GOOD}\n"));
        assert!(report.ok, "{:?}", report.failures());
        let grants = report.grants();
        assert_eq!(grants.allowlist.len(), 2);
        assert_eq!(grants.gpio.iter().collect::<Vec<_>>(), ["24000001"]);
        assert!(!grants.allow_destructive);
        assert_eq!(
            report.packet_size_change(),
            PacketSizeChange::Serials(["24000002".to_owned()].into())
        );
        assert!(!report.ptp_gate_open(150.0), "allow_ptp_enable is false: the idle window alone is not enough");
        assert_eq!(report.rx_dropped(), Some(7));
        assert_eq!(report.endpoints()[0]["name"], "lab");
        assert_eq!(report.nic_mtu(), Some(9000));
        assert_eq!(report.test_config(), None);
    }

    /// Plan §9.3 and `harness/safety.py: ptp_window_open`: `allow_ptp_enable`
    /// AND an idle window that contains now AND the harness's own verdict.
    #[test]
    fn the_ptp_gate_needs_the_permission_and_the_idle_window() {
        let report = |allow: bool, window: &str, harness: bool| {
            GateReport::parse(&format!(
                r#"{{"ok": true, "checks": [{{"name": "a", "ok": true, "detail": "ok"}}], "ptp_window_open": {harness}, "allocation": {{"allow_ptp_enable": {allow}, "idle_window_epoch": {window}}}}}"#
            ))
        };
        assert!(report(true, "[100.0, 200.0]", true).ptp_gate_open(150.0));
        assert!(!report(true, "[100.0, 200.0]", true).ptp_gate_open(200.0), "the window end is exclusive");
        assert!(!report(true, "[100.0, 200.0]", true).ptp_gate_open(99.0));
        assert!(!report(false, "[100.0, 200.0]", true).ptp_gate_open(150.0), "no allow_ptp_enable");
        assert!(!report(true, "null", true).ptp_gate_open(150.0), "no idle window (the owner's allocation)");
        assert!(!report(true, "[100.0, 200.0]", false).ptp_gate_open(150.0), "the harness says closed");
        assert!(!GateReport::parse("{}").ptp_gate_open(150.0));
        assert!(!GateReport::failed("x", "y").ptp_gate_open(150.0));
    }

    #[test]
    fn anything_else_is_a_failed_gate() {
        for (stdout, needle) in [
            ("", "printed nothing"),
            ("Traceback (most recent call last):", "unparsable"),
            (r#"{"ok": true, "checks": []}"#, ""),
            (r#"{"ok": true, "checks": [{"name": "window", "ok": false, "detail": "outside"}]}"#, "outside"),
            (r#"{"ok": false, "checks": [{"name": "a", "ok": true, "detail": "ok"}]}"#, ""),
        ] {
            let report = GateReport::parse(stdout);
            assert!(!report.ok, "{stdout}");
            assert!(report.failures().join(" ").contains(needle), "{stdout}: {:?}", report.failures());
        }
        assert!(GateReport::parse("{}").serials().is_empty());
        assert_eq!(GateReport::parse("{}").packet_size_change(), PacketSizeChange::Never);
    }

    #[test]
    fn a_gate_that_cannot_run_fails() {
        let gate = PythonGate {
            python: PathBuf::from("/nonexistent/python3"),
            repo_root: PathBuf::from("/nonexistent"),
            allocation: PathBuf::from("/nonexistent/ALLOCATION.yaml"),
            iface: "lo".to_owned(),
            configs_dir: PathBuf::from("/nonexistent/configs"),
            rx_seconds: 0.01,
            proc_root: PathBuf::from("/proc"),
            sys_root: PathBuf::from("/sys"),
        };
        let report = gate.run(GateMode::Start);
        assert!(!report.ok);
        assert!(report.failures()[0].contains("cannot run the gate helper"));
        assert!(HostEvidence::check(&gate).is_err());
    }
}
