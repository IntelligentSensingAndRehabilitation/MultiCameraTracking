//! The built `rs_engine` binary: usage, the build without the SDK,
//! `plan` / `--dry-run` against a temporary allocation file (the real Python
//! gate helper: the PTP gate, the watch mode), and `encode-tap`. Nothing here
//! opens an SDK: the test build has no `link-spinnaker`, `MCT_NO_HW=1` is
//! set, and the gate runs on the loopback interface.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use acquisition_hw::gate::{now_epoch, Gate, GateMode, PythonGate};
use acquisition_hw::tap::NpyU8;
use serde_json::{json, Value};

const SERIALS: &str = "24000001,24000002";

fn allocation(dir: &Path, window_end: &str) {
    std::fs::create_dir_all(dir.join("configs")).unwrap();
    std::fs::write(
        dir.join("ALLOCATION.yaml"),
        format!(
            "contact: \"test <test@example.invalid>\"\n\
             serials: [\"24000001\", \"24000002\"]\n\
             expires: \"2099-01-01T00:00:00+00:00\"\n\
             window: {{start: \"2020-01-01T00:00:00+00:00\", end: \"{window_end}\"}}\n\
             allow_ptp_enable: true\n"
        ),
    )
    .unwrap();
}

fn rs_engine(dir: &Path, allowlist: Option<&str>, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rs_engine"));
    command
        .args(args)
        .args(["--root", dir.to_str().unwrap(), "--iface", "lo", "--rx-seconds", "0.1"])
        .args(["--configs-dir", dir.join("configs").to_str().unwrap()])
        .env("MCT_NO_HW", "1")
        .env("MCT_DATAJOINT", "off")
        .env_remove("CI")
        .env_remove("MCT_PRODUCTION")
        .env_remove("MCT_HW_ALLOWLIST")
        .env_remove("MCT_REPO_ROOT");
    if let Some(allowlist) = allowlist {
        command.env("MCT_HW_ALLOWLIST", allowlist);
    }
    command.output().expect("rs_engine runs")
}

fn document(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&output.stdout)))
}

fn check<'a>(document: &'a Value, name: &str) -> &'a Value {
    document["gate"]["checks"]
        .as_array()
        .and_then(|checks| checks.iter().find(|c| c["name"] == name))
        .unwrap_or_else(|| panic!("no check {name} in {document:#}"))
}

#[test]
fn a_dry_run_evaluates_the_gate_and_prints_the_plan() {
    let dir = tempfile::tempdir().unwrap();
    allocation(dir.path(), "2098-01-01T00:00:00+00:00");
    let output = rs_engine(
        dir.path(),
        Some(SERIALS),
        &["validate-sync", "--config", "/nonexistent/rig.yaml", "--dry-run", "--run-id", "t1"],
    );
    let document = document(&output);
    for name in ["allocation-file", "environment", "allowlist-env", "allocation-window"] {
        assert_eq!(check(&document, name)["ok"], true, "{name}: {document:#}");
    }
    assert_eq!(document["plan"]["command"], "validate-sync");
    assert_eq!(document["plan"]["frames"], 100);
    assert_eq!(document["plan"]["video"], "none");
    assert_eq!(document["plan"]["dry_run"], true);
    assert_eq!(document["gate"]["allocation"]["serials"], serde_json::json!(["24000001", "24000002"]));
    let ok = document["gate_ok"] == true;
    assert_eq!(output.status.code(), Some(if ok { 0 } else { 2 }), "{document:#}");
    assert_eq!(document["would_run"], ok);
    // A dry run leaves nothing behind: no run directory, no locks, no config.
    let mut left: Vec<_> =
        std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
    left.sort();
    assert_eq!(left, ["ALLOCATION.yaml", "configs"]);
    assert_eq!(std::fs::read_dir(dir.path().join("configs")).unwrap().count(), 0);
}

#[test]
fn the_gate_refuses_a_missing_allowlist_an_ended_window_and_a_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    allocation(dir.path(), "2098-01-01T00:00:00+00:00");
    for (allowlist, name) in [(None, "allowlist-env"), (Some("24000001"), "allowlist-env")] {
        let output = rs_engine(dir.path(), allowlist, &["plan"]);
        assert_eq!(output.status.code(), Some(2));
        let document = document(&output);
        assert_eq!(check(&document, name)["ok"], false, "{document:#}");
        assert_eq!(document["would_run"], false);
    }

    allocation(dir.path(), "2021-01-01T00:00:00+00:00");
    let output = rs_engine(dir.path(), Some(SERIALS), &["plan"]);
    assert_eq!(output.status.code(), Some(2));
    assert_eq!(check(&document(&output), "allocation-window")["ok"], false);

    std::fs::remove_file(dir.path().join("ALLOCATION.yaml")).unwrap();
    let output = rs_engine(dir.path(), Some(SERIALS), &["plan"]);
    assert_eq!(output.status.code(), Some(2));
    let document = document(&output);
    assert_eq!(check(&document, "allocation-file")["ok"], false);
    assert_eq!(document["gate_ok"], false);
}

#[test]
fn usage_help_and_the_build_without_the_sdk() {
    let dir = tempfile::tempdir().unwrap();
    allocation(dir.path(), "2098-01-01T00:00:00+00:00");
    let help = Command::new(env!("CARGO_BIN_EXE_rs_engine")).arg("--help").output().unwrap();
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("validate-sync"));

    let usage = Command::new(env!("CARGO_BIN_EXE_rs_engine")).arg("record").output().unwrap();
    assert_eq!(usage.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&usage.stderr).contains("needs --config"));

    // Without --dry-run this build refuses before the gate: it has no SDK.
    if !cfg!(feature = "link-spinnaker") {
        let output =
            rs_engine(dir.path(), Some(SERIALS), &["validate-sync", "--config", "/nonexistent/rig.yaml"]);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("link-spinnaker"));
        assert!(output.stdout.is_empty());
    }
}

fn allocation_with(dir: &Path, extra: &str) {
    allocation(dir, "2098-01-01T00:00:00+00:00");
    let path = dir.join("ALLOCATION.yaml");
    let text = std::fs::read_to_string(&path).unwrap().replace("allow_ptp_enable: true\n", "");
    std::fs::write(&path, text + extra).unwrap();
}

/// The verifier's cases against the real helper (`harness/safety.py:
/// ptp_window_open`): the PTP gate needs `allow_ptp_enable` AND a
/// `production_idle_window` that contains now.
#[test]
fn the_ptp_gate_of_the_real_helper_needs_the_permission_and_the_idle_window() {
    const OPEN: &str = "production_idle_window: {start: \"2020-01-01T00:00:00+00:00\", end: \"2097-01-01T00:00:00+00:00\"}\n";
    const PAST: &str = "production_idle_window: {start: \"2020-01-01T00:00:00+00:00\", end: \"2021-01-01T00:00:00+00:00\"}\n";
    for (extra, expected, what) in [
        (format!("allow_ptp_enable: false\n{OPEN}"), false, "an idle window without allow_ptp_enable"),
        ("allow_ptp_enable: true\n".to_owned(), false, "allow_ptp_enable without an idle window"),
        (format!("allow_ptp_enable: true\n{PAST}"), false, "an idle window that is over"),
        (format!("allow_ptp_enable: true\n{OPEN}"), true, "both"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        allocation_with(dir.path(), &extra);
        let output = rs_engine(dir.path(), Some(SERIALS), &["plan"]);
        let document = document(&output);
        assert_eq!(check(&document, "allocation-file")["ok"], true, "{what}: {document:#}");
        assert_eq!(document["ptp_gate_open"], expected, "{what}: {document:#}");
        assert_eq!(document["gate"]["ptp_window_open"], expected, "{what}: the harness's own verdict");
    }
}

fn python_gate(dir: &Path) -> PythonGate {
    PythonGate {
        python: PathBuf::from("python3"),
        repo_root: PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../..")),
        allocation: dir.join("ALLOCATION.yaml"),
        iface: "lo".to_owned(),
        configs_dir: dir.join("configs"),
        rx_seconds: 0.05,
        proc_root: PathBuf::from("/proc"),
        sys_root: PathBuf::from("/sys"),
    }
}

/// The run watchdog's round through the real helper: the camera-free abort
/// conditions of plan §9.5, each reported, and the `rx_dropped` counter.
#[test]
fn the_watch_mode_of_the_real_helper_reports_every_condition() {
    let dir = tempfile::tempdir().unwrap();
    allocation(dir.path(), "2098-01-01T00:00:00+00:00");
    let gate = python_gate(dir.path());
    let start = gate.run(GateMode::Start);
    assert!(start.checks.iter().any(|c| c.name == "rx-dropped-counter" && c.ok), "{:?}", start.checks);
    assert!(start.rx_dropped().is_some());
    assert_eq!(start.endpoints(), json!([]));
    assert!(!start.ptp_gate_open(now_epoch()), "no idle window");

    let report = gate.watch(dir.path(), &start.endpoints());
    let names: Vec<&str> = report.checks.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        ["allocation-file", "allocation-window", "host-netns", "free-space", "production-endpoints", "rx-dropped-counter"]
    );
    let by_name = |name: &str| report.checks.iter().find(|c| c.name == name).unwrap();
    assert!(by_name("allocation-window").ok, "{:?}", report.checks);
    assert!(by_name("production-endpoints").ok, "no endpoints listed: {:?}", report.checks);
    assert!(report.rx_dropped().is_some());

    // The window closes during the run: the next round fails.
    allocation(dir.path(), "2021-01-01T00:00:00+00:00");
    let report = gate.watch(dir.path(), &start.endpoints());
    assert!(!report.ok);
    assert!(report.failures().iter().any(|f| f.starts_with("allocation-window:")), "{:?}", report.failures());
    // A gate that cannot be evaluated is a failed round.
    std::fs::remove_file(dir.path().join("ALLOCATION.yaml")).unwrap();
    assert!(!gate.watch(dir.path(), &start.endpoints()).ok);
}

/// `encode-tap` is offline: no allocation, no gate, no SDK. Without the
/// `ffmpeg-nvenc` build it writes the BGR dump and fails on the MKV.
#[test]
fn encode_tap_runs_without_an_allocation() {
    let dir = tempfile::tempdir().unwrap();
    let raw = dir.path().join("cam.raw.npy");
    std::fs::write(&raw, NpyU8 { shape: vec![4, 16, 24], data: (0..4 * 16 * 24).map(|i| (i % 251) as u8).collect() }.to_bytes())
        .unwrap();
    let (bgr, mkv) = (dir.path().join("rust.bgr.npy"), dir.path().join("rust.mkv"));
    let output = Command::new(env!("CARGO_BIN_EXE_rs_engine"))
        .args(["encode-tap", "--raw", raw.to_str().unwrap(), "--pixel-format", "BayerRG8", "--fps", "29.08"])
        .args(["--codec", "h265", "--bgr-dump", bgr.to_str().unwrap(), "--out", mkv.to_str().unwrap()])
        .env("MCT_NO_HW", "1")
        .output()
        .unwrap();
    let dump = NpyU8::parse(&std::fs::read(&bgr).unwrap()).unwrap();
    assert_eq!(dump.shape, [4, 16, 24, 3]);
    if cfg!(feature = "ffmpeg-nvenc") {
        assert_eq!(output.status.code(), Some(0), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(mkv.metadata().unwrap().len() > 0);
    } else {
        assert_eq!(output.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&output.stderr).contains("ffmpeg-nvenc"));
        assert!(!mkv.exists());
    }
}

/// The run_diff stage extras (H4 / H4m / H6) parse and show in the plan; a
/// dry run opens nothing.
#[test]
fn the_stage_extras_of_run_diff_show_in_the_plan() {
    let dir = tempfile::tempdir().unwrap();
    allocation(dir.path(), "2098-01-01T00:00:00+00:00");
    let output = rs_engine(
        dir.path(),
        Some(SERIALS),
        &["record", "--config", "/nonexistent/rig.yaml", "--trial", "t", "--synth-lanes", "4", "--raw-tap", "30",
          "--encoder-topology", "production", "--dry-run", "--run-id", "t1"],
    );
    let document = document(&output);
    let plan = &document["plan"];
    assert_eq!(plan["synth_lanes"], 4, "{document:#}");
    assert_eq!(plan["raw_tap"], 30);
    assert_eq!(plan["encoder_topology"], "production");
    assert_eq!(plan["encoder"], "auto");
    assert!(!dir.path().join("t1").join("REPORT.json").exists());

    let output = Command::new(env!("CARGO_BIN_EXE_rs_engine"))
        .args(["validate-sync", "--config", "c.yaml", "--synth-lanes", "4"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--synth-lanes"));
}

/// `synth-config` of the real helper: the lanes are added to a copy of the
/// test config; a serial that is configured, allocated or in a production
/// config is refused.
#[test]
fn the_synth_config_mode_of_the_real_helper_adds_the_lanes_or_refuses() {
    let dir = tempfile::tempdir().unwrap();
    allocation(dir.path(), "2098-01-01T00:00:00+00:00");
    let gate = python_gate(dir.path());
    let config = dir.path().join("test_rig.yaml");
    std::fs::write(
        &config,
        "acquisition-type: max_frames\nacquisition-settings: {frame_rate: 30}\n\
         camera-info:\n  24000001: {lens_info: a}\n  24000002: {lens_info: b}\n",
    )
    .unwrap();
    let lanes = ["24100001".to_owned(), "24100002".to_owned()];
    let report = gate.synth_config(&config, &lanes);
    assert!(report.ok, "{:?}", report.failures());
    let path = report.test_config().expect("the copy");
    assert_eq!(path.file_name().unwrap(), "synth_test_rig.yaml");
    let text = std::fs::read_to_string(&path).unwrap();
    for serial in ["24000001", "24000002", "24100001", "24100002"] {
        assert!(text.contains(serial), "{serial}: {text}");
    }
    assert!(!std::fs::read_to_string(&config).unwrap().contains("24100001"), "the test config is not changed");

    for (serials, needle) in [
        (vec!["24000001".to_owned()], "configured or allocated"),
        (vec!["24100001".to_owned(), "24100001".to_owned()], "not distinct"),
        (vec!["abc".to_owned()], "not distinct decimal"),
    ] {
        let report = gate.synth_config(&config, &serials);
        assert!(!report.ok && report.test_config().is_none(), "{serials:?}");
        assert!(report.failures().iter().any(|f| f.contains(needle)), "{:?}", report.failures());
    }
    // A serial that a production config names is a camera, not a lane.
    std::fs::write(dir.path().join("configs/prod.yaml"), "camera-info:\n  24100002: {lens_info: real}\n").unwrap();
    let report = gate.synth_config(&config, &lanes);
    assert!(!report.ok);
    assert!(report.failures().iter().any(|f| f.contains("production config")), "{:?}", report.failures());
}
