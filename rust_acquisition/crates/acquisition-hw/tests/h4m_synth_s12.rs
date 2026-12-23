//! H4m without hardware: the mixed rig of plan §8 L-D H4m (queue architecture
//! §6.4) with `ScriptedSpin` cameras standing where the allocated real
//! cameras are, plus the SynthSpin lanes of `--synth-lanes`, through
//! `acquisition_hw::runner` exactly as `rs_engine record` runs it: the engine,
//! the meter, the real libav lane sinks (H.264 on the CPU) and Matroska files.
//! No SDK, no camera, no socket.
//!
//! The stand-ins have the rig's geometry (2048 x 1536) and deliver their
//! first frame 298 ms after the action command, as the four real cameras of
//! the hardware run `hw-20261209T1950Z-diff2-h4m-r04l12-rs` did
//! (`first_frame_latency_ns`): the engine schedules the action 250 ms ahead.
//!
//! The test asserts the QA §6.3 S12 thresholds that H4m reads from
//! `REPORT.json` (`harness/bench.py` `S12`). It runs at full rate for
//! 35 s on twelve encoder threads, so it is `#[ignore]`d and needs the
//! `ffmpeg-nvenc` feature:
//!
//! ```bash
//! cd rust_acquisition && source env.sh
//! cargo test --release -p acquisition-hw --features ffmpeg-nvenc --test h4m_synth_s12 -- --ignored --nocapture
//! ```
//!
//! Environment: `MCT_H4M_REAL` (stand-in cameras, default 4), `MCT_H4M_SYNTH`
//! (SynthSpin lanes, default 8), `MCT_H4M_FRAMES` (default 1000),
//! `MCT_H4M_CODEC` (default h264), `MCT_H4M_ENCODER` (an `--encoder` value such
//! as `vaapi`; default: the production topology), `MCT_H4M_REPORT` (copy `REPORT.json` there).
//!
//! `grab_service_ms` is host-load sensitive: it is dominated by the 3 MB
//! copy into the slab (B-33, Python's `GetNDArray()`), which contends for
//! memory bandwidth with the other lanes' copies and the encoders, and is
//! preempted on a loaded host. Record `/proc/loadavg` next to the result.
//! Its p99 > 1 ms therefore only warns (D-new, proposed by the lead
//! 2026-12-10, owner may veto): each camera has 10 stream buffers (~340 ms at
//! 29 fps). The hard limit is 50 ms on the max (p999 if the max is missing).
#![cfg(feature = "ffmpeg-nvenc")]

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::console::CaptureConsole;
use acquisition_core::engine::NoMonitors;
use acquisition_core::scripted::{RigSpec, ScriptedRig, ScriptedSpin};
use acquisition_hw::cli::{exit, Cli};
use acquisition_hw::gate::{Gate, GateReport};
use acquisition_hw::runner::{self, Host, Opener};
use acquisition_hw::spin_real::{AccessRule, HostEvidence};
use serde_json::{json, Value};

/// The camera rate of the hardware run.
const RATE_HZ: f64 = 29.079_377_161_615_5;
/// `first_frame_latency_ns` of the real cameras in the hardware run.
const REAL_FIRST_FRAME_S: f64 = 0.298;

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|text| text.parse().ok()).unwrap_or(default)
}

fn real_serial(index: usize) -> String {
    format!("{}", 21_000_001 + index)
}

/// The stand-ins of the allocated cameras.
fn stand_in_rig(cameras: usize) -> ScriptedRig {
    let nodes = json!({"GevIEEE1588": true, "GevIEEE1588Status": "Slave", "GevSCPSPacketSize": 9000});
    let cameras: Vec<Value> = (0..cameras)
        .map(|index| {
            json!({"serial": real_serial(index), "sensor": {"width": 2048, "height": 1536},
                   "timestamp_offset_ns": 1000 * index, "ptp_offsets_ns": [10, 20],
                   "temperatures_c": [40.0, 41.5], "nodes": nodes})
        })
        .collect();
    let spec = RigSpec::from_json(&json!({
        "pacing": {"mode": "realtime", "rate_hz": RATE_HZ, "start_delay_s": REAL_FIRST_FRAME_S},
        "cameras": cameras,
    }))
    .expect("the rig spec parses");
    ScriptedRig::new(&spec).expect("the rig builds")
}

/// A gate with fixed answers (no Python, no host checks).
struct FixedGate {
    serials: Vec<String>,
}

impl HostEvidence for FixedGate {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
}

impl Gate for FixedGate {
    fn start(&self) -> GateReport {
        GateReport::parse(
            &json!({
                "mode": "start", "ok": true,
                "checks": [{"name": "allocation-window", "ok": true, "detail": "ok"}],
                "allocation": {
                    "serials": self.serials, "allow_ptp_enable": false, "gpio_serials": [], "expendable": [],
                    "sacrificial_force_ip": [], "allow_packet_size_change": [], "idle_window_epoch": null,
                },
                "link": {"mtu": 9000, "speed": 10000}, "ptp_window_open": false, "endpoints": [],
                "rx_dropped": 0, "test_config": null,
            })
            .to_string(),
        )
    }

    fn generate_test_config(&self, base_config: &Path, out_dir: &Path) -> GateReport {
        std::fs::create_dir_all(out_dir).unwrap();
        let path = out_dir.join(format!("test_{}", base_config.file_name().unwrap().to_string_lossy()));
        std::fs::copy(base_config, &path).unwrap();
        GateReport::parse(
            &json!({"ok": true, "checks": [{"name": "test-config", "ok": true, "detail": "ok"}],
                    "test_config": path})
            .to_string(),
        )
    }

    fn synth_config(&self, test_config: &Path, serials: &[String]) -> GateReport {
        let mut text = std::fs::read_to_string(test_config).unwrap();
        for serial in serials {
            text.push_str(&format!("  {serial}: {{lens_info: synthetic}}\n"));
        }
        let path =
            test_config.with_file_name(format!("synth_{}", test_config.file_name().unwrap().to_string_lossy()));
        std::fs::write(&path, text).unwrap();
        GateReport::parse(
            &json!({"ok": true, "checks": [{"name": "synth-config", "ok": true, "detail": "ok"}],
                    "test_config": path})
            .to_string(),
        )
    }

    fn watch(&self, _root: &Path, _baseline: &Value) -> GateReport {
        GateReport::parse(
            &json!({"ok": true, "checks": [{"name": "free-space", "ok": true, "detail": "ok"}], "rx_dropped": 0})
                .to_string(),
        )
    }
}

/// `harness/bench.py` `S12`: (path in `metrics`, limit). These fail the test.
const S12: [(&[&str], f64); 7] = [
    (&["recorder_overflow_drops"], 0.0),
    (&["synth_drops"], 0.0),
    (&["grab_service_ms", "max"], 50.0),
    (&["grab_gap_periods", "p999"], 1.5),
    (&["lane_lag_s", "p99"], 0.5),
    (&["lane_lag_s", "max"], 2.0),
    (&["aligner_row_latency_ms", "p99"], 150.0),
];

/// `harness/bench.py` `S12_FALLBACK`: a hard path judged on another quantity when it is not recorded.
const S12_FALLBACK: [(&[&str], &[&str]); 1] =
    [(&["grab_service_ms", "max"], &["grab_service_ms", "p999"])];

/// `harness/bench.py` `S12_WARN`: (path in `metrics`, limit). Reported as `warn`, never fail (D-new).
const S12_WARN: [(&[&str], f64); 1] = [(&["grab_service_ms", "p99"], 1.0)];

#[test]
#[ignore = "35 s at full rate on twelve encoder threads; run it on an idle host"]
fn the_mixed_rig_holds_the_s12_thresholds() {
    let (real, synth): (usize, usize) = (env_or("MCT_H4M_REAL", 4), env_or("MCT_H4M_SYNTH", 8));
    let frames: u64 = env_or("MCT_H4M_FRAMES", 1000);
    let codec: String = env_or("MCT_H4M_CODEC", "h264".to_owned());
    assert!(real >= 1, "the synthetic lanes attach to the interface of a real camera");

    let dir = tempfile::tempdir().unwrap();
    let mut config = format!(
        "meta-info: {{setup: synthetic, note: h4m}}\n\
         acquisition-type: max-frame\n\
         acquisition-settings: {{exposure_time: 15000, frame_rate: 30, chunk_data: [FrameID], video_segment_len: {frames}}}\n\
         gpio-settings: {{line0: 'Off', line1: 'Off', line2: 'Off', line3: 'Off'}}\n\
         camera-info:\n"
    );
    for index in 0..real {
        config.push_str(&format!("  {}: {{lens_info: stand-in}}\n", real_serial(index)));
    }
    std::fs::write(dir.path().join("h4m.yaml"), config).unwrap();

    let rig = stand_in_rig(real);
    let open: Opener<ScriptedSpin> = {
        let rig = rig.clone();
        Arc::new(move |_policy, _log| Ok(rig.system()))
    };
    let host = Host {
        open: Some(open),
        gate: Some(Arc::new(FixedGate { serials: (0..real).map(real_serial).collect() })),
        stop: Arc::new(|| false),
        no_hw: false,
        data_root: None,
        console: Arc::new(CaptureConsole::new()),
        monitors: Some(Arc::new(NoMonitors)),
        access: AccessRule::IfPresent,
        policy: Some(Arc::clone(rig.policy())),
        abort_grace: Duration::from_secs(2),
        synth: None, // the SynthSpin rig of `rs_engine`
    };
    let root = dir.path().to_str().unwrap().to_owned();
    let encoder = match std::env::var("MCT_H4M_ENCODER") {
        Ok(name) => format!("--encoder {name}"),
        Err(_) => "--encoder-topology production".to_owned(),
    };
    let mut line = format!(
        "record --frames {frames} --trial h4m --codec {codec} {encoder} --video mkv \
         --config {root}/h4m.yaml --root {root} --run-id r1"
    );
    if synth > 0 {
        line.push_str(&format!(" --synth-lanes {synth}"));
    }
    let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
    let cli = Cli::parse(&args).expect("the command line parses").expect("not --help");
    let code = runner::run(&cli, host);

    let report_path = std::fs::canonicalize(dir.path()).unwrap().join("r1/REPORT.json");
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    if let Ok(copy) = std::env::var("MCT_H4M_REPORT") {
        std::fs::copy(&report_path, copy).unwrap();
    }
    assert_eq!(code, exit::OK, "status {}: {}", report["status"], report["error"]);
    let metrics = &report["metrics"];
    println!("lanes {} ({real} stand-ins + {synth} SynthSpin), {frames} frames, {codec}", report["lane_count"]);
    println!("first_frame_latency_ns {}", report["first_frame_latency_ns"]);
    println!("synth {}", report["synth"]);
    println!("synth_drops_tail {} (after the last grab; not gated)", metrics["synth_drops_tail"]);
    for key in ["grab_service_ms", "grab_gap_periods", "lane_lag_s", "aligner_row_latency_ms"] {
        println!("{key} {}", metrics[key]);
    }
    for (serial, cam) in metrics["per_camera"].as_object().unwrap() {
        println!("  {serial} grab_service_ms {} frames_complete {}", cam["grab_service_ms"], cam["frames_complete"]);
    }
    let mut failed = Vec::new();
    let dig = |path: &[&str]| path.iter().fold(metrics, |at, key| &at[*key]);
    for (path, limit) in S12 {
        let mut value = dig(path);
        if value.is_null() {
            if let Some((_, fallback)) = S12_FALLBACK.iter().find(|(p, _)| *p == path) {
                value = dig(fallback);
            }
        }
        let ok = value.as_f64().is_some_and(|v| v <= limit);
        println!("s12_{:<32} {value} (limit {limit}) {}", path.join("_"), if ok { "pass" } else { "FAIL" });
        if !ok {
            failed.push(path.join("_"));
        }
    }
    for (path, limit) in S12_WARN {
        let value = dig(path);
        let ok = value.as_f64().is_some_and(|v| v <= limit);
        let result = if ok { "pass" } else { "warn (does not fail)" };
        println!("s12_{:<32} {value} (limit {limit}) {result}", path.join("_"));
    }
    assert_eq!(report["lane_count"], json!(real + synth), "{report:#}");
    assert_eq!(metrics["rows"], json!(frames));
    for (serial, cam) in metrics["per_camera"].as_object().unwrap() {
        assert_eq!(cam["frames_complete"], json!(frames), "{serial}");
    }
    assert!(failed.is_empty(), "S12 thresholds not held: {failed:?}");
}
