//! `mct-acq-e2e`: the Rust server of the L2.5 scripted end-to-end twin
//! (plan section 8 "L2.5", WP48).
//!
//! It is `mct-acq --backend scripted`: the start-up of
//! `crates/api-server/src/main.rs` (state, frozen test clock, recording
//! database, router, graceful shutdown) with the **real engine** attached
//! over a [`ScriptedRig`] through `engine_bridge::scripted`, and the real
//! encoder (in-process libx265 writing MKV/H.265; `--encoder mock` selects
//! the `MockEncoder` files for hosts without FFmpeg). Nothing here opens the
//! Spinnaker SDK, enumerates a camera or sends a packet.
//!
//! ```text
//! mct-acq-e2e --backend scripted --scenario <fixtures/scenarios/NAME.yaml>
//!             --port-file <path> [--encoder x265|mock]
//!             [--pure-wait-scale F] [--buffer-mode parity|production]
//! ```
//!
//! Differences from `mct-acq`, all of them harness matters:
//!
//! * **Ports.** The API listens on an ephemeral loopback port (never 8000,
//!   never 8001), so twin runs need no machine-wide lock. A second ephemeral
//!   loopback port serves the *rig control* routes below. Both numbers are
//!   written to `--port-file` as `{"port": .., "control_port": ..}` once
//!   both sockets listen.
//! * **`buffers.mode=parity`** by default (plan section 8: every L2.5 run).
//! * **Pure waits.** `--pure-wait-scale F` multiplies the engine's two pure
//!   waits (10 s after enabling PTP, 15 s in `reset_cameras`) by `F`, as
//!   `oracle/recording_clock.ShortenedAsyncio` does for the Python oracle.
//!   Every other sleep is real.
//!
//! Rig control (the counterpart of what the Python side does in-process on
//! `fake_pyspin.control`):
//!
//! | Route | Effect |
//! |---|---|
//! | `POST /intervene` `{op: kill_camera\|remove_camera\|restore_camera, serial}` | [`ScriptedRig::apply_intervention`] |
//! | `POST /stall` `{op: Init\|DeInit\|BeginAcquisition\|EndAcquisition\|GetNodeMap, seconds: f\|null}` | [`ScriptedRig::set_call_stall`] |
//! | `GET /outcome` | the engine's last [`TrialOutcome`] |
//! | `GET /rig` | handle balance and per-camera statistics |

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use acquisition_core::engine::{EngineOptions, TrialOutcome};
use acquisition_core::maintenance::{Ipv4Network, NetEnv};
use acquisition_core::scripted::{Scenario, ScriptedRig, ScriptedSpin};
use acquisition_core::{BufferMode, Clock, SystemClock};
use api_server::app::build_router;
use api_server::engine_bridge::{scripted, EngineRecorder};
use api_server::shutdown::{serve, termination_signal, ShutdownBounds};
use api_server::state::{AppState, ServerConfig};
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use encoder::capacity::{CpuCapacity, Host};
use encoder::sink::{Codec, EncoderSetting, SinkFactory};
use serde_json::{json, Value};

/// The production port. This binary never binds it.
const PRODUCTION_PORT: u16 = 8000;
/// The engine's pure waits (seconds) that `--pure-wait-scale` shortens:
/// `asyncio.sleep(10)` after enabling PTP and `asyncio.sleep(15)` in
/// `reset_cameras` (`oracle/recording_clock.PURE_WAITS`).
const PURE_WAITS: [Duration; 2] = [Duration::from_secs(10), Duration::from_secs(15)];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncoderChoice {
    X265,
    Mock,
}

#[derive(Debug)]
struct Args {
    scenario: PathBuf,
    port_file: PathBuf,
    encoder: EncoderChoice,
    pure_wait_scale: f64,
    buffer_mode: BufferMode,
}

fn parse_args() -> Result<Args, String> {
    let mut backend = None;
    let mut scenario = None;
    let mut port_file = None;
    let mut encoder = if cfg!(feature = "x265") { EncoderChoice::X265 } else { EncoderChoice::Mock };
    let mut pure_wait_scale = 1.0;
    let mut buffer_mode = BufferMode::Parity;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--backend" => backend = Some(value()?),
            "--scenario" => scenario = Some(PathBuf::from(value()?)),
            "--port-file" => port_file = Some(PathBuf::from(value()?)),
            "--encoder" => {
                encoder = match value()?.as_str() {
                    "x265" => EncoderChoice::X265,
                    "mock" => EncoderChoice::Mock,
                    other => return Err(format!("--encoder {other}: expected x265 or mock")),
                }
            }
            "--pure-wait-scale" => {
                let text = value()?;
                pure_wait_scale = text
                    .parse::<f64>()
                    .ok()
                    .filter(|scale| (0.0..=1.0).contains(scale))
                    .ok_or_else(|| format!("--pure-wait-scale {text}: expected a number within [0, 1]"))?;
            }
            "--buffer-mode" => {
                buffer_mode = match value()?.as_str() {
                    "parity" => BufferMode::Parity,
                    "production" => BufferMode::Production,
                    other => return Err(format!("--buffer-mode {other}: expected parity or production")),
                }
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    match backend.as_deref() {
        Some("scripted") => {}
        Some(other) => return Err(format!("--backend {other}: this binary has the scripted backend only")),
        None => return Err("--backend scripted is required".to_owned()),
    }
    if encoder == EncoderChoice::X265 && !cfg!(feature = "x265") {
        return Err("--encoder x265: this build has no libx265 (feature `x265`)".to_owned());
    }
    Ok(Args {
        scenario: scenario.ok_or("--scenario is required")?,
        port_file: port_file.ok_or("--port-file is required")?,
        encoder,
        pure_wait_scale,
        buffer_mode,
    })
}

/// The system clock with the two pure waits shortened.
struct PureWaitClock {
    scale: f64,
}

impl Clock for PureWaitClock {
    fn monotonic(&self) -> Duration {
        SystemClock.monotonic()
    }

    fn utc_now(&self) -> chrono::NaiveDateTime {
        SystemClock.utc_now()
    }

    fn local_now(&self) -> chrono::NaiveDateTime {
        SystemClock.local_now()
    }

    fn sleep(&self, duration: Duration) {
        if PURE_WAITS.contains(&duration) {
            SystemClock.sleep(duration.mul_f64(self.scale));
        } else {
            SystemClock.sleep(duration);
        }
    }
}

/// The host network of the scripted server: no interface, so nothing ever
/// queries a real one.
struct NoNet;

impl NetEnv for NoNet {
    fn network_interface(&self) -> Option<String> {
        None
    }

    fn interface_network(&self, _interface: &str) -> Option<Ipv4Network> {
        None
    }
}

/// Encoder capacity that never refuses a scripted rig: the capacity check
/// has its own tests, and the rigs here are 128x96 at a scripted rate.
fn roomy_host() -> Host {
    Host {
        encoder: EncoderSetting::Cpu,
        codec: Codec::H265,
        nvenc: None,
        vaapi_fps: None,
        cpu: CpuCapacity { h265: 10_000.0, h264: 10_000.0, mp4v: 10_000.0 },
        headroom: 1.3,
    }
}

#[cfg(feature = "x265")]
fn x265_sinks() -> Arc<dyn SinkFactory> {
    use encoder::mkv_nvenc::{LibavSinkConfig, LibavSinkFactory};
    Arc::new(LibavSinkFactory::new(
        LibavSinkConfig { setting: EncoderSetting::Cpu, ..LibavSinkConfig::default() },
        encoder::session_pool::SessionPool::new(0),
    ))
}

#[cfg(not(feature = "x265"))]
fn x265_sinks() -> Arc<dyn SinkFactory> {
    unreachable!("parse_args refuses --encoder x265 in a build without it")
}

fn mock_sinks() -> Arc<dyn SinkFactory> {
    use encoder::mock::{MockBackend, MockEncoderConfig, MockStore};
    use encoder::segment::{SegmentOptions, SegmentSinkFactory};
    Arc::new(SegmentSinkFactory::new(
        MockBackend::new(MockEncoderConfig::default(), MockStore::on_disk()),
        SegmentOptions::default(),
    ))
}

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
}

/// `main.rs::build_state` of `mct-acq` in a `test-control` build.
fn build_state(config: ServerConfig) -> AppState {
    let state = AppState::with_config(config);
    let frozen = std::env::var("MCT_TEST_CLOCK")
        .ok()
        .and_then(|text| chrono::NaiveDateTime::parse_from_str(&text, "%Y-%m-%dT%H:%M:%S%.f").ok());
    let offset = std::env::var("MCT_TEST_UTC_OFFSET_MINUTES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    api_server::test_control::prepare(state, frozen, offset)
}

/// `main.rs::open_database` of `mct-acq`.
async fn open_database(state: &AppState) {
    let opener = state.clone();
    match tokio::task::spawn_blocking(move || api_server::routes::db::recdb(&opener)).await {
        Ok(Ok(db)) => tracing::info!("recording database: {}", db.config().path.display()),
        Ok(Err(error)) => tracing::error!("cannot open the recording database: {error:?}"),
        Err(join) => tracing::error!("opening the recording database failed: {join}"),
    }
}

// ---------------------------------------------------------------------------
// Rig control
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Control {
    rig: ScriptedRig,
    recorder: Arc<EngineRecorder<ScriptedSpin>>,
}

type ControlError = (StatusCode, String);

async fn intervene(State(control): State<Control>, Json(action): Json<Value>) -> Result<Json<Value>, ControlError> {
    match control.rig.apply_intervention(&action) {
        Ok(true) => Ok(Json(json!({"applied": true}))),
        Ok(false) => Err((StatusCode::BAD_REQUEST, format!("not a rig intervention: {action}"))),
        Err(error) => Err((StatusCode::BAD_REQUEST, error.to_string())),
    }
}

async fn stall(State(control): State<Control>, Json(body): Json<Value>) -> Result<Json<Value>, ControlError> {
    let op = body
        .get("op")
        .and_then(Value::as_str)
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "stall: no 'op'".to_owned()))?;
    let wait = match body.get("seconds") {
        None | Some(Value::Null) => None,
        Some(seconds) => Some(Duration::from_secs_f64(
            seconds
                .as_f64()
                .filter(|s| s.is_finite() && *s >= 0.0)
                .ok_or_else(|| (StatusCode::BAD_REQUEST, "stall: 'seconds' is not a duration".to_owned()))?,
        )),
    };
    control.rig.set_call_stall(op, wait);
    Ok(Json(json!({"op": op, "stalled": control.rig.calls_stalled(op)})))
}

fn outcome_json(outcome: &TrialOutcome) -> Value {
    let per_camera = |value: &dyn Fn(usize) -> Value| -> Value {
        Value::Object(outcome.cam_serials.iter().enumerate().map(|(i, serial)| (serial.clone(), value(i))).collect())
    };
    let lane = |i: usize| outcome.lanes.get(i).and_then(Option::as_ref);
    json!({
        "records": outcome.records.len(),
        "record_files": outcome.records.iter().map(|r| r.filename.clone()).collect::<Vec<_>>(),
        "failure": outcome.failure.as_ref().map(|e| format!("{e:?}")),
        "failure_text": outcome.failure.as_ref().map(ToString::to_string),
        "cam_serials": outcome.cam_serials,
        "aborted_cameras": outcome.aborted_cameras,
        "grab_exits": per_camera(&|i| json!(outcome.grab_exits.get(i).and_then(Option::as_ref).map(|e| format!("{e:?}")))),
        "aligner_end": outcome.aligner_end.as_ref().map(|e| format!("{e:?}")),
        "lane_frames_pushed": per_camera(&|i| json!(lane(i).map(|l| l.frames_pushed))),
        "lane_frames_written": per_camera(&|i| json!(lane(i).map(|l| l.frames_written))),
        "lane_truncated": per_camera(&|i| json!(lane(i).map(|l| l.truncated))),
        "lane_files": per_camera(&|i| json!(lane(i).map(|l| l.files.iter().map(|f| f.to_string_lossy().into_owned()).collect::<Vec<_>>()))),
        "sink_dropped": per_camera(&|i| json!(outcome.sink_dropped.get(i))),
        "stop_failures": outcome.stop_failures.iter().map(|(serial, text)| json!([serial, text])).collect::<Vec<_>>(),
    })
}

async fn outcome(State(control): State<Control>) -> Json<Value> {
    Json(match control.recorder.last_trial_outcome() {
        Some(outcome) => outcome_json(&outcome),
        None => Value::Null,
    })
}

async fn rig(State(control): State<Control>) -> Json<Value> {
    let balance = control.rig.handle_balance();
    let cameras: serde_json::Map<String, Value> = control
        .rig
        .stats()
        .into_iter()
        .map(|(serial, s)| {
            (
                serial,
                json!({
                    "initialized": s.initialized, "streaming": s.streaming, "dead": s.dead, "present": s.present,
                    "acquisitions": s.acquisitions, "grabbed": s.grabbed, "images_in_use": s.images_in_use,
                    "handles": s.handles, "streams": s.streams, "grab_waiters": s.grab_waiters,
                }),
            )
        })
        .collect();
    Json(json!({
        "handle_balance": {
            "camera_handles": balance.camera_handles, "stream_handles": balance.stream_handles,
            "images_in_use": balance.images_in_use, "system_refs": balance.system_refs,
        },
        "needs_restart": control.recorder.engine().needs_restart_reason(),
        "cameras": cameras,
    }))
}

fn control_router(control: Control) -> Router {
    Router::new()
        .route("/intervene", post(intervene))
        .route("/stall", post(stall))
        .route("/outcome", get(outcome))
        .route("/rig", get(rig))
        .with_state(control)
}

// ---------------------------------------------------------------------------
// Start-up
// ---------------------------------------------------------------------------

async fn loopback_listener() -> std::io::Result<(tokio::net::TcpListener, u16)> {
    loop {
        let listener = tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).await?;
        let port = listener.local_addr()?.port();
        // An ephemeral port is never 8000; fail closed anyway.
        if port != PRODUCTION_PORT {
            return Ok((listener, port));
        }
    }
}

async fn run(args: Args) -> Result<i32, String> {
    if std::env::var("MCT_PRODUCTION").is_ok_and(|v| v == "1") {
        return Err("the scripted end-to-end server refuses to run with MCT_PRODUCTION=1".to_owned());
    }
    let scenario = Scenario::from_yaml_file(&args.scenario).map_err(|e| format!("{}: {e}", args.scenario.display()))?;
    let rig = ScriptedRig::new(&scenario.rig).map_err(|e| format!("rig: {e}"))?;

    let state = build_state(ServerConfig::from_env());
    open_database(&state).await;

    let sinks = match args.encoder {
        EncoderChoice::X265 => x265_sinks(),
        EncoderChoice::Mock => mock_sinks(),
    };
    let mut parts = scripted::parts(&rig, sinks, roomy_host());
    let clock: Arc<dyn Clock> = Arc::new(PureWaitClock { scale: args.pure_wait_scale });
    parts.sched = Arc::new(acquisition_core::engine::LiveSchedSource::new(Arc::clone(&clock)));
    // The production system monitor (read-only /sys and /proc counters), so a
    // trial has `system_snapshots` exactly when Python's has.
    parts.monitors = Arc::new(acquisition_core::engine::SysmonMonitors::new(Arc::clone(&clock)));
    parts.clock = clock;
    parts.net = Arc::new(NoNet);
    parts.options = EngineOptions { buffer_mode: args.buffer_mode, ..EngineOptions::default() };
    let recorder = scripted::install(&state, parts).map_err(|e| format!("engine: {e:?}"))?;

    let app = build_router(state.clone());
    let signal = termination_signal().map_err(|e| e.to_string())?;
    let (listener, port) = loopback_listener().await.map_err(|e| e.to_string())?;
    let (control_listener, control_port) = loopback_listener().await.map_err(|e| e.to_string())?;
    let control = control_router(Control { rig, recorder });
    tokio::spawn(async move {
        if let Err(error) = axum::serve(control_listener, control).await {
            tracing::error!("rig control: {error}");
        }
    });

    let ports = json!({"port": port, "control_port": control_port}).to_string();
    let partial = args.port_file.with_extension("tmp");
    std::fs::write(&partial, ports).map_err(|e| format!("{}: {e}", partial.display()))?;
    std::fs::rename(&partial, &args.port_file).map_err(|e| format!("{}: {e}", args.port_file.display()))?;
    tracing::info!(
        "mct-acq-e2e (scripted backend, {:?} encoder, buffers.mode={}) on http://127.0.0.1:{port}, rig control on {control_port}",
        args.encoder,
        args.buffer_mode.as_str(),
    );
    let report = serve(listener, app, state, signal, ShutdownBounds::default()).await.map_err(|e| e.to_string())?;
    Ok(report.exit_code())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("mct-acq-e2e: {message}");
            return ExitCode::from(2);
        }
    };
    init_logging();
    let runtime = match tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            tracing::error!("cannot start the runtime: {error}");
            return ExitCode::from(2);
        }
    };
    match runtime.block_on(run(args)) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(_) => ExitCode::from(1),
        Err(error) => {
            tracing::error!("mct-acq-e2e: {error}");
            ExitCode::from(2)
        }
    }
}
