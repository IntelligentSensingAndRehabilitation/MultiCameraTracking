//! Everything `rs_engine` does after its arguments are parsed, generic over
//! the backend: the binary passes the linked SDK, the tests `ScriptedSpin`.
//!
//! Order of a hardware command ([`run`]):
//!
//! 1. `plan` / `--dry-run`: evaluate the gate, print the plan, stop.
//! 2. Refuse without an SDK, under `MCT_NO_HW=1`, on a failed gate, on a NIC
//!    that is not jumbo, on a run root outside `/data`, on an output path
//!    outside the run root, on a lock held by another run.
//! 3. Open the SDK behind the [`GatedSpin`] with the `SafetyPolicy` in test
//!    mode; start the run watchdog and the stop watch.
//! 4. The command. Around every trial the PTP watchdog samples the cameras
//!    (held, not streaming) through the engine's own status read, under the
//!    write-log phase `watchdog`. The engine runs on a [`RunSpin`] over the
//!    gated backend, so every trial is measured ([`crate::meter`]) and
//!    `record --synth-lanes K` adds SynthSpin lanes to the same engine.
//! 5. Always: restore, `DeInit`, release; `REPORT.json`; on an abort also
//!    `ABORTED.json` (plan §9.5).
//!
//! An **abort** is: SIGINT / SIGTERM / the stop file, a run-watchdog rule, a
//! PTP-watchdog violation, a refused `Init`, an engine error, or cameras that
//! were not all restored and released. It is latched once
//! ([`AbortLatch`]); from then on no trial starts (`Engine::shutdown`), a
//! running trial is stopped, and the exit status is 3. An abort that is
//! latched before the SDK is opened (a signal during the gate's NIC
//! measurement, say) opens nothing; one latched before configure skips
//! configure, so no camera is initialised or written.
//!
//! The safety policy's rig (`SafetyPolicy::set_rig`) is the cameras the
//! engine holds on the real backend. The engine reports the whole rig at
//! configure, SynthSpin lanes included; [`real_rig`] takes those out again,
//! because in test mode the interface's `ActionCommand` is allowed only while
//! every held camera is allowlisted, and a synthetic serial never is.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use acquisition_core::console::Console;
use acquisition_core::engine::{Engine, EngineOptions, MonitorFactory, SpinFactory, TrialOutcome};
use acquisition_core::engine_handle::{CameraStatus, EngineError, EngineHandle};
use acquisition_core::synth::{
    BankSpec, SynthBank, SynthOptions, SynthRig, SynthSpin, DEFAULT_STREAM_BUFFER_COUNT,
};
use acquisition_core::{Clock, SystemClock};
use encoder::capacity::Host as EncoderHost;
use encoder::sink::SinkFactory;
use serde_json::{json, Value};
use spin_api::policy::SafetyPolicy;
use spin_api::{Discover, NodeMapKind, NodeValue, RawCamera, SpinApi, SpinError, SpinResult};

use crate::cli::{exit, Cli, Command, Video, DEFAULT_IFACE, USAGE};
use crate::gate::{now_epoch, Gate, GateReport, PythonGate};
use crate::meter::Meter;
use crate::rig::{RunSpin, SynthPart};
use crate::session::{self, EngineSetup, RowStop, Session, StopWatch};
use crate::sinks::{RawTap, RunSinks, SessionsHeld, RAW_TAP_DIR};
use crate::spin_real::{self, fallback_table, read_named, AccessRule, GateConfig, GatedSpin, InitGate};
use crate::tap::{self, TapArgs};
use crate::watch::{epoch_now, write_aborted_json, AbortLatch, PtpWatchdog, RunWatchdog};
use crate::write_log::WriteLog;

/// Opens the SDK's system with the policy and the write log as event sink.
pub type Opener<S> = Arc<dyn Fn(Arc<SafetyPolicy>, &Arc<WriteLog>) -> SpinResult<S> + Send + Sync>;

/// Builds the SynthSpin rig of `--synth-lanes`: `(lanes, frames per second)`.
pub type SynthBuilder = Arc<dyn Fn(usize, f64) -> Result<SynthRig, String> + Send + Sync>;

/// The SynthSpin rig `rs_engine` uses: `lanes` cameras of the rig's geometry
/// (2048 x 1536 `BayerRG8`) at `fps`, on the built-in frame bank (a rendered
/// scene with modelled sensor noise; provisional, see
/// `acquisition_core::synth`), paced in real time with the default stream
/// buffer count.
///
/// # Errors
///
/// The bank or the rig cannot be built.
pub fn default_synth_rig(lanes: usize, fps: f64) -> Result<SynthRig, String> {
    let bank = Arc::new(SynthBank::generate(&BankSpec::default()).map_err(|e| e.to_string())?);
    let spec = SynthRig::rig_spec(lanes, &bank, fps, DEFAULT_STREAM_BUFFER_COUNT);
    SynthRig::with_spec(&spec, bank, &SynthOptions::default()).map_err(|e| e.to_string())
}

/// The process's side of a run: what differs between the `rs_engine` binary
/// and a test.
pub struct Host<S: SpinApi + 'static> {
    /// The SDK; `None` in a build without `link-spinnaker`.
    pub open: Option<Opener<S>>,
    /// The gate; `None` is the [`PythonGate`] the command line describes.
    pub gate: Option<Arc<dyn Gate>>,
    /// SIGINT or SIGTERM was received.
    pub stop: Arc<dyn Fn() -> bool + Send + Sync>,
    /// `MCT_NO_HW=1`.
    pub no_hw: bool,
    /// The run root's real path must be under this (`/data`, plan §9.4).
    pub data_root: Option<PathBuf>,
    /// Python's stdout of the engine.
    pub console: Arc<dyn Console>,
    /// The engine's system monitor; `None` is the host's.
    pub monitors: Option<Arc<dyn MonitorFactory>>,
    /// The `DeviceAccessStatus` rule of the pre-Init gate.
    pub access: AccessRule,
    /// The policy; `None` is the test-mode policy of the allocation's grants.
    pub policy: Option<Arc<SafetyPolicy>>,
    /// How long an aborted trial gets to tear down before its cameras are
    /// aborted (`Engine::shutdown`).
    pub abort_grace: Duration,
    /// Builds the SynthSpin lanes; `None` is [`default_synth_rig`].
    pub synth: Option<SynthBuilder>,
}

impl<S: SpinApi + 'static> Host<S> {
    /// The hardware host: `/data`, `DeviceAccessStatus` required, the
    /// process's `MCT_NO_HW`, stdout.
    pub fn hardware(open: Option<Opener<S>>, stop: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        Self {
            open,
            gate: None,
            stop,
            no_hw: std::env::var("MCT_NO_HW").is_ok_and(|v| v.trim() == "1"),
            data_root: Some(PathBuf::from("/data")),
            console: Arc::new(acquisition_core::console::StdoutConsole),
            monitors: None,
            access: AccessRule::Required,
            policy: None,
            abort_grace: Duration::from_secs(10),
            synth: None,
        }
    }
}

fn refuse(message: impl std::fmt::Display) -> i32 {
    eprintln!("rs_engine: REFUSED: {message}");
    exit::REFUSED
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `os.path.realpath` for a path that need not exist: the real path of its
/// deepest existing ancestor, then the rest. A path with a `..` component is
/// refused, so the result names the file the kernel will open.
///
/// # Errors
///
/// A `..` component, or the error of resolving the existing part.
pub fn real_path(path: &Path) -> Result<PathBuf, String> {
    if path.components().any(|c| c == Component::ParentDir) {
        return Err(format!("{} contains '..'", path.display()));
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_err(|e| e.to_string())?.join(path)
    };
    let mut existing = absolute.as_path();
    let mut rest = Vec::new();
    loop {
        match std::fs::canonicalize(existing) {
            Ok(real) => {
                return Ok(rest.iter().rev().fold(real, |path, part| path.join(part)));
            }
            Err(error) => match (existing.parent(), existing.file_name()) {
                (Some(parent), Some(name)) => {
                    rest.push(name.to_owned());
                    existing = parent;
                }
                _ => return Err(format!("{}: {error}", path.display())),
            },
        }
    }
}

/// The real path of the output location `path`, which must be inside `root`
/// (a real path) and never inside the production config directory
/// (`harness/safety.py: check_output_path`).
///
/// # Errors
///
/// Why the path is refused.
pub fn confine(what: &str, path: &Path, root: &Path, configs_dir: &Path) -> Result<PathBuf, String> {
    let real = real_path(path).map_err(|e| format!("{what}: {e}"))?;
    if let Ok(configs) = std::fs::canonicalize(configs_dir) {
        if real.starts_with(&configs) {
            return Err(format!(
                "{what} {} is under the production config directory {}",
                path.display(),
                configs_dir.display()
            ));
        }
    }
    if real.starts_with(root) {
        Ok(real)
    } else {
        Err(format!("{what} {} is outside {}", path.display(), root.display()))
    }
}

/// `hw.lock` and one lock per serial, as `harness/alloc.py: HwLock`
/// (exclusive `flock`, global first, then the serials sorted). The locks are
/// held until the files are dropped.
///
/// # Errors
///
/// A lock file cannot be opened, or is held by another run.
pub fn lock_hardware(root: &Path, serials: &BTreeSet<String>) -> Result<Vec<File>, String> {
    let locks = root.join("locks");
    std::fs::create_dir_all(&locks).map_err(|e| format!("{}: {e}", locks.display()))?;
    let mut paths = vec![root.join("hw.lock")];
    paths.extend(serials.iter().map(|s| locks.join(format!("{s}.lock"))));
    let mut held = Vec::new();
    for path in paths {
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        file.try_lock().map_err(|e| format!("{} is held by another run ({e})", path.display()))?;
        held.push(file);
    }
    Ok(held)
}

// ---------------------------------------------------------------------------
// Encoders
// ---------------------------------------------------------------------------

/// The encoder lanes of `--video mkv`, the host's capacity and, with NVENC in
/// play, the session pool's held count.
type MkvEncoder = (Arc<dyn SinkFactory>, EncoderHost, Option<SessionsHeld>);

#[cfg(feature = "ffmpeg-nvenc")]
fn mkv_encoder(cli: &Cli) -> Result<MkvEncoder, String> {
    use encoder::capacity::{resolve_host, EncoderConfig, PROVISIONAL_NVENC_SESSION_BUDGET};
    use encoder::gpu::NvencProbe;
    use encoder::mkv_nvenc::{probe_session, probe_vaapi, LibavSinkConfig, LibavSinkFactory};
    use encoder::session_pool::SessionPool;
    use encoder::sink::EncoderSetting;

    let setting = cli.encoder_setting();
    let budget = cli.nvenc_session_budget.unwrap_or(PROVISIONAL_NVENC_SESSION_BUDGET);
    let config = EncoderConfig {
        encoder: setting,
        codec: cli.codec,
        nvenc_session_budget: budget,
        ..EncoderConfig::provisional_dev_host()
    };
    let probe = if matches!(setting, EncoderSetting::Cpu | EncoderSetting::Vaapi) || !cli.codec.nvenc_capable() {
        NvencProbe::NotProbed
    } else {
        let mut reasons = Vec::new();
        let gpus: Vec<u32> = (0..2)
            .filter(|gpu| match probe_session(cli.codec, *gpu, 2048, 1536) {
                Ok(()) => true,
                Err(reason) => {
                    reasons.push(reason);
                    false
                }
            })
            .collect();
        if gpus.is_empty() {
            NvencProbe::Unavailable { reason: reasons.join("; ") }
        } else {
            NvencProbe::Usable { gpus }
        }
    };
    let host = resolve_host(&config, &probe).map_err(|e| e.to_string())?;
    let mut vaapi = encoder::vaapi::VaapiSettings::default();
    if let Some(device) = &cli.vaapi_device {
        vaapi.device = device.clone();
    }
    if let Some(qp) = cli.vaapi_qp {
        vaapi.qp = qp;
    }
    vaapi.low_power = cli.vaapi_low_power;
    if setting == EncoderSetting::Vaapi {
        probe_vaapi(cli.codec, &vaapi).map_err(|e| format!("encoder=vaapi but VAAPI is unavailable: {e}"))?;
    }
    let pool = SessionPool::new(budget);
    let mut nvenc = encoder::mkv_nvenc::NvencSettings { preset: cli.nvenc_preset.clone(), ..Default::default() };
    if let Some(bytes) = cli.nvenc_upload_chunk {
        nvenc.upload_chunk_bytes = bytes;
    }
    if let Some(fraction) = cli.nvenc_upload_pace {
        nvenc.upload_pace_fraction = fraction;
    }
    if let Some(cq) = cli.nvenc_cq {
        nvenc.cq = cq;
    }
    nvenc.validate()?;
    let mut cpu = encoder::x265_cpu::CpuEncoderSettings { x265_params: cli.x265_params.clone(), ..Default::default() };
    if let Some(preset) = &cli.x265_preset {
        cpu.x265_preset = preset.clone();
    }
    if let Some(preset) = &cli.x264_preset {
        cpu.x264_preset = preset.clone();
    }
    if let Some(crf) = cli.x265_crf {
        cpu.x265_crf = crf;
    }
    if let Some(crf) = cli.x264_crf {
        cpu.x264_crf = crf;
    }
    if let Some(q) = cli.mpeg4_qscale {
        cpu.mpeg4_qscale = q;
    }
    let sinks = LibavSinkFactory::new(LibavSinkConfig { setting, nvenc, cpu, vaapi }, pool.clone());
    let held: SessionsHeld = Arc::new(move || pool.held());
    Ok((Arc::new(sinks), host, Some(held)))
}

#[cfg(not(feature = "ffmpeg-nvenc"))]
fn mkv_encoder(_cli: &Cli) -> Result<MkvEncoder, String> {
    Err("--video mkv needs a build with the ffmpeg-nvenc feature (source env.sh, then \
         `cargo build -p acquisition-hw --features link-spinnaker,ffmpeg-nvenc`); \
         --video none records the sidecar JSON without video"
        .to_owned())
}

#[cfg(feature = "ffmpeg-nvenc")]
fn tap_sinks() -> Option<Arc<dyn SinkFactory>> {
    use encoder::mkv_nvenc::{LibavSinkConfig, LibavSinkFactory};
    use encoder::session_pool::SessionPool;
    use encoder::sink::EncoderSetting;

    let config = LibavSinkConfig { setting: EncoderSetting::Cpu, ..LibavSinkConfig::default() };
    Some(Arc::new(LibavSinkFactory::new(config, SessionPool::new(0))))
}

#[cfg(not(feature = "ffmpeg-nvenc"))]
fn tap_sinks() -> Option<Arc<dyn SinkFactory>> {
    None
}

/// `rs_engine encode-tap` with the given encoder lanes.
pub fn encode_tap(cli: &Cli, sinks: Option<&dyn SinkFactory>) -> i32 {
    let (Some(raw), Some(pixel_format), Some(fps), Some(bgr_dump), Some(out)) =
        (&cli.raw, &cli.pixel_format, cli.fps, &cli.bgr_dump, &cli.out)
    else {
        return refuse("encode-tap needs --raw, --pixel-format, --fps, --bgr-dump and --out");
    };
    let args = TapArgs {
        raw: raw.clone(),
        pixel_format: pixel_format.clone(),
        fps,
        codec: cli.codec,
        bgr_dump: bgr_dump.clone(),
        out: out.clone(),
    };
    match tap::encode_tap(&args, sinks) {
        Ok(summary) => {
            println!(
                "{}",
                json!({"frames": summary.frames, "width": summary.width, "height": summary.height,
                       "frames_written": summary.frames_written, "bgr_dump": bgr_dump, "out": out})
            );
            exit::OK
        }
        Err(error) => {
            eprintln!("rs_engine: encode-tap: {error}");
            exit::FAILED
        }
    }
}

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

fn status_json(status: &[CameraStatus]) -> Value {
    status
        .iter()
        .map(|s| {
            json!({
                "SerialNumber": s.serial_number, "Status": s.status, "PixelFormat": s.pixel_format,
                "BinningHorizontal": s.binning_horizontal, "BinningVertical": s.binning_vertical,
                "Width": s.width, "Height": s.height, "SyncOffset": s.sync_offset,
            })
        })
        .collect()
}

fn write_json(path: &Path, document: &Value, pretty: bool) {
    let text = if pretty { serde_json::to_string_pretty(document) } else { serde_json::to_string(document) };
    let temporary = path.with_extension("json.tmp");
    let written = std::fs::write(&temporary, text.unwrap_or_default() + "\n")
        .and_then(|()| std::fs::rename(&temporary, path));
    if let Err(error) = written {
        eprintln!("rs_engine: cannot write {}: {error}", path.display());
    }
}

/// The engine's records as `records.json` (Appendix A.5; the timestamp in
/// ISO form, where Python's `json.dump(default=repr)` writes a `repr`).
fn records_json(outcome: &TrialOutcome) -> Value {
    outcome
        .records
        .iter()
        .map(|r| {
            json!({
                "filename": r.filename, "timestamp_spread": r.timestamp_spread,
                "recording_timestamp": r.recording_timestamp.format("%Y-%m-%dT%H:%M:%S%.6f").to_string(),
                "duration": r.duration, "frame_skip_count": r.frame_skip_count,
            })
        })
        .collect()
}

fn trial_json(outcome: &TrialOutcome) -> Value {
    json!({
        "cam_serials": outcome.cam_serials,
        "aborted_cameras": outcome.aborted_cameras,
        "stop_failures": outcome.stop_failures,
        "sink_dropped": outcome.sink_dropped,
        "lanes": outcome.lanes.iter().map(|lane| lane.as_ref().map(|l| json!({
            "frames_pushed": l.frames_pushed, "frames_written": l.frames_written,
            "files": l.files, "truncated": l.truncated,
        }))).collect::<Vec<_>>(),
        "timespread_alert_count": outcome.timespread_alerts.count,
    })
}

fn listing(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The synthetic serials of `--synth-lanes` must not clash with an allocated
/// camera, and the first camera of the mixed rig must be a real one.
///
/// The engine sorts its cameras by string serial and latches the timestamp
/// of the first (`TimestampLatchValue`) to schedule `GevActionTime`. That
/// value must be on the real cameras' PTP time base: a synthetic lane's is
/// the host clock, so with a synthetic camera first the real cameras would
/// be scheduled far in the past or the future.
///
/// # Errors
///
/// Why the mixed rig is refused.
pub fn check_synth_serials(real: &BTreeSet<String>, synthetic: &[String]) -> Result<(), String> {
    if let Some(clash) = synthetic.iter().find(|serial| real.contains(*serial)) {
        return Err(format!("the synthetic serial {clash} is an allocated camera"));
    }
    // `BTreeSet<String>` and `min()` order as the engine's string sort.
    match (real.first(), synthetic.iter().min()) {
        (Some(first_real), Some(first_synth)) if first_synth < first_real => Err(format!(
            "the synthetic serial {first_synth} sorts before every allocated camera (first: {first_real}); \
             the engine schedules the action command from the first camera's timestamp latch, which \
             must be a real camera's"
        )),
        _ => Ok(()),
    }
}

/// The policy's rig without the SynthSpin lanes: the cameras the engine
/// holds on the real backend (see the module documentation).
pub fn real_rig(policy: &SafetyPolicy, synthetic: &[String]) {
    let held = policy.rig();
    if synthetic.iter().any(|serial| held.contains(serial)) {
        policy.set_rig(held.into_iter().filter(|serial| !synthetic.contains(serial)));
    }
}

/// `ptp_offset_start` / `ptp_offset_end` of a sidecar as `{serial: ns}`.
fn sidecar_offsets(sidecar: &Value, key: &str) -> Option<BTreeMap<String, i64>> {
    let offsets = sidecar.get(key)?.as_object()?;
    Some(offsets.iter().filter_map(|(serial, value)| Some((serial.clone(), value.as_i64()?))).collect())
}

fn abort_error(reason: impl Into<String>) -> EngineError {
    EngineError::new("WatchdogAbort", reason)
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

/// `rs_engine <args>`: parse and run. Returns the exit status.
pub fn main<S: SpinApi + 'static>(args: &[String], host: Host<S>) -> i32 {
    let cli = match Cli::parse(args) {
        Ok(Some(cli)) => cli,
        Ok(None) => {
            print!("{USAGE}");
            return exit::OK;
        }
        Err(error) => {
            eprintln!("rs_engine: {error}");
            return exit::REFUSED;
        }
    };
    run(&cli, host)
}

/// Run a parsed command. Returns the exit status.
pub fn run<S: SpinApi + 'static>(cli: &Cli, host: Host<S>) -> i32 {
    if cli.command == Command::EncodeTap {
        return encode_tap(cli, tap_sinks().as_deref());
    }
    let unix_time = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let run_id = cli.run_id_or(unix_time);
    let iface = cli
        .iface
        .clone()
        .or_else(|| std::env::var("NETWORK_INTERFACE").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| DEFAULT_IFACE.to_owned());
    let gate: Arc<dyn Gate> = host.gate.clone().unwrap_or_else(|| {
        let repo_root = cli
            .repo_root
            .clone()
            .or_else(|| std::env::var_os("MCT_REPO_ROOT").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../..")));
        Arc::new(PythonGate {
            python: cli.python.clone(),
            repo_root,
            allocation: cli.allocation_path(),
            iface: iface.clone(),
            configs_dir: cli.configs_dir.clone(),
            rx_seconds: cli.rx_seconds,
            proc_root: PathBuf::from("/proc"),
            sys_root: PathBuf::from("/sys"),
        })
    });
    let plan = cli.plan(&run_id, &iface);
    let dry_run = cli.dry_run || cli.command == Command::Plan;
    if !dry_run && host.open.is_none() {
        eprintln!(
            "rs_engine: built without the link-spinnaker feature: only plan, --dry-run, encode-tap \
             and --help work. Rebuild with `cargo build -p acquisition-hw --features link-spinnaker`."
        );
        return exit::REFUSED;
    }
    if !dry_run && host.no_hw {
        return refuse("MCT_NO_HW=1: this process must not open the Spinnaker system");
    }

    let report = gate.start();
    if dry_run {
        let document = json!({
            "plan": plan,
            "gate_ok": report.ok,
            "gate_failures": report.failures(),
            "gate": report.document,
            "ptp_gate_open": report.ptp_gate_open(now_epoch()),
            "would_run": report.ok,
            "sdk_linked": host.open.is_some(),
        });
        println!("{}", serde_json::to_string_pretty(&document).unwrap_or_default());
        return if report.ok { exit::OK } else { exit::REFUSED };
    }
    if !report.ok {
        eprintln!("rs_engine: REFUSED by the allocation / window gate:");
        for failure in report.failures() {
            eprintln!("  {failure}");
        }
        return exit::REFUSED;
    }
    if report.nic_mtu() != Some(9000) && !cli.allow_non_jumbo {
        return refuse(format!(
            "the MTU of {iface} is {:?}, not 9000 (plan §9.6); --allow-non-jumbo overrides",
            report.nic_mtu()
        ));
    }
    let Some(open) = host.open.clone() else { return exit::REFUSED };
    hardware(cli, &host, &open, &gate, &report, &run_id, &iface, plan)
}

/// What the commands share after the SDK is open.
struct Run<'a> {
    cli: &'a Cli,
    run_dir: PathBuf,
    log: Arc<WriteLog>,
    init_gate: Arc<InitGate>,
    latch: Arc<AbortLatch>,
    /// Latches an external stop request (signal, stop file) and returns
    /// whether an abort is latched.
    stop: Arc<dyn Fn() -> bool + Send + Sync>,
    ptp: PtpWatchdog,
    report: Value,
}

impl Run<'_> {
    /// Fail with the latched abort, if any.
    fn check_abort(&self) -> Result<(), EngineError> {
        // Not only the stop watch's poll: a request made a moment ago counts.
        (self.stop)();
        match self.latch.reason() {
            Some(reason) => Err(abort_error(reason)),
            None => Ok(()),
        }
    }

    /// The between-run PTP sample (cameras held, not streaming): the engine's
    /// own status read latches every camera, and the gate reads the PTP
    /// status behind each latch. Write-log phase `watchdog`.
    fn ptp_sample<S: SpinApi + 'static>(&mut self, engine: &Engine<S>, label: &str) -> Result<(), EngineError> {
        self.check_abort()?;
        let previous = self.log.set_phase("watchdog");
        self.init_gate.begin_ptp_sample();
        let status = engine.camera_status();
        let readings = self.init_gate.end_ptp_sample();
        self.log.set_phase(&previous);
        status?;
        let violations = self.ptp.sample_between_runs(&readings, epoch_now());
        if self.ptp.master_seen() && !self.init_gate.master_seen() {
            self.init_gate.note_master("(between-run sample)");
        }
        if !violations.is_empty() {
            self.latch.abort(format!("PTP watchdog ({label}): {}", violations.join("; ")));
        }
        self.check_abort()
    }

    /// Plan §9.3 watchdog (b): judge the offsets the engine read anyway at
    /// the start and the end of the trial. No camera access.
    fn check_run(&mut self, offsets: &RunOffsets) {
        let violations = self.ptp.check_run(&offsets.start, &offsets.end, epoch_now());
        if !violations.is_empty() {
            self.latch.abort(format!("PTP watchdog (in-run offsets): {}", violations.join("; ")));
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn hardware<S: SpinApi + 'static>(
    cli: &Cli,
    host: &Host<S>,
    open: &Opener<S>,
    gate: &Arc<dyn Gate>,
    gate_report: &GateReport,
    run_id: &str,
    iface: &str,
    plan: Value,
) -> i32 {
    let serials = gate_report.serials();
    if serials.is_empty() {
        return refuse("the allocation names no camera");
    }
    // `reset`: every camera named must be allocated and marked expendable.
    if cli.command == Command::Reset {
        let expendable = gate_report.grants().expendable;
        if let Some(outside) = cli.serials.iter().find(|s| !serials.contains(*s)) {
            return refuse(format!("--serials names camera {outside}, which is not in the allocation"));
        }
        if let Some(kept) = cli.serials.iter().find(|s| !expendable.contains(*s)) {
            return refuse(format!("--serials names camera {kept}, which the allocation does not mark expendable"));
        }
    }
    // Outputs: <root>/<run-id>, with the root's real path under /data (plan §9.4).
    let root = match std::fs::canonicalize(&cli.root) {
        Ok(root) => root,
        Err(error) => return refuse(format!("{}: {error}", cli.root.display())),
    };
    if let Some(data_root) = &host.data_root {
        if !root.starts_with(data_root) {
            return refuse(format!("the run root {} is not under {}", root.display(), data_root.display()));
        }
    }
    // Every output location is checked before anything is created.
    let confined = |what: &str, path: &Path, inside: &Path| confine(what, path, inside, &cli.configs_dir);
    let run_dir = match confined("the run directory", &root.join(run_id), &root) {
        Ok(path) => path,
        Err(error) => return refuse(error),
    };
    let log_path = match &cli.write_log {
        Some(path) => match confined("--write-log", path, &root) {
            Ok(path) => path,
            Err(error) => return refuse(error),
        },
        None => run_dir.join("rust_write_log.jsonl"),
    };
    let output_dir = match &cli.output_dir {
        Some(path) => match confined("--output-dir", path, &root) {
            Ok(path) => path,
            Err(error) => return refuse(error),
        },
        None => run_dir.clone(),
    };
    let recording = match &cli.recording {
        Some(path) => match confined("--recording", path, &run_dir) {
            Ok(path) => Some(path),
            Err(error) => return refuse(error),
        },
        None => None,
    };
    if let Err(error) = std::fs::create_dir_all(&run_dir) {
        return refuse(format!("{}: {error}", run_dir.display()));
    }
    for parent in [log_path.parent(), recording.as_deref().and_then(Path::parent)].into_iter().flatten() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            return refuse(format!("{}: {error}", parent.display()));
        }
    }
    let config = match (&cli.config, cli.command.needs_config()) {
        (Some(base), true) => {
            let generated = gate.generate_test_config(base, &root.join("configs"));
            match (generated.ok, generated.test_config()) {
                (true, Some(path)) => Some(path),
                _ => return refuse(format!("test config: {}", generated.failures().join("; "))),
            }
        }
        _ => None,
    };
    let (sinks, encoder_host, sessions): MkvEncoder = match cli.video() {
        Video::None => (Arc::new(session::NullSinks), session::null_host(), None),
        Video::Mkv => match mkv_encoder(cli) {
            Ok(encoder) => encoder,
            Err(error) => return refuse(error),
        },
    };
    // `--synth-lanes`: the SynthSpin rig (no camera, no SDK) and a copy of the
    // test config that lists its serials after the allocated cameras.
    let (config, synth) = match (config, cli.synth_lanes) {
        (Some(test_config), lanes) if lanes > 0 => {
            let build = host.synth.clone().unwrap_or_else(|| Arc::new(default_synth_rig));
            let rig = match build(lanes, cli.synth_fps) {
                Ok(rig) => rig,
                Err(error) => return refuse(format!("--synth-lanes: {error}")),
            };
            if let Err(error) = check_synth_serials(&serials, rig.serials()) {
                return refuse(format!("--synth-lanes: {error}"));
            }
            let generated = gate.synth_config(&test_config, rig.serials());
            match (generated.ok, generated.test_config()) {
                (true, Some(path)) => (Some(path), Some(rig)),
                _ => return refuse(format!("--synth-lanes: {}", generated.failures().join("; "))),
            }
        }
        (config, _) => (config, None),
    };
    let meter = Meter::new();
    let tap = (cli.raw_tap > 0).then(|| RawTap::new(run_dir.join(RAW_TAP_DIR), cli.raw_tap));
    let sinks = Arc::new(RunSinks::new(sinks, Arc::clone(&meter), tap.clone(), sessions));
    if let Some(outside) = cli.allow_ptp_master.iter().find(|serial| !serials.contains(serial.as_str())) {
        return refuse(format!("--allow-ptp-master names camera {outside}, which is not in the allocation"));
    }
    let _locks = match lock_hardware(&root, &serials) {
        Ok(locks) => locks,
        Err(error) => return refuse(error),
    };
    let policy = match &host.policy {
        Some(policy) => Arc::clone(policy),
        None => match SafetyPolicy::test({
            let mut grants = gate_report.grants();
            // DeviceReset needs allow_destructive (and expendable, and the PTP
            // window): only the reset command grants it.
            grants.allow_destructive = cli.command == Command::Reset;
            grants
        }) {
            Ok(policy) => Arc::new(policy),
            Err(error) => return refuse(error),
        },
    };
    // Plan §9.3 PTP gate: allow_ptp_enable AND an idle window that contains
    // now; the InitGate closes it again when a camera reads Master.
    let ptp_gate_open = gate_report.ptp_gate_open(now_epoch());
    policy.set_ptp_window(ptp_gate_open);
    let log = match WriteLog::to_file(&log_path) {
        Ok(log) => log,
        Err(error) => return refuse(format!("{}: {error}", log_path.display())),
    };
    let init_gate = InitGate::new(
        GateConfig {
            access: host.access,
            packet_size_change: gate_report.packet_size_change(),
            ptp_gate_open,
            // `reset` writes nothing but DeviceReset, which returns the camera to
            // its power-on state: there is nothing to restore.
            restore: !cli.no_restore && cli.command != Command::Reset,
            settings_dump: cli.settings_dump,
            evidence_ttl: Duration::from_secs_f64(cli.evidence_ttl_s),
            ..GateConfig::hardware(serials.iter().cloned())
        },
        Arc::clone(gate) as Arc<dyn spin_real::HostEvidence>,
        Some(Arc::clone(&log)),
    );
    init_gate.close_ptp_window_of(Arc::clone(&policy));
    if cli.command == Command::Reset {
        init_gate.keep_ptp_window_for(cli.allow_ptp_master.iter().cloned());
    }
    let latch = AbortLatch::new();
    // An external stop is an abort; the latch is what every step reads.
    let external_stop: Arc<dyn Fn() -> bool + Send + Sync> = {
        let (stop, stop_file, latch) = (Arc::clone(&host.stop), cli.stop_file.clone(), Arc::clone(&latch));
        Arc::new(move || {
            if stop() {
                latch.abort("stop requested (SIGINT / SIGTERM)");
            } else if stop_file.as_deref().is_some_and(Path::exists) {
                latch.abort("stop requested (stop file)");
            }
            latch.aborted()
        })
    };
    let mut run = Run {
        cli,
        run_dir: run_dir.clone(),
        log: Arc::clone(&log),
        init_gate: Arc::clone(&init_gate),
        latch: Arc::clone(&latch),
        stop: Arc::clone(&external_stop),
        ptp: PtpWatchdog::new(serials.iter().cloned()),
        report: json!({
            "schema": "mct-rs-engine-report", "version": 1, "stack": "rust",
            "command": cli.command.as_str(), "run_id": run_id, "run_dir": run_dir,
            "plan": plan, "gate": gate_report.document, "config": config,
            "encoder_topology": cli.encoder_topology.map(crate::cli::Topology::as_str),
            "encoder": cli.encoder_setting().as_str(), "codec": cli.codec.as_str(),
            "synth_lanes": cli.synth_lanes,
            "synth_serials": synth.as_ref().map(|rig| rig.serials().to_vec()),
            "write_log": log_path, "ptp_gate_open": ptp_gate_open,
            "status": "failed", "released": false,
        }),
    };
    if !cli.allow_ptp_master.is_empty() {
        eprintln!(
            "rs_engine: OVERRIDE --allow-ptp-master: a PTP Master is accepted on {} (the PTP gate still closes \
             when it is seen)",
            cli.allow_ptp_master.join(", ")
        );
        run.ptp.allow_master(cli.allow_ptp_master.iter().cloned());
    }
    let watchdog = RunWatchdog::spawn(
        Arc::clone(gate),
        root.clone(),
        gate_report.endpoints(),
        gate_report.rx_dropped(),
        Duration::from_secs_f64(cli.watch_interval_s),
        Arc::clone(&latch),
    );
    if !watchdog.running() {
        return refuse("the run watchdog thread could not be started");
    }
    let outcome = if cli.command == Command::Reset {
        reset_command(&mut run, open, &policy, &*host.console)
    } else if matches!(cli.command, Command::Status | Command::H2Errors) {
        without_engine(&mut run, open, &policy, &serials)
    } else {
        let Some(config) = config else { return refuse("no config") };
        let setup = Setup {
            config,
            output_dir,
            recording,
            sinks,
            encoder_host,
            iface: iface.to_owned(),
            serials: serials.clone(),
            synth,
            meter,
            tap,
        };
        with_engine(&mut run, host, open, &policy, setup)
    };
    run.report["watchdog_rounds"] = json!(watchdog.finish());
    finish(run, outcome)
}

/// How a command ended, before the report is closed.
struct Outcome {
    /// `Ok(verdict)`, or the error that ended the command.
    worked: Result<bool, String>,
    /// `close()` failed.
    close_error: Option<String>,
}

fn reset_command<S: SpinApi + 'static>(
    run: &mut Run<'_>,
    open: &Opener<S>,
    policy: &Arc<SafetyPolicy>,
    console: &dyn Console,
) -> Outcome {
    let cli = run.cli;
    run.log.set_phase("reset_cameras");
    if let Err(error) = run.check_abort() {
        return Outcome { worked: Err(format!("{}: {error}", error.exception_type)), close_error: None };
    }
    let targets: BTreeSet<String> = cli.serials.iter().cloned().collect();
    let gated_open = || -> SpinResult<GatedSpin<S>> {
        open(Arc::clone(policy), &run.log).map(|system| GatedSpin::new(system, Arc::clone(&run.init_gate)))
    };
    let stop = Arc::clone(&run.stop);
    let timing = crate::reset::ResetTiming {
        settle: Duration::from_secs_f64(cli.reset_settle_s),
        timeout: Duration::from_secs_f64(cli.reset_timeout_s.max(cli.reset_settle_s)),
        poll: Duration::from_millis(500),
    };
    let worked = crate::reset::reset_and_wait(&gated_open, &targets, console, &|| stop(), timing);
    let worked = match worked {
        Ok((value, verdict)) => {
            println!("{}", serde_json::to_string_pretty(&value).unwrap_or_default());
            run.report["result"] = value;
            Ok(verdict)
        }
        Err(error) => Err(error.to_string()),
    };
    run.report["writes"] = json!(run.log.count("write") + run.log.count("execute"));
    Outcome { worked, close_error: None }
}

fn without_engine<S: SpinApi + 'static>(
    run: &mut Run<'_>,
    open: &Opener<S>,
    policy: &Arc<SafetyPolicy>,
    serials: &BTreeSet<String>,
) -> Outcome {
    let cli = run.cli;
    run.log.set_phase(if cli.command == Command::Status { "watchdog" } else { cli.command.as_str() });
    if let Err(error) = run.check_abort() {
        return Outcome { worked: Err(format!("{}: {error}", error.exception_type)), close_error: None };
    }
    let worked = open(Arc::clone(policy), &run.log).and_then(|system| {
        let result = if cli.command == Command::Status {
            let visible: Vec<Value> = system
                .cameras(Discover::PYSPIN_SYSTEM)?
                .iter()
                .map(|camera| {
                    let serial = camera
                        .node_map(NodeMapKind::TlDevice)
                        .ok()
                        .and_then(|map| read_named(&map, "DeviceSerialNumber"))
                        .and_then(|value| match value {
                            NodeValue::Str(serial) if !serial.is_empty() => Some(serial),
                            _ => None,
                        });
                    let allowlisted = serial.as_ref().is_some_and(|s| serials.contains(s));
                    json!({"serial": serial, "allowlisted": allowlisted})
                })
                .collect();
            let gated = GatedSpin::new(system, Arc::clone(&run.init_gate));
            let sample = if (run.stop)() {
                Err(SpinError::Camera("stop requested before the PTP sample".to_owned()))
            } else {
                session::ptp_status(&gated, serials)
            };
            let released = gated.release_instance();
            let (readings, errors) = sample?;
            released?;
            let violations = run.ptp.sample_between_runs(&readings, epoch_now());
            if run.ptp.master_seen() {
                run.init_gate.note_master("(status)");
            }
            let value = json!({
                "visible": visible,
                "ptp": readings.iter().map(|(s, r)| (s.clone(), r.to_json())).collect::<serde_json::Map<_, _>>(),
                "read_errors": errors,
                "violations": violations,
                "ok": violations.is_empty(),
            });
            (value, violations.is_empty())
        } else {
            let serial = cli.serial.clone().unwrap_or_default();
            if !serials.contains(&serial) {
                return Err(SpinError::Camera(format!("camera {serial} is not in the allocation")));
            }
            let samples = spin_real::h2_safe_errors(&system, &serial)?;
            system.release_instance()?;
            let value = json!({
                "serial": serial,
                "samples": samples.iter().map(|s| s.to_json()).collect::<Vec<_>>(),
                "fallback_table": fallback_table(),
            });
            (value, true)
        };
        Ok(result)
    });
    let worked = match worked {
        Ok((value, verdict)) => {
            println!("{}", serde_json::to_string_pretty(&value).unwrap_or_default());
            run.report["result"] = value;
            Ok(verdict)
        }
        Err(error) => Err(error.to_string()),
    };
    run.report["writes"] = json!(run.log.count("write") + run.log.count("execute"));
    Outcome { worked, close_error: None }
}

struct Setup {
    config: PathBuf,
    output_dir: PathBuf,
    recording: Option<PathBuf>,
    sinks: Arc<RunSinks>,
    encoder_host: EncoderHost,
    iface: String,
    /// The allocated (real) serials.
    serials: BTreeSet<String>,
    /// The SynthSpin lanes of `--synth-lanes`.
    synth: Option<SynthRig>,
    meter: Arc<Meter>,
    /// `--raw-tap`.
    tap: Option<Arc<RawTap>>,
}

/// What a finished trial leaves for [`Meter::report`].
struct Measured {
    serials: Vec<String>,
    sink_dropped: Vec<u64>,
    /// The trial had encoder lanes.
    recorded: bool,
}

/// The PTP offsets the engine itself read around a trial (the sidecars'
/// `ptp_offset_start` and `ptp_offset_end`).
#[derive(Debug, Default)]
struct RunOffsets {
    start: BTreeMap<String, i64>,
    end: BTreeMap<String, i64>,
}

/// Read the trial's sidecars (`<filename>.json` of each record). The meter
/// gets the engine's own stream-stat deltas (`camera_stream_stats`; only the
/// final sidecar carries them). Returned are the engine's PTP offsets: the
/// start offsets of the first sidecar that has them, the end offsets of the
/// last.
fn merge_sidecars(meter: &Meter, outcome: &TrialOutcome) -> RunOffsets {
    let mut offsets = RunOffsets::default();
    let mut start_seen = false;
    for record in &outcome.records {
        let path = PathBuf::from(format!("{}.json", record.filename));
        match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|bytes| {
            serde_json::from_slice::<Value>(&bytes).map_err(|e| e.to_string())
        }) {
            Ok(sidecar) => {
                meter.merge_sidecar_stats(&sidecar);
                if let (false, Some(start)) = (start_seen, sidecar_offsets(&sidecar, "ptp_offset_start")) {
                    offsets.start = start;
                    start_seen = true;
                }
                if let Some(end) = sidecar_offsets(&sidecar, "ptp_offset_end") {
                    offsets.end = end;
                }
            }
            Err(error) => eprintln!("rs_engine: cannot read the sidecar {}: {error}", path.display()),
        }
    }
    offsets
}

fn with_engine<S: SpinApi + 'static>(
    run: &mut Run<'_>,
    host: &Host<S>,
    open: &Opener<S>,
    policy: &Arc<SafetyPolicy>,
    setup: Setup,
) -> Outcome {
    let cli = run.cli;
    // A stop that is already latched (during the gate, the locks, the encoder
    // probe) opens no SDK.
    if let Err(error) = run.check_abort() {
        return Outcome { worked: Err(format!("{}: {error}", error.exception_type)), close_error: None };
    }
    let meter = Arc::clone(&setup.meter);
    let synth_serials: Vec<String> = setup.synth.as_ref().map(|rig| rig.serials().to_vec()).unwrap_or_default();
    let factory: SpinFactory<RunSpin<GatedSpin<S>, SynthSpin>> = {
        let (open, policy, log, init_gate) =
            (Arc::clone(open), Arc::clone(policy), Arc::clone(&run.log), Arc::clone(&run.init_gate));
        let (synth, real_serials, meter) = (setup.synth.clone(), setup.serials.clone(), Arc::clone(&meter));
        Arc::new(move || {
            let real = GatedSpin::new(open(Arc::clone(&policy), &log)?, Arc::clone(&init_gate));
            // The SynthSpin lanes: their own backend, their own serials.
            let lanes = synth.as_ref().map(|rig| {
                Arc::new(SynthPart {
                    spin: rig.system(),
                    serials: rig.serials().iter().cloned().collect(),
                    attach_to: real_serials.clone(),
                })
            });
            Ok(RunSpin::new(real, lanes, Arc::clone(&meter)))
        })
    };
    let synth_before = setup.synth.as_ref().map(SynthRig::stats);
    let row_stop = cli.stop_after_frames.map(RowStop::new);
    let engine_setup = EngineSetup {
        sinks: Arc::clone(&setup.sinks) as Arc<dyn SinkFactory>,
        encoder_host: setup.encoder_host,
        console: Arc::clone(&host.console),
        monitors: host.monitors.clone(),
        clock: None,
        options: EngineOptions::default(),
        row_stop: row_stop.clone(),
        meter: Some(Arc::clone(&meter)),
    };
    let Session { engine, bus } = match session::build_engine(factory, Some(Arc::clone(policy)), engine_setup) {
        Ok(session) => session,
        Err(error) => {
            return Outcome { worked: Err(format!("{}: {error}", error.exception_type)), close_error: None };
        }
    };
    let watch = {
        let (planned, external_stop, meter) = (row_stop.clone(), Arc::clone(&run.stop), Arc::clone(&meter));
        StopWatch::spawn_with_abort(
            &engine,
            move || {
                // The stop watch's poll doubles as the meter's off-path tick.
                meter.poll();
                planned.as_ref().is_some_and(|stop| stop.requested())
            },
            move || external_stop(),
            host.abort_grace,
        )
    };
    let frames = cli.trial_frames();
    let mut out = std::io::stdout();
    let mut measured: Option<Measured> = None;
    let mut work = || -> Result<bool, EngineError> {
        if !watch.running() {
            return Err(abort_error("the stop watch thread could not be started"));
        }
        // A stop latched while the SDK was opened: no Init, no configure write.
        run.check_abort()?;
        let status = session::configure(&engine, &setup.config, Some(&run.log), &mut out);
        // Also after a failed configure: the engine has reported its rig.
        real_rig(policy, &synth_serials);
        let status = status?;
        run.report["camera_status"] = status_json(&status);
        // Cameras found with IEEE1588 off were enabled by configure: their
        // offsets are judged only after the convergence gate.
        // The watchdog judges the cameras this run holds (the test config's),
        // not every camera of the allocation: the others are never latched.
        run.ptp.scope_to(status.iter().map(|s| s.serial_number.to_string()));
        let enabled = run.init_gate.ptp_enabled();
        run.ptp.note_ptp_enabled(enabled);
        run.ptp_sample(&engine, "before the run")?;
        match cli.command {
            Command::Configure => {
                println!("{}", serde_json::to_string_pretty(&run.report["camera_status"]).unwrap_or_default());
                let deadline = Instant::now() + Duration::from_secs_f64(cli.hold_s);
                while Instant::now() < deadline && !run.latch.aborted() {
                    std::thread::sleep(Duration::from_millis(50));
                }
                run.check_abort()?;
                Ok(true)
            }
            Command::ValidateSync => {
                let result =
                    session::validate_sync(&engine, frames, cli.threshold_ms, Some(&run.log), &mut out);
                // No lanes and no sidecar: the grab-side figures only.
                measured = Some(Measured { serials: meter.serials(), sink_dropped: Vec::new(), recorded: false });
                let result = result?;
                run.report["validation"] =
                    serde_json::from_str(&session::sync_validation_json(&result)).unwrap_or(Value::Null);
                run.ptp_sample(&engine, "after the run")?;
                Ok(result.passed)
            }
            _ => {
                let nic = Some(setup.iface.as_str());
                let outcome = if cli.command == Command::DiagRecording {
                    session::diag_recording(&engine, &setup.output_dir, frames, nic, Some(&run.log), &mut out)?
                } else {
                    let base = match (&setup.recording, &cli.trial) {
                        (Some(recording), _) => recording.clone(),
                        (None, Some(trial)) => {
                            let directory = run.run_dir.join("rust");
                            std::fs::create_dir_all(&directory)
                                .map_err(|e| EngineError::new("OSError", format!("{}: {e}", directory.display())))?;
                            let stamp = SystemClock.local_now().format("%Y%m%d_%H%M%S");
                            directory.join(format!("{trial}_{stamp}"))
                        }
                        (None, None) => run.run_dir.join(&cli.name),
                    };
                    run.report["recording_path"] = json!(base);
                    let outcome = session::record(&engine, &base, frames, nic, Some(&run.log))?;
                    if cli.trial.is_some() {
                        write_json(&run.run_dir.join("records.json"), &records_json(&outcome), false);
                        run.report["records_file"] = json!("records.json");
                        run.report["trial_name"] = json!(cli.trial);
                    }
                    if let Some(directory) = base.parent().filter(|d| *d != run.run_dir.as_path()) {
                        run.report["recording"] = json!(listing(directory));
                    }
                    outcome
                };
                let offsets = merge_sidecars(&meter, &outcome);
                run.check_run(&offsets);
                measured = Some(Measured {
                    serials: outcome.cam_serials.clone(),
                    sink_dropped: outcome.sink_dropped.clone(),
                    recorded: true,
                });
                run.report["records"] = records_json(&outcome);
                run.report["trial"] = trial_json(&outcome);
                if let Some(tap) = &setup.tap {
                    let index = tap.write_index().map_err(|e| EngineError::new("OSError", format!("raw tap: {e}")))?;
                    run.report["raw_tap"] = json!({
                        "directory": RAW_TAP_DIR, "index": index.file_name().map(|n| n.to_string_lossy()),
                        "frames_per_end": tap.frames, "lanes": tap.written(),
                    });
                }
                if let Some(stop) = &row_stop {
                    run.report["stop_after_frames"] = json!(cli.stop_after_frames);
                    run.report["stop_requested_at"] = json!(stop.requested_at());
                    run.report["rows_seen"] = json!(stop.rows_seen());
                }
                if let Some(failure) = outcome.failure {
                    return Err(failure);
                }
                run.ptp_sample(&engine, "after the run")?;
                Ok(true)
            }
        }
    };
    let worked = work().map_err(|error| format!("{}: {error}", error.exception_type));
    drop(watch);
    // Always: restore (inside DeInit), DeInit, release.
    let closed = session::close(&engine, Some(&run.log));
    run.report["needs_restart"] = json!(engine.needs_restart_reason());
    run.report["statuses"] = json!(bus.statuses());
    drop(engine);
    // After the engine is gone, so that the encoder sessions it held count
    // as closed (or show as a leak).
    if let Some(measured) = measured {
        let fields = meter.report(
            &measured.serials,
            &measured.sink_dropped,
            measured.recorded,
            setup.sinks.sessions_held(),
        );
        for (key, value) in fields.as_object().into_iter().flatten() {
            run.report[key] = value.clone();
        }
        // The SynthSpin pools' own drop counter (QA §6.3 "simulated Spinnaker
        // drops"): frames discarded because no stream buffer was free, between
        // two frames the recording delivered. Frames discarded after a lane's
        // last `GetNextImage` (`dropped_tail`: the camera keeps streaming until
        // `EndAcquisition` while the trial is torn down) never reach the
        // recording and are reported apart, as `synth_drops_tail`. The real
        // cameras' `StreamDroppedFrameCount` delta excludes them the same way:
        // its end sample is taken when the grab thread ends
        // (`tl_stream_sampling.end_sample_at = grab_end`).
        let mut synth_drops_tail = 0_u64;
        let synth_drops = match (&setup.synth, &synth_before) {
            (Some(rig), Some(before)) => {
                let after = rig.stats();
                run.report["synth"] = json!(after
                    .iter()
                    .map(|(serial, stats)| {
                        let earlier = before.get(serial).copied().unwrap_or_default();
                        (serial.clone(), json!({
                            "arrived": stats.arrived - earlier.arrived,
                            "delivered": stats.delivered - earlier.delivered,
                            "dropped": stats.dropped - earlier.dropped,
                            "dropped_tail": stats.dropped_tail - earlier.dropped_tail,
                            "high_water": stats.high_water, "buffer_count": stats.buffer_count,
                        }))
                    })
                    .collect::<serde_json::Map<_, _>>());
                let mut in_recording = 0_u64;
                for (serial, stats) in &after {
                    let earlier = before.get(serial).copied().unwrap_or_default();
                    let tail = stats.dropped_tail - earlier.dropped_tail;
                    synth_drops_tail += tail;
                    in_recording += (stats.dropped - earlier.dropped).saturating_sub(tail);
                }
                in_recording
            }
            _ => 0_u64,
        };
        run.report["metrics"]["synth_drops"] = json!(synth_drops);
        run.report["metrics"]["synth_drops_tail"] = json!(synth_drops_tail);
    }
    Outcome { worked, close_error: closed.err().map(|e| format!("{}: {e}", e.exception_type)) }
}

/// Close the report, write `REPORT.json` (and `ABORTED.json`), and decide the
/// exit status.
fn finish(mut run: Run<'_>, outcome: Outcome) -> i32 {
    let cli = run.cli;
    let gate_part = run.init_gate.report();
    for key in
        ["found_state", "restore", "unrestored", "initialised", "settings_dump", "ptp_master_seen", "ptp_enabled"]
    {
        if let Some(value) = gate_part.get(key) {
            run.report[key] = value.clone();
        }
    }
    run.report["ptp_master_override"] = run.ptp.master_override();
    // A run that initialised no camera has nothing to release or restore.
    let initialised = gate_part["initialised"].as_array().is_some_and(|a| !a.is_empty());
    let released = if cli.command == Command::Reset {
        // A reset camera's DeInit may fail (it is rebooting). Its control
        // channel is free when it re-enumerates with an open access status.
        let result = &run.report["result"];
        outcome.close_error.is_none()
            && (!initialised
                || gate_part["released"] == json!(true)
                || (result["not_back"].as_array().is_some_and(Vec::is_empty)
                    && result["missing"].as_array().is_some_and(Vec::is_empty)))
    } else {
        outcome.close_error.is_none() && (!initialised || gate_part["released"] == json!(true))
    };
    let restored = cli.no_restore
        || cli.command == Command::Reset
        || gate_part["restore"].as_object().is_some_and(|m| m.values().all(|r| r["ok"] == json!(true)))
            && gate_part["unrestored"].as_array().is_some_and(Vec::is_empty);
    run.report["released"] = json!(released);
    run.report["restored"] = json!(restored);
    run.report["ptp_samples"] = json!(run.ptp.samples());
    run.report["write_log_error"] = json!(run.log.io_error());
    if let Some(error) = &outcome.close_error {
        run.report["close_error"] = json!(error);
        eprintln!("rs_engine: close failed: {error}");
    }
    if let Err(error) = &outcome.worked {
        run.report["error"] = json!(error);
        eprintln!("rs_engine: {error}");
    }
    // The first reason wins: a latched abort, then the command's error, then
    // cameras that were not left as found.
    let reason = run.latch.reason().or_else(|| outcome.worked.clone().err()).or_else(|| {
        (!released || !restored).then(|| {
            format!(
                "the cameras were not all restored and released (released: {released}, restored: {restored})"
            )
        })
    });
    let code = match (&reason, &outcome.worked) {
        (Some(_), _) => exit::ABORTED,
        (None, Ok(true)) => exit::OK,
        (None, _) => exit::FAILED,
    };
    run.report["status"] = json!(match code {
        exit::OK => "ok",
        exit::ABORTED => "aborted",
        _ => "failed",
    });
    if let Some(reason) = &reason {
        run.report["reason"] = json!(reason);
        let details = json!({
            "run_id": run.report["run_id"], "found_state": run.report["found_state"],
            "restore": run.report["restore"], "released": released, "restored": restored,
            "error": run.report.get("error"),
        });
        if let Err(error) = write_aborted_json(&run.run_dir, reason, &details) {
            eprintln!("rs_engine: cannot write ABORTED.json: {error}");
        }
        eprintln!("rs_engine: ABORTED: {reason}");
    }
    write_json(&run.run_dir.join("REPORT.json"), &run.report, true);
    eprintln!("rs_engine: {} -> {}", run.report["status"], run.run_dir.join("REPORT.json").display());
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_path_resolves_the_existing_part_and_refuses_dot_dot() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        std::fs::create_dir(root.join("run")).unwrap();
        assert_eq!(real_path(&root.join("run/a/b.json")).unwrap(), root.join("run/a/b.json"));
        assert!(real_path(&root.join("run/../../x")).unwrap_err().contains("'..'"));
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), root.join("link")).unwrap();
            let real = real_path(&root.join("link/new/file")).unwrap();
            assert!(real.starts_with(std::fs::canonicalize(outside.path()).unwrap()), "{}", real.display());
            let error = confine("--output-dir", &root.join("link/new"), &root, Path::new("/nonexistent")).unwrap_err();
            assert!(error.contains("is outside"), "{error}");
        }
    }

    #[test]
    fn confine_keeps_outputs_inside_the_root_and_out_of_the_configs() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let configs = root.join("prod_configs");
        std::fs::create_dir(&configs).unwrap();
        let ok = confine("--write-log", &root.join("r1/log.jsonl"), &root, &configs).unwrap();
        assert_eq!(ok, root.join("r1/log.jsonl"));
        for (path, needle) in [
            (root.join("r1/../../x"), "'..'"),
            (PathBuf::from("/tmp/elsewhere/log.jsonl"), "is outside"),
            (configs.join("x.jsonl"), "production config directory"),
        ] {
            let error = confine("--write-log", &path, &root, &configs).unwrap_err();
            assert!(error.contains(needle), "{}: {error}", path.display());
        }
        // --recording is confined to the run directory, not just the root.
        let error = confine("--recording", &root.join("other/rust/rec"), &root.join("r1"), &configs).unwrap_err();
        assert!(error.contains("is outside"), "{error}");
    }

    #[test]
    fn a_mixed_rig_starts_with_a_real_camera_and_shares_no_serial() {
        let set = |serials: &[&str]| serials.iter().map(|s| (*s).to_owned()).collect::<BTreeSet<_>>();
        let synth = ["24100002".to_owned(), "24100001".to_owned()];
        assert!(check_synth_serials(&set(&["20150962", "23280538"]), &synth).is_ok());
        // One real camera before the lanes is enough.
        assert!(check_synth_serials(&set(&["23280538", "25000001"]), &synth).is_ok());
        let error = check_synth_serials(&set(&["24100001", "20150962"]), &synth).unwrap_err();
        assert!(error.contains("24100001 is an allocated camera"), "{error}");
        let error = check_synth_serials(&set(&["24100003", "25000001"]), &synth).unwrap_err();
        assert!(error.contains("24100001 sorts before every allocated camera (first: 24100003)"), "{error}");
        // The engine's sort is on strings: "9" sorts after "24100001".
        assert!(check_synth_serials(&set(&["9"]), &synth).is_err());
        assert!(check_synth_serials(&set(&["20150962"]), &[]).is_ok());
    }

    #[test]
    fn the_policys_rig_keeps_the_real_cameras_only() {
        use spin_api::policy::{PolicyTarget, TestGrants};
        let grants = TestGrants {
            allowlist: ["24000001".to_owned(), "24000002".to_owned()].into(),
            ..TestGrants::default()
        };
        let policy = SafetyPolicy::test(grants).unwrap();
        let synth = ["24100001".to_owned(), "24100002".to_owned()];
        // What the engine reports at configure of a mixed rig.
        policy.set_rig(["24000001", "24000002", "24100001", "24100002"]);
        assert!(policy.check_execute(PolicyTarget::interface(), "ActionCommand").is_err());
        real_rig(&policy, &synth);
        assert_eq!(policy.rig(), ["24000001".to_owned(), "24000002".to_owned()].into());
        policy.check_execute(PolicyTarget::interface(), "ActionCommand").expect("the real rig is allowlisted");
        // A held camera outside the allowlist still denies; nothing is hidden.
        policy.set_rig(["24000001", "24000009", "24100001"]);
        real_rig(&policy, &synth);
        assert_eq!(policy.rig().len(), 2);
        assert!(policy.check_execute(PolicyTarget::interface(), "ActionCommand").is_err());
        // An empty rig stays empty.
        policy.clear_rig();
        real_rig(&policy, &synth);
        assert!(policy.rig().is_empty());
    }

    #[test]
    fn sidecar_offsets_are_read_per_serial() {
        let sidecar = json!({"ptp_offset_start": {"1": 5, "2": -7}, "ptp_offset_end": {"1": 9, "2": null}});
        assert_eq!(sidecar_offsets(&sidecar, "ptp_offset_start").unwrap(), BTreeMap::from([("1".to_owned(), 5), ("2".to_owned(), -7)]));
        assert_eq!(sidecar_offsets(&sidecar, "ptp_offset_end").unwrap(), BTreeMap::from([("1".to_owned(), 9)]));
        assert!(sidecar_offsets(&json!({}), "ptp_offset_end").is_none());
    }

    #[test]
    fn hardware_locks_exclude_a_second_holder() {
        let dir = tempfile::tempdir().unwrap();
        let serials: BTreeSet<String> = ["24000002".to_owned(), "24000001".to_owned()].into();
        let held = lock_hardware(dir.path(), &serials).unwrap();
        assert_eq!(held.len(), 3);
        assert!(dir.path().join("hw.lock").exists());
        assert!(dir.path().join("locks/24000001.lock").exists());
        let error = lock_hardware(dir.path(), &serials).unwrap_err();
        assert!(error.contains("hw.lock is held by another run"), "{error}");
        // Another run with other cameras is excluded by the global lock too.
        let other: BTreeSet<String> = ["24000009".to_owned()].into();
        assert!(lock_hardware(dir.path(), &other).is_err());
        drop(held);
        // A child forked by a concurrent test (the gate helper) shares the
        // lock's open file description until its exec, so allow a moment.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let again = loop {
            match lock_hardware(dir.path(), &serials) {
                Ok(locks) => break locks,
                Err(error) if std::time::Instant::now() > deadline => panic!("{error}"),
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        };
        assert_eq!(again.len(), 3);
    }
}
