//! The command line of `rs_engine` (pure parsing; nothing here touches a
//! camera, the network or the file system).

use std::path::PathBuf;

use encoder::sink::{Codec, EncoderSetting};
use serde_json::{json, Value};

/// Exit codes, as `harness/run_python_engine.py` and the harness drivers use
/// them.
pub mod exit {
    /// The command did what it was asked to.
    pub const OK: i32 = 0;
    /// The command ran to its end and its verdict is negative
    /// (`validate-sync` FAILED, a PTP status with violations, an
    /// `encode-tap` that failed). The cameras were restored and released.
    pub const FAILED: i32 = 1;
    /// The command was refused before the SDK was opened: usage, the gate, a
    /// build without the SDK, a lock held by another run.
    pub const REFUSED: i32 = 2;
    /// The run was aborted after the SDK was opened: a stop request, a
    /// watchdog rule, a gate or found-state refusal at `Init`, an engine
    /// error, a failed restore or release. `ABORTED.json` says why.
    pub const ABORTED: i32 = 3;
}

/// The default allocation root (plan §9.2).
pub const DEFAULT_ROOT: &str = "/data/rust_acq_tests";
/// The camera NIC of the development host.
pub const DEFAULT_IFACE: &str = "enp6s0";

/// What `rs_engine` is asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// Evaluate the gate and print the plan; never opens the SDK.
    Plan,
    /// Configure the cameras, print their status, hold, release.
    Configure,
    /// Configure and run one recorded trial.
    Record,
    /// `tests/acquisition/validate_sync.py`.
    ValidateSync,
    /// `tests/acquisition/diag_recording.py`.
    DiagRecording,
    /// The between-run PTP sample (plan §9.3 Watchdog (a)): per allowlisted
    /// camera `Init`, `GevIEEE1588Status`, latch, latched offset, `DeInit`.
    Status,
    /// The H2 error-text samples on one camera (no `Init`).
    H2Errors,
    /// Offline (no camera, no SDK): raw frames to the pre-encode BGR dump
    /// and an MKV (`harness/run_diff.py: DEFAULT_TAP_CMD`).
    EncodeTap,
    /// The camera part of `FlirRecorder.reset_cameras` (`fra:2470-2535`),
    /// scoped to `--serials` (allocated and `expendable`): per camera in
    /// parallel `Init`, `DeviceReset`, `DeInit`; release; then the settle
    /// pause and a re-enumeration poll until every reset camera is back.
    Reset,
}

impl Command {
    /// The spelling on the command line.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Configure => "configure",
            Self::Record => "record",
            Self::ValidateSync => "validate-sync",
            Self::DiagRecording => "diag-recording",
            Self::Status => "status",
            Self::H2Errors => "h2-errors",
            Self::EncodeTap => "encode-tap",
            Self::Reset => "reset",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        [
            Self::Plan,
            Self::Configure,
            Self::Record,
            Self::ValidateSync,
            Self::DiagRecording,
            Self::Status,
            Self::H2Errors,
            Self::EncodeTap,
            Self::Reset,
        ]
        .into_iter()
        .find(|c| c.as_str() == text)
    }

    /// The command configures cameras, so it needs `--config`.
    pub const fn needs_config(self) -> bool {
        matches!(self, Self::Configure | Self::Record | Self::ValidateSync | Self::DiagRecording)
    }

    /// The command never opens the SDK and needs no allocation.
    pub const fn offline(self) -> bool {
        matches!(self, Self::EncodeTap)
    }

    /// The command writes video files unless `--video none`.
    pub const fn records(self) -> bool {
        matches!(self, Self::Record | Self::DiagRecording)
    }
}

/// `--video`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Video {
    /// MKV through the in-process FFmpeg encoders (needs the `ffmpeg-nvenc`
    /// build feature).
    Mkv,
    /// Frames are counted and discarded; the sidecar JSON is still written.
    None,
}

/// `--encoder-topology`: which encoders the lanes of a recording get.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Topology {
    /// The production topology of plan §6.4 (`encoder: auto`): NVENC is
    /// probed, lanes take NVENC sessions within the budget and the rest go
    /// to the CPU encoder; the capacity check refuses a rig the host cannot
    /// encode. The codec stays what `--codec` says: it is never switched
    /// automatically.
    Production,
    /// Every lane on the CPU encoder (`--encoder cpu`, the default).
    Cpu,
    /// Every lane on NVENC, or the configure fails (`--encoder nvenc`).
    Nvenc,
}

impl Topology {
    /// The spelling on the command line.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Cpu => "cpu",
            Self::Nvenc => "nvenc",
        }
    }

    /// The `encoder:` setting it stands for.
    pub const fn encoder(self) -> EncoderSetting {
        match self {
            Self::Production => EncoderSetting::Auto,
            Self::Cpu => EncoderSetting::Cpu,
            Self::Nvenc => EncoderSetting::Nvenc,
        }
    }
}

/// The most SynthSpin lanes `--synth-lanes` accepts.
pub const MAX_SYNTH_LANES: usize = 32;
/// The most frames per end `--raw-tap` accepts (each lane keeps `2N` raw
/// frames in memory, about 6.3 MB per frame pair at 2048 x 1536).
pub const MAX_RAW_TAP: usize = 300;
/// The frame rate of the SynthSpin lanes unless `--synth-fps` says otherwise:
/// the rig's nominal `AcquisitionFrameRate`.
pub const DEFAULT_SYNTH_FPS: f64 = 29.08;

/// The parsed command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Cli {
    pub command: Command,
    /// `--dry-run`: evaluate the gate and print the plan only.
    pub dry_run: bool,
    /// `--config`: the base camera config; a test config is generated from it.
    pub config: Option<PathBuf>,
    /// `--allocation` (default `<root>/ALLOCATION.yaml`).
    pub allocation: Option<PathBuf>,
    /// `--root`.
    pub root: PathBuf,
    /// `--run-id`: the run directory is `<root>/<run-id>`.
    pub run_id: Option<String>,
    /// `--iface` (default `$NETWORK_INTERFACE`, then `enp6s0`).
    pub iface: Option<String>,
    /// `--configs-dir`: the production config directory.
    pub configs_dir: PathBuf,
    /// `--frames`.
    pub frames: Option<i64>,
    /// `--threshold-ms` (`validate-sync`).
    pub threshold_ms: f64,
    /// `--output-dir` (`diag-recording`; default the run directory).
    pub output_dir: Option<PathBuf>,
    /// `--name`: the base file name of `record` (default `rec`).
    pub name: String,
    /// `--recording PATH` (`record`; `harness/single_cam.py`): the recording
    /// base path, the argument of `start_acquisition(recording_path=...)`.
    /// It must be inside the run directory.
    pub recording: Option<PathBuf>,
    /// `--trial NAME` (`record`; `harness/run_diff.py`): record under
    /// `<run>/rust/<NAME>_<YYYYMMDD_HHMMSS>` and write `<run>/records.json`.
    pub trial: Option<String>,
    /// `--stop-after-frames N` (`record`): `stop_acquisition()` after N
    /// synchronised rows.
    pub stop_after_frames: Option<u64>,
    /// `--allow-ptp-master S[,S]`: allocated cameras on which
    /// `GevIEEE1588Status == Master` is accepted by the PTP watchdog. Empty
    /// (the default): a Master aborts the run. An explicit override by the
    /// rig's owner, recorded in `REPORT.json: ptp_master_override`.
    pub allow_ptp_master: Vec<String>,
    /// `--synth-lanes K` (`record`; H4m): add `K` SynthSpin lanes to the
    /// allocated cameras, in the same engine. 0: none.
    pub synth_lanes: usize,
    /// `--synth-fps`: the frame rate of the SynthSpin lanes.
    pub synth_fps: f64,
    /// `--raw-tap N` (`record`; H6): write the first and last `N` raw frames
    /// of every lane to `<run>/raw_tap`. 0: no tap.
    pub raw_tap: usize,
    /// `--encoder-topology`; `None`: what `--encoder` says.
    pub encoder_topology: Option<Topology>,
    /// `--watch-interval-s`: the period of the run watchdog.
    pub watch_interval_s: f64,
    /// `encode-tap --raw`: the `(N, H, W) uint8` `.npy` of raw frames.
    pub raw: Option<PathBuf>,
    /// `encode-tap --pixel-format`.
    pub pixel_format: Option<String>,
    /// `encode-tap --fps`.
    pub fps: Option<f64>,
    /// `encode-tap --bgr-dump`: the `.npy` to write.
    pub bgr_dump: Option<PathBuf>,
    /// `encode-tap --out`: the `.mkv` to write.
    pub out: Option<PathBuf>,
    /// `--encoder`.
    pub encoder: EncoderSetting,
    /// `--codec`.
    pub codec: Codec,
    /// `--nvenc-preset` (`p1`..`p7`; deprecated pre-SDK-10 names are refused).
    pub nvenc_preset: String,
    /// `--nvenc-session-budget` (default: the provisional 7). The GeForce driver
    /// allows 8 concurrent sessions per system on driver 580, 12 on 610+.
    pub nvenc_session_budget: Option<u32>,
    /// `--nvenc-upload-chunk BYTES`: chunk size of the paced host-to-GPU
    /// upload of NVENC lanes; 0 = libavcodec's whole-frame upload (the old
    /// path). `None`: the encoder default (64 KiB).
    pub nvenc_upload_chunk: Option<usize>,
    /// `--nvenc-upload-pace F`: fraction of the frame period the upload is
    /// spread over; 0 = back to back. `None`: the encoder default (0.8).
    pub nvenc_upload_pace: Option<f64>,
    /// `--x265-params`: extra libx265 parameters of the CPU lanes (e.g. `pools=4`).
    pub x265_params: Option<String>,
    /// `--nvenc-cq N` (0..51): NVENC constant-quality level. `None`: the encoder default.
    pub nvenc_cq: Option<u32>,
    /// `--vaapi-device`.
    pub vaapi_device: Option<String>,
    /// `--vaapi-qp`.
    pub vaapi_qp: Option<u32>,
    /// `--vaapi-low-power`: the VDEnc path (`low_power=1`).
    pub vaapi_low_power: bool,
    /// `--x265-preset P` / `--x264-preset P`: CPU encoder presets. `None`: the encoder default.
    pub x265_preset: Option<String>,
    /// See `x265_preset`.
    pub x264_preset: Option<String>,
    /// `--x265-crf X` / `--x264-crf X` (0..51): CPU encoder CRF. `None`: the encoder default.
    pub x265_crf: Option<f32>,
    /// See `x265_crf`.
    pub x264_crf: Option<f32>,
    /// `--mpeg4-qscale N` (1..31): fixed quantiser of the mp4v lanes. `None`: the encoder default.
    pub mpeg4_qscale: Option<u32>,
    /// `--video`; `None` is the command's default.
    pub video: Option<Video>,
    /// `--write-log` (default `<run>/rust_write_log.jsonl`).
    pub write_log: Option<PathBuf>,
    /// `--settings-dump`.
    pub settings_dump: bool,
    /// `--no-restore`: leave the cameras as the engine left them, as Python
    /// does.
    pub no_restore: bool,
    /// `--allow-non-jumbo`: run although the camera NIC's MTU is not 9000.
    pub allow_non_jumbo: bool,
    /// `--rx-seconds`: how long the gate measures the NIC.
    pub rx_seconds: f64,
    /// `--evidence-ttl-s`: how long host evidence stays valid between Inits.
    pub evidence_ttl_s: f64,
    /// `--hold-s` (`configure`): seconds to stay configured.
    pub hold_s: f64,
    /// `--stop-file`: a trial stops when this file appears.
    pub stop_file: Option<PathBuf>,
    /// `--serial` (`h2-errors`).
    pub serial: Option<String>,
    /// `--serials S[,S]` (`reset`): the cameras to reset.
    pub serials: Vec<String>,
    /// `--reset-settle-s` (`reset`): the minimum wait after the resets,
    /// Python's `await asyncio.sleep(15)`.
    pub reset_settle_s: f64,
    /// `--reset-timeout-s` (`reset`): how long the re-enumeration poll waits
    /// for every reset camera, counted from the release.
    pub reset_timeout_s: f64,
    /// `--python`.
    pub python: PathBuf,
    /// `--repo-root` (default `$MCT_REPO_ROOT`, then the build's source tree).
    pub repo_root: Option<PathBuf>,
}

/// The text of `rs_engine --help`.
pub const USAGE: &str = "\
rs_engine: the Rust acquisition engine on real cameras (plan §8 L-D, WP60)

USAGE: rs_engine <command> [options]

COMMANDS
  plan             evaluate the allocation/window gate and print the plan (no SDK)
  configure        configure the cameras, print their status, hold, restore, release
  record           configure, one recorded trial, restore, release
  validate-sync    as tests/acquisition/validate_sync.py (no video, no JSON)
  diag-recording   as tests/acquisition/diag_recording.py
  status           the between-run PTP sample: per allowlisted camera Init, read
                   GevIEEE1588Status, latch and read the offset, DeInit; exit 1
                   on a watchdog violation (Master, not Slave, |offset| > 1 ms)
  h2-errors        the H2 error-text samples on --serial (no Init, no writes)
  encode-tap       offline, no camera: --raw frames.npy --pixel-format F --fps X
                   --codec C --bgr-dump out.npy --out out.mkv
  reset            FlirRecorder.reset_cameras on --serials only (each allocated and
                   expendable): per camera in parallel Init, DeviceReset, DeInit;
                   release; wait --reset-settle-s (Python: 15) and poll the
                   enumeration until every reset camera is back with an open
                   access status; exit 1 if a reset failed or a camera is not back

OPTIONS
  --config PATH        base camera config; a test config restricted to the
                       allocation is generated under <root>/configs
  --allocation PATH    default <root>/ALLOCATION.yaml
  --root DIR           default /data/rust_acq_tests (outputs go to <root>/<run-id>)
  --run-id ID          default <command>-<unix time>
  --iface NAME         camera NIC; default $NETWORK_INTERFACE, then enp6s0
  --configs-dir DIR    production configs, default /configs
  --frames N           frames of the trial (validate-sync 100, diag-recording 500, record 300)
  --threshold-ms X     validate-sync timespread threshold, default 5.0
  --output-dir DIR     diag-recording output directory, default the run directory
  --name BASE          record base name, default rec (<run>/<BASE>)
  --recording PATH     record: the recording base path, inside the run directory
                       (harness/single_cam.py: <run>/rust/rec)
  --trial NAME         record: record under <run>/rust/<NAME>_<YYYYmmdd_HHMMSS> and
                       write <run>/records.json (harness/run_diff.py)
  --stop-after-frames N  record: stop after N synchronised rows
  --allow-ptp-master S[,S]
                       accept GevIEEE1588Status == Master on these allocated
                       cameras (default: none; a Master aborts the run). An
                       explicit override, recorded in REPORT.json
                       (ptp_master_override); the PTP gate still closes
  --synth-lanes K      record: add K SynthSpin lanes (synthetic cameras at
                       --synth-fps, 2048x1536 BayerRG8) to the allocated cameras
                       in the same engine (H4m mixed rig); they never reach the
                       SDK or the network
  --synth-fps X        frame rate of the SynthSpin lanes, default 29.08
  --raw-tap N          record: write the first and last N raw frames of every
                       lane, as the encoder got them, to <run>/raw_tap/<serial>.raw.npy
                       with raw_tap/tap.json (H6)
  --encoder-topology production|cpu|nvenc
                       production: NVENC within the session budget, the other
                       lanes on the CPU encoder (as --encoder auto); excludes
                       --encoder
  --watch-interval-s S   period of the run watchdog (allocation window, host
                       netns, free space, production endpoints, rx_dropped), default 10
  --encoder auto|nvenc|cpu|vaapi   default cpu; vaapi (Intel GPU) is never chosen by auto
  --codec h265|h264|mp4v       default h265
  --nvenc-preset p1..p7        NVENC preset, default p3 (legacy names such as hq/ll are refused)
  --nvenc-session-budget N     NVENC sessions this run may hold, 0..16 (default 7)
  --nvenc-upload-chunk BYTES   paced host-to-GPU upload chunk of NVENC lanes (default
                               65536; 0 = libavcodec's whole-frame upload, the old path)
  --nvenc-upload-pace F        spread each frame's upload over this fraction of the
                               frame period, 0..1 (default 0.8; 0 = back to back)
  --x265-params P              extra libx265 parameters of CPU lanes, e.g. pools=4
  --nvenc-cq N                 NVENC constant quality 0..51 (default 23)
  --vaapi-device PATH          DRM render node (default /dev/dri/renderD128)
  --vaapi-qp N                 VAAPI constant quantiser 1..51 (default 24)
  --vaapi-low-power            VAAPI fixed-function VDEnc path (low_power=1); own qp scale
  --x265-preset P, --x265-crf X   libx265 preset and CRF (default ultrafast, 24)
  --x264-preset P, --x264-crf X   libx264 preset and CRF (default ultrafast, 28)
  --mpeg4-qscale N             mp4v fixed quantiser 1..31 (default 5)
  --video mkv|none     none counts frames and writes no video (default for
                       validate-sync and configure; mkv needs the ffmpeg-nvenc build)
  --write-log PATH     default <run>/rust_write_log.jsonl; inside the run root
  --settings-dump      add the after_configure/after_run dumps to REPORT.json
  --no-restore         do not restore the found node values before DeInit
  --allow-non-jumbo    run although the NIC MTU is not 9000
  --rx-seconds S       NIC idle measurement, default 5
  --evidence-ttl-s S   validity of host evidence between Inits, default 5
  --hold-s S           configure: seconds to stay configured, default 0
  --stop-file PATH     abort when this file appears (SIGINT/SIGTERM also abort): no
                       trial starts or continues; restore, release, ABORTED.json
  --serial S           h2-errors: the camera
  --serials S[,S]      reset: the cameras to reset (required)
  --reset-settle-s S   reset: minimum wait after the resets, default 15 (Python's)
  --reset-timeout-s S  reset: re-enumeration timeout from the release, default 120
  --python PATH        default python3
  --repo-root DIR      repository root (holds rust_acquisition/harness)
  --dry-run            evaluate the gate, print the plan, touch nothing

ENVIRONMENT
  MCT_HW_ALLOWLIST must equal the serials of the allocation file. MCT_NO_HW=1
  refuses every command that would open the SDK. MCT_PRODUCTION must be unset.

REPORT.json of a trial holds, besides status / released / restore: first_frame_latency_ns,
tl_stream_delta, discovery_calls_during_recording, recorder_overflow_drops,
packet_resend_delta, nvenc_sessions, lane_count, lanes, stream_buffer,
task_affinity and metrics (grab service time, grab gaps, lane lag, aligner
row latency), measured on the host without extra camera traffic.

EXIT STATUS  0 ok; 1 ran to the end with a negative verdict; 2 refused before the
SDK was opened; 3 aborted after it was opened (ABORTED.json; cameras restored
and released unless REPORT.json says otherwise)
";

fn take<'a>(args: &mut impl Iterator<Item = &'a String>, flag: &str) -> Result<&'a str, String> {
    args.next().map(String::as_str).ok_or_else(|| format!("{flag} needs a value"))
}

fn number<T: std::str::FromStr>(text: &str, flag: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{flag}: {text:?} is not a valid number"))
}

fn seconds(text: &str, flag: &str) -> Result<f64, String> {
    let value: f64 = number(text, flag)?;
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(format!("{flag}: {text:?} is not a duration in seconds"))
    }
}

impl Cli {
    /// Parse the arguments after the program name. `Ok(None)` is `--help`.
    ///
    /// # Errors
    ///
    /// A usage error, as one line.
    pub fn parse(args: &[String]) -> Result<Option<Self>, String> {
        let mut args = args.iter();
        let Some(first) = args.next() else {
            return Err("no command given (try --help)".to_owned());
        };
        if matches!(first.as_str(), "--help" | "-h" | "help") {
            return Ok(None);
        }
        let command =
            Command::parse(first).ok_or_else(|| format!("unknown command {first:?} (try --help)"))?;
        let mut cli = Self {
            command,
            dry_run: false,
            config: None,
            allocation: None,
            root: PathBuf::from(DEFAULT_ROOT),
            run_id: None,
            iface: None,
            configs_dir: PathBuf::from("/configs"),
            frames: None,
            threshold_ms: 5.0,
            output_dir: None,
            name: "rec".to_owned(),
            recording: None,
            trial: None,
            stop_after_frames: None,
            allow_ptp_master: Vec::new(),
            synth_lanes: 0,
            synth_fps: DEFAULT_SYNTH_FPS,
            raw_tap: 0,
            encoder_topology: None,
            watch_interval_s: 10.0,
            raw: None,
            pixel_format: None,
            fps: None,
            bgr_dump: None,
            out: None,
            encoder: EncoderSetting::Cpu,
            codec: Codec::H265,
            nvenc_preset: "p3".to_owned(),
            nvenc_session_budget: None,
            nvenc_upload_chunk: None,
            nvenc_upload_pace: None,
            x265_params: None,
            nvenc_cq: None,
            vaapi_device: None,
            vaapi_qp: None,
            vaapi_low_power: false,
            x265_preset: None,
            x264_preset: None,
            x265_crf: None,
            x264_crf: None,
            mpeg4_qscale: None,
            video: None,
            write_log: None,
            settings_dump: false,
            no_restore: false,
            allow_non_jumbo: false,
            rx_seconds: 5.0,
            evidence_ttl_s: 5.0,
            hold_s: 0.0,
            stop_file: None,
            serial: None,
            serials: Vec::new(),
            reset_settle_s: 15.0,
            reset_timeout_s: 120.0,
            python: PathBuf::from("python3"),
            repo_root: None,
        };
        let mut encoder_given = false;
        while let Some(flag) = args.next() {
            let flag = flag.as_str();
            match flag {
                "--help" | "-h" => return Ok(None),
                "--dry-run" => cli.dry_run = true,
                "--settings-dump" => cli.settings_dump = true,
                "--no-restore" => cli.no_restore = true,
                "--allow-non-jumbo" => cli.allow_non_jumbo = true,
                "--config" => cli.config = Some(take(&mut args, flag)?.into()),
                "--allocation" => cli.allocation = Some(take(&mut args, flag)?.into()),
                "--root" => cli.root = take(&mut args, flag)?.into(),
                "--run-id" => cli.run_id = Some(take(&mut args, flag)?.to_owned()),
                "--iface" => cli.iface = Some(take(&mut args, flag)?.to_owned()),
                "--configs-dir" => cli.configs_dir = take(&mut args, flag)?.into(),
                "--output-dir" => cli.output_dir = Some(take(&mut args, flag)?.into()),
                "--name" => cli.name = take(&mut args, flag)?.to_owned(),
                "--recording" => cli.recording = Some(take(&mut args, flag)?.into()),
                "--trial" => cli.trial = Some(take(&mut args, flag)?.to_owned()),
                "--stop-after-frames" => {
                    let rows: u64 = number(take(&mut args, flag)?, flag)?;
                    if rows < 1 {
                        return Err("--stop-after-frames must be at least 1".to_owned());
                    }
                    cli.stop_after_frames = Some(rows);
                }
                "--watch-interval-s" => {
                    cli.watch_interval_s = seconds(take(&mut args, flag)?, flag)?;
                    if cli.watch_interval_s <= 0.0 {
                        return Err("--watch-interval-s must be positive".to_owned());
                    }
                }
                "--raw" => cli.raw = Some(take(&mut args, flag)?.into()),
                "--pixel-format" => cli.pixel_format = Some(take(&mut args, flag)?.to_owned()),
                "--fps" => {
                    let fps = seconds(take(&mut args, flag)?, flag)?;
                    if fps <= 0.0 {
                        return Err("--fps must be positive".to_owned());
                    }
                    cli.fps = Some(fps);
                }
                "--bgr-dump" => cli.bgr_dump = Some(take(&mut args, flag)?.into()),
                "--out" => cli.out = Some(take(&mut args, flag)?.into()),
                "--allow-ptp-master" => {
                    let mut serials: Vec<String> = take(&mut args, flag)?
                        .split(',')
                        .map(str::trim)
                        .filter(|serial| !serial.is_empty())
                        .map(str::to_owned)
                        .collect();
                    serials.sort();
                    serials.dedup();
                    if serials.is_empty() || serials.iter().any(|s| !s.bytes().all(|b| b.is_ascii_digit())) {
                        return Err("--allow-ptp-master needs a comma-separated list of serials".to_owned());
                    }
                    cli.allow_ptp_master = serials;
                }
                "--synth-lanes" => {
                    let lanes: usize = number(take(&mut args, flag)?, flag)?;
                    if !(1..=MAX_SYNTH_LANES).contains(&lanes) {
                        return Err(format!("--synth-lanes must be 1 to {MAX_SYNTH_LANES}"));
                    }
                    cli.synth_lanes = lanes;
                }
                "--synth-fps" => {
                    let fps = seconds(take(&mut args, flag)?, flag)?;
                    if !(1.0..=1000.0).contains(&fps) {
                        return Err("--synth-fps must be between 1 and 1000".to_owned());
                    }
                    cli.synth_fps = fps;
                }
                "--raw-tap" => {
                    let frames: usize = number(take(&mut args, flag)?, flag)?;
                    if !(1..=MAX_RAW_TAP).contains(&frames) {
                        return Err(format!("--raw-tap must be 1 to {MAX_RAW_TAP}"));
                    }
                    cli.raw_tap = frames;
                }
                "--encoder-topology" => {
                    let text = take(&mut args, flag)?;
                    cli.encoder_topology = Some(
                        [Topology::Production, Topology::Cpu, Topology::Nvenc]
                            .into_iter()
                            .find(|t| t.as_str() == text)
                            .ok_or_else(|| format!("--encoder-topology: {text:?} is not production, cpu or nvenc"))?,
                    );
                }
                "--write-log" => cli.write_log = Some(take(&mut args, flag)?.into()),
                "--stop-file" => cli.stop_file = Some(take(&mut args, flag)?.into()),
                "--serial" => cli.serial = Some(take(&mut args, flag)?.to_owned()),
                "--serials" => {
                    let mut serials: Vec<String> = take(&mut args, flag)?
                        .split(',')
                        .map(str::trim)
                        .filter(|serial| !serial.is_empty())
                        .map(str::to_owned)
                        .collect();
                    serials.sort();
                    serials.dedup();
                    if serials.is_empty() || serials.iter().any(|s| !s.bytes().all(|b| b.is_ascii_digit())) {
                        return Err("--serials needs a comma-separated list of serials".to_owned());
                    }
                    cli.serials = serials;
                }
                "--reset-settle-s" => cli.reset_settle_s = seconds(take(&mut args, flag)?, flag)?,
                "--reset-timeout-s" => cli.reset_timeout_s = seconds(take(&mut args, flag)?, flag)?,
                "--python" => cli.python = take(&mut args, flag)?.into(),
                "--repo-root" => cli.repo_root = Some(take(&mut args, flag)?.into()),
                "--frames" => {
                    let frames: i64 = number(take(&mut args, flag)?, flag)?;
                    if frames < 1 {
                        return Err("--frames must be at least 1".to_owned());
                    }
                    cli.frames = Some(frames);
                }
                "--threshold-ms" => cli.threshold_ms = seconds(take(&mut args, flag)?, flag)?,
                "--rx-seconds" => cli.rx_seconds = seconds(take(&mut args, flag)?, flag)?,
                "--evidence-ttl-s" => cli.evidence_ttl_s = seconds(take(&mut args, flag)?, flag)?,
                "--hold-s" => cli.hold_s = seconds(take(&mut args, flag)?, flag)?,
                "--encoder" => {
                    let text = take(&mut args, flag)?;
                    cli.encoder = EncoderSetting::parse(text)
                        .ok_or_else(|| format!("--encoder: {text:?} is not auto, nvenc, cpu or vaapi"))?;
                    encoder_given = true;
                }
                "--codec" => {
                    let text = take(&mut args, flag)?;
                    cli.codec = Codec::parse(text)
                        .ok_or_else(|| format!("--codec: {text:?} is not h265, h264 or mp4v"))?;
                }
                "--nvenc-preset" => {
                    let text = take(&mut args, flag)?;
                    encoder::mkv_nvenc::validate_nvenc_preset(text)
                        .map_err(|e| format!("--nvenc-preset: {e}"))?;
                    cli.nvenc_preset = text.to_owned();
                }
                "--nvenc-session-budget" => {
                    let text = take(&mut args, flag)?;
                    let n: u32 = text.parse().ok().filter(|n| *n <= 16).ok_or_else(|| {
                        format!("--nvenc-session-budget: {text:?} is not 0..16 (GeForce allows 8 per system on driver 580, 12 on 610+)")
                    })?;
                    cli.nvenc_session_budget = Some(n);
                }
                "--nvenc-upload-chunk" => {
                    let text = take(&mut args, flag)?;
                    let bytes: usize =
                        text.parse().map_err(|_| format!("--nvenc-upload-chunk: {text:?} is not a byte count"))?;
                    encoder::mkv_nvenc::validate_upload_chunk(bytes)
                        .map_err(|e| format!("--nvenc-upload-chunk: {e}"))?;
                    cli.nvenc_upload_chunk = Some(bytes);
                }
                "--nvenc-upload-pace" => {
                    let text = take(&mut args, flag)?;
                    let fraction: f64 =
                        text.parse().map_err(|_| format!("--nvenc-upload-pace: {text:?} is not a number"))?;
                    encoder::mkv_nvenc::validate_upload_pace(fraction)
                        .map_err(|e| format!("--nvenc-upload-pace: {e}"))?;
                    cli.nvenc_upload_pace = Some(fraction);
                }
                "--x265-params" => {
                    cli.x265_params = Some(take(&mut args, flag)?.to_owned());
                }
                "--nvenc-cq" => {
                    let text = take(&mut args, flag)?;
                    let n: u32 = text.parse().ok().filter(|n| *n <= 51)
                        .ok_or_else(|| format!("--nvenc-cq: {text:?} is not 0..51"))?;
                    cli.nvenc_cq = Some(n);
                }
                "--vaapi-low-power" => cli.vaapi_low_power = true,
                "--vaapi-device" => cli.vaapi_device = Some(take(&mut args, flag)?.to_owned()),
                "--vaapi-qp" => {
                    let text = take(&mut args, flag)?;
                    let n: u32 = text.parse().ok().filter(|n| (1..=51).contains(n))
                        .ok_or_else(|| format!("--vaapi-qp: {text:?} is not 1..51"))?;
                    cli.vaapi_qp = Some(n);
                }
                "--mpeg4-qscale" => {
                    let text = take(&mut args, flag)?;
                    let q: u32 = text.parse().ok().filter(|q| (1..=31).contains(q))
                        .ok_or_else(|| format!("--mpeg4-qscale: {text:?} is not 1..31"))?;
                    cli.mpeg4_qscale = Some(q);
                }
                "--x265-crf" | "--x264-crf" => {
                    let text = take(&mut args, flag)?;
                    let crf: f32 = text.parse().ok().filter(|c: &f32| (0.0..=51.0).contains(c))
                        .ok_or_else(|| format!("{flag}: {text:?} is not 0..51"))?;
                    if flag == "--x265-crf" { cli.x265_crf = Some(crf) } else { cli.x264_crf = Some(crf) }
                }
                "--x265-preset" | "--x264-preset" => {
                    let text = take(&mut args, flag)?;
                    const PRESETS: [&str; 10] = ["ultrafast", "superfast", "veryfast", "faster", "fast",
                                                 "medium", "slow", "slower", "veryslow", "placebo"];
                    if !PRESETS.contains(&text) {
                        return Err(format!("{flag}: {text:?} is not an x264/x265 preset ({})", PRESETS.join(", ")));
                    }
                    if flag == "--x265-preset" { cli.x265_preset = Some(text.to_owned()) } else { cli.x264_preset = Some(text.to_owned()) }
                }
                "--video" => {
                    cli.video = Some(match take(&mut args, flag)? {
                        "mkv" => Video::Mkv,
                        "none" => Video::None,
                        other => return Err(format!("--video: {other:?} is not mkv or none")),
                    });
                }
                other => return Err(format!("unknown option {other:?} (try --help)")),
            }
        }
        if encoder_given && cli.encoder_topology.is_some() {
            return Err("--encoder and --encoder-topology exclude each other".to_owned());
        }
        cli.validate()?;
        Ok(Some(cli))
    }

    fn validate(&self) -> Result<(), String> {
        if self.command.needs_config() && self.config.is_none() {
            return Err(format!("{} needs --config", self.command.as_str()));
        }
        if self.command == Command::H2Errors && self.serial.is_none() {
            return Err("h2-errors needs --serial".to_owned());
        }
        if (self.command == Command::Reset) != !self.serials.is_empty() {
            return Err(if self.command == Command::Reset {
                "reset needs --serials".to_owned()
            } else {
                "--serials is an option of reset".to_owned()
            });
        }
        if let Some(run_id) = &self.run_id {
            let valid = !run_id.is_empty()
                && run_id.len() <= 64
                && run_id.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
                && run_id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
            if !valid {
                return Err(format!(
                    "--run-id {run_id:?} is not a valid run id (letters, digits, '.', '_', '-')"
                ));
            }
        }
        if self.name.is_empty() || self.name.contains(['/', '.']) {
            return Err(format!("--name {:?} must be a plain base name", self.name));
        }
        if let Some(trial) = &self.trial {
            let plain = !trial.is_empty()
                && trial.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'));
            if !plain {
                return Err(format!("--trial {trial:?} must be a plain name (letters, digits, '_', '-')"));
            }
        }
        if self.recording.is_some() && self.trial.is_some() {
            return Err("--recording and --trial exclude each other".to_owned());
        }
        if self.command != Command::Record {
            for (given, flag) in [
                (self.recording.is_some(), "--recording"),
                (self.trial.is_some(), "--trial"),
                (self.stop_after_frames.is_some(), "--stop-after-frames"),
                (self.synth_lanes > 0, "--synth-lanes"),
                (self.raw_tap > 0, "--raw-tap"),
            ] {
                if given {
                    return Err(format!("{flag} is an option of record"));
                }
            }
        }
        if self.command == Command::EncodeTap {
            for (given, flag) in [
                (self.raw.is_some(), "--raw"),
                (self.pixel_format.is_some(), "--pixel-format"),
                (self.fps.is_some(), "--fps"),
                (self.bgr_dump.is_some(), "--bgr-dump"),
                (self.out.is_some(), "--out"),
            ] {
                if !given {
                    return Err(format!("encode-tap needs {flag}"));
                }
            }
        }
        Ok(())
    }

    /// The frames of the trial: `--frames`, or the command's default (the
    /// Python scripts' defaults).
    pub fn trial_frames(&self) -> i64 {
        self.frames.unwrap_or(match self.command {
            Command::ValidateSync => 100,
            Command::DiagRecording => 500,
            _ => 300,
        })
    }

    /// `--video`, or the command's default: `mkv` for the recording commands.
    pub fn video(&self) -> Video {
        self.video.unwrap_or(if self.command.records() { Video::Mkv } else { Video::None })
    }

    /// The `encoder:` setting of the run: `--encoder-topology` if given,
    /// else `--encoder`.
    pub fn encoder_setting(&self) -> EncoderSetting {
        self.encoder_topology.map_or(self.encoder, Topology::encoder)
    }

    /// The allocation file.
    pub fn allocation_path(&self) -> PathBuf {
        self.allocation.clone().unwrap_or_else(|| self.root.join("ALLOCATION.yaml"))
    }

    /// The run id: `--run-id`, or `<command>-<unix time>`.
    pub fn run_id_or(&self, unix_time: u64) -> String {
        self.run_id.clone().unwrap_or_else(|| format!("{}-{unix_time}", self.command.as_str()))
    }

    /// What the command would do, for `plan` and `--dry-run`.
    pub fn plan(&self, run_id: &str, iface: &str) -> Value {
        let run_dir = self.root.join(run_id);
        let steps: Vec<&str> = match self.command {
            Command::Plan => vec!["gate (start mode)"],
            Command::Status => vec![
                "gate", "lock hw.lock and the serial locks", "open the SDK", "one enumeration",
                "per allowlisted camera: pre-Init gate, Init, found-state check, read \
                 GevIEEE1588Status, execute GevIEEE1588DataSetLatch, read the latched offset, DeInit",
                "judge the sample by the PTP watchdog rules", "release",
            ],
            Command::EncodeTap => vec!["read --raw", "debayer to --bgr-dump", "encode --out (no camera, no SDK)"],
            Command::Reset => vec![
                "gate", "every --serials camera allocated and expendable",
                "lock hw.lock and the serial locks", "open the SDK", "one enumeration",
                "per --serials camera, in parallel: pre-Init gate, Init, found-state check, \
                 execute DeviceReset, DeInit (no restore: nothing else is written)",
                "release",
                "poll the enumeration (new system reference) until --reset-settle-s has passed and \
                 every reset camera is back with an open access status, or --reset-timeout-s",
                "release",
            ],
            Command::H2Errors => vec![
                "gate",
                "open the SDK",
                "one enumeration",
                "provoke the safe errors on the un-initialised camera (no Init, no writes)",
                "release",
            ],
            Command::Configure => vec![
                "gate", "generate the test config", "lock hw.lock and the serial locks", "open the SDK",
                "configure (pre-Init gate and found-state check per camera)", "print the camera status",
                "hold", "restore found values", "DeInit and release",
            ],
            Command::ValidateSync => vec![
                "gate", "generate the test config", "lock hw.lock and the serial locks", "open the SDK",
                "configure (pre-Init gate and found-state check per camera)",
                "PTP watchdog sample (before the run)", "validate_sync burst (no video, no JSON)",
                "PTP watchdog sample (after the run)", "restore found values", "DeInit and release",
            ],
            Command::Record if self.synth_lanes > 0 => vec![
                "gate", "generate the test config", "add the SynthSpin lanes to a copy of the test config",
                "generate the SynthSpin frame bank (no camera)", "lock hw.lock and the serial locks",
                "open the SDK",
                "configure (pre-Init gate and found-state check per real camera; SynthSpin lanes \
                 are opened on the synthetic backend only)",
                "PTP watchdog sample (before the run)", "one recorded trial of the mixed rig",
                "PTP watchdog sample (after the run)", "restore found values", "DeInit and release",
            ],
            Command::Record | Command::DiagRecording => vec![
                "gate", "generate the test config", "lock hw.lock and the serial locks", "open the SDK",
                "configure (pre-Init gate and found-state check per camera)",
                "PTP watchdog sample (before the run)", "one recorded trial",
                "PTP watchdog sample (after the run)", "restore found values", "DeInit and release",
            ],
        };
        json!({
            "command": self.command.as_str(),
            "dry_run": self.dry_run || self.command == Command::Plan,
            "config": self.config,
            "allocation": self.allocation_path(),
            "root": self.root,
            "run_id": run_id,
            "run_dir": run_dir,
            "iface": iface,
            "frames": self.command.needs_config().then(|| self.trial_frames()),
            "video": match self.video() { Video::Mkv => "mkv", Video::None => "none" },
            "encoder": self.encoder_setting().as_str(),
            "encoder_topology": self.encoder_topology.map(Topology::as_str),
            "allow_ptp_master": self.allow_ptp_master,
            "synth_lanes": self.synth_lanes,
            "synth_fps": (self.synth_lanes > 0).then_some(self.synth_fps),
            "raw_tap": self.raw_tap,
            "codec": self.codec.as_str(),
            "nvenc_preset": self.nvenc_preset,
            "nvenc_session_budget": self.nvenc_session_budget,
            "nvenc_upload_chunk": self.nvenc_upload_chunk,
            "nvenc_upload_pace": self.nvenc_upload_pace,
            "x265_params": self.x265_params,
            "nvenc_cq": self.nvenc_cq,
            "vaapi_device": self.vaapi_device,
            "vaapi_qp": self.vaapi_qp,
            "vaapi_low_power": self.vaapi_low_power,
            "x265_preset": self.x265_preset,
            "x265_crf": self.x265_crf,
            "x264_preset": self.x264_preset,
            "x264_crf": self.x264_crf,
            "mpeg4_qscale": self.mpeg4_qscale,
            "restore": !self.no_restore,
            "settings_dump": self.settings_dump,
            "recording": self.recording,
            "trial": self.trial,
            "stop_after_frames": self.stop_after_frames,
            "reset_serials": self.serials,
            "write_log": self.write_log.clone().unwrap_or_else(|| run_dir.join("rust_write_log.jsonl")),
            "steps": steps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Result<Option<Cli>, String> {
        let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        Cli::parse(&args)
    }

    #[test]
    fn the_settings_diff_command_line_parses() {
        // harness/settings_diff.py: DEFAULT_RUST_CMD
        let cli = parse(
            "record --config /data/rust_acq_tests/configs/c.yaml --run-id h1-c1-ab-rs \
             --root /data/rust_acq_tests --allocation /data/rust_acq_tests/ALLOCATION.yaml \
             --frames 300 --write-log /data/rust_acq_tests/h1-c1-ab-rs/rust_write_log.jsonl --settings-dump",
        )
        .unwrap()
        .unwrap();
        assert_eq!(cli.command, Command::Record);
        assert_eq!(cli.trial_frames(), 300);
        assert!(cli.settings_dump && !cli.no_restore && !cli.dry_run);
        assert_eq!(cli.video(), Video::Mkv);
        assert_eq!(cli.run_id_or(7), "h1-c1-ab-rs");
        let plan = cli.plan("h1-c1-ab-rs", "enp6s0");
        assert_eq!(plan["run_dir"], "/data/rust_acq_tests/h1-c1-ab-rs");
        assert_eq!(plan["restore"], true);
    }

    /// The Rust-arm command lines of the other two harness drivers.
    #[test]
    fn the_single_cam_and_run_diff_command_lines_parse() {
        // harness/single_cam.py: DEFAULT_RUST_CMD
        let cli = parse(
            "record --config /data/rust_acq_tests/configs/c.yaml --run-id s1-rs --root /data/rust_acq_tests \
             --allocation /data/rust_acq_tests/ALLOCATION.yaml --frames 300 \
             --write-log /data/rust_acq_tests/s1-rs/rust_write_log.jsonl --settings-dump \
             --recording /data/rust_acq_tests/s1-rs/rust/rec",
        )
        .unwrap()
        .unwrap();
        assert_eq!(cli.recording, Some(PathBuf::from("/data/rust_acq_tests/s1-rs/rust/rec")));
        // harness/run_diff.py: DEFAULT_RUST_CMD plus the H5 extra.
        let cli = parse(
            "record --config c.yaml --run-id w-h5-rs --root /data/rust_acq_tests --allocation a.yaml \
             --frames 500 --write-log /data/rust_acq_tests/w-h5-rs/rust_write_log.jsonl --trial trial \
             --stop-after-frames 300",
        )
        .unwrap()
        .unwrap();
        assert_eq!((cli.trial.as_deref(), cli.stop_after_frames), (Some("trial"), Some(300)));
        assert_eq!(cli.plan("w-h5-rs", "lo")["trial"], "trial");
        // harness/run_diff.py: DEFAULT_TAP_CMD
        let cli = parse(
            "encode-tap --raw a.raw.npy --pixel-format BayerRG8 --fps 29.08 --codec h265 \
             --bgr-dump a.bgr.npy --out a.mkv",
        )
        .unwrap()
        .unwrap();
        assert_eq!(cli.command, Command::EncodeTap);
        assert!(cli.command.offline());
        assert_eq!((cli.fps, cli.pixel_format.as_deref()), (Some(29.08), Some("BayerRG8")));
        // harness/run_diff.py: the stage extras of H4 / H4m / H6.
        let cli = parse(
            "record --config c.yaml --trial t --synth-lanes 8 --encoder-topology production --raw-tap 30",
        )
        .unwrap()
        .unwrap();
        assert_eq!((cli.synth_lanes, cli.raw_tap, cli.synth_fps), (8, 30, DEFAULT_SYNTH_FPS));
        assert_eq!(cli.encoder_topology, Some(Topology::Production));
        assert_eq!(cli.encoder_setting(), EncoderSetting::Auto);
        let plan = cli.plan("x", "lo");
        assert_eq!((plan["synth_lanes"].as_u64(), plan["raw_tap"].as_u64()), (Some(8), Some(30)));
        assert_eq!((&plan["encoder"], &plan["encoder_topology"]), (&json!("auto"), &json!("production")));
        assert!(plan["steps"].as_array().unwrap().iter().any(|s| s.as_str().unwrap().contains("SynthSpin")));
        // Without the option the encoder is what --encoder says (default cpu).
        let plain = parse("record --config c.yaml --encoder nvenc").unwrap().unwrap();
        assert_eq!(plain.encoder_setting(), EncoderSetting::Nvenc);
        assert_eq!(plain.plan("x", "lo")["encoder_topology"], Value::Null);
        assert_eq!(parse("record --config c.yaml").unwrap().unwrap().encoder_setting(), EncoderSetting::Cpu);
    }

    #[test]
    fn nvenc_upload_options() {
        let cli = parse("record --config c.yaml").unwrap().unwrap();
        assert_eq!((cli.nvenc_upload_chunk, cli.nvenc_upload_pace), (None, None));
        let cli = parse("record --config c.yaml --nvenc-upload-chunk 262144 --nvenc-upload-pace 0.5")
            .unwrap()
            .unwrap();
        assert_eq!((cli.nvenc_upload_chunk, cli.nvenc_upload_pace), (Some(262_144), Some(0.5)));
        let plan = cli.plan("x", "lo");
        assert_eq!((&plan["nvenc_upload_chunk"], &plan["nvenc_upload_pace"]), (&json!(262_144), &json!(0.5)));
        // 0 and 0: the old whole-frame path, and unpaced chunks.
        let cli = parse("record --config c.yaml --nvenc-upload-chunk 0 --nvenc-upload-pace 0").unwrap().unwrap();
        assert_eq!((cli.nvenc_upload_chunk, cli.nvenc_upload_pace), (Some(0), Some(0.0)));
        assert!(USAGE.contains("--nvenc-upload-chunk") && USAGE.contains("--nvenc-upload-pace"));
    }

    #[test]
    fn defaults_follow_the_python_scripts() {
        let cli = parse("validate-sync --config /configs/a.yaml").unwrap().unwrap();
        assert_eq!((cli.trial_frames(), cli.threshold_ms), (100, 5.0));
        assert_eq!(cli.video(), Video::None);
        assert_eq!(cli.allocation_path(), PathBuf::from("/data/rust_acq_tests/ALLOCATION.yaml"));
        assert_eq!(cli.run_id_or(1_700_000_000), "validate-sync-1700000000");
        let cli = parse("diag-recording --config /configs/a.yaml --dry-run").unwrap().unwrap();
        assert_eq!(cli.trial_frames(), 500);
        assert!(cli.dry_run);
        assert_eq!(cli.plan("x", "enp6s0")["dry_run"], true);
        assert_eq!(parse("plan").unwrap().unwrap().plan("x", "lo")["steps"][0], "gate (start mode)");
    }

    #[test]
    fn quality_options_are_parsed() {
        let cli = parse("record --config a.yaml --nvenc-cq 29 --x265-preset veryfast --x265-crf 20 --x264-crf 21.5")
            .unwrap()
            .unwrap();
        assert_eq!(cli.nvenc_cq, Some(29));
        assert_eq!(cli.x265_preset.as_deref(), Some("veryfast"));
        assert_eq!(cli.x265_crf, Some(20.0));
        assert_eq!(cli.x264_crf, Some(21.5));
        assert_eq!(cli.x264_preset, None);
        assert_eq!(parse("record --config a.yaml --mpeg4-qscale 3").unwrap().unwrap().mpeg4_qscale, Some(3));
    }

    #[test]
    fn vaapi_options() {
        let cli = parse("record --config c.yaml --encoder vaapi --vaapi-qp 26 --vaapi-device /dev/dri/renderD129")
            .unwrap()
            .unwrap();
        assert_eq!(cli.encoder_setting(), EncoderSetting::Vaapi);
        assert_eq!((cli.vaapi_qp, cli.vaapi_device.as_deref()), (Some(26), Some("/dev/dri/renderD129")));
        let plan = cli.plan("x", "lo");
        assert_eq!((&plan["encoder"], &plan["vaapi_qp"]), (&json!("vaapi"), &json!(26)));
        assert!(!cli.vaapi_low_power);
        let cli = parse("record --config c.yaml --encoder vaapi --vaapi-low-power").unwrap().unwrap();
        assert!(cli.vaapi_low_power);
    }

    #[test]
    fn usage_errors_are_refused() {
        for (line, needle) in [
            ("", "no command"),
            ("fly", "unknown command"),
            ("record", "needs --config"),
            ("h2-errors", "needs --serial"),
            ("record --config a.yaml --frames 0", "at least 1"),
            ("record --config a.yaml --frames x", "not a valid number"),
            ("record --config a.yaml --run-id ../x", "not a valid run id"),
            ("record --config a.yaml --name a/b", "plain base name"),
            ("record --config a.yaml --video avi", "not mkv or none"),
            ("record --config a.yaml --encoder gpu", "not auto, nvenc, cpu or vaapi"),
            ("record --config a.yaml --vaapi-qp 0", "not 1..51"),
            ("record --config a.yaml --nvenc-cq 52", "not 0..51"),
            ("record --config a.yaml --mpeg4-qscale 0", "not 1..31"),
            ("record --config a.yaml --x265-crf -1", "not 0..51"),
            ("record --config a.yaml --x264-preset turbo", "not an x264/x265 preset"),
            ("record --config a.yaml --rx-seconds -1", "not a duration"),
            ("record --config", "needs a value"),
            ("record --config a.yaml --force", "unknown option"),
            ("record --config a.yaml --trial a/b", "plain name"),
            ("record --config a.yaml --trial t --recording /x/rec", "exclude each other"),
            ("validate-sync --config a.yaml --trial t", "option of record"),
            ("validate-sync --config a.yaml --stop-after-frames 3", "option of record"),
            ("record --config a.yaml --stop-after-frames 0", "at least 1"),
            ("record --config a.yaml --watch-interval-s 0", "must be positive"),
            ("encode-tap --raw a.npy", "encode-tap needs --pixel-format"),
            ("record --config a.yaml --synth-lanes 0", "must be 1 to 32"),
            ("record --config a.yaml --synth-lanes 33", "must be 1 to 32"),
            ("record --config a.yaml --synth-fps 0", "between 1 and 1000"),
            ("record --config a.yaml --raw-tap 0", "must be 1 to 300"),
            ("record --config a.yaml --raw-tap x", "not a valid number"),
            ("record --config a.yaml --encoder-topology fast", "not production, cpu or nvenc"),
            ("record --config a.yaml --encoder cpu --encoder-topology production", "exclude each other"),
            ("validate-sync --config a.yaml --synth-lanes 2", "option of record"),
            ("diag-recording --config a.yaml --raw-tap 5", "option of record"),
            ("record --config a.yaml --nvenc-upload-chunk x", "not a byte count"),
            ("record --config a.yaml --nvenc-upload-chunk 100", "at least 4096"),
            ("record --config a.yaml --nvenc-upload-pace 1.5", "0..1"),
            ("record --config a.yaml --nvenc-upload-pace fast", "not a number"),
        ] {
            let error = parse(line).unwrap_err();
            assert!(error.contains(needle), "{line:?}: {error}");
        }
        assert_eq!(parse("--help").unwrap(), None);
        assert_eq!(parse("record --help").unwrap(), None);
        assert!(USAGE.contains("validate-sync") && USAGE.contains("--dry-run"));
    }
}
