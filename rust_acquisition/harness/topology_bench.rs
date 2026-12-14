//! `topology_bench`: the S12 full-rate synthetic soak and the lane capacity
//! measurement (plan WP33, §14.3 R18; queue design §6.3).
//!
//! No camera, no socket, no vendor library: frames come from `SynthSpin`
//! (`acquisition_core::synth`), the realistic pre-generated Bayer bank
//! delivered at camera rate through a simulated Spinnaker buffer pool. They go
//! through the engine exactly as shipped (`acquisition_core::engine::Engine`
//! in `production` buffer mode: grab threads, arenas, one lane per camera,
//! aligner, JSON writer) into the real libav lane sinks
//! (`encoder::mkv_nvenc::LibavSinkFactory`: fused demosaic + CSC, libx265 /
//! libx264 / mpeg4, Matroska). Nothing is mocked between `GetNextImage` and
//! the `.mkv` file.
//!
//! Build and run (needs `source env.sh` for libclang, like every
//! `ffmpeg-nvenc` build):
//!
//! ```bash
//! cd rust_acquisition && source env.sh
//! cargo build --release -p acquisition-core --features ffmpeg-nvenc --bin topology_bench
//! BENCH=$CARGO_TARGET_DIR/release/topology_bench
//! $BENCH capacity                       # lane capacity per codec, 12 lanes, unpaced
//! $BENCH soak --codec h265              # S12: 30 min at the largest rig the check accepts
//! $BENCH soak --codec h264 --cameras 12 # the 12-camera H.264 case
//! $BENCH encode --help                  # raw frames in, .mkv out through the Rust writer
//! ```
//!
//! # Subcommands
//!
//! * `capacity` measures what the configure-time capacity check needs
//!   (`encoder.cpu_capacity_fps.*`): N lanes at once, each pushing bank frames
//!   into its own lane sink as fast as the sink takes them. Unlike gate G1x
//!   (concurrent `ffmpeg` processes fed frames that were demosaiced
//!   beforehand) the figure includes the per-lane demosaic + CSC and the mux,
//!   so it is the capacity of the real lane. It also measures the demosaic +
//!   CSC stage alone at 1 and N threads, which is the memory-bandwidth
//!   question behind WP30b.
//! * `soak` is S12. It refuses to start below `--min-free-gb` (70) of free
//!   space, sizes the rig with `encoder::capacity::check` (`--cameras auto` is
//!   the largest rig the check accepts on this host for the codec), records
//!   one continuous trial for `--minutes` (30) and **verifies and deletes
//!   every finalized segment while the trial runs**: each file is decoded in
//!   full by the `ffmpeg` CLI, the decoded frame count must equal the
//!   sidecar's row count, the §6.5 pixel code of every decoded frame must
//!   carry the camera's serial and the frame id of the sidecar row, and the
//!   container fields are checked with `ffprobe`; then the file is unlinked.
//!   The run stops with a failure if the output directory ever exceeds
//!   `--peak-gb` (5).
//! * `encode` drives the lane sink from a file of raw frames. It is the
//!   "Rust writer" entry point of `harness/offline_encode_compare.py` and of
//!   gate G2 (`--writer rust`).
//! * `bank` exports the frames a synthetic camera delivers as one raw file,
//!   so that G2 can measure the soak's content next to its corpus.
//!
//! # What the soak reports
//!
//! Counters: simulated Spinnaker drops (`SynthRig::stats`), sidecar frame-id
//! gaps, frame-skip events, `sink_dropped`, lane failures, verification
//! failures, and `recorder_overflow_drops` **inferred** as delivered frames
//! minus real frames pushed to the lanes (the engine keeps its own counter
//! inside the trial). Lane lag per second (frames delivered to the grab
//! thread and not yet taken by the encoder, in seconds of video; it only
//! means "lag" while no frame was refused). The time each
//! `push_frame` took (demosaic + CSC + encoder submit + packet write) and the
//! share of a core each `enc-{serial}` thread used. Process CPU by thread
//! name, the CPU other processes used ("foreign cores": the host is shared
//! with other builds), RSS and PSS, bytes per frame per segment
//! (`disk.bytes_per_frame_estimate`), bytes written, peak footprint, free
//! space at start and end, and stop-to-idle time.
//!
//! `--stall-for` scripts a slow-encoder episode (every `push_frame` sleeps
//! first for a while). That is an overload test, not an S12 baseline run: it
//! shows where the loss goes when the lanes fall behind (refused at admission
//! and counted, as designed, or dropped in the camera's stream buffers
//! because a grab thread waited).
//!
//! # First-pass scope (plan §14.3, §14.5 M3 delta)
//!
//! Not part of this run, each deferred by the plan: the `recvmmsg` receive
//! stand-ins, cpusets, SRI, a preview client, the S12 variants (cpu, disk,
//! gpu, cont, mem, ph) and the NVENC topology (pending EXT-4). The lane
//! wrapper that meters `push_frame` adds two clock reads and one atomic add
//! per frame; it changes nothing else.
//!
//! # The production guard
//!
//! The development host is also the lab's acquisition host. `capacity` and
//! `soak` load every core for minutes, so they watch the receive counter of
//! the camera interface in `/proc/net/dev` (a passive read): they do not
//! start while cameras stream, and stop within a fraction of a second when a
//! stream starts (exit status 3). The guard reacts to a stream; it cannot see
//! one coming, so a long run still belongs in an hour when nobody records. `--yield-iface none` turns the guard off
//! and belongs only on a host without a production recorder.
//!
//! The process writes only below `--out` / `--work`, which must be under
//! `/data/rust-acq-test`, `/data/rust_acq_tests` or a temp directory.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use acquisition_core::buffers::ProcMemory;
use acquisition_core::console::{Console, NullConsole};
use acquisition_core::engine::{
    Engine, EngineDeps, EngineOptions, LiveSchedSource, SysmonMonitors, TrialOutcome,
};
use acquisition_core::engine_handle::{
    ConfigureRequest, DiagnosticEnvelope, EngineHandle, StatusBus, StatusEvent, TrialRequest,
};
use acquisition_core::maintenance::HostNet;
use acquisition_core::scripted::pixel_code;
use acquisition_core::synth::{BankSpec, SynthBank, SynthRig, DEFAULT_FRAME_RATE, FIRST_SERIAL};
use acquisition_core::{Clock, SystemClock};
use encoder::capacity::{
    self, CameraDemand, CapacityError, EncoderConfig, Host, LaneAssignment, LaneEncoder, Rig,
};
use encoder::csc::{ChromaLayout, FrameConverter, Yuv420Buf};
use encoder::gpu::NvencProbe;
use encoder::mkv_nvenc::{LibavSinkConfig, LibavSinkFactory};
use encoder::session_pool::SessionPool;
use encoder::sink::{
    Codec, EncoderSetting, EncoderSink, LaneSpec, LaneSummary, RawFrame, RawPixelFormat, SegTag,
    SegmentRef, SinkError, SinkFactory, TrialEnd,
};
use encoder::vaapi::{vaapi_encoder_name, VaapiSettings};
use encoder::x265_cpu::CpuEncoderSettings;
use parking_lot::Mutex;
use serde_json::{json, Value};

const GIB: u64 = 1 << 30;
/// Side of the pixel-code block the verifier crops out of every decoded frame.
const BLOCK: usize = pixel_code::BLOCK;
/// Largest value a decoded placeholder block may have. The plan's rule is 3
/// in full range; the cropped luma may arrive in limited range (black = 16).
const BLACK_MAX: u8 = 20;

type Res<T> = Result<T, String>;

/// Set by `--vaapi-qp`: every lane uses the VAAPI GPU instead of the CPU
/// encoder.
static VAAPI: OnceLock<VaapiSettings> = OnceLock::new();

/// The libavcodec encoder of every lane, for the reports.
fn encoder_name(codec: Codec) -> &'static str {
    VAAPI
        .get()
        .and_then(|_| vaapi_encoder_name(codec))
        .unwrap_or(capacity::cpu_encoder_name(codec))
}

/// The encoder backend of every lane.
fn backend() -> (EncoderSetting, LaneEncoder) {
    match VAAPI.get() {
        Some(_) => (EncoderSetting::Vaapi, LaneEncoder::Vaapi),
        None => (EncoderSetting::Cpu, LaneEncoder::Cpu),
    }
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

/// `--key value` pairs after the subcommand.
struct Args {
    values: BTreeMap<String, String>,
    used: Mutex<BTreeSet<String>>,
}

impl Args {
    fn parse(raw: &[String]) -> Res<Self> {
        let mut values = BTreeMap::new();
        let mut it = raw.iter();
        while let Some(key) = it.next() {
            let Some(name) = key.strip_prefix("--") else {
                return Err(format!(
                    "unexpected argument {key:?}; options are --key value"
                ));
            };
            let value = match name {
                "help" | "keep" | "no-decode" | "abort-on-drop" | "vaapi-low-power" => "1".to_owned(),
                _ => it
                    .next()
                    .ok_or_else(|| format!("--{name} needs a value"))?
                    .clone(),
            };
            values.insert(name.to_owned(), value);
        }
        Ok(Self {
            values,
            used: Mutex::new(BTreeSet::new()),
        })
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.used.lock().insert(name.to_owned());
        self.values.get(name).map(String::as_str)
    }

    fn flag(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Res<T> {
        match self.get(name) {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| format!("--{name}: cannot parse {text:?}")),
        }
    }

    fn codec(&self, default: Codec) -> Res<Codec> {
        match self.get("codec") {
            None => Ok(default),
            Some(text) => Codec::parse(text)
                .ok_or_else(|| format!("--codec must be h265, h264 or mp4v, got {text:?}")),
        }
    }

    /// The CPU encoder quality settings, with the production defaults.
    fn cpu_settings(&self) -> Res<CpuEncoderSettings> {
        let d = CpuEncoderSettings::default();
        Ok(CpuEncoderSettings {
            x265_preset: self.get("x265-preset").map_or(d.x265_preset, str::to_owned),
            x265_crf: self.num("x265-crf", d.x265_crf)?,
            x265_params: self.get("x265-params").map(str::to_owned).or(d.x265_params),
            x264_preset: self.get("x264-preset").map_or(d.x264_preset, str::to_owned),
            x264_crf: self.num("x264-crf", d.x264_crf)?,
            mpeg4_qscale: self.num("mpeg4-q", d.mpeg4_qscale)?,
            worker_nice: self.num("worker-nice", d.worker_nice)?,
        })
    }

    fn finish(&self) -> Res<()> {
        let used = self.used.lock();
        match self.values.keys().find(|k| !used.contains(*k)) {
            Some(unknown) => Err(format!("unknown option --{unknown}")),
            None => Ok(()),
        }
    }
}

fn settings_json(s: &CpuEncoderSettings) -> Value {
    json!({
        "x265_preset": s.x265_preset, "x265_crf": s.x265_crf, "x265_params": s.x265_params,
        "x264_preset": s.x264_preset, "x264_crf": s.x264_crf, "mpeg4_qscale": s.mpeg4_qscale,
        "worker_nice": s.worker_nice, "vaapi_qp": VAAPI.get().map(|v| v.qp), "vaapi_low_power": VAAPI.get().map(|v| v.low_power),
    })
}

// ---------------------------------------------------------------------------
// Host figures
// ---------------------------------------------------------------------------

/// Where this tool may write (plan hard rules: `/data` is shared with
/// production recordings).
fn confined(path: &Path) -> Res<PathBuf> {
    // Decide on the nearest existing ancestor (symlinks resolved) plus the
    // part that does not exist yet, so that a refused path creates nothing.
    let absolute = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut existing = absolute.as_path();
    let mut missing = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                missing.push(name.to_owned());
                existing = parent;
            }
            _ => return Err(format!("{}: no existing ancestor", path.display())),
        }
    }
    let mut real = existing
        .canonicalize()
        .map_err(|e| format!("{}: {e}", existing.display()))?;
    for name in missing.iter().rev() {
        if name == ".." || name == "." {
            return Err(format!(
                "{}: relative components below a missing directory",
                path.display()
            ));
        }
        real.push(name);
    }
    let tmp = std::env::temp_dir()
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    let roots = [
        PathBuf::from("/data/rust-acq-test"),
        PathBuf::from("/data/rust_acq_tests"),
        PathBuf::from("/tmp"),
        tmp,
    ];
    if roots.iter().any(|root| real.starts_with(root)) {
        std::fs::create_dir_all(&real)
            .map_err(|e| format!("cannot create {}: {e}", real.display()))?;
        Ok(real)
    } else {
        Err(format!(
            "{} is outside /data/rust-acq-test, /data/rust_acq_tests and the temp directory; refusing to write there",
            real.display()
        ))
    }
}

fn free_bytes(path: &Path) -> Res<u64> {
    let stat =
        nix::sys::statvfs::statvfs(path).map_err(|e| format!("statvfs {}: {e}", path.display()))?;
    Ok(stat.blocks_available() as u64 * stat.fragment_size() as u64)
}

fn ticks_per_second() -> f64 {
    // SAFETY: sysconf has no preconditions.
    let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if hz > 0 {
        hz as f64
    } else {
        100.0
    }
}

/// Busy jiffies of the whole host (`/proc/stat`: everything except idle and
/// iowait).
fn system_busy_ticks() -> u64 {
    let text = std::fs::read_to_string("/proc/stat").unwrap_or_default();
    let Some(line) = text.lines().next() else {
        return 0;
    };
    let fields: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|f| f.parse().ok())
        .collect();
    // user nice system idle iowait irq softirq steal
    fields
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 3 && *i != 4 && *i < 8)
        .map(|(_, v)| *v)
        .sum()
}

/// `(comm, utime + stime)` from a `/proc/.../stat` line.
fn parse_stat(text: &str) -> Option<(String, u64)> {
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    let comm = text.get(open + 1..close)?.to_owned();
    let rest: Vec<&str> = text.get(close + 1..)?.split_whitespace().collect();
    // After the comm: state is field 0, utime field 11, stime field 12.
    let utime: u64 = rest.get(11)?.parse().ok()?;
    let stime: u64 = rest.get(12)?.parse().ok()?;
    Some((comm, utime + stime))
}

fn self_ticks() -> u64 {
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|t| parse_stat(&t))
        .map_or(0, |(_, t)| t)
}

/// CPU of finished child processes (the verifier's `ffmpeg` runs), seconds.
fn children_cpu_s() -> f64 {
    // SAFETY: an all-zero rusage is a valid value and getrusage only fills it.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid out pointer for the duration of the call.
    if unsafe { libc::getrusage(libc::RUSAGE_CHILDREN, &mut usage) } != 0 {
        return 0.0;
    }
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

/// `(Rss, Pss)` of this process in bytes (`/proc/self/smaps_rollup`).
fn rss_pss() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let field = |name: &str| {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(0, |kb| kb * 1024)
    };
    (field("Rss:"), field("Pss:"))
}

/// Per-thread CPU accounting that survives threads ending between samples
/// (the encoder's workers are joined when a trial ends).
#[derive(Default)]
struct ThreadCpu {
    last: HashMap<u64, (String, u64)>,
    /// Ticks per thread-name class.
    by_class: BTreeMap<String, u64>,
    /// Ticks per exact thread name, for the `enc-{serial}` threads.
    by_name: BTreeMap<String, u64>,
    /// Threads of the process at each sample, and how many were runnable.
    thread_counts: Vec<f64>,
    runnable_counts: Vec<f64>,
}

impl ThreadCpu {
    fn class_of(comm: &str) -> String {
        for prefix in [
            "grab-", "enc-open", "enc-", "json", "aligner", "verify", "monitor", "sysmon", "tokio",
        ] {
            if comm.starts_with(prefix) {
                return prefix.trim_end_matches('-').to_owned();
            }
        }
        comm.trim_end_matches(|c: char| c.is_ascii_digit() || c == '-' || c == '_')
            .to_owned()
    }

    /// The first sample only sets the baseline.
    fn sample(&mut self) {
        let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
            return;
        };
        let first = self.last.is_empty();
        let (mut count, mut runnable) = (0u32, 0u32);
        for entry in dir.flatten() {
            let Some(tid) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<u64>().ok())
            else {
                continue;
            };
            let Ok(text) = std::fs::read_to_string(entry.path().join("stat")) else {
                continue;
            };
            let Some((comm, ticks)) = parse_stat(&text) else {
                continue;
            };
            count += 1;
            if text.rfind(')').and_then(|at| text.get(at + 2..at + 3)) == Some("R") {
                runnable += 1;
            }
            let before = match self.last.get(&tid) {
                Some((_, before)) => *before,
                // A thread that appeared after the baseline: all its time counts.
                None if !first => 0,
                None => ticks,
            };
            let delta = ticks.saturating_sub(before);
            if delta > 0 {
                *self.by_class.entry(Self::class_of(&comm)).or_default() += delta;
                if comm.starts_with("enc-") && comm != "enc-open" {
                    *self.by_name.entry(comm.clone()).or_default() += delta;
                }
            }
            self.last.insert(tid, (comm, ticks));
        }
        self.thread_counts.push(f64::from(count));
        self.runnable_counts.push(f64::from(runnable));
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn summary(values: &[f64]) -> Value {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean = if sorted.is_empty() {
        0.0
    } else {
        sorted.iter().sum::<f64>() / sorted.len() as f64
    };
    json!({
        "n": sorted.len(), "mean": round(mean), "p50": round(percentile(&sorted, 50.0)),
        "p95": round(percentile(&sorted, 95.0)), "p99": round(percentile(&sorted, 99.0)),
        "max": round(sorted.last().copied().unwrap_or(0.0)),
    })
}

fn round(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn utc_now() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

fn host_info() -> Value {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpuinfo
        .lines()
        .find(|l| l.starts_with("model name"))
        .and_then(|l| l.split(':').nth(1))
        .map_or_else(String::new, |m| m.trim().to_owned());
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .unwrap_or_default()
        .trim()
        .to_owned();
    json!({
        "hostname": hostname, "cpu": model,
        "logical_cpus": std::thread::available_parallelism().map_or(0, usize::from),
        "loadavg": std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim(),
    })
}

fn write_report(path: Option<&str>, report: &Value) -> Res<()> {
    let text = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    if let Some(path) = path {
        if let Some(parent) = Path::new(path).parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(path, &text).map_err(|e| format!("{path}: {e}"))?;
        println!("report: {path}");
    } else {
        println!("{text}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The production guard
// ---------------------------------------------------------------------------

/// Set when the camera network interface carries a stream: somebody is
/// acquiring from real cameras on this host. Every load this tool generates
/// stops when it is set.
static YIELD: AtomicBool = AtomicBool::new(false);
/// The receive rate that set [`YIELD`], in kB/s.
static YIELD_KBPS: AtomicU64 = AtomicU64::new(0);

/// Why a command stopped early; `main` maps it to exit status 3.
const YIELDED: &str = "yielded to a live acquisition";

/// This tool loads every core of the host for minutes, and the development
/// host is also the lab's acquisition host: its production recorder (another
/// container) receives the cameras on the same CPUs. The guard watches the
/// receive byte counter of the camera interface in `/proc/net/dev` (a passive
/// read; nothing is sent, no camera or port is touched). The tool refuses to
/// start while cameras stream, and stops within a fraction of a second when a
/// stream starts.
#[derive(Debug, Clone)]
struct ProductionGuard {
    /// `None`: no guard (`--yield-iface none`, or the host has no such interface).
    iface: Option<String>,
    limit_mbps: f64,
    quiet_s: f64,
}

fn rx_bytes(iface: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/net/dev").ok()?;
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{iface}:")))?;
    line.split(':')
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

impl ProductionGuard {
    fn from_args(args: &Args) -> Res<Self> {
        let wanted = match args.get("yield-iface") {
            Some("none") => None,
            Some(name) => Some(name.to_owned()),
            None => {
                Some(std::env::var("NETWORK_INTERFACE").unwrap_or_else(|_| "enp6s0".to_owned()))
            }
        };
        let explicit = args.get("yield-iface").is_some();
        let iface = match wanted {
            Some(name) if rx_bytes(&name).is_some() => Some(name),
            Some(name) if explicit => {
                return Err(format!(
                    "--yield-iface: no interface {name} in /proc/net/dev"
                ))
            }
            // Fail closed: without the counter the tool cannot see a live
            // acquisition, and it must not run unguarded by accident.
            Some(name) => {
                return Err(format!(
                    "the production guard cannot read interface {name} in /proc/net/dev \
                     (default: $NETWORK_INTERFACE, else enp6s0); name the camera interface with \
                     --yield-iface, or pass --yield-iface none on a host without a production recorder"
                ))
            }
            None => {
                eprintln!("topology_bench: production guard OFF (--yield-iface none)");
                None
            }
        };
        Ok(Self {
            iface,
            limit_mbps: args.num("yield-mbps", 20.0)?,
            quiet_s: args.num("quiet-seconds", 20.0)?,
        })
    }

    fn describe(&self) -> Value {
        json!({
            "interface": self.iface, "limit_mbyte_per_s": self.limit_mbps, "quiet_seconds_before_start": self.quiet_s,
            "yielded": YIELD.load(Ordering::Acquire),
            "rate_at_yield_mbyte_per_s": YIELD_KBPS.load(Ordering::Acquire) as f64 / 1000.0,
        })
    }

    /// Refuse to start unless the interface stayed quiet for `quiet_s`.
    fn require_idle(&self) -> Res<()> {
        let Some(iface) = &self.iface else {
            return Ok(());
        };
        let steps = (self.quiet_s * 2.0).ceil().max(1.0) as usize;
        let mut last = rx_bytes(iface).unwrap_or(0);
        for _ in 0..steps {
            std::thread::sleep(Duration::from_millis(500));
            let now = rx_bytes(iface).unwrap_or(last);
            let mbps = now.saturating_sub(last) as f64 * 2.0 / 1e6;
            if mbps > self.limit_mbps {
                return Err(format!(
                    "{YIELDED}: {iface} receives {mbps:.0} MB/s, so cameras are streaming on this host; \
                     not starting a full-CPU benchmark next to a live acquisition"
                ));
            }
            last = now;
        }
        Ok(())
    }

    /// Watch the interface until the process ends; set [`YIELD`] on a stream.
    /// Fails closed: without the watch thread the run would be unguarded, so
    /// the caller must not start its load.
    fn watch(&self) -> Res<()> {
        let Some(iface) = self.iface.clone() else {
            return Ok(());
        };
        let limit = self.limit_mbps;
        let spawned = std::thread::Builder::new().name("yield-watch".into()).spawn(move || {
            let mut last = rx_bytes(&iface).unwrap_or(0);
            loop {
                std::thread::sleep(Duration::from_millis(100));
                let now = rx_bytes(&iface).unwrap_or(last);
                let mbps = now.saturating_sub(last) as f64 * 10.0 / 1e6;
                last = now;
                if mbps > limit && !YIELD.swap(true, Ordering::AcqRel) {
                    YIELD_KBPS.store((mbps * 1000.0) as u64, Ordering::Release);
                    eprintln!("topology_bench: {iface} receives {mbps:.0} MB/s: a live acquisition started; stopping");
                }
            }
        });
        spawned.map(|_| ()).map_err(|error| {
            format!("cannot start the production guard thread ({error}); not running unguarded")
        })
    }
}

/// Sleep for `seconds`, or until [`YIELD`] is set; `true` if it ran in full.
fn sleep_unless_yield(seconds: f64) -> bool {
    let until = Instant::now() + Duration::from_secs_f64(seconds);
    while Instant::now() < until {
        if YIELD.load(Ordering::Acquire) {
            return false;
        }
        std::thread::sleep(
            Duration::from_millis(50).min(until.saturating_duration_since(Instant::now())),
        );
    }
    !YIELD.load(Ordering::Acquire)
}

// ---------------------------------------------------------------------------
// The metered lane sink
// ---------------------------------------------------------------------------

/// What one lane's sink did, readable while the trial runs.
#[derive(Default)]
struct LaneMeter {
    /// Frames the sink has taken (real frames and placeholders).
    pushed: AtomicU64,
    placeholders: AtomicU64,
    /// Microseconds of every `push_frame`.
    push_us: Mutex<Vec<u32>>,
    /// Seconds of `end_trial` (drain + finalize of the last file).
    end_trial_s: Mutex<Option<f64>>,
    error: Mutex<Option<String>>,
}

impl LaneMeter {
    /// Real frames the sink has taken (placeholders excluded).
    fn real_pushed(&self) -> u64 {
        self.pushed
            .load(Ordering::Relaxed)
            .saturating_sub(self.placeholders.load(Ordering::Relaxed))
    }
}

/// A scripted slow-encoder episode (`--stall-at`, `--stall-for`,
/// `--stall-push-ms`): during the window every `push_frame` of every lane
/// first sleeps, which is what an encoder that lost its CPU looks like to
/// the lane. Off unless asked for; it turns the soak into an overload test.
#[derive(Debug, Clone, Copy)]
struct Stall {
    at: Duration,
    length: Duration,
    push: Duration,
}

struct MeterSink {
    inner: Box<dyn EncoderSink>,
    meter: Arc<LaneMeter>,
    stall: Option<Stall>,
    trial_begun: Instant,
}

impl EncoderSink for MeterSink {
    fn lane(&self) -> &LaneSpec {
        self.inner.lane()
    }
    fn begin_trial(&mut self) -> Result<(), SinkError> {
        self.trial_begun = Instant::now();
        self.inner.begin_trial()
    }
    fn push_frame(
        &mut self,
        segment: SegmentRef<'_>,
        frame: RawFrame<'_>,
    ) -> Result<(), SinkError> {
        if let Some(stall) = self.stall {
            let t = self.trial_begun.elapsed();
            if t >= stall.at && t < stall.at + stall.length {
                std::thread::sleep(stall.push);
            }
        }
        let begun = Instant::now();
        let result = self.inner.push_frame(segment, frame);
        let us = u32::try_from(begun.elapsed().as_micros()).unwrap_or(u32::MAX);
        self.meter.push_us.lock().push(us);
        self.meter.pushed.fetch_add(1, Ordering::Relaxed);
        if let Err(error) = &result {
            *self.meter.error.lock() = Some(error.to_string());
        }
        result
    }
    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        let result = self.inner.push_placeholders(segment, count);
        self.meter
            .pushed
            .fetch_add(u64::from(count), Ordering::Relaxed);
        self.meter
            .placeholders
            .fetch_add(u64::from(count), Ordering::Relaxed);
        if let Err(error) = &result {
            *self.meter.error.lock() = Some(error.to_string());
        }
        result
    }
    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
        let begun = Instant::now();
        let result = self.inner.end_trial(end);
        *self.meter.end_trial_s.lock() = Some(begun.elapsed().as_secs_f64());
        if let Err(error) = &result {
            *self.meter.error.lock() = Some(error.to_string());
        }
        result
    }
    fn deferred_sync(&mut self) -> Result<(), SinkError> {
        self.inner.deferred_sync()
    }
}

/// The production sink factory with a meter around every lane.
struct MeterSinks {
    inner: LibavSinkFactory,
    meters: Mutex<BTreeMap<String, Arc<LaneMeter>>>,
    stall: Option<Stall>,
}

impl MeterSinks {
    fn new(inner: LibavSinkFactory, stall: Option<Stall>) -> Self {
        Self {
            inner,
            meters: Mutex::new(BTreeMap::new()),
            stall,
        }
    }

    fn meters(&self) -> BTreeMap<String, Arc<LaneMeter>> {
        self.meters.lock().clone()
    }
}

impl SinkFactory for MeterSinks {
    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<Box<dyn EncoderSink>, SinkError> {
        let inner = self.inner.open_lane(spec, assignment)?;
        let meter = Arc::clone(self.meters.lock().entry(spec.serial.clone()).or_default());
        Ok(Box::new(MeterSink {
            inner,
            meter,
            stall: self.stall,
            trial_begun: Instant::now(),
        }))
    }
}

fn libav_factory(settings: &CpuEncoderSettings) -> LibavSinkFactory {
    LibavSinkFactory::new(
        LibavSinkConfig {
            setting: backend().0,
            cpu: settings.clone(),
            vaapi: VAAPI.get().cloned().unwrap_or_default(),
            ..LibavSinkConfig::default()
        },
        SessionPool::new(0),
    )
}

fn lane_assignment(serial: &str, codec: Codec) -> LaneAssignment {
    LaneAssignment {
        serial: serial.to_owned(),
        encoder: backend().1,
        codec,
    }
}

/// The frame bank: `--bank FILE` (headerless BayerRG8 frames of
/// `--bank-width` x `--bank-height`, for example frames of a consented
/// recording), else the rendered SynthSpin bank, with `--bank-gain-db`
/// replacing the noise model's assumed analogue gain (18 dB). The default
/// bank is the S12 content: written as the Python recorder writes it (cv2
/// mp4v) it costs 1.0x the bytes per frame of the median real recording
/// (plan Q42's 2x rule; `gates/g2_quality_sweep.py --bank-validity-only`).
/// A higher gain adds sensor noise for a stress bound: 29 dB matches the key
/// frame size of the mp4v-derived corpus frames but is 5.3x a real recording
/// as a sequence, so it is not valid S12 content.
fn bank_from_args(args: &Args) -> Res<SynthBank> {
    let mut spec = BankSpec::default();
    let file = args.get("bank").map(PathBuf::from);
    let width: usize = args.num("bank-width", spec.width)?;
    let height: usize = args.num("bank-height", spec.height)?;
    let gain: Option<f64> = match args.get("bank-gain-db") {
        None => None,
        Some(text) => Some(
            text.parse()
                .map_err(|_| format!("--bank-gain-db: cannot parse {text:?}"))?,
        ),
    };
    if let Some(path) = file {
        if gain.is_some() {
            return Err(
                "--bank-gain-db applies to the rendered bank, not to --bank FILE".to_owned(),
            );
        }
        let description = format!("raw file {}", path.display());
        return SynthBank::from_raw_file(&path, width, height, description)
            .map_err(|e| e.to_string());
    }
    spec.width = width;
    spec.height = height;
    if let (Some(gain_db), Some(noise)) = (gain, spec.noise.as_mut()) {
        noise.gain_db = gain_db;
    }
    SynthBank::generate(&spec).map_err(|e| e.to_string())
}

fn serial_of(index: usize) -> String {
    (u64::from(FIRST_SERIAL) + index as u64).to_string()
}

// ---------------------------------------------------------------------------
// The host's capacity configuration and the rig size
// ---------------------------------------------------------------------------

/// The per-host encoder policy this bench checks rigs against: the committed
/// development-host figures, CPU encoders (or VAAPI) only, with optional
/// overrides.
fn encoder_host(args: &Args, codec: Codec) -> Res<Host> {
    let mut config = EncoderConfig {
        encoder: backend().0,
        codec,
        ..EncoderConfig::provisional_dev_host()
    };
    config.cpu_capacity_fps.h265 = args.num("capacity-h265", config.cpu_capacity_fps.h265)?;
    config.cpu_capacity_fps.h264 = args.num("capacity-h264", config.cpu_capacity_fps.h264)?;
    config.cpu_capacity_fps.mp4v = args.num("capacity-mp4v", config.cpu_capacity_fps.mp4v)?;
    config.headroom = args.num("headroom", config.headroom)?;
    config.validate()?;
    capacity::resolve_host(&config, &NvencProbe::NotProbed).map_err(|e| e.to_string())
}

fn rig_of(cameras: usize, width: u32, height: u32, yaml_fps: f64) -> Rig {
    Rig {
        cameras: (0..cameras)
            .map(|i| CameraDemand {
                serial: serial_of(i),
                fps: yaml_fps,
                width,
                height,
            })
            .collect(),
    }
}

/// The largest rig of up to `limit` cameras the capacity check accepts.
fn largest_accepted(host: &Host, width: u32, height: u32, yaml_fps: f64, limit: usize) -> usize {
    (1..=limit)
        .rev()
        .find(|n| capacity::check(&rig_of(*n, width, height, yaml_fps), host).is_ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// `capacity`
// ---------------------------------------------------------------------------

struct CapacityRun {
    lanes: usize,
    frames: u64,
    wall_s: f64,
    bytes: u64,
    self_cores: f64,
    foreign_cores: f64,
    per_lane_fps: Vec<f64>,
}

/// `lanes` sinks at once, each fed bank frames as fast as it takes them.
fn capacity_run(
    bank: &Arc<SynthBank>,
    codec: Codec,
    lanes: usize,
    seconds: f64,
    settings: &CpuEncoderSettings,
    work: &Path,
) -> Res<CapacityRun> {
    let dir = work.join(format!("capacity-{}-{lanes}", codec.as_str()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let factory = libav_factory(settings);
    let (width, height) = (bank.width() as u32, bank.height() as u32);
    let mut sinks = Vec::new();
    for lane in 0..lanes {
        let spec = LaneSpec {
            serial: serial_of(lane),
            width,
            height,
            pixel_format: RawPixelFormat::BayerRG8,
            fps: DEFAULT_FRAME_RATE,
        };
        let sink = factory
            .open_lane(&spec, &lane_assignment(&spec.serial, codec))
            .map_err(|e| e.to_string())?;
        sinks.push(sink);
    }
    let base = dir.join("capacity_20260101_000000");
    let barrier = Arc::new(Barrier::new(lanes + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let hz = ticks_per_second();
    let results: Vec<Res<(u64, f64)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = sinks
            .into_iter()
            .enumerate()
            .map(|(lane, mut sink)| {
                let (bank, barrier, stop, base) = (
                    Arc::clone(bank),
                    Arc::clone(&barrier),
                    Arc::clone(&stop),
                    base.clone(),
                );
                std::thread::Builder::new()
                    .name(format!("enc-{}", serial_of(lane)))
                    .spawn_scoped(scope, move || -> Res<(u64, f64)> {
                        sink.begin_trial().map_err(|e| e.to_string())?;
                        barrier.wait();
                        let begun = Instant::now();
                        let segment = SegmentRef {
                            tag: SegTag(0),
                            base_filename: &base,
                        };
                        let mut frames = 0u64;
                        while !stop.load(Ordering::Relaxed) {
                            let data = bank.frame(bank.index_for(lane, frames));
                            sink.push_frame(
                                segment,
                                RawFrame {
                                    data,
                                    stride: width,
                                },
                            )
                            .map_err(|e| e.to_string())?;
                            frames += 1;
                        }
                        let summary = sink.end_trial(TrialEnd::Eos).map_err(|e| e.to_string())?;
                        if summary.frames_written != frames {
                            return Err(format!(
                                "lane {lane}: wrote {} of {frames} frames",
                                summary.frames_written
                            ));
                        }
                        Ok((frames, begun.elapsed().as_secs_f64()))
                    })
                    .expect("spawn a capacity lane")
            })
            .collect();
        barrier.wait();
        let (begun, self0, sys0) = (Instant::now(), self_ticks(), system_busy_ticks());
        sleep_unless_yield(seconds);
        stop.store(true, Ordering::Relaxed);
        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("lane panicked".into())))
            .collect();
        let wall = begun.elapsed().as_secs_f64();
        let self_cores = (self_ticks() - self0) as f64 / hz / wall;
        let sys_cores = (system_busy_ticks() - sys0) as f64 / hz / wall;
        CPU_SCRATCH
            .lock()
            .replace((self_cores, (sys_cores - self_cores).max(0.0)));
        results
    });
    let (self_cores, foreign_cores) = CPU_SCRATCH.lock().take().unwrap_or((0.0, 0.0));
    if YIELD.load(Ordering::Acquire) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(YIELDED.to_owned());
    }
    let mut frames = 0;
    let mut wall_s: f64 = 0.0;
    let mut per_lane_fps = Vec::new();
    for result in results {
        let (n, secs) = result?;
        frames += n;
        wall_s = wall_s.max(secs);
        per_lane_fps.push(n as f64 / secs);
    }
    let bytes = dir_bytes(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(CapacityRun {
        lanes,
        frames,
        wall_s,
        bytes,
        self_cores,
        foreign_cores,
        per_lane_fps,
    })
}

/// Hands the CPU figures of a scoped measurement out of its scope.
static CPU_SCRATCH: Mutex<Option<(f64, f64)>> = Mutex::new(None);

/// Demosaic + CSC alone on `threads` threads: frames per second in total.
fn convert_run(bank: &Arc<SynthBank>, threads: usize, seconds: f64) -> Res<(f64, f64)> {
    let (width, height) = (bank.width(), bank.height());
    let stop = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(threads + 1));
    let counts: Vec<Res<u64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|lane| {
                let (bank, stop, barrier) =
                    (Arc::clone(bank), Arc::clone(&stop), Arc::clone(&barrier));
                scope.spawn(move || -> Res<u64> {
                    let mut converter =
                        FrameConverter::new(RawPixelFormat::BayerRG8, width, height)
                            .map_err(|e| e.to_string())?;
                    let mut out = Yuv420Buf::new(width, height, ChromaLayout::Planar)
                        .map_err(|e| e.to_string())?;
                    barrier.wait();
                    let mut frames = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        converter
                            .convert(
                                bank.frame(bank.index_for(lane, frames)),
                                width,
                                &mut out.as_mut(),
                            )
                            .map_err(|e| e.to_string())?;
                        frames += 1;
                    }
                    Ok(frames)
                })
            })
            .collect();
        barrier.wait();
        sleep_unless_yield(seconds);
        stop.store(true, Ordering::Relaxed);
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("convert thread panicked".into()))
            })
            .collect()
    });
    if YIELD.load(Ordering::Acquire) {
        return Err(YIELDED.to_owned());
    }
    let mut total = 0;
    for count in counts {
        total += count?;
    }
    let fps = total as f64 / seconds;
    Ok((fps, threads as f64 * 1000.0 / fps))
}

fn cmd_capacity(args: &Args) -> Res<bool> {
    let lanes_list: Vec<usize> = args
        .get("lanes")
        .unwrap_or("12")
        .split(',')
        .map(|t| {
            t.parse()
                .map_err(|_| format!("--lanes: cannot parse {t:?}"))
        })
        .collect::<Res<_>>()?;
    let codecs: Vec<Codec> = args
        .get("codecs")
        .unwrap_or("h265,h264,mp4v")
        .split(',')
        .map(|t| Codec::parse(t).ok_or_else(|| format!("--codecs: unknown codec {t:?}")))
        .collect::<Res<_>>()?;
    let seconds: f64 = args.num("seconds", 20.0)?;
    let repeats: usize = args.num("repeats", 1)?;
    let max_foreign: f64 = args.num("max-foreign-cores", 1.0)?;
    let attempts: usize = args.num("attempts", 4)?;
    let settings = args.cpu_settings()?;
    let work_arg = args
        .get("work")
        .unwrap_or("/data/rust-acq-test/s12")
        .to_owned();
    let report_path = args.get("report").map(str::to_owned);
    let guard = ProductionGuard::from_args(args)?;
    let bank = bank_from_args(args);
    // A usage error creates nothing: the work directory comes after `finish`.
    args.finish()?;
    let work = confined(Path::new(&work_arg))?;
    println!("frame bank ready");
    let bank = Arc::new(bank?);
    guard.require_idle()?;
    guard.watch()?;

    let demand_per_camera = DEFAULT_FRAME_RATE;
    let mut rows = Vec::new();
    for &codec in &codecs {
        for &lanes in &lanes_list {
            for repeat in 0..repeats {
                // The host is shared: a run during which other processes used
                // more than `--max-foreign-cores` is repeated, and flagged if
                // no attempt was clean (the cleanest attempt is kept).
                let mut run = capacity_run(&bank, codec, lanes, seconds, &settings, &work)?;
                let mut tries = 1;
                while run.foreign_cores > max_foreign && tries < attempts.max(1) {
                    std::thread::sleep(Duration::from_secs(5));
                    let again = capacity_run(&bank, codec, lanes, seconds, &settings, &work)?;
                    if again.foreign_cores < run.foreign_cores {
                        run = again;
                    }
                    tries += 1;
                }
                let contaminated = run.foreign_cores > max_foreign;
                let fps = run.frames as f64 / run.wall_s;
                let min_lane = run
                    .per_lane_fps
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                println!(
                    "{:5} {:2} lanes: {:7.1} fps total ({:5.1} per lane, slowest {:5.1}), {:6.0} B/frame, \
                     {:4.1} cores, {:4.1} foreign cores{}",
                    codec.as_str(), lanes, fps, fps / lanes as f64, min_lane,
                    run.bytes as f64 / run.frames.max(1) as f64, run.self_cores, run.foreign_cores,
                    if contaminated { " CONTAMINATED" } else { "" },
                );
                rows.push(json!({
                    "codec": codec.as_str(), "lanes": run.lanes, "repeat": repeat, "frames": run.frames,
                    "wall_s": round(run.wall_s), "aggregate_fps": round(fps),
                    "per_lane_fps_mean": round(fps / lanes as f64), "per_lane_fps_min": round(min_lane),
                    "cameras_at_1_3x": (fps / (1.3 * 30.0)).floor(),
                    "cameras_no_margin": (fps / 30.0).floor(),
                    "headroom_at_lanes": round(fps / (lanes as f64 * demand_per_camera)),
                    "bytes_per_frame": (run.bytes as f64 / run.frames.max(1) as f64).round(),
                    "process_cores": round(run.self_cores), "foreign_cores": round(run.foreign_cores),
                    "attempts": tries, "contaminated": contaminated,
                }));
            }
        }
    }
    let mut convert = Vec::new();
    let convert_threads: BTreeSet<usize> = lanes_list.iter().copied().chain([1]).collect();
    for threads in convert_threads {
        let (fps, ms) = convert_run(&bank, threads, seconds.min(10.0))?;
        println!("demosaic+CSC {threads:2} threads: {fps:7.1} fps total, {ms:.2} ms per frame per thread");
        convert.push(
            json!({"threads": threads, "aggregate_fps": round(fps), "ms_per_frame": round(ms)}),
        );
    }
    let report = json!({
        "tool": "topology_bench capacity", "generated": utc_now(), "host": host_info(),
        "content": {"bank": bank.provenance().to_string(), "bank_sha256": bank.sha256(),
                    "width": bank.width(), "height": bank.height()},
        "method": "N concurrent lane sinks (fused demosaic + CSC, CPU encoder, Matroska mux), each fed bank \
                   frames unpaced; aggregate fps = frames written / wall time including the EOF drain",
        "settings": settings_json(&settings), "seconds_per_run": seconds,
        "max_foreign_cores": max_foreign, "production_guard": guard.describe(),
        "runs": rows, "demosaic_csc_only": convert,
    });
    write_report(report_path.as_deref(), &report)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// `soak`: the verifier
// ---------------------------------------------------------------------------

fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(std::fs::Metadata::is_file)
        .map(|m| m.len())
        .sum()
}

/// `{base}.{serial}.mkv` -> `(base, serial)`.
fn split_video_name(name: &str) -> Option<(String, String)> {
    let stem = name.strip_suffix(".mkv")?;
    let (base, serial) = stem.rsplit_once('.')?;
    Some((base.to_owned(), serial.to_owned()))
}

/// The sidecar of one segment, as far as the verifier needs it.
struct Sidecar {
    rows: usize,
    /// Frame ids per camera serial, one per row.
    frame_ids: BTreeMap<String, Vec<i64>>,
    frame_id_gaps: i64,
    skip_events: usize,
    ptp_jump_events: usize,
    max_sync_wait: i64,
    max_queue_depth: i64,
}

fn read_sidecar(path: &Path) -> Res<Sidecar> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let serials: Vec<String> = doc["serials"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|s| s.as_str().map_or_else(|| s.to_string(), str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let rows = doc["frame_id"].as_array().cloned().unwrap_or_default();
    let mut frame_ids: BTreeMap<String, Vec<i64>> =
        serials.iter().map(|s| (s.clone(), Vec::new())).collect();
    for row in &rows {
        for (serial, id) in serials.iter().zip(row.as_array().into_iter().flatten()) {
            if let Some(ids) = frame_ids.get_mut(serial) {
                ids.push(id.as_i64().unwrap_or(-1));
            }
        }
    }
    let frame_id_gaps = doc["camera_error_summary"].as_object().map_or(0, |cams| {
        cams.values()
            .map(|c| c["frame_id_gaps"].as_i64().unwrap_or(0))
            .sum()
    });
    let max_sync_wait = doc["sync_wait_cycles"]
        .as_array()
        .map_or(0, |a| a.iter().filter_map(Value::as_i64).max().unwrap_or(0));
    let max_queue_depth = doc["queue_depths"].as_array().map_or(0, |rows| {
        rows.iter()
            .filter_map(Value::as_object)
            .flat_map(|row| row.values().filter_map(Value::as_i64))
            .max()
            .unwrap_or(0)
    });
    Ok(Sidecar {
        rows: rows.len(),
        frame_ids,
        frame_id_gaps,
        skip_events: doc["frame_skip_events"].as_array().map_or(0, Vec::len),
        ptp_jump_events: doc["ptp_jump_events"].as_array().map_or(0, Vec::len),
        max_sync_wait,
        max_queue_depth,
    })
}

/// What the verifier found in one video file.
#[derive(Default, Clone)]
struct FileCheck {
    base: String,
    serial: String,
    bytes: u64,
    decoded: usize,
    expected: usize,
    placeholders: usize,
    first_id: Option<u32>,
    last_id: Option<u32>,
    verify_s: f64,
    problems: Vec<String>,
}

struct VerifyCtx {
    codec: Codec,
    width: usize,
    height: usize,
    fps_rational: String,
    decode: bool,
}

fn run_capture(mut command: Command) -> Res<Vec<u8>> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run {:?}: {e}", command.get_program()))?;
    let mut out = Vec::new();
    let mut err = String::new();
    // stderr is small (`-v error`); stdout is drained first so the child never blocks on it.
    child.stdout.take().map(|mut s| s.read_to_end(&mut out));
    child.stderr.take().map(|mut s| s.read_to_string(&mut err));
    let status = child.wait().map_err(|e| e.to_string())?;
    if status.success() {
        Ok(out)
    } else {
        Err(format!(
            "{:?} failed ({status}): {}",
            command.get_program(),
            err.trim().chars().take(300).collect::<String>()
        ))
    }
}

/// Decode one finalized file in full and compare it with its sidecar column.
fn verify_file(
    ctx: &VerifyCtx,
    path: &Path,
    base: &str,
    serial: &str,
    sidecar: &Sidecar,
    last_segment: bool,
) -> FileCheck {
    let begun = Instant::now();
    let mut check = FileCheck {
        base: base.to_owned(),
        serial: serial.to_owned(),
        bytes: std::fs::metadata(path).map_or(0, |m| m.len()),
        expected: sidecar.rows,
        ..FileCheck::default()
    };
    let mut problem = |text: String| check.problems.push(text);

    // Container fields.
    let mut probe = Command::new("nice");
    probe.args(["-n", "19", "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,pix_fmt,has_b_frames,nb_read_packets:format_tags",
                "-of", "json"]);
    probe.arg(path);
    let mut packets = None;
    match run_capture(probe)
        .and_then(|out| serde_json::from_slice::<Value>(&out).map_err(|e| e.to_string()))
    {
        Err(error) => problem(format!("ffprobe: {error}")),
        Ok(doc) => {
            let stream = &doc["streams"][0];
            let want_codec = match ctx.codec {
                Codec::H265 => "hevc",
                Codec::H264 => "h264",
                Codec::Mp4v => "mpeg4",
            };
            let field = |name: &str| stream[name].as_str().unwrap_or("").to_owned();
            if field("codec_name") != want_codec {
                problem(format!(
                    "codec_name {} != {want_codec}",
                    field("codec_name")
                ));
            }
            if stream["width"].as_u64() != Some(ctx.width as u64)
                || stream["height"].as_u64() != Some(ctx.height as u64)
            {
                problem(format!("geometry {}x{}", stream["width"], stream["height"]));
            }
            if field("r_frame_rate") != ctx.fps_rational {
                problem(format!(
                    "r_frame_rate {} != {}",
                    field("r_frame_rate"),
                    ctx.fps_rational
                ));
            }
            if field("pix_fmt") != "yuv420p" {
                problem(format!("pix_fmt {}", field("pix_fmt")));
            }
            if stream["has_b_frames"].as_u64() != Some(0) {
                problem(format!("has_b_frames {}", stream["has_b_frames"]));
            }
            packets = field("nb_read_packets").parse::<usize>().ok();
            let tags = &doc["format"]["tags"];
            for bad in ["MCT_TRUNCATED", "MCT_LANE_FAILED", "MCT_SINK_DROPPED"] {
                if !tags[bad].is_null() {
                    problem(format!("tag {bad}={}", tags[bad]));
                }
            }
            if tags["MCT_CODEC"].as_str() != Some(ctx.codec.as_str()) {
                problem(format!("tag MCT_CODEC={}", tags["MCT_CODEC"]));
            }
        }
    }

    // Every frame decoded; the pixel-code block of each one.
    let ids = sidecar.frame_ids.get(serial);
    if ids.is_none() {
        problem("the sidecar has no column for this camera".to_owned());
    }
    if ctx.decode {
        let mut decode = Command::new("nice");
        decode.args([
            "-n", "19", "ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-i",
        ]);
        decode.arg(path);
        decode.args([
            "-map",
            "0:v:0",
            "-vf",
            &format!("crop={BLOCK}:{BLOCK}:0:0,format=gray"),
            "-f",
            "rawvideo",
            "-",
        ]);
        match run_capture(decode) {
            Err(error) => problem(format!("decode: {error}")),
            Ok(blocks) => {
                check.decoded = blocks.len() / (BLOCK * BLOCK);
                let want_serial = pixel_code::serial_code(serial);
                let mut bad_codes = 0usize;
                let mut id_mismatch = 0usize;
                for (index, block) in blocks.as_chunks::<{ BLOCK * BLOCK }>().0.iter().enumerate() {
                    let expected_id = ids.and_then(|ids| ids.get(index)).copied();
                    match pixel_code::decode(block, BLOCK, BLOCK, BLOCK, 1) {
                        Some(code) if code.serial_code == want_serial => {
                            check.first_id.get_or_insert(code.frame_id);
                            check.last_id = Some(code.frame_id);
                            if let Some(id) = expected_id {
                                if i64::from(code.frame_id)
                                    != id & ((1 << pixel_code::FRAME_ID_BITS) - 1)
                                {
                                    id_mismatch += 1;
                                }
                            }
                        }
                        Some(_) => bad_codes += 1,
                        None if block.iter().all(|&p| p <= BLACK_MAX) => check.placeholders += 1,
                        None => bad_codes += 1,
                    }
                }
                if bad_codes > 0 {
                    problem(format!(
                        "{bad_codes} frames without a valid pixel code of this camera"
                    ));
                }
                if id_mismatch > 0 {
                    problem(format!("{id_mismatch} frames whose pixel-code frame id differs from the sidecar row"));
                }
            }
        }
    } else {
        check.decoded = packets.unwrap_or(0);
    }
    if let Some(packets) = packets {
        if packets != check.decoded {
            problem(format!(
                "{packets} packets but {} decoded frames",
                check.decoded
            ));
        }
    }
    // The last segment of a trial may hold frames whose rows the aligner no
    // longer emitted (the stop row), so only "at least the rows" holds there.
    let count_ok = if last_segment {
        check.decoded >= check.expected
    } else {
        check.decoded == check.expected
    };
    if !count_ok {
        problem(format!(
            "decoded {} frames, the sidecar has {} rows",
            check.decoded, check.expected
        ));
    }
    check.verify_s = begun.elapsed().as_secs_f64();
    check
}

/// State shared between the scanner, the verify workers and the monitor.
#[derive(Default)]
struct VerifyShared {
    /// Files waiting for a worker: `(path, base, serial, last segment of the trial)`.
    queue: Mutex<VecDeque<(PathBuf, String, String, bool)>>,
    claimed: Mutex<BTreeSet<PathBuf>>,
    done: Mutex<Vec<FileCheck>>,
    /// Seconds between a newer segment's file appearing and the older file's
    /// last write: how long a rollover took to finalize the old file.
    rollover_finalize_s: Mutex<Vec<f64>>,
    footprint: AtomicU64,
    peak_footprint: AtomicU64,
    bytes_deleted: AtomicU64,
    trial_over: AtomicBool,
    /// Delete what is left without verifying it (the run yielded).
    discard: AtomicBool,
    scanner_done: AtomicBool,
    in_flight: AtomicU64,
}

fn mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Finds finalized segments: every file of a camera except its newest one,
/// once its sidecar exists and it has not been written for 2 s; after the
/// trial, every file.
fn scanner(out: &Path, shared: &VerifyShared) {
    let mut first_seen: BTreeMap<PathBuf, SystemTime> = BTreeMap::new();
    let mut finalize_noted: BTreeSet<PathBuf> = BTreeSet::new();
    loop {
        let over = shared.trial_over.load(Ordering::Acquire);
        let mut by_serial: BTreeMap<String, Vec<(String, PathBuf)>> = BTreeMap::new();
        let mut total = 0u64;
        if let Ok(entries) = std::fs::read_dir(out) {
            for entry in entries.flatten() {
                let path = entry.path();
                total += entry.metadata().map_or(0, |m| m.len());
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if let Some((base, serial)) = split_video_name(name) {
                    first_seen
                        .entry(path.clone())
                        .or_insert_with(SystemTime::now);
                    by_serial.entry(serial).or_default().push((base, path));
                }
            }
        }
        shared.footprint.store(total, Ordering::Relaxed);
        shared.peak_footprint.fetch_max(total, Ordering::Relaxed);
        let mut pending = 0usize;
        for (serial, mut files) in by_serial {
            files.sort();
            let newest = files.len() - 1;
            for (index, (base, path)) in files.iter().enumerate() {
                if index < newest && finalize_noted.insert(path.clone()) {
                    // Noted on the scan after the next file appeared.
                    if let (Some(written), Some(next_seen)) =
                        (mtime(path), first_seen.get(&files[index + 1].1))
                    {
                        let lag = written
                            .duration_since(*next_seen)
                            .map_or(0.0, |d| d.as_secs_f64());
                        shared.rollover_finalize_s.lock().push(lag);
                    }
                }
                if index == newest && !over {
                    continue;
                }
                pending += 1;
                let quiet = mtime(path)
                    .and_then(|m| m.elapsed().ok())
                    .is_some_and(|age| age >= Duration::from_secs(2));
                let sidecar = out.join(format!("{base}.json"));
                if (!quiet || !sidecar.exists()) && !over {
                    continue;
                }
                if shared.claimed.lock().insert(path.clone()) {
                    shared.queue.lock().push_back((
                        path.clone(),
                        base.clone(),
                        serial.clone(),
                        over && index == newest,
                    ));
                }
            }
        }
        if over
            && pending == 0
            && shared.in_flight.load(Ordering::Acquire) == 0
            && shared.queue.lock().is_empty()
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(if over { 200 } else { 100 }));
    }
    shared.scanner_done.store(true, Ordering::Release);
}

fn verify_worker(out: &Path, ctx: &VerifyCtx, shared: &VerifyShared) {
    loop {
        let job = {
            let mut queue = shared.queue.lock();
            let job = queue.pop_front();
            if job.is_some() {
                shared.in_flight.fetch_add(1, Ordering::AcqRel);
            }
            job
        };
        let Some((path, base, serial, last)) = job else {
            if shared.scanner_done.load(Ordering::Acquire) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
            continue;
        };
        if shared.discard.load(Ordering::Acquire) {
            let _ = std::fs::remove_file(&path);
            shared.in_flight.fetch_sub(1, Ordering::AcqRel);
            continue;
        }
        let sidecar_path = out.join(format!("{base}.json"));
        // "Not written for 2 s" is only a hint that a file is final: a lane that is starved of
        // CPU can still hold the file's last packets. A check that fails is therefore repeated
        // (up to three more times, 5 s apart) before the file counts as bad.
        let mut attempt = 0;
        let check = loop {
            attempt += 1;
            let check = match read_sidecar(&sidecar_path) {
                Ok(sidecar) => verify_file(ctx, &path, &base, &serial, &sidecar, last),
                Err(error) => FileCheck {
                    base: base.clone(),
                    serial: serial.clone(),
                    bytes: std::fs::metadata(&path).map_or(0, |m| m.len()),
                    problems: vec![format!("sidecar: {error}")],
                    ..FileCheck::default()
                },
            };
            if check.problems.is_empty() || attempt >= 4 || shared.discard.load(Ordering::Acquire) {
                break check;
            }
            std::thread::sleep(Duration::from_secs(5));
        };
        if check.problems.is_empty() {
            if std::fs::remove_file(&path).is_ok() {
                shared
                    .bytes_deleted
                    .fetch_add(check.bytes, Ordering::Relaxed);
            }
        } else {
            eprintln!(
                "VERIFY FAILED {}: {}",
                path.display(),
                check.problems.join("; ")
            );
            // Kept for inspection, out of the scanner's way.
            let failed = out.join("failed");
            let _ = std::fs::create_dir_all(&failed);
            if let Some(name) = path.file_name() {
                let _ = std::fs::rename(&path, failed.join(name));
            }
        }
        shared.done.lock().push(check);
        shared.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

// ---------------------------------------------------------------------------
// `soak`: the run
// ---------------------------------------------------------------------------

/// Counts what the engine publishes; keeps the diagnostics.
#[derive(Default)]
struct CountingBus {
    progress: AtomicU64,
    statuses: Mutex<Vec<String>>,
    diagnostics: Mutex<Vec<String>>,
}

impl StatusBus for CountingBus {
    fn publish_status(&self, event: StatusEvent) {
        if event.progress.is_some() {
            self.progress.fetch_add(1, Ordering::Relaxed);
        } else {
            self.statuses.lock().push(event.status);
        }
    }
    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        self.diagnostics.lock().push(format!(
            "{} {} [{}]: {}",
            envelope.level.as_str(),
            envelope.code,
            envelope.serial,
            envelope.message
        ));
    }
}

fn soak_config_yaml(cameras: usize, yaml_fps: u32, segment_len: u64) -> String {
    let mut text = String::from("camera-info:\n");
    for index in 0..cameras {
        let _ = writeln!(
            text,
            "  {}:\n    lens_info: \"synthetic\"",
            serial_of(index)
        );
    }
    let _ = write!(
        text,
        "acquisition-type: 'continuous'\nacquisition-settings:\n  exposure_time: 15000\n  frame_rate: {yaml_fps}\n  \
         video_segment_len: {segment_len}\n  chunk_data: ['FrameID', 'SerialData']\ngpio-settings:\n  line0: 'Off'\n  \
         line1: 'Off'\n  line2: '3V3_Enable'\n  line3: 'Off'\nmeta-info:\n  system: \"S12 SynthSpin\"\n  \
         location: \"topology_bench\"\n"
    );
    text
}

struct Sample {
    t: f64,
    self_cores: f64,
    system_cores: f64,
    max_lag_frames: u64,
    pool_drops: u64,
    pool_queued_max: usize,
    rss: u64,
    pss: u64,
}

#[allow(clippy::too_many_lines)]
fn cmd_soak(args: &Args) -> Res<bool> {
    let codec = args.codec(Codec::H265)?;
    let minutes: f64 = args.num("minutes", 30.0)?;
    let segment_len: u64 = args.num("segment-len", 1000)?;
    let yaml_fps: u32 = args.num("yaml-fps", 30)?;
    let min_free_gb: f64 = args.num("min-free-gb", 70.0)?;
    let peak_gb: f64 = args.num("peak-gb", 5.0)?;
    let verify_workers: usize = args.num("verify-workers", 2)?;
    let headroom_seconds: f64 = args.num("headroom-seconds", 15.0)?;
    let stall_for: f64 = args.num("stall-for", 0.0)?;
    let stall = (stall_for > 0.0)
        .then(|| -> Res<Stall> {
            Ok(Stall {
                at: Duration::from_secs_f64(args.num("stall-at", 20.0)?),
                length: Duration::from_secs_f64(stall_for),
                push: Duration::from_secs_f64(args.num("stall-push-ms", 60.0)? / 1000.0),
            })
        })
        .transpose()?;
    let settings = args.cpu_settings()?;
    let keep = args.flag("keep");
    let abort_on_drop = args.flag("abort-on-drop");
    let decode = !args.flag("no-decode");
    let cameras_arg = args.get("cameras").unwrap_or("auto").to_owned();
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
    let default_out = format!("/data/rust-acq-test/s12/{}-{stamp}", codec.as_str());
    // Before anything is created: a refused run or a usage error leaves no
    // directory behind, so every option is read (and `finish` has rejected
    // unknown ones) before `confined` creates the output directory.
    let guard = ProductionGuard::from_args(args)?;
    let out_arg = args.get("out").unwrap_or(&default_out).to_owned();
    let report_arg = args.get("report").map(str::to_owned);
    let host = encoder_host(args, codec)?;
    // Generated before the idle check (4 threads for a few seconds), so that
    // the full load starts right after the interface was seen quiet.
    let bank = bank_from_args(args);
    args.finish()?;
    let out = confined(Path::new(&out_arg))?;
    let report_path = report_arg.unwrap_or_else(|| format!("{}.report.json", out.display()));
    let bank = match bank {
        Ok(bank) => Arc::new(bank),
        Err(error) => {
            let _ = std::fs::remove_dir(&out);
            return Err(error);
        }
    };
    if let Err(error) = guard.require_idle().and_then(|()| guard.watch()) {
        let _ = std::fs::remove_dir(&out);
        return Err(error);
    }

    // The disk budget (Q42): refuse below the floor.
    let free_start = free_bytes(&out)?;
    if (free_start as f64) < min_free_gb * GIB as f64 {
        let _ = std::fs::remove_dir(&out);
        return Err(format!(
            "refusing to start: {:.1} GB free under {}, the soak needs at least {min_free_gb} GB",
            free_start as f64 / GIB as f64,
            out.display()
        ));
    }

    let (width, height) = (bank.width() as u32, bank.height() as u32);

    // The rig size: what the configure-time capacity check accepts.
    let accepted = largest_accepted(&host, width, height, f64::from(yaml_fps), 64);
    let cameras = match cameras_arg.as_str() {
        "auto" => accepted.min(12),
        text => text
            .parse()
            .map_err(|_| format!("--cameras: cannot parse {text:?}"))?,
    };
    let refusal_above = match capacity::check(
        &rig_of(accepted + 1, width, height, f64::from(yaml_fps)),
        &host,
    ) {
        Err(CapacityError::Exceeded { message }) => Some(message),
        _ => None,
    };
    println!(
        "codec {}: capacity {} fps at headroom {}: the check accepts up to {accepted} cameras; running {cameras}",
        codec.as_str(),
        host.vaapi_fps.unwrap_or(host.cpu.for_codec(codec)),
        host.headroom
    );
    if cameras == 0 {
        return Err("the capacity check accepts no camera".to_owned());
    }

    // Encoder headroom (queue design 6.3: lane fps / camera fps >= 1.3 per
    // lane): the same number of lanes, unpaced, before the trial.
    let headroom_run = if headroom_seconds > 0.0 {
        let run = capacity_run(&bank, codec, cameras, headroom_seconds, &settings, &out)
            .inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&out);
            })?;
        let slowest = run
            .per_lane_fps
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        println!(
            "unpaced, {cameras} lanes: {:.1} fps total, slowest lane {slowest:.1} fps = {:.2} x camera rate \
             ({:.1} foreign cores)",
            run.frames as f64 / run.wall_s, slowest / DEFAULT_FRAME_RATE, run.foreign_cores
        );
        Some((run, slowest))
    } else {
        None
    };
    let lane_headroom = headroom_run
        .as_ref()
        .map(|(_, slowest)| slowest / DEFAULT_FRAME_RATE);

    // The engine with the production seams, on SynthSpin.
    let rig = Arc::new(SynthRig::new(cameras, Arc::clone(&bank)).map_err(|e| e.to_string())?);
    let sinks = Arc::new(MeterSinks::new(libav_factory(&settings), stall));
    let bus = Arc::new(CountingBus::default());
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let console: Arc<dyn Console> = Arc::new(NullConsole);
    let spin_rig = Arc::clone(&rig);
    let engine = Engine::new(EngineDeps {
        spin: Arc::new(move || Ok(spin_rig.system())),
        bus: Arc::clone(&bus) as Arc<dyn StatusBus>,
        console,
        sched: Arc::new(LiveSchedSource::new(Arc::clone(&clock))),
        sinks: Arc::clone(&sinks) as Arc<dyn SinkFactory>,
        encoder_host: host.clone(),
        memory: Arc::new(ProcMemory::new()),
        monitors: Arc::new(SysmonMonitors::new(Arc::clone(&clock))),
        clock,
        net: Arc::new(HostNet),
        policy: None,
        options: EngineOptions::default(),
    })
    .map_err(|e| format!("engine: {e}"))?;
    let config_path = out.join("s12_config.yaml");
    std::fs::write(
        &config_path,
        soak_config_yaml(cameras, yaml_fps, segment_len),
    )
    .map_err(|e| e.to_string())?;
    let configured = engine.configure(&ConfigureRequest {
        config_file: Some(config_path.clone()),
        num_cams: None,
        trigger: true,
    });
    let statuses = match configured {
        Ok(statuses) => statuses,
        Err(error) => {
            // The expected result for a rig above the capacity (12 x h265 on a CPU-only host).
            println!("configure refused the rig: {error}");
            let report = json!({
                "tool": "topology_bench soak", "generated": utc_now(), "host": host_info(),
                "codec": codec.as_str(), "cameras": cameras, "capacity_check_accepts": accepted,
                "configure_refused": error.to_string(), "pass": false,
            });
            let _ = engine.close();
            let _ = std::fs::remove_file(&config_path);
            let _ = std::fs::remove_dir(&out);
            write_report(Some(&report_path), &report)?;
            return Ok(false);
        }
    };
    println!(
        "configured {} cameras: {}",
        statuses.len(),
        statuses
            .iter()
            .map(|s| s.status.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    // The verifier.
    let fps_rational = encoder::x265_cpu::fps_rational(DEFAULT_FRAME_RATE)
        .map_or_else(String::new, |(n, d)| format!("{n}/{d}"));
    let ctx = Arc::new(VerifyCtx {
        codec,
        width: width as usize,
        height: height as usize,
        fps_rational,
        decode,
    });
    let shared = Arc::new(VerifyShared::default());
    let mut verify_threads = Vec::new();
    {
        let (out, shared) = (out.clone(), Arc::clone(&shared));
        verify_threads.push(
            std::thread::Builder::new()
                .name("verify-scan".into())
                .spawn(move || scanner(&out, &shared))
                .map_err(|e| e.to_string())?,
        );
    }
    for index in 0..verify_workers.max(1) {
        let (out, ctx, shared) = (out.clone(), Arc::clone(&ctx), Arc::clone(&shared));
        verify_threads.push(
            std::thread::Builder::new()
                .name(format!("verify-{index}"))
                .spawn(move || verify_worker(&out, &ctx, &shared))
                .map_err(|e| e.to_string())?,
        );
    }

    // The trial.
    let base = out.join(format!("s12_{stamp}"));
    let request = TrialRequest {
        recording_path: Some(base.clone()),
        max_frames: i64::try_from(segment_len).unwrap_or(1000),
        ..TrialRequest::default()
    };
    let trial_engine = engine.clone();
    let trial = std::thread::Builder::new()
        .name("trial".into())
        .spawn(move || trial_engine.run_trial(&request, None))
        .map_err(|e| e.to_string())?;

    let hz = ticks_per_second();
    let duration = Duration::from_secs_f64(minutes * 60.0);
    let peak_limit = (peak_gb * GIB as f64) as u64;
    let begun = Instant::now();
    let mut samples: Vec<Sample> = Vec::new();
    let mut threads = ThreadCpu::default();
    threads.sample();
    let (self0, sys0, children0) = (self_ticks(), system_busy_ticks(), children_cpu_s());
    let (mut self_prev, mut sys_prev, mut t_prev) = (self0, sys0, 0.0);
    let mut abort_reason: Option<String> = None;
    let mut next_print = 60.0;
    let mut memory = rss_pss();
    let mut yielded = false;
    while begun.elapsed() < duration {
        if !sleep_unless_yield(1.0) {
            yielded = true;
            abort_reason = Some(format!(
                "{YIELDED}: the camera interface started to receive {:.0} MB/s at t = {:.0} s",
                YIELD_KBPS.load(Ordering::Acquire) as f64 / 1000.0,
                begun.elapsed().as_secs_f64()
            ));
            // Whatever is on disk is removed without decoding it: no more load.
            shared.discard.store(true, Ordering::Release);
            break;
        }
        let t = begun.elapsed().as_secs_f64();
        let (self_now, sys_now) = (self_ticks(), system_busy_ticks());
        let dt = (t - t_prev).max(1e-3);
        let stats = rig.stats();
        let meters = sinks.meters();
        let max_lag_frames = stats
            .iter()
            .map(|(serial, s)| {
                s.delivered
                    .saturating_sub(meters.get(serial).map_or(0, |m| m.real_pushed()))
            })
            .max()
            .unwrap_or(0);
        if samples.len().is_multiple_of(5) {
            threads.sample();
            memory = rss_pss();
        }
        samples.push(Sample {
            t,
            self_cores: (self_now - self_prev) as f64 / hz / dt,
            system_cores: (sys_now - sys_prev) as f64 / hz / dt,
            max_lag_frames,
            pool_drops: stats.values().map(|s| s.dropped).sum(),
            pool_queued_max: stats.values().map(|s| s.queued).max().unwrap_or(0),
            rss: memory.0,
            pss: memory.1,
        });
        (self_prev, sys_prev, t_prev) = (self_now, sys_now, t);
        if trial.is_finished() {
            abort_reason = Some("the trial ended by itself before the planned stop".to_owned());
            break;
        }
        if abort_on_drop
            && samples.last().is_some_and(|s| {
                s.pool_drops > 0 || s.max_lag_frames as f64 / DEFAULT_FRAME_RATE > 2.0
            })
        {
            let last = samples.last().expect("checked above");
            abort_reason = Some(format!(
                "--abort-on-drop: frames were dropped or a lane fell more than 2 s behind at t = {:.0} s (process {:.1} cores, \
                 host {:.1} busy cores)",
                last.t, last.self_cores, last.system_cores
            ));
            break;
        }
        if shared.footprint.load(Ordering::Relaxed) > peak_limit {
            abort_reason = Some(format!("the output directory exceeded {peak_gb} GB"));
            break;
        }
        if t >= next_print {
            next_print += 60.0;
            let last = samples.last().expect("a sample was just pushed");
            println!(
                "[{:5.1} min] {:5.1} cores (host {:5.1}), lane lag {:3} frames, drops {}, verified {} files, \
                 footprint {:.2} GB, RSS {:.2} GB",
                t / 60.0, last.self_cores, last.system_cores, last.max_lag_frames, rig.total_dropped(),
                shared.done.lock().len(), shared.footprint.load(Ordering::Relaxed) as f64 / GIB as f64,
                last.rss as f64 / GIB as f64,
            );
        }
    }
    let recorded_s = begun.elapsed().as_secs_f64();
    let stop_begun = Instant::now();
    engine.stop_acquisition();
    let outcome: Result<TrialOutcome, String> = match trial.join() {
        Ok(Ok(outcome)) => Ok(outcome),
        Ok(Err(error)) => Err(format!("start_acquisition raised: {error}")),
        Err(_) => Err("the trial thread panicked".to_owned()),
    };
    let stop_to_idle_s = stop_begun.elapsed().as_secs_f64();
    threads.sample();
    let total_s = begun.elapsed().as_secs_f64();
    let self_cpu_s = (self_ticks() - self0) as f64 / hz;
    let system_cpu_s = (system_busy_ticks() - sys0) as f64 / hz;
    let synth = rig.stats();
    let meters = sinks.meters();

    // Verify and delete what is left, the last segments included.
    shared.trial_over.store(true, Ordering::Release);
    for handle in verify_threads {
        let _ = handle.join();
    }
    let verify_cpu_s = children_cpu_s() - children0;
    let _ = engine.close();

    // ---- The numbers ----
    let checks = shared.done.lock().clone();
    let mut sidecars: BTreeMap<String, Sidecar> = BTreeMap::new();
    let mut sidecar_errors = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&out) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(base) = name.strip_suffix(".json") {
                match read_sidecar(&path) {
                    Ok(sidecar) => {
                        sidecars.insert(base.to_owned(), sidecar);
                    }
                    Err(error) => sidecar_errors.push(error),
                }
            }
        }
    }
    let rows: usize = sidecars.values().map(|s| s.rows).sum();
    let frame_id_gaps: i64 = sidecars.values().map(|s| s.frame_id_gaps).sum();
    let skip_events: usize = sidecars.values().map(|s| s.skip_events).sum();
    let ptp_jumps: usize = sidecars.values().map(|s| s.ptp_jump_events).sum();
    // Frame ids of consecutive rows of one camera, across all segments.
    let mut id_breaks = 0usize;
    for index in 0..cameras {
        let serial = serial_of(index);
        let mut previous: Option<i64> = None;
        for sidecar in sidecars.values() {
            for &id in sidecar
                .frame_ids
                .get(&serial)
                .map_or(&[][..], Vec::as_slice)
            {
                if previous.is_some_and(|p| id != p + 1) {
                    id_breaks += 1;
                }
                previous = Some(id);
            }
        }
    }
    // The video of each camera across its files: consecutive pixel-code ids.
    let mut by_serial: BTreeMap<&str, Vec<&FileCheck>> = BTreeMap::new();
    for check in &checks {
        by_serial
            .entry(check.serial.as_str())
            .or_default()
            .push(check);
    }
    let mut video_id_breaks = 0usize;
    for files in by_serial.values_mut() {
        files.sort_by(|a, b| a.base.cmp(&b.base));
        for pair in files.windows(2) {
            if let (Some(last), Some(first)) = (pair[0].last_id, pair[1].first_id) {
                if pair[0].placeholders == 0
                    && pair[1].placeholders == 0
                    && first != (last + 1) % (1 << pixel_code::FRAME_ID_BITS)
                {
                    video_id_breaks += 1;
                }
            }
        }
    }
    let failed_files: Vec<Value> = checks
        .iter()
        .filter(|c| !c.problems.is_empty())
        .map(|c| json!({"file": format!("{}.{}.mkv", c.base, c.serial), "problems": c.problems}))
        .collect();
    let decoded_total: usize = checks.iter().map(|c| c.decoded).sum();
    let placeholders_total: usize = checks.iter().map(|c| c.placeholders).sum();
    let bytes_total: u64 = checks.iter().map(|c| c.bytes).sum();
    let full_segments: Vec<f64> = checks
        .iter()
        .filter(|c| c.decoded as u64 == segment_len)
        .map(|c| c.bytes as f64 / c.decoded as f64)
        .collect();
    let verify_times: Vec<f64> = checks.iter().map(|c| c.verify_s).collect();

    let fps = DEFAULT_FRAME_RATE;
    let lag_s: Vec<f64> = samples
        .iter()
        .map(|s| s.max_lag_frames as f64 / fps)
        .collect();
    let growth_from = |from_s: f64| -> f64 {
        let part: Vec<&Sample> = samples.iter().filter(|s| s.t >= from_s).collect();
        match (part.first(), part.last()) {
            (Some(a), Some(b)) if b.t > a.t + 60.0 && a.pss > 0 => {
                (b.pss as f64 - a.pss as f64) / a.pss as f64 * 100.0 / ((b.t - a.t) / 3600.0)
            }
            _ => 0.0,
        }
    };
    let rss_growth_pct_per_h = growth_from(120.0);
    // Reported next to the criterion, not instead of it: a bounded buffer that
    // is still filling after 2 minutes shows as growth there and as none here.
    let growth_second_half = growth_from(samples.last().map_or(0.0, |s| s.t / 2.0));
    let mut lanes_json = Vec::new();
    let mut lane_errors = Vec::new();
    let mut slowest_lane_headroom = f64::INFINITY;
    let period_ms = 1000.0 / fps;
    for (serial, meter) in &meters {
        let push_ms: Vec<f64> = meter
            .push_us
            .lock()
            .iter()
            .map(|us| f64::from(*us) / 1000.0)
            .collect();
        let stats = synth.get(serial).copied().unwrap_or_default();
        let enc_cores = threads
            .by_name
            .get(&format!("enc-{serial}"))
            .map_or(0.0, |t| *t as f64 / hz / total_s);
        let mean_ms = if push_ms.is_empty() {
            0.0
        } else {
            push_ms.iter().sum::<f64>() / push_ms.len() as f64
        };
        if mean_ms > 0.0 {
            slowest_lane_headroom = slowest_lane_headroom.min(period_ms / mean_ms);
        }
        if let Some(error) = meter.error.lock().clone() {
            lane_errors.push(format!("{serial}: {error}"));
        }
        lanes_json.push(json!({
            "serial": serial, "arrived": stats.arrived, "delivered": stats.delivered,
            "spinnaker_pool_drops": stats.dropped, "pool_high_water": stats.high_water,
            "pool_size": stats.buffer_count,
            "pushed": meter.pushed.load(Ordering::Relaxed),
            "placeholders": meter.placeholders.load(Ordering::Relaxed),
            "push_frame_ms": summary(&push_ms),
            "lane_headroom_from_push_time": round(if mean_ms > 0.0 { period_ms / mean_ms } else { 0.0 }),
            "enc_thread_cores": round(enc_cores),
            "end_trial_s": meter.end_trial_s.lock().map(round),
        }));
    }
    let synth_dropped: u64 = synth.values().map(|s| s.dropped).sum();
    let delivered: u64 = synth.values().map(|s| s.delivered).sum();
    let pushed: u64 = meters
        .values()
        .map(|m| m.pushed.load(Ordering::Relaxed))
        .sum();
    let placeholders_pushed: u64 = meters
        .values()
        .map(|m| m.placeholders.load(Ordering::Relaxed))
        .sum();
    // The engine does not hand its Rust-only counters out (`RustCounters` stays inside the
    // trial), so the frames refused at admission (`drop_as_gap`) are inferred: every delivered
    // frame is either pushed to its lane as a real frame or was refused. Valid after a trial
    // whose lanes drained (no lane error, no `sink_dropped`).
    let refused_inferred = delivered.saturating_sub(pushed - placeholders_pushed);
    let (outcome_json, outcome_ok, sink_dropped, lanes_ok) = match &outcome {
        Err(error) => (json!({"error": error}), false, 0, false),
        Ok(o) => {
            let sink_dropped: u64 = o.sink_dropped.iter().sum();
            let summaries: Vec<Value> = o
                .lanes
                .iter()
                .map(|l| match l {
                    Some(l) => {
                        json!({"frames_pushed": l.frames_pushed, "frames_written": l.frames_written,
                                      "files": l.files.len(), "truncated": l.truncated})
                    }
                    None => Value::Null,
                })
                .collect();
            let lanes_ok = o.lanes.len() == cameras
                && o.lanes.iter().all(|l| {
                    l.as_ref()
                        .is_some_and(|l| l.frames_pushed == l.frames_written && !l.truncated)
                });
            (
                json!({
                    "records": o.records.len(),
                    "failure": o.failure.as_ref().map(ToString::to_string),
                    "frame_skip_count": o.records.iter().map(|r| r.frame_skip_count).sum::<i64>(),
                    "max_timestamp_spread_ms": o.records.iter().map(|r| r.timestamp_spread).fold(0.0, f64::max),
                    "grab_exits": o.grab_exits.iter().map(|e| format!("{e:?}")).collect::<Vec<_>>(),
                    "aligner_end": format!("{:?}", o.aligner_end),
                    "aborted_cameras": o.aborted_cameras, "stop_failures": o.stop_failures.len(),
                    "lanes": summaries, "sink_dropped": sink_dropped,
                }),
                o.failure.is_none() && o.aborted_cameras.is_empty() && o.stop_failures.is_empty(),
                sink_dropped,
                lanes_ok,
            )
        }
    };
    let written_by_lanes: u64 = outcome.as_ref().map_or(0, |o| {
        o.lanes.iter().flatten().map(|l| l.frames_written).sum()
    });
    let free_end = free_bytes(&out).unwrap_or(0);
    let peak_footprint = shared.peak_footprint.load(Ordering::Relaxed);
    let lag_sorted = {
        let mut v = lag_s.clone();
        v.sort_by(f64::total_cmp);
        v
    };
    let foreign_mean = ((system_cpu_s - self_cpu_s - verify_cpu_s) / total_s).max(0.0);
    // One row per 10 s: [t, process cores, host busy cores, lane lag in frames, pool drops so far].
    let timeline: Vec<Value> = samples
        .chunks(10)
        .map(|chunk| {
            let n = chunk.len() as f64;
            let last = chunk.last().expect("chunks are not empty");
            json!([
                last.t.round(),
                round(chunk.iter().map(|s| s.self_cores).sum::<f64>() / n),
                round(chunk.iter().map(|s| s.system_cores).sum::<f64>() / n),
                chunk.iter().map(|s| s.max_lag_frames).max().unwrap_or(0),
                last.pool_drops,
            ])
        })
        .collect();
    // When the first frame was lost, and what the host was doing in the 30 s before.
    let first_loss = samples.iter().position(|s| s.pool_drops > 0 || s.max_lag_frames as f64 / DEFAULT_FRAME_RATE > 2.0).map(|at| {
        let before = &samples[at.saturating_sub(30)..=at];
        let n = before.len() as f64;
        let process = before.iter().map(|s| s.self_cores).sum::<f64>() / n;
        let host_busy = before.iter().map(|s| s.system_cores).sum::<f64>() / n;
        json!({
            "t_s": samples[at].t.round(),
            "process_cores_30s_before": round(process), "host_busy_cores_30s_before": round(host_busy),
            "other_processes_cores_30s_before": round((host_busy - process).max(0.0)),
        })
    });
    let diagnostics = bus.diagnostics.lock().clone();

    let criteria = [
        ("ran the planned duration", abort_reason.is_none()),
        ("trial ended without failure", outcome_ok),
        ("simulated Spinnaker pool drops = 0", synth_dropped == 0),
        ("sidecar frame_id_gaps = 0 and no frame-skip event", frame_id_gaps == 0 && skip_events == 0 && id_breaks == 0),
        ("sink_dropped = 0 and no lane error", sink_dropped == 0 && lane_errors.is_empty() && lanes_ok),
        ("recorder_overflow_drops = 0 (inferred: delivered - real frames pushed) and no placeholder",
         refused_inferred == 0 && placeholders_pushed == 0),
        ("every delivered frame was written", delivered == pushed && pushed == written_by_lanes),
        ("every segment verified (decoded count, pixel codes, container) and deleted",
         failed_files.is_empty() && sidecar_errors.is_empty() && !checks.is_empty() && decoded_total as u64 == written_by_lanes),
        ("video frame ids continuous across segments", video_id_breaks == 0),
        ("lane lag p99 <= 0.5 s and max <= 2 s",
         percentile(&lag_sorted, 99.0) <= 0.5 && lag_sorted.last().copied().unwrap_or(0.0) <= 2.0),
        ("peak footprint <= limit", peak_footprint <= peak_limit),
        ("PSS growth <= 1 %/h after warm-up (runs of 10 min or more)", recorded_s < 600.0 || rss_growth_pct_per_h <= 1.0),
        ("stop to idle <= 3 s + finalize (4 s)", stop_to_idle_s <= 4.0),
        ("encoder headroom >= 1.3 per lane (unpaced pre-run)", lane_headroom.is_none_or(|h| h >= 1.3)),
    ];
    let pass = criteria.iter().all(|(_, ok)| *ok);

    let thread_cores: BTreeMap<&str, f64> = threads
        .by_class
        .iter()
        .map(|(class, ticks)| (class.as_str(), round(*ticks as f64 / hz / total_s)))
        .collect();
    let demand_fps = cameras as f64 * fps;
    let report = json!({
        "tool": "topology_bench soak (S12)", "generated": utc_now(), "host": host_info(),
        "scope": "first pass (plan 14.3): no receive stand-ins, no cpusets, no SRI, no preview client; CPU encoders",
        "content": {"bank": bank.provenance().to_string(), "bank_sha256": bank.sha256(), "provisional": bank.provenance().is_provisional()},
        "codec": codec.as_str(), "encoder": encoder_name(codec), "settings": settings_json(&settings),
        "cameras": cameras, "width": width, "height": height, "camera_fps": fps, "yaml_frame_rate": yaml_fps,
        "segment_len": segment_len, "buffer_mode": "production",
        "production_guard": guard.describe(),
        "injected_stall": stall.map(|s| json!({
            "at_s": s.at.as_secs_f64(), "for_s": s.length.as_secs_f64(), "push_sleep_ms": s.push.as_secs_f64() * 1000.0,
            "note": "overload test: every push_frame sleeps first during the window; not an S12 baseline run",
        })),
        "encoder_headroom_unpaced": headroom_run.as_ref().map(|(run, slowest)| json!({
            "lanes": run.lanes, "seconds": round(run.wall_s),
            "aggregate_fps": round(run.frames as f64 / run.wall_s), "slowest_lane_fps": round(*slowest),
            "slowest_lane_over_camera_fps": round(slowest / DEFAULT_FRAME_RATE),
            "aggregate_over_demand": round(run.frames as f64 / run.wall_s / (cameras as f64 * DEFAULT_FRAME_RATE)),
            "process_cores": round(run.self_cores), "foreign_cores": round(run.foreign_cores),
        })),
        "capacity_check": {
            "configured_capacity_fps": host.vaapi_fps.unwrap_or(host.cpu.for_codec(codec)), "headroom": host.headroom,
            "accepts_up_to_cameras": accepted, "refusal_for_one_more": refusal_above,
        },
        "duration": {"planned_s": minutes * 60.0, "recorded_s": round(recorded_s), "abort_reason": abort_reason,
                     "stop_to_idle_s": round(stop_to_idle_s)},
        "frames": {
            "camera_frames_delivered": delivered, "pushed_to_sinks": pushed, "written_by_lanes": written_by_lanes,
            "placeholders_pushed": placeholders_pushed, "recorder_overflow_drops_inferred": refused_inferred,
            "decoded_by_verifier": decoded_total, "placeholders_decoded": placeholders_total,
            "sidecar_rows": rows, "sidecars": sidecars.len(), "video_files": checks.len(),
            "spinnaker_pool_drops": synth_dropped, "sidecar_frame_id_gaps": frame_id_gaps,
            "sidecar_frame_id_breaks": id_breaks, "frame_skip_events": skip_events, "ptp_jump_events": ptp_jumps,
            "sink_dropped": sink_dropped, "video_frame_id_breaks": video_id_breaks,
            "max_sync_wait_cycles": sidecars.values().map(|s| s.max_sync_wait).max().unwrap_or(0),
            "max_queue_depth": sidecars.values().map(|s| s.max_queue_depth).max().unwrap_or(0),
            "progress_events": bus.progress.load(Ordering::Relaxed),
        },
        "lane_lag_s": summary(&lag_s),
        "first_loss_or_lag_over_2s": first_loss,
        "timeline_columns": ["t_s", "process_cores", "host_busy_cores", "max_lane_lag_frames", "pool_drops_total"],
        "timeline_10s": timeline,
        "spinnaker_pool_queued_max": samples.iter().map(|s| s.pool_queued_max).max().unwrap_or(0),
        "lanes": lanes_json,
        "slowest_lane_headroom_from_push_time": round(if slowest_lane_headroom.is_finite() { slowest_lane_headroom } else { 0.0 }),
        "cpu": {
            "process_cores_mean": round(self_cpu_s / total_s),
            "process_cores": summary(&samples.iter().map(|s| s.self_cores).collect::<Vec<_>>()),
            "host_busy_cores": summary(&samples.iter().map(|s| s.system_cores).collect::<Vec<_>>()),
            "verifier_cores_mean": round(verify_cpu_s / total_s),
            "foreign_cores_mean": round(foreign_mean),
            "cores_by_thread_class": thread_cores,
            "process_threads": summary(&threads.thread_counts),
            "runnable_threads": summary(&threads.runnable_counts),
            "logical_cpus": std::thread::available_parallelism().map_or(0, usize::from),
            "cores_per_camera": round(self_cpu_s / total_s / cameras as f64),
            "demand_fps": round(demand_fps),
        },
        "memory": {
            "rss_gb": summary(&samples.iter().map(|s| s.rss as f64 / GIB as f64).collect::<Vec<_>>()),
            "pss_gb": summary(&samples.iter().map(|s| s.pss as f64 / GIB as f64).collect::<Vec<_>>()),
            "pss_growth_pct_per_hour_after_2min": round(rss_growth_pct_per_h),
            "pss_growth_pct_per_hour_second_half": round(growth_second_half),
        },
        "disk": {
            "bytes_written": bytes_total, "bytes_per_frame_mean": round(bytes_total as f64 / decoded_total.max(1) as f64),
            "bytes_per_frame_full_segments": summary(&full_segments),
            "mbit_per_s_per_camera": round(bytes_total as f64 / decoded_total.max(1) as f64 * fps * 8.0 / 1e6),
            "peak_footprint_bytes": peak_footprint, "peak_limit_bytes": peak_limit,
            "free_start_gb": round(free_start as f64 / GIB as f64), "free_end_gb": round(free_end as f64 / GIB as f64),
            "bytes_deleted_after_verify": shared.bytes_deleted.load(Ordering::Relaxed),
            "rollover_finalize_s": summary(&shared.rollover_finalize_s.lock()),
        },
        "verify": {"mode": if decode { "full decode + pixel code of every frame + ffprobe" } else { "ffprobe packet count" },
                   "files": checks.len(), "failed": failed_files, "sidecar_errors": sidecar_errors,
                   "seconds_per_file": summary(&verify_times), "workers": verify_workers},
        "trial": outcome_json,
        "statuses": bus.statuses.lock().clone(),
        "diagnostics": diagnostics.iter().take(50).collect::<Vec<_>>(),
        "lane_errors": lane_errors,
        "criteria": criteria.iter().map(|(name, ok)| json!({"criterion": name, "pass": ok})).collect::<Vec<_>>(),
        "pass": pass,
    });

    // Clean up: the sidecars and the config are small, but nothing is kept by default.
    if !keep {
        if let Ok(entries) = std::fs::read_dir(&out) {
            for entry in entries.flatten() {
                if entry.path().is_file() {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        let _ = std::fs::remove_dir(&out);
    }
    write_report(Some(&report_path), &report)?;
    println!(
        "S12 {} x {} for {:.1} min: {} camera-frames, {} pool drops, {} gaps, lane lag p99 {:.3} s, \
         {:.1} cores, {:.0} B/frame, peak footprint {:.2} GB",
        cameras, codec.as_str(), recorded_s / 60.0, delivered, synth_dropped, frame_id_gaps,
        percentile(&lag_sorted, 99.0), self_cpu_s / total_s, bytes_total as f64 / decoded_total.max(1) as f64,
        peak_footprint as f64 / GIB as f64,
    );
    for (name, ok) in criteria {
        println!("  [{}] {name}", if ok { "ok" } else { "FAIL" });
    }
    println!("S12: {}", if pass { "PASS" } else { "FAIL" });
    if yielded {
        return Err(YIELDED.to_owned());
    }
    Ok(pass)
}

// ---------------------------------------------------------------------------
// `encode`: raw frames in, .mkv out through the Rust writer
// ---------------------------------------------------------------------------

const ENCODE_HELP: &str = "\
topology_bench encode --input RAW --output-base BASE --width W --height H [options]

Writes BASE.SERIAL.mkv with the recorder's lane sink (demosaic + CSC, CPU encoder, Matroska).
RAW holds frames of W*H bytes each (BayerRG8, BayerBG8 or Mono8).

  --codec h265|h264|mp4v     default h265
  --pixel-format FORMAT      BayerRG8 (default), BayerBG8, Mono8
  --fps F                    default 29.08
  --serial S                 default 24100001
  --segment-len N            roll to BASE_<k> every N frames (default: one file)
  --placeholders A:N[,A:N]   push N placeholder frames before input frame A (A = frame count appends)
  --x265-preset/--x265-crf/--x265-params, --x264-preset/--x264-crf, --mpeg4-q   quality settings
Prints one JSON line: files, frames, bytes, seconds.";

fn cmd_encode(args: &Args) -> Res<bool> {
    if args.flag("help") {
        println!("{ENCODE_HELP}");
        return Ok(true);
    }
    let codec = args.codec(Codec::H265)?;
    let input = PathBuf::from(args.get("input").ok_or("--input is required")?);
    let base = PathBuf::from(args.get("output-base").ok_or("--output-base is required")?);
    let width: u32 = args.num("width", 0)?;
    let height: u32 = args.num("height", 0)?;
    let fps: f64 = args.num("fps", DEFAULT_FRAME_RATE)?;
    let serial = args
        .get("serial")
        .map_or_else(|| serial_of(0), str::to_owned);
    let segment_len: u64 = args.num("segment-len", 0)?;
    let format_text = args.get("pixel-format").unwrap_or("BayerRG8");
    let pixel_format = RawPixelFormat::parse(format_text)
        .ok_or_else(|| format!("--pixel-format: unknown format {format_text:?}"))?;
    let mut placeholders: BTreeMap<u64, u32> = BTreeMap::new();
    for item in args
        .get("placeholders")
        .unwrap_or("")
        .split(',')
        .filter(|i| !i.is_empty())
    {
        let (at, count) = item
            .split_once(':')
            .ok_or_else(|| format!("--placeholders: {item:?} is not A:N"))?;
        placeholders.insert(
            at.parse().map_err(|_| format!("--placeholders: {at:?}"))?,
            count
                .parse()
                .map_err(|_| format!("--placeholders: {count:?}"))?,
        );
    }
    let settings = args.cpu_settings()?;
    args.finish()?;
    if width == 0 || height == 0 {
        return Err("--width and --height are required".to_owned());
    }
    if let Some(parent) = base.parent() {
        confined(parent)?;
    }
    let raw = std::fs::read(&input).map_err(|e| format!("{}: {e}", input.display()))?;
    let frame_len = width as usize * height as usize;
    if raw.is_empty() || raw.len() % frame_len != 0 {
        return Err(format!(
            "{} holds {} bytes, not a multiple of {width}x{height}",
            input.display(),
            raw.len()
        ));
    }
    let spec = LaneSpec {
        serial: serial.clone(),
        width,
        height,
        pixel_format,
        fps,
    };
    let mut sink = libav_factory(&settings)
        .open_lane(&spec, &lane_assignment(&serial, codec))
        .map_err(|e| e.to_string())?;
    let begun = Instant::now();
    sink.begin_trial().map_err(|e| e.to_string())?;
    let base_text = base.to_string_lossy().into_owned();
    let mut pushed = 0u64;
    let segment_base = |pushed: u64| -> (SegTag, PathBuf) {
        match segment_len {
            0 => (SegTag(0), base.clone()),
            n => {
                let tag = u32::try_from(pushed / n).unwrap_or(u32::MAX);
                (
                    SegTag(tag),
                    if tag == 0 {
                        base.clone()
                    } else {
                        PathBuf::from(format!("{base_text}_{tag}"))
                    },
                )
            }
        }
    };
    let total_frames = (raw.len() / frame_len) as u64;
    for index in 0..=total_frames {
        // One placeholder at a time, so a run may cross a segment boundary.
        for _ in 0..placeholders.get(&index).copied().unwrap_or(0) {
            let (tag, name) = segment_base(pushed);
            sink.push_placeholders(
                SegmentRef {
                    tag,
                    base_filename: &name,
                },
                1,
            )
            .map_err(|e| e.to_string())?;
            pushed += 1;
        }
        if index == total_frames {
            break;
        }
        let (tag, name) = segment_base(pushed);
        let at = index as usize * frame_len;
        sink.push_frame(
            SegmentRef {
                tag,
                base_filename: &name,
            },
            RawFrame {
                data: &raw[at..at + frame_len],
                stride: width,
            },
        )
        .map_err(|e| e.to_string())?;
        pushed += 1;
    }
    let done = sink.end_trial(TrialEnd::Eos).map_err(|e| e.to_string())?;
    let seconds = begun.elapsed().as_secs_f64();
    let bytes: u64 = done
        .files
        .iter()
        .map(|f| std::fs::metadata(f).map_or(0, |m| m.len()))
        .sum();
    println!(
        "{}",
        json!({
            "files": done.files, "frames_pushed": done.frames_pushed, "frames_written": done.frames_written,
            "bytes": bytes, "seconds": round(seconds), "codec": codec.as_str(),
            "encoder": encoder_name(codec), "settings": settings_json(&settings),
        })
    );
    Ok(done.frames_written == pushed)
}

// ---------------------------------------------------------------------------
// `bank`: export the frames a synthetic camera delivers
// ---------------------------------------------------------------------------

/// Writes the first `--frames` frames camera `--camera` delivers (bank frame,
/// camera phase and pixel code, exactly as `SynthSpin` hands them out) as one
/// raw BayerRG8 file, for gate G2 and the bitrate comparison with the corpus.
fn cmd_bank(args: &Args) -> Res<bool> {
    let output = PathBuf::from(args.get("output").ok_or("--output is required")?);
    let frames: u64 = args.num("frames", 32)?;
    let camera: usize = args.num("camera", 0)?;
    let bank = bank_from_args(args);
    args.finish()?;
    if let Some(parent) = output.parent() {
        confined(parent)?;
    }
    let bank = bank?;
    let serial = serial_of(camera);
    let mut raw = Vec::with_capacity(bank.frame_len() * frames as usize);
    let mut frame = Vec::new();
    for n in 0..frames {
        bank.render_into(
            camera,
            n + 1,
            &serial,
            i64::try_from(n).unwrap_or(0) + 1,
            &mut frame,
        );
        raw.extend_from_slice(&frame);
    }
    std::fs::write(&output, &raw).map_err(|e| format!("{}: {e}", output.display()))?;
    println!(
        "{}",
        json!({
            "output": output, "frames": frames, "width": bank.width(), "height": bank.height(),
            "pixel_format": "BayerRG8", "serial": serial, "bank_frames": bank.frames(),
            "bank_sha256": bank.sha256(), "provenance": bank.provenance().to_string(),
            "provisional": bank.provenance().is_provisional(),
        })
    );
    Ok(true)
}

// ---------------------------------------------------------------------------

const HELP: &str = "\
topology_bench <capacity|soak|encode|bank> [--key value ...]

capacity  lane capacity per codec on the SynthSpin bank (unpaced, real lane sinks)
            --lanes 12[,6,...]  --codecs h265,h264,mp4v  --seconds 20  --repeats 1  --work DIR  --report FILE
            --max-foreign-cores 1  --attempts 4   (a run disturbed by other processes is repeated)
soak      S12: SynthSpin at camera rate through the engine and the lane sinks, verify-and-delete
            --codec h265  --cameras auto|N  --minutes 30  --segment-len 1000  --out DIR  --report FILE
            --min-free-gb 70  --peak-gb 5  --verify-workers 2  --no-decode  --keep  --headroom-seconds 15
            --abort-on-drop   (stop at the first simulated Spinnaker drop or lane lag over 2 s: the run is lost anyway)
            --stall-at 20 --stall-for 0 --stall-push-ms 60   (overload test: slow every lane for a while)
            --capacity-h265/--capacity-h264/--capacity-mp4v FPS  --headroom 1.3
encode    raw frames in, .mkv out through the Rust writer (see `encode --help`)
bank      export the frames a synthetic camera delivers:  --output FILE  --frames 32  --camera 0

Frame bank (capacity, soak, bank): --bank-gain-db 18 (sensor gain of the rendered bank's noise model)
  or --bank FILE --bank-width 2048 --bank-height 1536 (headerless BayerRG8 frames)

Production guard (capacity and soak): --yield-iface enp6s0|none  --yield-mbps 20  --quiet-seconds 20
  The tool reads the receive counter of the camera interface (default $NETWORK_INTERFACE, else
  enp6s0; without it the tool refuses to run unless --yield-iface none). It does not start while cameras stream on this host, and stops at
  once when a stream starts: a full-CPU benchmark must not run next to a live acquisition.

Quality options everywhere: --x265-preset --x265-crf --x265-params --x264-preset --x264-crf --mpeg4-q
  --vaapi-qp N   every lane on the VAAPI GPU at this quantiser (h265, h264) instead of the CPU encoders
  --vaapi-low-power   with --vaapi-qp: the fixed-function VDEnc path (low_power=1)
Exit status: 0 pass, 1 fail or refused, 2 usage error, 3 yielded to a live acquisition.";

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = raw.first().map(String::as_str) else {
        eprintln!("{HELP}");
        return ExitCode::from(2);
    };
    if matches!(command, "--help" | "-h" | "help") {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    // Hard rule of this workspace: the bench never touches hardware, and says so.
    if std::env::var("MCT_NO_HW").as_deref() != Ok("1") {
        eprintln!("note: MCT_NO_HW is not 1; this tool uses SynthSpin only and opens no camera either way");
    }
    let args = match Args::parse(&raw[1..]) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("{error}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    if args.get("vaapi-qp").is_some() {
        let vaapi = args.num("vaapi-qp", 0).and_then(|qp| {
            let low_power = args.flag("vaapi-low-power");
            let vaapi = VaapiSettings { qp, low_power, ..VaapiSettings::default() };
            vaapi.validate().map(|()| vaapi)
        });
        match vaapi {
            Ok(vaapi) => VAAPI.set(vaapi).expect("set once"),
            Err(error) => {
                eprintln!("topology_bench: --vaapi-qp: {error}");
                return ExitCode::from(2);
            }
        }
    }
    let result = match command {
        "capacity" => cmd_capacity(&args),
        "soak" => cmd_soak(&args),
        "encode" => cmd_encode(&args),
        "bank" => cmd_bank(&args),
        other => {
            eprintln!("unknown subcommand {other:?}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("topology_bench: {error}");
            ExitCode::from(if error.starts_with(YIELDED) {
                3
            } else if error.starts_with("unknown option") || error.starts_with("--") {
                2
            } else {
                1
            })
        }
    }
}
