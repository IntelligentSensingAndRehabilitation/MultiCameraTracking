//! Shared fixtures of the lane tests (`tests/lane_*.rs`, WP26): mock video
//! paths, lanes around them, and a rig that runs the real grab loop of every
//! camera into its real lane.
//!
//! Each test file includes this file as a module. Compiled on its own (cargo
//! builds every `tests/*.rs` as a test crate) it has no tests.

#![allow(dead_code)]

#[path = "grab_common.rs"]
pub mod grab;

use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use acquisition_core::clock::SystemClock;
use acquisition_core::console::{CaptureConsole, Console};
use acquisition_core::grab::{GrabConfig, GrabRecording, GrabReport, NoChunkNodes, NoFaults, PreviewTap};
use acquisition_core::lane::{Lane, LaneConfig, LaneTrial, LaneTx, SegmentNames};
use acquisition_core::overflow::{self, Params};
use acquisition_core::sched::CamIdx;
use acquisition_core::types::{Arena, BufferMode, HardAbort, LaneItem, LanePool, SegTag};
use encoder::capacity::{LaneAssignment, LaneEncoder};
use encoder::mock::{MockBackend, MockEncoderConfig, MockFile, MockStore};
use encoder::segment::{SegmentOptions, SegmentSinkFactory};
use encoder::sink::{Codec, LaneSpec, RawPixelFormat};
use spin_api::GrabTimeout;

use grab::{FakeStream, Harness, Trial};

/// Frame geometry of the test cameras: 16 x 4 pixels, 64 bytes.
pub const WIDTH: u32 = 16;
pub const HEIGHT: u32 = 4;
pub const FRAME_LEN: usize = (WIDTH * HEIGHT) as usize;

/// The recording path every test trial uses. Mock stores are in memory, so
/// nothing is written there.
pub const RECORDING_PATH: &str = "/data/rust-acq-test/lane/trial_20260101_120000";

pub fn spec(serial: &str, fps: f64) -> LaneSpec {
    LaneSpec { serial: serial.to_owned(), width: WIDTH, height: HEIGHT, pixel_format: RawPixelFormat::BayerRG8, fps }
}

pub fn assignment(serial: &str) -> LaneAssignment {
    LaneAssignment { serial: serial.to_owned(), encoder: LaneEncoder::Cpu, codec: Codec::H265 }
}

/// A mock video path: `MockEncoder` behind the real segment sink and mux
/// thread, files recorded in memory.
pub struct Video {
    pub factory: SegmentSinkFactory<MockBackend>,
    pub hard_abort: Arc<HardAbort>,
    pub console: Arc<CaptureConsole>,
}

impl Video {
    pub fn new(backend: MockBackend, mut options: SegmentOptions) -> Self {
        let hard_abort = Arc::new(HardAbort::new());
        options.hard_abort = hard_abort.clone();
        Self {
            factory: SegmentSinkFactory::new(backend, options),
            hard_abort,
            console: Arc::new(CaptureConsole::new()),
        }
    }

    pub fn with_config(config: MockEncoderConfig) -> Self {
        Self::new(MockBackend::new(config, MockStore::in_memory()), SegmentOptions::default())
    }

    pub fn store(&self) -> &MockStore {
        self.factory.backend().store()
    }

    /// Open the lane of `serial` as configure does.
    pub fn lane(&self, cfg: LaneConfig) -> Lane {
        let serial = cfg.serial.clone();
        let sink = self
            .factory
            .open_segment_sink(&spec(&serial, cfg.acquisition_fps), &assignment(&serial))
            .expect("open the mock lane");
        let control = self.factory.lane_control(&serial).expect("the lane's control handle");
        let console: Arc<dyn Console> = self.console.clone();
        Lane::new(cfg, Box::new(sink), Arc::new(control), self.hard_abort.clone(), console)
    }

    /// The frames of every finalized-or-not file of `serial`, in file order.
    pub fn files(&self, serial: &str) -> Vec<MockFile> {
        self.store().files_of(serial)
    }

    /// The frame sequence of `serial` over all its files.
    pub fn frame_ids(&self, serial: &str) -> Vec<Option<u64>> {
        self.files(serial).iter().flat_map(MockFile::frame_ids).collect()
    }
}

/// Segment names `seg{tag}` under a fixed directory.
pub fn fixed_names() -> Arc<dyn SegmentNames> {
    Arc::new(|tag: SegTag| Some(format!("/data/rust-acq-test/lane/seg{}", tag.0)))
}

pub fn segment_path(tag: u32, serial: &str) -> PathBuf {
    PathBuf::from(format!("/data/rust-acq-test/lane/seg{tag}.{serial}.mkv"))
}

/// A lane trial with fixed segment names.
pub fn trial(mode: BufferMode, max_frames: u64, arena_capacity: u32) -> LaneTrial {
    LaneTrial { mode, max_frames, video_segment_len: max_frames, arena_capacity, names: fixed_names() }
}

/// A real frame whose slab carries `id` in its first eight bytes (what the
/// mock encoder reads back). Waits for a free slab if the arena is exhausted:
/// the test then plays a grab thread that must not refuse (the encode thread
/// frees a slab per frame).
pub fn frame(arena: &Arc<Arena>, id: u64, ts: i64, tag: u32) -> LaneItem {
    let give_up = std::time::Instant::now() + Duration::from_secs(30);
    let mut slab = loop {
        if let Some(slab) = arena.try_acquire() {
            break slab;
        }
        assert!(std::time::Instant::now() < give_up, "no slab came free within 30 s");
        std::thread::yield_now();
    };
    let bytes = slab.as_mut_slice().expect("a fresh slab is unshared");
    bytes.fill(id as u8);
    bytes[..8].copy_from_slice(&id.to_le_bytes());
    LaneItem::Frame { slab, ts, seg_tag: SegTag(tag) }
}

pub fn zero(count: u32, first_fid: i64, tag: u32) -> LaneItem {
    LaneItem::Zero { count, first_fid, seg_tag: SegTag(tag) }
}

/// A small deterministic generator (xorshift64*), so the stress tests need no
/// external crate and reproduce from their seed.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
}

// ---------------------------------------------------------------------------
// The rig: real grab loops into real lanes
// ---------------------------------------------------------------------------

/// The parameters of a [`Rig`].
#[derive(Clone)]
pub struct RigSpec {
    pub serials: Vec<String>,
    pub mode: BufferMode,
    pub continuous: bool,
    /// `video_segment_len` (the trial length in max-frame mode).
    pub segment_len: i64,
    /// Slabs per lane arena (C).
    pub arena_slabs: u32,
    pub fps: f64,
    pub params: Params,
    pub preview: Option<Arc<dyn PreviewTap>>,
    /// `LaneConfig::abort_grace` of every lane.
    pub abort_grace: Duration,
}

impl RigSpec {
    pub fn production(cameras: usize, segment_len: i64, arena_slabs: u32, fps: f64) -> Self {
        Self {
            serials: (0..cameras).map(|i| format!("2400{:04}", i + 1)).collect(),
            mode: BufferMode::Production,
            continuous: false,
            segment_len,
            arena_slabs,
            fps,
            params: Params::default(),
            preview: None,
            abort_grace: Duration::from_secs(5),
        }
    }
}

/// Cameras with their arenas, lanes and grab threads on one harness.
pub struct Rig {
    pub spec: RigSpec,
    pub harness: Arc<Harness>,
    pub pools: Vec<Arc<LanePool>>,
    pub lanes: Vec<Lane>,
    pub epoch: u64,
    handles: Vec<Option<JoinHandle<GrabReport>>>,
}

impl Rig {
    /// Build the rig on `video` and begin a trial. No thread runs yet.
    pub fn new(video: &Video, spec: RigSpec) -> Self {
        let pools: Vec<Arc<LanePool>> = spec
            .serials
            .iter()
            .map(|_| Arc::new(LanePool::new(Arena::new(FRAME_LEN, spec.arena_slabs).expect("arena"))))
            .collect();
        let serials: Vec<&str> = spec.serials.iter().map(String::as_str).collect();
        let harness = Harness::new(
            &serials,
            pools.iter().cloned().map(Some).collect(),
            Arc::new(SystemClock),
            spec.preview.clone(),
        );
        let epoch = harness.begin_trial(&Trial { mode: spec.mode, ..Trial::default() });
        let lanes = spec
            .serials
            .iter()
            .map(|serial| {
                let mut cfg = LaneConfig::new(serial.clone(), WIDTH, spec.fps);
                cfg.params = spec.params;
                cfg.tick = Duration::from_millis(10);
                cfg.abort_grace = spec.abort_grace;
                video.lane(cfg)
            })
            .collect();
        let handles = spec.serials.iter().map(|_| None).collect();
        Self { spec, harness, pools, lanes, epoch, handles }
    }

    /// The grab configuration of camera `cam`.
    pub fn grab_config(&self, cam: usize) -> GrabConfig {
        let mut cfg = GrabConfig::new(CamIdx(cam as u16), self.spec.serials[cam].clone(), self.spec.segment_len);
        cfg.mode = self.spec.mode;
        cfg.continuous = self.spec.continuous;
        cfg.recording = Some(GrabRecording::from_recording_path(RECORDING_PATH));
        cfg.acquisition_frame_rate = self.spec.fps;
        cfg.overflow = overflow::refusal_policy(self.spec.arena_slabs, self.spec.fps, &self.spec.params);
        cfg.grab_timeout = GrabTimeout::After(Duration::from_millis(20));
        cfg
    }

    /// Start camera `cam`'s lane and its grab thread on `stream`.
    pub fn start(&mut self, cam: usize, stream: FakeStream) {
        let harness = Arc::clone(&self.harness);
        let names: Arc<dyn SegmentNames> =
            Arc::new(move |tag: SegTag| harness.shared.segment_name(CamIdx(cam as u16), tag));
        let tx: LaneTx = self.lanes[cam]
            .start_trial(LaneTrial {
                mode: self.spec.mode,
                max_frames: self.spec.segment_len.unsigned_abs(),
                video_segment_len: self.spec.segment_len.unsigned_abs(),
                arena_capacity: self.spec.arena_slabs,
                names,
            })
            .expect("start the lane");
        let cfg = self.grab_config(cam);
        self.handles[cam] = Some(self.harness.spawn(cfg, stream, NoChunkNodes, tx, NoFaults));
    }

    /// End camera `cam` through its camera abort (no `End`, the lane drains).
    pub fn abort(&self, cam: usize) {
        self.harness.aborts[cam].set(self.epoch);
    }

    /// Wait for camera `cam`'s grab thread.
    pub fn join_grab(&mut self, cam: usize, within: Duration) -> GrabReport {
        grab::join_within(self.handles[cam].take().expect("a running grab thread"), within)
    }

    pub fn rust_counters(&self, cam: usize) -> acquisition_core::grab::RustCounters {
        self.harness.shared.cam(CamIdx(cam as u16)).counters.rust()
    }

    pub fn python_counters(&self, cam: usize) -> acquisition_core::sched::ErrorCounters {
        self.harness.shared.cam(CamIdx(cam as u16)).counters.python()
    }

    /// The refusal runs of camera `cam` so far.
    pub fn drop_runs(&self, cam: usize) -> Vec<acquisition_core::skip::DropRun> {
        self.harness.shared.cam(CamIdx(cam as u16)).drops.runs()
    }

    /// Monotonic nanoseconds of the harness clock.
    pub fn now_ns(&self) -> u64 {
        u64::try_from(self.harness.clock.monotonic().as_nanos()).unwrap_or(u64::MAX)
    }
}
