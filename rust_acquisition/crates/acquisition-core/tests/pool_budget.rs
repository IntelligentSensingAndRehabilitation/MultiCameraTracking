//! T14 (WP22; queue architecture §3.6, §6 row T14, R6, Q47): the memory
//! budget with an injected memory probe.
//!
//! * Configure sizes the fixed production arenas from the budget, shrinks
//!   them when the budget is short and fails cleanly, with nothing left
//!   mapped, when even the smallest accepted reservation does not fit.
//! * A parity trial above the budget is refused at start.
//! * `MemAvailable` shrinking in the middle of a trial makes a parity arena's
//!   growth fail softly: no mapping is attempted, the grab loop waits, and it
//!   continues when memory returns. A production arena never grows, so its
//!   exhaustion is level L3 (refusal; `tests/grab_admission.rs`).

#[path = "grab_common.rs"]
mod common;

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use acquisition_core::buffers::{
    mapped_bytes, parity_slabs, production_slabs, Budget, BufferError, BufferParams, FixedMemory, MemoryProbe,
    MemorySnapshot, PrefaultMethod, ProcMemory, RigBuffers, CHUNK_SLABS,
};
use acquisition_core::clock::SystemClock;
use acquisition_core::grab::{GrabConfig, GrabExit, GrabRecording, NoChunkNodes, NoFaults, ARENA_WAIT_STEP};
use acquisition_core::sched::CamIdx;
use acquisition_core::types::{BufferMode, CameraGeometry, LaneItem, RawPixelFormat, SlabRef};
use spin_api::GrabTimeout;

use common::{join_within, wait_for, FakeStream, Harness, Step, Trial};

/// `mapped_bytes()` is a figure of the whole process: the tests of this file
/// run one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const MIB: u64 = 1 << 20;
/// 256 x 128 pixels, 8 bit: 32768 bytes, which is also the slab stride.
const GEOMETRY: CameraGeometry = CameraGeometry { width: 256, height: 128, pixel_format: RawPixelFormat::BayerRG8 };
const SLAB: u64 = 32768;
const FPS: f64 = 30.0;

/// Reservation 2 s (60 + 4 slabs), floor 0.5 s (15 + 4 slabs), 1 MiB headroom.
fn params() -> BufferParams {
    BufferParams {
        slack_seconds: 2.0,
        spare_slabs: 4,
        min_slack_seconds: 0.5,
        headroom_bytes: MIB,
        pixel_fraction: 0.75,
        hysteresis_s: 2.0,
        lag_max_s: 60.0,
    }
}

#[test]
fn the_budget_rule() {
    let p = params();
    let plain = MemorySnapshot { mem_available: 65 * MIB, cgroup_max: None, cgroup_current: None };
    assert_eq!(Budget::from_snapshot(&plain, &p), Budget { total: 64 * MIB, pixel: 48 * MIB });
    // A cgroup limit below MemAvailable wins: 40 - 30 = 10 MiB usable.
    let limited = MemorySnapshot { cgroup_max: Some(40 * MIB), cgroup_current: Some(30 * MIB), ..plain };
    assert_eq!(limited.usable(), 10 * MIB);
    assert_eq!(Budget::from_snapshot(&limited, &p), Budget { total: 9 * MIB, pixel: 9 * MIB * 3 / 4 });
    // Less than the headroom: nothing, not a wrap-around.
    let tiny = MemorySnapshot { mem_available: MIB / 2, ..plain };
    assert_eq!(Budget::from_snapshot(&tiny, &p), Budget { total: 0, pixel: 0 });

    // The slab rule: reservation, capped by the budget share and by the lag
    // limit, refused below the floor.
    assert_eq!(production_slabs(&p, FPS, 10_000), Some(64));
    assert_eq!(production_slabs(&p, FPS, 40), Some(40));
    assert_eq!(production_slabs(&p, FPS, 19), Some(19));
    assert_eq!(production_slabs(&p, FPS, 18), None);
    let short_lag = BufferParams { lag_max_s: 1.0, ..p };
    assert_eq!(production_slabs(&short_lag, FPS, 10_000), Some(27), "ceil(0.9 * 1 s * 30 fps)");
    assert_eq!(parity_slabs(1000), 1004);
}

#[test]
fn the_real_probe_reads_meminfo_and_the_cgroup_files() {
    let dir = tempfile::tempdir().unwrap();
    let meminfo = dir.path().join("meminfo");
    std::fs::write(&meminfo, "MemTotal:       65536 kB\nMemFree:  100 kB\nMemAvailable:    2048 kB\n").unwrap();
    let probe = ProcMemory::with_roots(&meminfo, dir.path());
    assert_eq!(
        probe.read().unwrap(),
        MemorySnapshot { mem_available: 2 * MIB, cgroup_max: None, cgroup_current: None }
    );
    std::fs::write(dir.path().join("memory.max"), "max\n").unwrap();
    std::fs::write(dir.path().join("memory.current"), "524288\n").unwrap();
    let snapshot = probe.read().unwrap();
    assert_eq!((snapshot.cgroup_max, snapshot.cgroup_current), (None, Some(524_288)));
    assert_eq!(snapshot.usable(), 2 * MIB);
    std::fs::write(dir.path().join("memory.max"), "1572864\n").unwrap();
    assert_eq!(probe.read().unwrap().usable(), MIB, "memory.max - memory.current");

    // An unreadable source is an error of the probe, reported as such.
    let missing = ProcMemory::with_roots(dir.path().join("nope"), dir.path());
    assert!(missing.read().is_err());
    match RigBuffers::production(&[GEOMETRY], FPS, &params(), &missing) {
        Err(BufferError::Probe(_)) => {}
        other => panic!("expected a probe error, got {other:?}"),
    }
}

#[test]
fn configure_sizes_the_production_arenas_from_the_budget() {
    let _one = ONE_AT_A_TIME.lock();
    let before = mapped_bytes();
    let probe = FixedMemory::new(65 * MIB);
    let buffers = RigBuffers::production(&[GEOMETRY, GEOMETRY], FPS, &params(), &probe).unwrap();
    assert_eq!((buffers.mode(), buffers.len()), (BufferMode::Production, 2));
    for pool in buffers.pools() {
        let arena = pool.current();
        // The full reservation: ceil(2 s * 30 fps) + 4.
        assert_eq!((arena.capacity(), arena.mapped_slabs(), arena.slab_len()), (64, 64, SLAB as usize));
    }
    let mapped = 2 * 64 * SLAB as usize;
    assert_eq!(buffers.mapped_bytes(), mapped);
    assert_eq!(mapped_bytes() - before, mapped);
    // Pre-faulted synchronously at configure, with a measured duration.
    let prefault = buffers.prefault_report();
    assert_eq!(prefault.bytes, mapped);
    assert_ne!(prefault.method, PrefaultMethod::Skipped);
    println!(
        "pool_budget: pre-faulted {} bytes in {:?} ({:?}, {:.2} GiB/s)",
        prefault.bytes,
        prefault.duration,
        prefault.method,
        prefault.gib_per_s()
    );

    // A fixed arena never grows and never asks for memory again: with the
    // host out of memory it is exhausted at its capacity, softly.
    probe.set_available(0);
    let pool = buffers.pool(0);
    let held: Vec<SlabRef> = std::iter::from_fn(|| pool.try_acquire()).collect();
    assert_eq!(held.len(), 64);
    assert!(pool.try_acquire().is_none());
    assert_eq!((pool.current().mapped_slabs(), pool.current().growth_refused()), (64, 0));
    drop(held);
    drop(buffers);
    assert_eq!(mapped_bytes(), before, "everything is unmapped with the rig");
}

#[test]
fn a_short_budget_shrinks_the_reservation() {
    let _one = ONE_AT_A_TIME.lock();
    // P = 0.75 * B = 2 cameras * 40 slabs.
    let total = (2 * 40 * SLAB * 4).div_ceil(3);
    let probe = FixedMemory::new(total + MIB);
    let budget = Budget::measure(&probe, &params()).unwrap();
    assert_eq!(budget.pixel / 2 / SLAB, 40);
    let buffers = RigBuffers::production(&[GEOMETRY, GEOMETRY], FPS, &params(), &probe).unwrap();
    for pool in buffers.pools() {
        assert_eq!(pool.current().capacity(), 40);
    }
    assert!(buffers.mapped_bytes() as u64 <= budget.pixel);

    // Exactly the floor still configures.
    let total = (2 * 19 * SLAB * 4).div_ceil(3);
    let probe = FixedMemory::new(total + MIB);
    let buffers = RigBuffers::production(&[GEOMETRY, GEOMETRY], FPS, &params(), &probe).unwrap();
    assert_eq!(buffers.pool(1).current().capacity(), 19);
}

#[test]
fn configure_fails_cleanly_when_the_reservation_does_not_fit() {
    let _one = ONE_AT_A_TIME.lock();
    let before = mapped_bytes();
    // One slab short of the floor for two cameras.
    let pixel = 2 * 19 * SLAB - 1;
    let total = (pixel * 4).div_ceil(3);
    let probe = FixedMemory::new(total + MIB);
    let pixel_budget = Budget::measure(&probe, &params()).unwrap().pixel;
    assert!(pixel_budget / 2 / SLAB == 18, "{pixel_budget}");
    let error = RigBuffers::production(&[GEOMETRY, GEOMETRY], FPS, &params(), &probe).unwrap_err();
    assert_eq!(
        error,
        BufferError::ReservationDoesNotFit {
            cameras: 2,
            needed_bytes: 2 * 19 * SLAB,
            pixel_budget_bytes: pixel_budget
        }
    );
    assert_eq!(
        error.to_string(),
        format!(
            "Not enough memory for the frame buffers of 2 camera(s): the smallest reservation needs \
             1245184 bytes, the pixel budget is {pixel_budget} bytes"
        )
    );
    assert_eq!(mapped_bytes(), before, "a refused configure leaves nothing mapped");

    // The host has less than the headroom: the same clean refusal.
    let error = RigBuffers::production(&[GEOMETRY], FPS, &params(), &FixedMemory::new(MIB / 4)).unwrap_err();
    assert!(matches!(error, BufferError::ReservationDoesNotFit { cameras: 1, pixel_budget_bytes: 0, .. }));
    // A cgroup limit counts like the host's memory.
    let probe = FixedMemory::new(1024 * MIB);
    probe.set(MemorySnapshot { mem_available: 1024 * MIB, cgroup_max: Some(100 * MIB), cgroup_current: Some(99 * MIB) });
    assert!(matches!(
        RigBuffers::production(&[GEOMETRY], FPS, &params(), &probe),
        Err(BufferError::ReservationDoesNotFit { .. })
    ));
    // A frame rate sizing cannot use.
    for fps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            RigBuffers::production(&[GEOMETRY], fps, &params(), &FixedMemory::new(1024 * MIB)),
            Err(BufferError::BadFrameRate(_))
        ));
    }
    assert_eq!(mapped_bytes(), before);
}

#[test]
fn a_parity_trial_above_the_budget_is_refused_at_start() {
    let _one = ONE_AT_A_TIME.lock();
    let before = mapped_bytes();
    let needed = 2 * 1004 * SLAB;
    // One byte short of B.
    let probe = Arc::new(FixedMemory::new(needed - 1 + MIB));
    let error = RigBuffers::parity(&[GEOMETRY, GEOMETRY], 1000, &params(), probe.clone()).unwrap_err();
    assert_eq!(
        error,
        BufferError::ParityTrialTooLarge { max_frames: 1000, needed_bytes: needed, budget_bytes: needed - 1 }
    );
    assert_eq!(
        error.to_string(),
        format!(
            "A parity-mode trial of 1000 frames needs {needed} bytes of frame buffers, above the memory \
             budget of {} bytes",
            needed - 1
        )
    );
    assert_eq!(mapped_bytes(), before, "a refused trial maps nothing");

    // Exactly B: the trial starts, and costs one chunk per camera so far.
    probe.set_available(needed + MIB);
    let buffers = RigBuffers::parity(&[GEOMETRY, GEOMETRY], 1000, &params(), probe).unwrap();
    assert_eq!(buffers.mode(), BufferMode::Parity);
    for pool in buffers.pools() {
        assert_eq!((pool.current().capacity(), pool.current().mapped_slabs()), (1004, CHUNK_SLABS));
    }
    assert_eq!(mapped_bytes() - before, 2 * CHUNK_SLABS as usize * SLAB as usize);
}

/// Memory shrinks in the middle of a trial: the arena does not try to map.
#[test]
fn growth_is_refused_softly_when_memory_shrinks_and_resumes_when_it_returns() {
    let _one = ONE_AT_A_TIME.lock();
    let probe = Arc::new(FixedMemory::new(1024 * MIB));
    let buffers = RigBuffers::parity(&[GEOMETRY], 1000, &params(), probe.clone()).unwrap();
    let pool = buffers.pool(0);
    let arena = pool.current();
    let mut held: Vec<SlabRef> = (0..CHUNK_SLABS).map(|_| pool.try_acquire().expect("the first chunk")).collect();
    assert_eq!(arena.mapped_slabs(), CHUNK_SLABS);

    // One byte less than headroom + one chunk: growth would eat the headroom.
    let chunk = u64::from(CHUNK_SLABS) * SLAB;
    probe.set_available(MIB + chunk - 1);
    let mapped = mapped_bytes();
    for attempt in 1..=50u64 {
        assert!(pool.try_acquire().is_none(), "growth is refused, the acquire fails softly");
        assert_eq!(arena.growth_refused(), attempt);
    }
    assert_eq!((arena.mapped_slabs(), mapped_bytes()), (CHUNK_SLABS, mapped), "nothing was mapped");
    // A released slab is still handed out: only growth is refused.
    held.pop();
    held.push(pool.try_acquire().expect("the released slab"));
    assert_eq!(arena.growth_refused(), 50);

    // A cgroup limit does the same as the host's own figure.
    probe.set(MemorySnapshot {
        mem_available: 1024 * MIB,
        cgroup_max: Some(512 * MIB),
        cgroup_current: Some(512 * MIB - chunk),
    });
    assert!(pool.try_acquire().is_none());
    assert_eq!(arena.growth_refused(), 51);

    // Memory returns: exactly enough for the headroom and one chunk.
    probe.set(MemorySnapshot { mem_available: MIB + chunk, cgroup_max: None, cgroup_current: None });
    held.push(pool.try_acquire().expect("growth is allowed again"));
    assert_eq!((arena.mapped_slabs(), arena.growth_refused()), (2 * CHUNK_SLABS, 51));
    assert_eq!(mapped_bytes(), mapped + chunk as usize);
    assert_eq!(arena.in_use(), CHUNK_SLABS + 1);
}

/// The same from the grab loop: a parity trial whose arena cannot grow waits
/// (it drops nothing and does not die) and continues when memory returns.
#[test]
fn a_parity_grab_loop_survives_a_memory_shrink() {
    let _one = ONE_AT_A_TIME.lock();
    const SERIAL: &str = "24000001";
    let probe = Arc::new(FixedMemory::new(1024 * MIB));
    let buffers = RigBuffers::parity(&[GEOMETRY], 200, &params(), probe.clone()).unwrap();
    let pool = Arc::clone(buffers.pool(0));
    let harness = Harness::new(&[SERIAL], vec![Some(Arc::clone(&pool))], Arc::new(SystemClock), None);
    harness.begin_trial(&Trial { mode: BufferMode::Parity, ..Trial::default() });
    let mut cfg = GrabConfig::new(CamIdx(0), SERIAL, 100);
    cfg.mode = BufferMode::Parity;
    cfg.video_segment_len = 100;
    cfg.recording = Some(GrabRecording::from_recording_path("/data/rust-acq-test/rec/trial_20260101_120000"));
    cfg.grab_timeout = GrabTimeout::After(Duration::from_millis(20));
    let (stream, feed, stats) = FakeStream::fed(GEOMETRY.frame_len());
    // The lane holds a whole trial, as Python's image queue does; nothing
    // takes from it (an encoder that has stalled completely).
    let (lane_tx, lane_rx) = crossbeam_channel::bounded::<LaneItem>(100);
    let handle = harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults);

    // The host runs out of memory before the first chunk is used up.
    for id in 1..=10 {
        feed.send(Step::frame(id)).unwrap();
    }
    let counters = &harness.shared.cam(CamIdx(0)).counters;
    wait_for("ten frames", Duration::from_secs(5), || counters.python().total_acquired == 10);
    probe.set_available(0);
    for id in 11..=100 {
        feed.send(Step::frame(id)).unwrap();
    }
    wait_for("the 65th image", Duration::from_secs(10), || stats.completed.load(Ordering::Relaxed) == 65);
    std::thread::sleep(ARENA_WAIT_STEP * 10);
    let arena = pool.current();
    assert_eq!(counters.python().total_acquired, 64, "the first chunk is in the lane");
    assert_eq!(stats.completed.load(Ordering::Relaxed), 65, "the 65th frame waits for a slab");
    assert!(arena.growth_refused() >= 5, "the loop asked again, and was refused, every 10 ms");
    assert_eq!(arena.mapped_slabs(), CHUNK_SLABS);
    assert!(!handle.is_finished());
    let rust = counters.rust();
    assert_eq!((rust.recorder_overflow_drops, counters.python().exceptions), (0, 0), "parity never drops");

    // Memory returns; the trial completes with every frame.
    probe.set_available(1024 * MIB);
    let report = join_within(handle, Duration::from_secs(10));
    assert_eq!(report.exit, GrabExit::MaxFrames);
    assert_eq!(counters.python().total_acquired, 100);
    assert_eq!(counters.rust().recorder_overflow_drops, 0);
    assert_eq!(arena.mapped_slabs(), 2 * CHUNK_SLABS);
    let timestamps: Vec<i64> = lane_rx
        .try_iter()
        .map(|item| match item {
            LaneItem::Frame { slab, ts, .. } => {
                assert!(common::is_stamped(slab.as_slice(), u64::try_from(ts / 1000).unwrap()));
                ts
            }
            LaneItem::Zero { .. } => panic!("no frame was lost, so no placeholder"),
        })
        .collect();
    assert_eq!(timestamps, (1..=100).map(|id| id * 1000).collect::<Vec<i64>>());
    assert!(harness.shared.skip_events().is_empty());
    assert_eq!(arena.in_use(), 0);
    assert!(buffers.end_trial(Duration::from_millis(50)).unwrap().is_empty());
}
