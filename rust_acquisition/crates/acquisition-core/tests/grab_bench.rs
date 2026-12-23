//! Grab service time for a 3 MP frame (WP22; plan §14.3: "≤ 0.5 ms p99 for a
//! 3 MP copy", reported, noisy on a shared host and therefore not gating).
//!
//! The service time of a frame is what the camera's stream sees: from
//! `GetNextImage` returning the image to the grab thread calling
//! `GetNextImage` again. It covers admission, the metadata reads, the one
//! pixel copy into the slab, `Release`, the gap rule, the lane push, the
//! metadata send, the preview lease and the counters. The fake stream
//! measures it on the grab thread; the loop's own copy counters give the
//! copy alone.
//!
//! The hard bound is loose (`GRAB_BENCH_P99_US`, default 20000) because this
//! host is shared and the default test profile is unoptimized around the
//! copy; `GRAB_BENCH_STRICT=1` applies the 500 µs target.

#[path = "grab_common.rs"]
mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use acquisition_core::buffers::{ArenaSpec, PreviewLease, RigBuffers};
use acquisition_core::clock::SystemClock;
use acquisition_core::grab::{GrabConfig, GrabExit, GrabRecording, NoChunkNodes, NoFaults, PreviewTap};
use acquisition_core::sched::{CamIdx, Sched};
use acquisition_core::skip::OverflowPolicy;
use acquisition_core::types::{BufferMode, FrameMeta, LaneItem, MetaItem};
use spin_api::GrabTimeout;

use common::{join_within, quantile, wait_for, FakeStream, Harness, Trial};

/// 2048 x 1536, 8 bit.
const FRAME_LEN: usize = 2048 * 1536;
/// 96 MiB of slabs: the copies run through memory that is not in the cache,
/// as in a recording.
const SLABS: u32 = 32;
const WARM_UP: usize = 50;
const FRAMES: usize = 400;

#[derive(Default)]
struct Slot {
    latest: Mutex<Option<PreviewLease>>,
    stored: AtomicU64,
}

impl PreviewTap for Slot {
    fn active(&self) -> bool {
        true
    }
    fn store(&self, _cam: CamIdx, frame: PreviewLease, _meta: &FrameMeta) {
        self.stored.fetch_add(1, Ordering::Relaxed);
        *self.latest.lock() = Some(frame);
    }
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

#[test]
fn grab_service_time_for_a_3_mp_frame() {
    const SERIAL: &str = "24000001";
    // Production buffers, pre-faulted as at configure.
    let buffers = RigBuffers::from_specs(BufferMode::Production, vec![ArenaSpec::fixed(FRAME_LEN, SLABS)], true)
        .expect("96 MiB of frame buffers");
    let prefault = buffers.prefault_report();
    let pool = Arc::clone(buffers.pool(0));
    let slot = Arc::new(Slot::default());
    let harness = Harness::new(
        &[SERIAL],
        vec![Some(Arc::clone(&pool))],
        Arc::new(SystemClock),
        Some(slot.clone() as Arc<dyn PreviewTap>),
    );
    harness.begin_trial(&Trial { meta_capacity: 256, ..Trial::default() });

    let total = WARM_UP + FRAMES;
    let mut cfg = GrabConfig::new(CamIdx(0), SERIAL, 1_000_000);
    cfg.mode = BufferMode::Production;
    cfg.continuous = true;
    cfg.video_segment_len = 1_000_000;
    cfg.acquisition_frame_rate = 30.0;
    cfg.recording = Some(GrabRecording::from_recording_path("/data/rust-acq-test/rec/trial_20260101_120000"));
    cfg.overflow = OverflowPolicy::new(SLABS, 30.0, 2.0);
    cfg.grab_timeout = GrabTimeout::After(Duration::from_millis(50));

    // 2 ms between frames: the encoder below always keeps up, so every
    // frame is admitted and copied.
    let (stream, stats) = FakeStream::endless(FRAME_LEN, 1, Duration::from_millis(2));
    let stream = stream.timed(total + 16);
    let (lane_tx, lane_rx) = crossbeam_channel::bounded::<LaneItem>(64);
    let encoder = std::thread::spawn(move || {
        let mut frames = 0u64;
        for item in lane_rx {
            if let LaneItem::Frame { slab, ts, .. } = item {
                // The first bytes are the frame's own (a full check of 3 MB
                // per frame would compete with the copy being measured).
                let id = u64::try_from(ts / 1000).unwrap();
                assert_eq!(slab.as_slice()[..8], id.to_le_bytes());
                assert_eq!(slab.as_slice()[FRAME_LEN - 1], id as u8);
                frames += 1;
            }
        }
        frames
    });
    let aligner = std::thread::spawn({
        let harness = Arc::clone(&harness);
        move || while harness.sched.aligner_get(CamIdx(0)) != MetaItem::End {}
    });
    let handle = harness.spawn(cfg, stream, NoChunkNodes, lane_tx, NoFaults);
    wait_for("the measured frames", Duration::from_secs(120), || {
        stats.service_ns.lock().len() >= total
    });
    let counters = harness.shared.cam(CamIdx(0)).counters.rust();
    harness.sched.set_stop_frame(0, 0);
    assert_eq!(join_within(handle, Duration::from_secs(10)).exit, GrabExit::Stop);
    aligner.join().unwrap();
    let encoded = encoder.join().unwrap();
    *slot.latest.lock() = None;

    let mut samples: Vec<u64> = stats.service_ns.lock()[WARM_UP..total].to_vec();
    assert_eq!(samples.len(), FRAMES);
    assert_eq!(counters.recorder_overflow_drops, 0, "every frame was admitted");
    assert!(counters.copies as usize >= total && encoded as usize >= total);
    assert!(slot.stored.load(Ordering::Relaxed) as usize >= total);
    let (p50, p99) = (quantile(&mut samples, 0.50), quantile(&mut samples, 0.99));
    let (min, max) = (samples[0], samples[FRAMES - 1]);
    let copy_mean = counters.copy_ns_total / counters.copies.max(1);
    let gib_per_s = FRAME_LEN as f64 / (1u64 << 30) as f64 / (copy_mean.max(1) as f64 / 1e9);
    println!(
        "grab_bench 3 MP ({FRAME_LEN} bytes, {} build): service time over {FRAMES} frames: min {} us, p50 {} us, \
         p99 {} us, max {} us; pixel copy alone: mean {} us ({gib_per_s:.1} GiB/s), max {} us over {} copies; \
         pre-fault of {} bytes took {:?} ({:?})",
        if cfg!(debug_assertions) { "debug" } else { "release" },
        min / 1000,
        p50 / 1000,
        p99 / 1000,
        max / 1000,
        copy_mean / 1000,
        counters.copy_ns_max / 1000,
        counters.copies,
        prefault.bytes,
        prefault.duration,
        prefault.method,
    );
    assert_eq!(pool.current().in_use(), 0);

    let bound_us = if std::env::var("GRAB_BENCH_STRICT").is_ok_and(|v| v == "1") {
        500
    } else {
        env_u64("GRAB_BENCH_P99_US").unwrap_or(20_000)
    };
    assert!(p99 / 1000 <= bound_us, "grab service time p99 {} us exceeds {bound_us} us", p99 / 1000);
}
