//! Render cost of the 12-camera grid, end to end (WP42 acceptance, QA §4.9):
//! superpixel views, cell resizes, labels, the canvas resize **and** the JPEG.
//!
//! Budget: <= 25 ms per grid on one core, and <= 0.4 core at the default
//! `preview.max_fps` (15 for rigs with >= 10 cameras).
//!
//! The test is `#[ignore]`d because it only means something in a release
//! build on a quiet, pinned core:
//!
//! ```bash
//! taskset -c 16 cargo test -p preview --release --test render_cost -- --ignored --nocapture
//! taskset -c 16 cargo test -p preview --release --features turbojpeg --test render_cost -- --ignored --nocapture
//! ```
//!
//! It measures every compiled-in JPEG backend and applies the budget to the
//! one the renderer uses by default (`Backend::preferred`). Set
//! `MCT_PREVIEW_BENCH_REPORT_ONLY=1` to print without asserting (for noisy
//! machines).
//!
//! On the i9-12900K the `ctl` cpuset of the plan holds P-core threads (0-1)
//! and E-cores (16-23); an E-core is roughly 1.7x slower. libjpeg-turbo only
//! has its SIMD code when **nasm** is on the PATH while `turbojpeg-sys` is
//! built; without it the `turbojpeg` feature is slower than the default
//! build and misses the budget.

mod common;

use std::time::{Duration, Instant};

use common::scene;
use encoder::sink::RawPixelFormat;
use preview::compositor::{default_max_fps, Compositor, PreviewFrame, Renderer};
use preview::jpeg::{Backend, JpegEncoder};

const CAMERAS: usize = 12;
const WIDTH: usize = 2048;
const HEIGHT: usize = 1536;
const WARMUP: usize = 10;
const RUNS: usize = 100;
const BUDGET_MS: f64 = 25.0;
const BUDGET_CORES: f64 = 0.4;

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// `(median, p95, max)` in milliseconds.
fn stats(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    (at(0.5), at(0.95), samples[samples.len() - 1])
}

fn measure(mut f: impl FnMut()) -> (f64, f64, f64) {
    for _ in 0..WARMUP {
        f();
    }
    let mut samples: Vec<f64> = (0..RUNS)
        .map(|_| {
            let t = Instant::now();
            f();
            ms(t.elapsed())
        })
        .collect();
    stats(&mut samples)
}

#[test]
#[ignore = "benchmark: run in release on a pinned core (see the module docs)"]
fn twelve_camera_grid_render_cost() {
    if cfg!(debug_assertions) {
        panic!("run this benchmark with --release");
    }
    let raws: Vec<Vec<u8>> = (0..CAMERAS)
        .map(|k| scene(k, WIDTH, HEIGHT, RawPixelFormat::BayerRG8))
        .collect();
    let serials: Vec<String> = (0..CAMERAS)
        .map(|k| format!("2333{}", 6000 + 37 * k))
        .collect();
    let frames: Vec<PreviewFrame<'_>> = (0..CAMERAS)
        .map(|k| PreviewFrame {
            data: &raws[k],
            width: WIDTH,
            height: HEIGHT,
            stride: WIDTH,
            format: RawPixelFormat::BayerRG8,
            serial: &serials[k],
        })
        .collect();
    let fps = default_max_fps(CAMERAS).expect("a 12-camera rig has a default max_fps");
    assert_eq!(fps, 15.0);

    // Stage split: composition alone, then each JPEG backend alone.
    let mut compositor = Compositor::new();
    let (c_med, c_p95, c_max) = measure(|| {
        std::hint::black_box(
            compositor
                .compose(&frames, None)
                .unwrap()
                .unwrap()
                .pixels
                .len(),
        );
    });
    println!("compose (views + 12 cell resizes + labels + canvas resize): median {c_med:.2} ms, p95 {c_p95:.2}, max {c_max:.2}");
    let img = compositor.compose(&frames, None).unwrap().unwrap();
    assert_eq!((img.width, img.height), (1920, 1080));
    for &backend in Backend::available() {
        let mut enc = JpegEncoder::with_backend(backend).unwrap();
        let mut out = Vec::new();
        let (med, p95, max) = measure(|| {
            enc.encode_bgr(img.pixels, img.width, img.height, &mut out)
                .unwrap()
        });
        println!("JPEG 1920x1080 q95 4:2:0 [{}]: median {med:.2} ms, p95 {p95:.2}, max {max:.2} ({} bytes)", backend.name(), out.len());
    }

    // End to end, per backend; the budget applies to the default backend.
    let mut verdict = None;
    for &backend in Backend::available() {
        let mut renderer = Renderer::with_backend(backend).unwrap();
        let mut jpeg = Vec::new();
        let (med, p95, max) = measure(|| {
            renderer
                .render_into(&frames, None, &mut jpeg)
                .unwrap()
                .unwrap();
        });
        let cores = med * fps / 1e3;
        println!(
            "END TO END [{}]: median {med:.2} ms, p95 {p95:.2}, max {max:.2}; {cores:.3} core at max_fps {fps} ({:.3} core at 29.08 renders/s)",
            backend.name(),
            med * 29.08 / 1e3
        );
        if backend == Backend::preferred() {
            verdict = Some((backend, med, cores));
        }
    }
    // The selected-camera view, for the record (no budget in the plan).
    let mut renderer = Renderer::new();
    let mut jpeg = Vec::new();
    let (med, p95, _) = measure(|| {
        renderer
            .render_into(&frames, Some(3), &mut jpeg)
            .unwrap()
            .unwrap();
    });
    println!(
        "selected camera, full demosaic, 1080x810 [{}]: median {med:.2} ms, p95 {p95:.2}",
        renderer.backend().name()
    );

    let (backend, med, cores) = verdict.expect("the preferred backend is available");
    if std::env::var_os("MCT_PREVIEW_BENCH_REPORT_ONLY").is_some() {
        return;
    }
    assert!(
        med <= BUDGET_MS,
        "12-camera grid render on {}: median {med:.2} ms exceeds the {BUDGET_MS} ms budget",
        backend.name()
    );
    assert!(
        cores <= BUDGET_CORES,
        "{cores:.3} core at max_fps {fps} exceeds {BUDGET_CORES}"
    );
}
