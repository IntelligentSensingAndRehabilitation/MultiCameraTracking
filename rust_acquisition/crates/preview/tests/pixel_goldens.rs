//! Whole renders against Python's `receive_frames`:
//! `fixtures/preview/pixel_cases.json` (plan §7.10, WP42 acceptance).
//!
//! Per case, with the synthetic scenes regenerated from their integer formulas:
//!
//! * **before JPEG** the composed image is byte-identical to the image the
//!   oracle encoded (single-camera view), or to the D24 reference (grid: the
//!   oracle pipeline fed from the superpixel half-resolution view);
//! * **after JPEG**, for every compiled-in backend and with both sides decoded
//!   by the same decoder: same dimensions and stream parameters as the
//!   oracle's JPEG, MAE <= 2 and SSIM >= 0.98 against the oracle (single) or
//!   the D24 reference (grid), and the `grid_vs_oracle` thresholds of
//!   `MANIFEST.json` against the oracle's own full-demosaic grid;
//! * the **label region** of every camera is compared separately;
//! * the scene's saturated **red patch** comes out in the same channel as in
//!   the oracle's JPEG (cv2 channel mapping).

mod common;

use common::{
    cases, mae, pixel_format, read, rect, scene, sha256_hex, ssim, string, tolerance, uint, Rgb,
    Tolerance,
};
use encoder::sink::RawPixelFormat;
use preview::compositor::{Compositor, GridGeometry, Layout, PreviewFrame, Renderer, SINGLE_WIDTH};
use preview::hershey::LabelStyle;
use preview::jpeg::{frame_header, Backend};
use serde_json::Value;

/// Label regions of JPEG-decoded images: high-contrast text rings under JPEG,
/// so the bound is looser than the whole-image one; the label itself is
/// checked exactly before the JPEG step and in `label_goldens.rs`.
const LABEL_REGION: Tolerance = Tolerance {
    mae_max: 4.0,
    ssim_min: 0.97,
};

struct Case {
    id: String,
    width: usize,
    height: usize,
    formats: Vec<RawPixelFormat>,
    serials: Vec<String>,
    raws: Vec<Vec<u8>>,
    selected: Option<i64>,
    json: Value,
}

impl Case {
    fn load(json: &Value) -> Self {
        let (width, height) = (uint(json, "width"), uint(json, "height"));
        let cams = json["cameras"].as_array().unwrap();
        let formats: Vec<_> = cams
            .iter()
            .map(|c| pixel_format(string(c, "pixel_format")))
            .collect();
        let serials: Vec<_> = cams
            .iter()
            .map(|c| string(c, "serial").to_owned())
            .collect();
        let id = string(json, "id").to_owned();
        let raws: Vec<Vec<u8>> = formats
            .iter()
            .enumerate()
            .map(|(k, &f)| scene(k, width, height, f))
            .collect();
        for (k, raw) in raws.iter().enumerate() {
            let want = json["raw_sha256"][k].as_str().unwrap();
            assert_eq!(
                sha256_hex(raw),
                want,
                "{id}: scene {k} differs from gen_preview.py's"
            );
        }
        Self {
            id,
            width,
            height,
            formats,
            serials,
            raws,
            selected: json["selected"].as_i64(),
            json: json.clone(),
        }
    }

    fn frames(&self) -> Vec<PreviewFrame<'_>> {
        (0..self.raws.len())
            .map(|k| PreviewFrame {
                data: &self.raws[k],
                width: self.width,
                height: self.height,
                stride: self.width,
                format: self.formats[k],
                serial: &self.serials[k],
            })
            .collect()
    }

    fn is_single(&self) -> bool {
        string(&self.json, "mode") == "single"
    }

    /// Per camera shown: `(camera index, [x0, y0, x1, y1) of its image in the output)`.
    fn placements(&self, layout: Layout) -> Vec<(usize, [f64; 4])> {
        match layout {
            Layout::Single { index } => {
                let h = uint(&self.json, "out_height") as f64;
                vec![(index, [0.0, 0.0, SINGLE_WIDTH as f64, h])]
            }
            Layout::Grid(g) => {
                let sx = g.out_width as f64 / g.canvas_width as f64;
                let sy = g.out_height as f64 / g.canvas_height as f64;
                (0..self.raws.len())
                    .map(|i| {
                        let (x0, y0) = g.cell_origin(i);
                        let r = [x0, y0, x0 + g.cell_width, y0 + g.cell_height].map(|v| v as f64);
                        (i, [r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy])
                    })
                    .collect()
            }
        }
    }

    /// Output rectangles that contain each camera's label.
    fn label_regions(&self, layout: Layout) -> Vec<(usize, [usize; 4])> {
        self.placements(layout)
            .into_iter()
            .map(|(i, place)| {
                // The label is drawn on the image before the final resize:
                // the 1080-wide output itself, or the grid cell.
                let (drawn_w, scale_x, scale_y) = match layout {
                    Layout::Single { .. } => (SINGLE_WIDTH, 1.0, 1.0),
                    Layout::Grid(g) => (
                        g.cell_width,
                        g.out_width as f64 / g.canvas_width as f64,
                        g.out_height as f64 / g.canvas_height as f64,
                    ),
                };
                let b = LabelStyle::for_width(drawn_w).bounds(self.serials[i].as_bytes());
                let clamp = |v: f64, lo: f64, hi: f64| v.max(lo).min(hi);
                let x0 = clamp(place[0] + b.0 as f64 * scale_x - 1.0, place[0], place[2]);
                let y0 = clamp(place[1] + b.1 as f64 * scale_y - 1.0, place[1], place[3]);
                let x1 = clamp(place[0] + b.2 as f64 * scale_x + 1.0, place[0], place[2]);
                let y1 = clamp(place[1] + b.3 as f64 * scale_y + 1.0, place[1], place[3]);
                (
                    i,
                    [
                        x0.floor() as usize,
                        y0.floor() as usize,
                        x1.ceil() as usize,
                        y1.ceil() as usize,
                    ],
                )
            })
            .collect()
    }

    /// The inner half of each camera's red patch in output coordinates.
    fn red_patches(&self, layout: Layout) -> Vec<(usize, [usize; 4])> {
        let [px0, py0, px1, py1] = rect(&self.json, "red_patch").map(|v| v as f64);
        let (qw, qh) = ((px1 - px0) / 4.0, (py1 - py0) / 4.0);
        self.placements(layout)
            .into_iter()
            .map(|(i, p)| {
                let fx = (p[2] - p[0]) / self.width as f64;
                let fy = (p[3] - p[1]) / self.height as f64;
                let r = [
                    p[0] + (px0 + qw) * fx,
                    p[1] + (py0 + qh) * fy,
                    p[0] + (px1 - qw) * fx,
                    p[1] + (py1 - qh) * fy,
                ];
                (
                    i,
                    [
                        r[0].ceil() as usize,
                        r[1].ceil() as usize,
                        r[2].floor() as usize,
                        r[3].floor() as usize,
                    ],
                )
            })
            .collect()
    }
}

fn check(what: &str, got: &Rgb, want: &Rgb, tol: Tolerance) -> (f64, f64) {
    let (m, s) = (mae(got, want), ssim(got, want));
    assert!(
        m <= tol.mae_max && s >= tol.ssim_min,
        "{what}: MAE {m:.4} (max {}), SSIM {s:.5} (min {})",
        tol.mae_max,
        tol.ssim_min
    );
    (m, s)
}

fn run_case(json: &Value, strict: Tolerance, grid_vs_oracle: Tolerance) {
    let case = Case::load(json);
    let id = &case.id;
    let frames = case.frames();
    let want_size = (uint(json, "out_width"), uint(json, "out_height"));

    // --- before JPEG: exact --------------------------------------------------------
    let mut compositor = Compositor::new();
    let img = compositor
        .compose(&frames, case.selected)
        .unwrap()
        .expect("a non-empty row renders");
    let layout = img.layout;
    assert_eq!((img.width, img.height), want_size, "{id}: geometry");
    match layout {
        Layout::Single { index } => {
            assert!(
                case.is_single(),
                "{id}: rendered single, oracle rendered a grid"
            );
            assert_eq!(Some(index as i64), case.selected);
            assert_eq!(
                sha256_hex(img.pixels),
                string(json, "oracle_image_sha256"),
                "{id}: the single-camera image differs from the one Python encoded"
            );
        }
        Layout::Grid(g) => {
            assert!(
                !case.is_single(),
                "{id}: rendered a grid, oracle rendered single"
            );
            assert_eq!(
                Some(g),
                GridGeometry::new(frames.len(), case.width, case.height)
            );
            assert_eq!(
                sha256_hex(img.pixels),
                string(json, "d24_reference_image_sha256"),
                "{id}: the grid image differs from the D24 reference"
            );
        }
    }

    // --- after JPEG: tolerance, per backend --------------------------------------------
    let oracle_jpeg = read(string(json, "oracle_jpeg"));
    let oracle = Rgb::decode_jpeg(&oracle_jpeg);
    assert_eq!((oracle.width, oracle.height), want_size);
    let reference = json["d24_reference_jpeg"]
        .as_str()
        .map(|rel| Rgb::decode_jpeg(&read(rel)));

    for &backend in Backend::available() {
        let tag = format!("{id} [{}]", backend.name());
        let mut renderer = Renderer::with_backend(backend).unwrap();
        let jpeg = renderer
            .render(&frames, case.selected)
            .unwrap()
            .expect("a JPEG");
        assert_eq!(
            frame_header(&jpeg),
            frame_header(&oracle_jpeg),
            "{tag}: JPEG frame header"
        );
        let ours = Rgb::decode_jpeg(&jpeg);
        assert_eq!((ours.width, ours.height), want_size, "{tag}");

        let (m, s) = match &reference {
            None => check(&format!("{tag} vs oracle"), &ours, &oracle, strict),
            Some(reference) => {
                check(&format!("{tag} vs D24 reference"), &ours, reference, strict);
                check(
                    &format!("{tag} vs oracle (full-demosaic grid)"),
                    &ours,
                    &oracle,
                    grid_vs_oracle,
                )
            }
        };
        println!(
            "{tag}: vs oracle MAE {m:.3} SSIM {s:.4} ({} bytes, oracle {})",
            jpeg.len(),
            oracle_jpeg.len()
        );

        // Label region of every camera shown.
        let labels = case.label_regions(layout);
        assert_eq!(
            labels.len(),
            if case.is_single() { 1 } else { frames.len() }
        );
        for (i, r) in labels {
            assert!(
                r[2] - r[0] >= 16 && r[3] - r[1] >= 8,
                "{tag}: label region of camera {i} is empty: {r:?}"
            );
            let what = format!(
                "{tag}: label region {r:?} of camera {i} ({:?})",
                case.serials[i]
            );
            check(&what, &ours.crop(r), &oracle.crop(r), LABEL_REGION);
            // The label is really there: light text on a dark outline (one-pixel
            // strokes of small cells do not reach full white after the resize).
            let crop = ours.crop(r);
            let (lo, hi) = crop
                .data
                .iter()
                .fold((255u8, 0u8), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            assert!(
                lo < 80 && hi > 150,
                "{what}: no label contrast ({lo}..{hi})"
            );
        }

        // Red patch: same channel mapping as cv2.
        for (i, r) in case.red_patches(layout) {
            let (mine, theirs) = (ours.crop(r).mean(), oracle.crop(r).mean());
            assert!(
                r[2] > r[0] + 4 && r[3] > r[1] + 4,
                "{tag}: red patch of camera {i} is empty"
            );
            for c in 0..3 {
                assert!(
                    (mine[c] - theirs[c]).abs() <= 3.0,
                    "{tag}: red patch of camera {i}: RGB {mine:?}, oracle {theirs:?}"
                );
            }
            if case.formats[i] == RawPixelFormat::Mono8 {
                // (230 + 2*25 + 20) >> 2 = 75, grey in all channels.
                assert!(
                    theirs.iter().all(|v| (v - 75.0).abs() < 6.0),
                    "{tag}: mono patch {theirs:?}"
                );
            } else {
                // The scene's red (230, 25, 20) is red in the browser, for both Bayer layouts.
                assert!(
                    theirs[0] > 200.0 && theirs[1] < 60.0 && theirs[2] < 60.0,
                    "{tag}: the oracle's patch of camera {i} is not red: {theirs:?}"
                );
                assert!(
                    mine[0] > 200.0 && mine[1] < 60.0 && mine[2] < 60.0,
                    "{tag}: patch {mine:?}"
                );
            }
        }
    }
}

fn run_matching(filter: impl Fn(&str) -> bool) -> usize {
    let strict = tolerance("single_vs_oracle");
    assert!(
        strict.mae_max <= 2.0 && strict.ssim_min >= 0.98,
        "plan 7.10 tolerance weakened"
    );
    let d24 = tolerance("grid_vs_d24_reference");
    assert!(
        d24.mae_max <= 2.0 && d24.ssim_min >= 0.98,
        "plan 7.10 tolerance weakened"
    );
    let grid_vs_oracle = tolerance("grid_vs_oracle");
    let mut ran = 0;
    for json in cases("pixel_cases.json") {
        if filter(string(&json, "id")) {
            run_case(&json, strict, grid_vs_oracle);
            ran += 1;
        }
    }
    ran
}

#[test]
fn single_camera_view_matches_the_oracle() {
    assert!(run_matching(|id| id.starts_with("single_")) >= 4);
}

#[test]
fn small_grids_match_the_d24_reference_and_the_oracle() {
    // Includes both out-of-range selections (99 and -1), which fall through to the grid.
    assert!(
        run_matching(|id| id.starts_with("grid") && !id.contains("2048") && !id.contains("1440"))
            >= 4
    );
}

#[test]
fn production_grids_match_the_d24_reference_and_the_oracle() {
    // 12 cameras at 2048x1536, the 5-camera mixed-format grid and the n = 1 grid.
    assert!(
        run_matching(|id| id.starts_with("grid") && (id.contains("2048") || id.contains("1440")))
            >= 3
    );
}

#[test]
fn every_case_is_covered_by_one_test() {
    let ids: Vec<String> = cases("pixel_cases.json")
        .iter()
        .map(|c| string(c, "id").to_owned())
        .collect();
    assert!(ids.len() >= 11);
    assert!(ids
        .iter()
        .all(|id| id.starts_with("single_") || id.starts_with("grid")));
    let modes: Vec<String> = cases("pixel_cases.json")
        .iter()
        .map(|c| string(c, "mode").to_owned())
        .collect();
    for (id, mode) in ids.iter().zip(&modes) {
        assert_eq!(id.starts_with("single_"), mode == "single", "{id}");
    }
}

/// K34: an all-placeholder row renders nothing, in every mode, and does not
/// disturb the renderer.
#[test]
fn all_placeholder_row_is_a_silent_no_op() {
    let json = cases("pixel_cases.json")
        .into_iter()
        .find(|c| string(c, "id") == "single_mono_of2_720")
        .unwrap();
    let case = Case::load(&json);
    let frames = case.frames();
    let mut renderer = Renderer::new();
    let before = renderer.render(&frames, case.selected).unwrap().unwrap();
    let mut out = b"previous mailbox content".to_vec();
    for selected in [None, Some(0), Some(1), Some(-1), Some(99)] {
        assert_eq!(renderer.render_into(&[], selected, &mut out), Ok(None));
        assert_eq!(out, b"previous mailbox content");
    }
    assert_eq!(
        renderer.render(&frames, case.selected).unwrap().unwrap(),
        before
    );
}
