//! Geometry of the preview against Python's `receive_frames` (exact):
//! `fixtures/preview/geometry.json`, produced by running the oracle's code.
//!
//! Covers single and grid layouts for n = 1..17 frames, every kind of
//! `selected_camera` (none, valid, `== n`, negative, large) and the empty row
//! (K34: Python's task dies with `ZeroDivisionError`, nothing is produced).

mod common;

use common::{cases, string, uint};
use encoder::sink::RawPixelFormat;
use preview::compositor::{
    selected_index, single_size, Compositor, GridGeometry, Layout, PreviewFrame, Renderer,
};
use preview::jpeg::frame_header;

#[test]
fn layout_and_output_size_match_receive_frames() {
    let all = cases("geometry.json");
    assert!(
        all.len() > 200,
        "geometry.json looks truncated: {} cases",
        all.len()
    );
    let (mut singles, mut grids, mut nones, mut out_of_range) = (0, 0, 0, 0);
    for case in &all {
        let (n, w, h) = (uint(case, "n"), uint(case, "width"), uint(case, "height"));
        let selected = case["selected"].as_i64();
        let got = match selected_index(selected, n) {
            Some(_) => single_size(w, h).map(|size| ("single", size)),
            None => GridGeometry::new(n, w, h).map(|g| ("grid", (g.out_width, g.out_height))),
        };
        match string(case, "mode") {
            "none" => {
                assert_eq!(
                    n, 0,
                    "the oracle produced nothing for a non-empty row: {case}"
                );
                assert_eq!(string(case, "python_exception"), "ZeroDivisionError");
                assert_eq!(got, None, "{case}");
                nones += 1;
            }
            mode => {
                let want = (mode, (uint(case, "out_width"), uint(case, "out_height")));
                assert_eq!(got, Some(want), "{case}");
                if mode == "single" {
                    singles += 1;
                } else {
                    grids += 1;
                    if selected.is_some() {
                        out_of_range += 1;
                    }
                }
            }
        }
    }
    // The acceptance list: single and grid, n = 1..12, out-of-range selection, K34.
    assert!(
        singles >= 24 && grids >= 150 && nones == 4 && out_of_range >= 36,
        "{singles} {grids} {nones} {out_of_range}"
    );
    for n in 1..=12 {
        assert!(
            all.iter()
                .any(|c| uint(c, "n") == n && uint(c, "width") == 2048 && c["selected"].is_null()),
            "no production-geometry grid case for n = {n}"
        );
    }
}

/// Render every case of the small geometries end to end and read the size
/// back from the JPEG, as the generator did for the oracle.
#[test]
fn rendered_jpeg_has_the_oracle_size() {
    let mut renderer = Renderer::new();
    let mut compositor = Compositor::new();
    let mut jpeg = Vec::new();
    let mut rendered = 0;
    for case in cases("geometry.json") {
        let (n, w, h) = (
            uint(&case, "n"),
            uint(&case, "width"),
            uint(&case, "height"),
        );
        if w * h > 64 * 64 && !(w == 2048 && [1, 5, 12].contains(&n) && cfg!(not(debug_assertions)))
        {
            continue;
        }
        let raw = vec![128u8; w * h];
        let serials: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let frames: Vec<PreviewFrame<'_>> = serials
            .iter()
            .map(|s| PreviewFrame {
                data: &raw,
                width: w,
                height: h,
                stride: w,
                format: RawPixelFormat::BayerRG8,
                serial: s,
            })
            .collect();
        let selected = case["selected"].as_i64();
        let layout = renderer
            .render_into(&frames, selected, &mut jpeg)
            .unwrap_or_else(|e| panic!("{case}: {e}"));
        let want = (uint(&case, "out_width"), uint(&case, "out_height"));
        match (string(&case, "mode"), layout) {
            ("single", Some(Layout::Single { index })) => assert_eq!(Some(index as i64), selected),
            ("grid", Some(Layout::Grid(g))) => assert_eq!((g.out_width, g.out_height), want),
            (mode, other) => panic!("{case}: expected {mode}, rendered {other:?}"),
        }
        let (jw, jh, components, sampling) = frame_header(&jpeg).expect("a JPEG frame header");
        assert_eq!(((jw, jh), components, sampling), (want, 3, 0x22), "{case}");
        let img = compositor.compose(&frames, selected).unwrap().unwrap();
        assert_eq!(
            (img.width, img.height, img.pixels.len()),
            (want.0, want.1, want.0 * want.1 * 3)
        );
        rendered += 1;
    }
    assert!(rendered >= 38, "only {rendered} cases rendered");
}
