//! The serial label against Python's `draw_serial_label` run on OpenCV 4.x
//! (bit-exact): `fixtures/preview/label_cases.json`.

mod common;

use common::{cases, label_background, read, rect, sha256_hex, string, uint};
use preview::hershey::{draw_serial_label, LabelStyle};

#[test]
fn label_is_bit_exact_with_cv2_put_text() {
    let all = cases("label_cases.json");
    assert!(all.len() >= 18);
    let mut thicknesses = std::collections::BTreeSet::new();
    for case in &all {
        let id = string(case, "id");
        let (w, h) = (uint(case, "width"), uint(case, "height"));
        let serial = string(case, "serial");
        let background = label_background(w, h);
        let mut img = background.clone();
        draw_serial_label(&mut img, w, h, w * 3, serial);
        thicknesses.insert(LabelStyle::for_width(w).thickness);

        // The label region, byte for byte.
        let [cx0, cy0, cx1, cy1] = rect(case, "crop");
        let mut crop = Vec::with_capacity((cx1 - cx0) * (cy1 - cy0) * 3);
        for y in cy0..cy1 {
            crop.extend_from_slice(&img[(y * w + cx0) * 3..(y * w + cx1) * 3]);
        }
        if let Some(rel) = case["crop_file"].as_str() {
            let want = read(rel);
            assert_eq!(want.len(), crop.len(), "{id}: crop size");
            let diffs: Vec<usize> = (0..crop.len()).filter(|&i| crop[i] != want[i]).collect();
            if let Some(&at) = diffs.first() {
                let worst = diffs
                    .iter()
                    .map(|&i| crop[i].abs_diff(want[i]))
                    .max()
                    .unwrap();
                let (px, cw) = (at / 3, cx1 - cx0);
                panic!(
                    "{id} ({serial:?}): {} of {} bytes differ, max |diff| {worst}; first at ({}, {}) channel {}: got {}, cv2 {}",
                    diffs.len(),
                    crop.len(),
                    cx0 + px % cw,
                    cy0 + px / cw,
                    at % 3,
                    crop[at],
                    want[at]
                );
            }
        }
        assert_eq!(
            sha256_hex(&crop),
            string(case, "crop_sha256"),
            "{id}: label region"
        );
        // The whole image: nothing outside the region changed.
        assert_eq!(
            sha256_hex(&img),
            string(case, "image_sha256"),
            "{id}: whole image"
        );

        // The pixels the label touched are the ones the oracle touched, and
        // LabelStyle::bounds contains them.
        let [tx0, ty0, tx1, ty1] = rect(case, "touched");
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for y in 0..h {
            for x in 0..w {
                if img[(y * w + x) * 3..][..3] != background[(y * w + x) * 3..][..3] {
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                }
            }
        }
        assert_eq!([x0, y0, x1, y1], [tx0, ty0, tx1, ty1], "{id}: touched box");
        let b = LabelStyle::for_width(w).bounds(serial.as_bytes());
        assert!(
            b.0 <= tx0 as i64 && b.1 <= ty0 as i64 && b.2 >= tx1 as i64 && b.3 >= ty1 as i64,
            "{id}: bounds {b:?} do not contain the touched box {:?}",
            [tx0, ty0, tx1, ty1]
        );
    }
    // Thin (LineAA only) and thick (filled quads and joints) strokes are covered.
    assert!(thicknesses.contains(&1) && thicknesses.contains(&2) && thicknesses.contains(&3));
    assert!(thicknesses.iter().any(|&t| t >= 6), "{thicknesses:?}");
}
