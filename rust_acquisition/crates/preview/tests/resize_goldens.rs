//! `resize_linear` against `cv2.resize` (bit-exact):
//! `fixtures/preview/resize_cases.json`.

mod common;

use common::{cases, read, sha256_hex, splitmix_bytes, string, uint};
use preview::resize::{resize_linear, PackedBgr, ResizeScratch};

#[test]
fn resize_is_bit_exact_with_cv2() {
    let mut scratch = ResizeScratch::new();
    let (mut stored, mut generated) = (0, 0);
    for case in cases("resize_cases.json") {
        let id = string(&case, "id");
        let (sw, sh) = (uint(&case, "src_width"), uint(&case, "src_height"));
        let (dw, dh) = (uint(&case, "dst_width"), uint(&case, "dst_height"));
        let src = match case["src"].as_str() {
            Some(rel) => read(rel),
            None => {
                if cfg!(debug_assertions) && sw * sh > 1024 * 768 {
                    continue; // 3 MP cases run in release builds only
                }
                let seed = u64::from_str_radix(string(&case, "src_seed"), 16).unwrap();
                let bytes = splitmix_bytes(seed, sw * sh * 3);
                assert_eq!(
                    sha256_hex(&bytes),
                    string(&case, "src_sha256"),
                    "{id}: generated source"
                );
                bytes
            }
        };
        assert_eq!(src.len(), sw * sh * 3, "{id}");
        // Resize into a padded destination to prove the stride is honoured.
        let stride = dw * 3 + 7;
        let mut dst = vec![0xA5u8; dh * stride];
        let view = PackedBgr::new(&src, sw, sh, sw * 3).unwrap();
        resize_linear(&view, &mut dst, dw, dh, stride, &mut scratch);
        let mut packed = Vec::with_capacity(dw * dh * 3);
        for row in dst.chunks(stride) {
            packed.extend_from_slice(&row[..dw * 3]);
            assert!(
                row[dw * 3..].iter().all(|&b| b == 0xA5),
                "{id}: padding written"
            );
        }
        if let Some(rel) = case["dst"].as_str() {
            let want = read(rel);
            if packed != want {
                let at = packed.iter().zip(&want).position(|(a, b)| a != b).unwrap();
                let worst = packed
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap();
                panic!(
                    "{id}: first difference at byte {at} (pixel {}, row {}): got {}, cv2 {}; max |diff| {worst}",
                    at / 3 % dw,
                    at / 3 / dw,
                    packed[at],
                    want[at]
                );
            }
            stored += 1;
        } else {
            generated += 1;
        }
        assert_eq!(sha256_hex(&packed), string(&case, "dst_sha256"), "{id}");
    }
    assert!(stored >= 14, "only {stored} stored cases ran");
    assert!(
        generated >= if cfg!(debug_assertions) { 2 } else { 4 },
        "only {generated} generated cases ran"
    );
}
