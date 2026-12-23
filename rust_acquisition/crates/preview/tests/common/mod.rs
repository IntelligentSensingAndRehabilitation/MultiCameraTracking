//! Shared helpers of the `preview` golden tests: fixture access, the
//! deterministic content of `oracle/gen_preview.py` (ported exactly), SHA-256,
//! JPEG decoding and the two image metrics of plan §7.10.

#![allow(dead_code)]

use std::path::PathBuf;

use encoder::sink::RawPixelFormat;
use serde_json::Value;

/// `rust_acquisition/fixtures/preview/`.
pub fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/preview")
}

/// Read a fixture file by its path relative to the fixture directory.
pub fn read(rel: &str) -> Vec<u8> {
    let path = fixture_dir().join(rel);
    std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()))
}

/// Parse a JSON fixture.
pub fn json(rel: &str) -> Value {
    serde_json::from_slice(&read(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// The `cases` array of a JSON fixture.
pub fn cases(rel: &str) -> Vec<Value> {
    json(rel)["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("{rel}: no cases"))
        .clone()
}

/// A required unsigned integer field.
pub fn uint(v: &Value, key: &str) -> usize {
    v[key]
        .as_u64()
        .unwrap_or_else(|| panic!("field {key} missing in {v}")) as usize
}

/// A required string field.
pub fn string<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("field {key} missing in {v}"))
}

/// A `[x0, y0, x1, y1]` field.
pub fn rect(v: &Value, key: &str) -> [usize; 4] {
    let a = v[key]
        .as_array()
        .unwrap_or_else(|| panic!("field {key} missing in {v}"));
    [0, 1, 2, 3].map(|i| a[i].as_u64().unwrap() as usize)
}

/// A tolerance pair of `MANIFEST.json`.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub mae_max: f64,
    pub ssim_min: f64,
}

/// `MANIFEST.json` `tolerances.<name>`.
pub fn tolerance(name: &str) -> Tolerance {
    let m = json("MANIFEST.json");
    let t = &m["tolerances"][name];
    Tolerance {
        mae_max: t["mae_max"]
            .as_f64()
            .unwrap_or_else(|| panic!("no tolerance {name}")),
        ssim_min: t["ssim_min"].as_f64().unwrap(),
    }
}

// --- SHA-256 (FIPS 180-4), so fixtures can be compared by digest ---------------------

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_block(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

/// Lower-case hex SHA-256 of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let (blocks, rest) = data.as_chunks::<64>();
    for block in blocks {
        sha256_block(&mut state, block);
    }
    let mut tail = rest.to_vec();
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in tail.as_chunks::<64>().0 {
        sha256_block(&mut state, block);
    }
    state.iter().map(|w| format!("{w:08x}")).collect()
}

// --- deterministic content (gen_preview.py) --------------------------------------------

/// `splitmix_bytes(seed, n)`.
pub fn splitmix_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n + 8);
    let mut k = 1u64;
    while out.len() < n {
        let mut z = seed.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.extend_from_slice(&z.to_le_bytes());
        k += 1;
    }
    out.truncate(n);
    out
}

/// `red_patch_rect(w, h)`: `[x0, y0, x1, y1)`.
pub fn red_patch_rect(w: usize, h: usize) -> [usize; 4] {
    let (x0, y0) = (w / 8, h * 5 / 8);
    [x0, y0, x0 + w / 6, y0 + h / 6]
}

/// `scene(k, w, h, pixel_format)`: the raw frame of synthetic camera `k`.
pub fn scene(k: usize, w: usize, h: usize, format: RawPixelFormat) -> Vec<u8> {
    let (wi, hi, ki) = (w as i64, h as i64, k as i64);
    let (cx, cy, rad) = (wi * (3 + ki % 4) / 8, hi / 2, hi / 5);
    let [px0, py0, px1, py1] = red_patch_rect(w, h).map(|v| v as i64);
    let mut raw = Vec::with_capacity(w * h);
    for y in 0..hi {
        for x in 0..wi {
            let mut r = 40 + x * 150 / wi + 8 * (ki % 5);
            let mut g = 50 + y * 140 / hi;
            let mut b = 60 + (x + y) * 120 / (wi + hi);
            if y < hi / 6 && x >= wi / 2 {
                g += (x % 32 - 16).abs() * 4 - 32;
            }
            if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= rad * rad {
                (r, g, b) = (40, 180, 200);
            }
            if x >= px0 && x < px1 && y >= py0 && y < py1 {
                (r, g, b) = (230, 25, 20);
            }
            let (even_y, even_x) = (y % 2 == 0, x % 2 == 0);
            let value = match format {
                RawPixelFormat::BayerRG8 => match (even_y, even_x) {
                    (true, true) => r,
                    (false, false) => b,
                    _ => g,
                },
                RawPixelFormat::BayerBG8 => match (even_y, even_x) {
                    (true, true) => b,
                    (false, false) => r,
                    _ => g,
                },
                RawPixelFormat::Mono8 => (r + 2 * g + b) >> 2,
            };
            let hashed =
                ((x * 73_856_093) ^ (y * 19_349_663) ^ ((ki + 1) * 83_492_791)) & 0xFFFF_FFFF;
            let noise = ((hashed >> 8) % 7) - 3;
            raw.push((value + noise).clamp(0, 255) as u8);
        }
    }
    raw
}

/// `label_background(w, h)`.
pub fn label_background(w: usize, h: usize) -> Vec<u8> {
    let mut img = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            img.extend_from_slice(&[((5 * x + 3 * y) & 255) as u8, ((x ^ y) & 255) as u8, 96]);
        }
    }
    img
}

// --- images and metrics -------------------------------------------------------------

/// A decoded image, packed RGB.
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    /// Decode a JPEG (the same decoder is used for both sides of a comparison).
    pub fn decode_jpeg(jpeg: &[u8]) -> Self {
        let img = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
            .expect("JPEG decodes")
            .into_rgb8();
        Self {
            width: img.width() as usize,
            height: img.height() as usize,
            data: img.into_raw(),
        }
    }

    /// The sub-image `[x0, y0, x1, y1)`, clipped to the image.
    pub fn crop(&self, r: [usize; 4]) -> Rgb {
        let (x0, y0) = (r[0].min(self.width), r[1].min(self.height));
        let (x1, y1) = (r[2].min(self.width).max(x0), r[3].min(self.height).max(y0));
        let mut data = Vec::with_capacity((x1 - x0) * (y1 - y0) * 3);
        for y in y0..y1 {
            data.extend_from_slice(
                &self.data[(y * self.width + x0) * 3..(y * self.width + x1) * 3],
            );
        }
        Rgb {
            width: x1 - x0,
            height: y1 - y0,
            data,
        }
    }

    /// Mean of each channel `[r, g, b]`.
    pub fn mean(&self) -> [f64; 3] {
        let mut sum = [0u64; 3];
        for px in self.data.as_chunks::<3>().0 {
            for c in 0..3 {
                sum[c] += u64::from(px[c]);
            }
        }
        let n = (self.width * self.height).max(1) as f64;
        sum.map(|s| s as f64 / n)
    }

    fn luma(&self) -> Vec<f64> {
        self.data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                (299.0 * f64::from(p[0]) + 587.0 * f64::from(p[1]) + 114.0 * f64::from(p[2]))
                    / 1000.0
            })
            .collect()
    }
}

/// Mean absolute difference over all bytes.
pub fn mae(a: &Rgb, b: &Rgb) -> f64 {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "MAE needs equal sizes"
    );
    let sum: u64 = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / a.data.len().max(1) as f64
}

/// Mean SSIM of the luma over non-overlapping 8x8 blocks (the definition in
/// `MANIFEST.json` `tolerances.metric`).
pub fn ssim(a: &Rgb, b: &Rgb) -> f64 {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "SSIM needs equal sizes"
    );
    const N: usize = 8;
    let (ya, yb) = (a.luma(), b.luma());
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let (mut total, mut blocks) = (0.0, 0usize);
    for by in 0..a.height / N {
        for bx in 0..a.width / N {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for y in by * N..(by + 1) * N {
                for x in bx * N..(bx + 1) * N {
                    let (p, q) = (ya[y * a.width + x], yb[y * a.width + x]);
                    sa += p;
                    sb += q;
                    saa += p * p;
                    sbb += q * q;
                    sab += p * q;
                }
            }
            let n = (N * N) as f64;
            let (ma, mb) = (sa / n, sb / n);
            let (va, vb, cov) = (saa / n - ma * ma, sbb / n - mb * mb, sab / n - ma * mb);
            total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            blocks += 1;
        }
    }
    assert!(blocks > 0, "image smaller than one SSIM block");
    total / blocks as f64
}

/// Parse a `pixel_format` string of the fixtures.
pub fn pixel_format(name: &str) -> RawPixelFormat {
    RawPixelFormat::parse(name).unwrap_or_else(|| panic!("unknown pixel format {name}"))
}
