//! Shared support for the `spin-api` integration tests: repository paths, a
//! SHA-256 for the staleness checks (the crate has no hashing dependency), a
//! text-only parser for the quickSpin struct members of the `spinc` headers,
//! and [`fake`], a node-level test double of one camera.
//!
//! Each integration test is its own crate and uses a different part of this
//! module, hence the `dead_code` allowance.
#![allow(dead_code)]

pub mod fake;

use std::path::{Path, PathBuf};

use serde_json::Value;

/// `rust_acquisition/crates/spin-api`.
pub fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// `rust_acquisition`.
pub fn rust_root() -> PathBuf {
    crate_dir().join("../..").canonicalize().expect("the workspace root exists")
}

/// The repository root (the parent of `rust_acquisition`).
pub fn repo_root() -> PathBuf {
    rust_root().join("..").canonicalize().expect("the repository root exists")
}

/// `crates/spin-api/tests/golden`.
pub fn golden_dir() -> PathBuf {
    crate_dir().join("tests/golden")
}

/// Read a file as text, naming it on failure.
pub fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
}

/// Read and parse a JSON file.
pub fn read_json(path: &Path) -> Value {
    serde_json::from_str(&read(path))
        .unwrap_or_else(|e| panic!("{} is not valid JSON: {e}", path.display()))
}

/// Where the SDK's C headers live on a machine that has the SDK.
pub const SPINC_INCLUDE_DIR: &str = "/opt/spinnaker/include/spinc";

/// The five quickSpin structs: `(nodemap kind, header that declares the struct
/// or includes its definition, struct name)`. `QuickSpinC.h` holds the camera
/// struct through its `#include "QuickSpinDefsC.h"`.
pub const QUICKSPIN_STRUCTS: [(&str, &str, &str); 5] = [
    ("camera", "QuickSpinC.h", "quickSpin"),
    ("tl_device", "TransportLayerDeviceC.h", "quickSpinTLDevice"),
    ("tl_stream", "TransportLayerStreamC.h", "quickSpinTLStream"),
    ("iface_tl", "TransportLayerInterfaceC.h", "quickSpinTLInterface"),
    ("system_tl", "TransportLayerSystemC.h", "quickSpinTLSystem"),
];

/// The members of `typedef struct _<name> { quickSpin<Type>Node <Member>; ... }
/// <name>;` in a header text, as `(member, type)` in declaration order.
/// Text-only: no preprocessing, no SDK. `None` if the text has no such struct.
pub fn parse_quickspin_struct(text: &str, name: &str) -> Option<Vec<(String, String)>> {
    let opener = format!("typedef struct _{name}");
    let mut start = None;
    for (at, _) in text.match_indices(&opener) {
        // `_quickSpin` is a prefix of `_quickSpinTLDevice`: require a word boundary.
        let after = text[at + opener.len()..].chars().next();
        if after.is_some_and(|c| !(c.is_ascii_alphanumeric() || c == '_')) {
            start = Some(at + opener.len());
            break;
        }
    }
    let rest = &text[start?..];
    let open = rest.find('{')?;
    let close = rest.find('}')?;
    let tail = rest[close + 1..].trim_start();
    assert!(tail.starts_with(name), "struct _{name} does not end in `}} {name};`");
    let mut members = Vec::new();
    for statement in rest[open + 1..close].split(';') {
        // Drop comments, then expect `quickSpin<Type>Node <Member>`.
        let code: String = statement
            .lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join(" ");
        let mut words = code.split_whitespace();
        let (Some(ty), Some(member), None) = (words.next(), words.next(), words.next()) else {
            assert!(code.trim().is_empty(), "unexpected member declaration {code:?} in {name}");
            continue;
        };
        let ty = ty
            .strip_prefix("quickSpin")
            .and_then(|t| t.strip_suffix("Node"))
            .unwrap_or_else(|| panic!("unexpected member type {ty:?} in {name}"));
        members.push((member.to_owned(), ty.to_owned()));
    }
    Some(members)
}

/// Parse one quickSpin struct from the header `header` in `dir`, following the
/// header's local `#include "..."` lines when it does not define the struct
/// itself. Returns the members and the file that defines the struct.
pub fn quickspin_members(dir: &Path, header: &str, name: &str) -> (Vec<(String, String)>, String) {
    let text = read(&dir.join(header));
    if let Some(members) = parse_quickspin_struct(&text, name) {
        return (members, header.to_owned());
    }
    for line in text.lines() {
        let Some(included) = line.trim().strip_prefix("#include \"") else { continue };
        let included = included.trim_end_matches('"');
        let path = dir.join(included);
        if !path.is_file() {
            continue;
        }
        if let Some(members) = parse_quickspin_struct(&read(&path), name) {
            return (members, included.to_owned());
        }
    }
    panic!("struct {name} not found in {header} or the headers it includes");
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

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

/// The SHA-256 of `data` as lower-case hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (state, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *state = state.wrapping_add(value);
        }
    }
    h.iter().map(|word| format!("{word:08x}")).collect()
}

/// The SHA-256 of a file as lower-case hex.
pub fn sha256_file(path: &Path) -> String {
    let data =
        std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    sha256_hex(&data)
}
