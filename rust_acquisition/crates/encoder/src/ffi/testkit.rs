//! Test support for the libav writers: synthetic frames that carry the
//! oracle's `(serial, frame_id)` pixel code, and readers built on the `ffprobe` / `ffmpeg` command-line
//! tools, which are independent of the code under test.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

use crate::sink::{LaneSpec, RawPixelFormat};

/// The `(serial, frame_id)` pixel block code of plan §6.5 item 5, as defined
/// by `rust_acquisition/oracle/pixel_code.py`: a 64x64 block in the top-left
/// corner, 8x8 cells of 8x8 pixels, one bit per cell, MSB first, row-major.
/// Bits 63..32 are the serial code, 31..8 the frame id, 7..0 a CRC-8.
const BLOCK: usize = 64;
const CELLS: usize = 8;
const CELL: usize = BLOCK / CELLS;
const LOW: u8 = 48;
const HIGH: u8 = 208;

fn serial_code(serial: &str) -> u32 {
    serial.parse().expect("test serials are decimal and below 2^32")
}

fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
        }
    }
    crc
}

fn code_word(serial: &str, frame_id: u32) -> u64 {
    let upper = (u64::from(serial_code(serial)) << 24) | u64::from(frame_id & 0xFF_FFFF);
    (upper << 8) | u64::from(crc8(&upper.to_be_bytes()[1..]))
}

/// A raw sensor frame (`width * height` bytes, no padding) for `lane` with
/// moving content, a little noise, and `(lane.serial, frame_id)` as the pixel
/// block code. The code is uniform per cell in the raw data, so it survives
/// demosaicing (grey) and lossy encoding.
pub(crate) fn synth_frame(lane: &LaneSpec, frame_id: u16) -> Vec<u8> {
    let (width, height) = (lane.width as usize, lane.height as usize);
    assert!(width >= BLOCK && height >= BLOCK, "frame too small for the pixel code");
    let mut state = 0x9E37_79B9_u32 ^ u32::from(frame_id).wrapping_mul(0x85EB_CA6B);
    let mut noise = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 29) as u8 // 0..=7
    };
    let shift = usize::from(frame_id) * 3;
    let mut frame = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let base = ((x + shift) / 2 + y / 3) % 160;
            // Mono8 keeps the ramp; Bayer data gets a colour cast from the mosaic.
            let cast = match lane.pixel_format {
                RawPixelFormat::Mono8 => 0,
                RawPixelFormat::BayerRG8 | RawPixelFormat::BayerBG8 => 12 * ((x & 1) + (y & 1)),
            };
            frame[y * width + x] = (40 + base + cast) as u8 + noise();
        }
    }
    let word = code_word(&lane.serial, u32::from(frame_id));
    for cell in 0..CELLS * CELLS {
        let value = if word >> (63 - cell) & 1 == 1 { HIGH } else { LOW };
        let (cx, cy) = (cell % CELLS * CELL, cell / CELLS * CELL);
        for y in cy..cy + CELL {
            frame[y * width + cx..y * width + cx + CELL].fill(value);
        }
    }
    frame
}

/// Decode the pixel code from a decoded luma plane (limited range):
/// `(serial code, frame id)`, or `None` for a frame without a valid code,
/// which includes black placeholders.
pub(crate) fn read_code(luma: &[u8], width: usize) -> Option<(u32, u32)> {
    // The grey levels as limited-range luma, and the threshold between them.
    let to_luma = |level: u8| 16 + u32::from(level) * 219 / 255;
    let threshold = (to_luma(LOW) + to_luma(HIGH)) / 2;
    let mut word = 0u64;
    for cell in 0..CELLS * CELLS {
        let (cx, cy) = (cell % CELLS * CELL, cell / CELLS * CELL);
        let mut sum = 0u32;
        // The centre 4x4 pixels of the cell.
        for y in cy + 2..cy + 6 {
            for x in cx + 2..cx + 6 {
                sum += u32::from(luma[y * width + x]);
            }
        }
        word = word << 1 | u64::from(sum / 16 > threshold);
    }
    let (upper, crc) = (word >> 8, (word & 0xFF) as u8);
    if word == 0 || crc8(&upper.to_be_bytes()[1..]) != crc {
        return None;
    }
    Some(((upper >> 24) as u32, (upper & 0xFF_FFFF) as u32))
}

fn run(program: &str, args: &[&str], path: &Path) -> Vec<u8> {
    let output = Command::new(program)
        .args(args)
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {program}: {e}"));
    assert!(
        output.status.success(),
        "{program} failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// `ffprobe -show_format -show_streams -count_frames -show_frames` as JSON.
pub(crate) fn ffprobe(path: &Path) -> Value {
    let stdout = run(
        "ffprobe",
        &[
            "-v", "error", "-count_frames", "-show_format", "-show_streams", "-show_frames",
            "-of", "json",
        ],
        path,
    );
    serde_json::from_slice(&stdout).expect("ffprobe prints JSON")
}

/// Decode a file with the `ffmpeg` tool and return the luma plane of every
/// frame (`width * height` bytes each, limited range as coded).
pub(crate) fn decode_luma(path: &Path, width: usize, height: usize) -> Vec<Vec<u8>> {
    let command = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .output()
        .expect("cannot run ffmpeg");
    assert!(
        command.status.success(),
        "ffmpeg failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&command.stderr)
    );
    let frame_len = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
    assert_eq!(command.stdout.len() % frame_len, 0, "decoded size is whole frames");
    command.stdout.chunks(frame_len).map(|frame| frame[..width * height].to_vec()).collect()
}

/// Decode a file with the `ffmpeg` tool: every frame as `yuv420p`, all planes,
/// concatenated (for bit-exact comparisons of two files).
pub(crate) fn decode_yuv(path: &Path) -> Vec<u8> {
    let command = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .output()
        .expect("cannot run ffmpeg");
    assert!(command.status.success(), "ffmpeg failed on {}", path.display());
    command.stdout
}

/// The frame ids decoded from a file of `lane`, in order. Every frame must
/// carry a valid code with the lane's serial.
pub(crate) fn decode_ids(path: &Path, lane: &LaneSpec) -> Vec<u16> {
    decode_luma(path, lane.width as usize, lane.height as usize)
        .iter()
        .enumerate()
        .map(|(index, luma)| {
            let (serial, frame_id) = read_code(luma, lane.width as usize)
                .unwrap_or_else(|| panic!("{}: frame {index} has no pixel code", path.display()));
            assert_eq!(serial, serial_code(&lane.serial), "{}: frame {index}", path.display());
            u16::try_from(frame_id).expect("test frame ids fit 16 bits")
        })
        .collect()
}

/// The track's `DefaultDuration` in nanoseconds, read from the raw EBML.
pub(crate) fn default_duration_ns(path: &Path) -> Option<u64> {
    let bytes = std::fs::read(path).expect("readable file");
    let head = &bytes[..bytes.len().min(1 << 16)];
    let at = head.windows(3).position(|w| w == [0x23, 0xE3, 0x83])?;
    let size = usize::from(*head.get(at + 3)? & 0x7F);
    let value = head.get(at + 4..at + 4 + size)?;
    Some(value.iter().fold(0u64, |acc, byte| acc << 8 | u64::from(*byte)))
}

/// `true` if the file contains a `Cues` element.
pub(crate) fn has_cues(path: &Path) -> bool {
    let bytes = std::fs::read(path).expect("readable file");
    bytes.windows(4).any(|w| w == [0x1C, 0x53, 0xBB, 0x6B])
}

/// The `MCT_*` format tags of an ffprobe result (name, value), sorted.
pub(crate) fn mct_tags(probe: &Value) -> Vec<(String, String)> {
    let mut tags: Vec<(String, String)> = probe["format"]["tags"]
        .as_object()
        .map(|tags| {
            tags.iter()
                .filter(|(key, _)| key.to_uppercase().starts_with("MCT_"))
                .map(|(key, value)| (key.to_uppercase(), value.as_str().unwrap_or_default().to_owned()))
                .collect()
        })
        .unwrap_or_default();
    tags.sort();
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIXEL_CODE_24000001_1: u64 = 103_079_219_398_967_591;
    const PIXEL_CODE_21210001_0: u64 = 91_096_260_643_127_495;

    /// The word layout of `oracle/pixel_code.py`, checked on values computed
    /// with that module: `encode_word("24000001", 1)` and
    /// `encode_word("21210001", 0)`.
    #[test]
    fn code_word_matches_the_oracle_definition() {
        assert_eq!(code_word("24000001", 1), PIXEL_CODE_24000001_1);
        assert_eq!(code_word("21210001", 0), PIXEL_CODE_21210001_0);
    }

    #[test]
    fn code_round_trips_through_limited_range_luma() {
        let lane = LaneSpec {
            serial: "21210001".to_owned(),
            width: 96,
            height: 64,
            pixel_format: RawPixelFormat::Mono8,
            fps: 30.0,
        };
        for frame_id in [0u16, 1, 255, 4660, u16::MAX] {
            let raw = synth_frame(&lane, frame_id);
            let luma: Vec<u8> = raw.iter().map(|&v| (16 + u32::from(v) * 219 / 255) as u8).collect();
            assert_eq!(read_code(&luma, 96), Some((21_210_001, u32::from(frame_id))));
        }
        assert_eq!(read_code(&vec![16u8; 96 * 64], 96), None, "a black frame has no code");
    }
}
