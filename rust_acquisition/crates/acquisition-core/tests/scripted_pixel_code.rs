//! The pixel code of `ScriptedSpin` against the Python oracle (WP20).
//!
//! The constants below were computed with the oracle's own code
//! (`rust_acquisition/oracle/pixel_code.py` and `fake_pyspin`'s frame
//! renderer), not with the Rust implementation:
//!
//! ```text
//! cd rust_acquisition/oracle && python3 -c "
//! import pixel_code; print(hex(pixel_code.encode_word('24000001', 1)))"
//! ```
//!
//! and, for the frames, the SHA-256 of `fake_pyspin`'s rendered array
//! (`level = 64 + (frame_id * 7) % 64`, then `pixel_code.stamp` on
//! single-channel 8-bit frames).

use serde_json::json;
use sha2::{Digest, Sha256};

use acquisition_core::scripted::{pixel_code, RigOptions, RigSpec, ScriptedRig};
use spin_api::simple_cam::SimpleCam;
use spin_api::{Discover, GrabTimeout, ImageOps, NodeValue, RawCamera, SimpleCamOps, SpinApi, StreamOps};

/// `(serial, frame_id, pixel_code.encode_word(serial, frame_id))`.
const WORDS: [(&str, i64, u64); 7] = [
    ("24000001", 1, 0x016e_3601_0000_0127),
    ("4294967295", 16_777_215, 0xffff_ffff_ffff_ff0c),
    ("TF47", 77, 0x12ab_e063_0000_4d39),
    ("0", 5, 0x0000_0000_0000_051b),
    ("24000002", -3, 0x016e_3602_ffff_fd1b),
    ("4294967296", 9, 0xc2c2_99f1_0000_094a),
    ("", 2, 0x0000_0000_0000_020e),
];

#[test]
fn words_equal_the_python_oracle() {
    for (serial, frame_id, word) in WORDS {
        assert_eq!(pixel_code::encode_word(serial, frame_id), word, "encode_word({serial:?}, {frame_id})");
        let code = pixel_code::decode_word(word).expect("an oracle word decodes");
        assert_eq!(code.serial_code, pixel_code::serial_code(serial));
        assert_eq!(u64::from(code.frame_id), (frame_id as u64) & pixel_code::FRAME_ID_MASK);
        assert_eq!(u64::from(code.serial_code), word >> 32);
    }
    // Numeric serials are their value; others are hashed (oracle values).
    assert_eq!(pixel_code::serial_code("24000001"), 24_000_001);
    assert_eq!(pixel_code::serial_code("TF47"), 313_253_987);
    assert_eq!(pixel_code::serial_code("4294967296"), 3_267_533_297);
}

#[test]
fn a_single_bit_error_is_rejected() {
    for (_, _, word) in WORDS {
        for bit in 0..64 {
            assert_eq!(pixel_code::decode_word(word ^ (1 << bit)), None, "bit {bit} of {word:#x}");
        }
    }
}

struct Frame {
    serial: &'static str,
    frame_id: i64,
    width: i64,
    height: i64,
    format: &'static str,
    bytes: usize,
    sha256: &'static str,
}

/// Frames as `fake_pyspin` renders them (oracle SHA-256 of the array bytes).
const FRAMES: [Frame; 6] = [
    Frame {
        serial: "24000001",
        frame_id: 1,
        width: 128,
        height: 96,
        format: "BayerRG8",
        bytes: 12288,
        sha256: "b15e7590c93b797809b7dbf70acba9cb65dc3eef9b046ce9c298a49a173fb338",
    },
    Frame {
        serial: "24000002",
        frame_id: 300,
        width: 128,
        height: 96,
        format: "Mono8",
        bytes: 12288,
        sha256: "9e8a0d684427137b858d11656b3a5dc48b8ecc022ef8b2149cd8b8e6eedbadcc",
    },
    Frame {
        serial: "TF47",
        frame_id: 0,
        width: 64,
        height: 64,
        format: "BayerRG8",
        bytes: 4096,
        sha256: "9f73abcc0e56d724403e1e99c6aa21eb9b27de100d6fa36c288f85d98bf0ddfc",
    },
    // Smaller than the code block: no code.
    Frame {
        serial: "24000001",
        frame_id: 5,
        width: 48,
        height: 32,
        format: "BayerRG8",
        bytes: 1536,
        sha256: "cb3b10e28d2ecb93099a581627060f366611dc540eb31abe6c45b4f76d2dcdef",
    },
    // 16-bit and three-channel frames carry no code.
    Frame {
        serial: "24000001",
        frame_id: 7,
        width: 128,
        height: 96,
        format: "BayerRG16",
        bytes: 24576,
        sha256: "9ee09b362beb94cc895a3946d604c93fafaae122517034b015a5ac752da8a3a9",
    },
    Frame {
        serial: "24000001",
        frame_id: 9,
        width: 128,
        height: 96,
        format: "RGB8Packed",
        bytes: 36864,
        sha256: "72bf0e938f36ebdb5e72ce780bbcd98b4c7c0625fbb71b708a831a4b99a88081",
    },
];

#[test]
fn frames_from_the_stream_equal_fake_pyspin_renders() {
    for frame in &FRAMES {
        let what = format!("{} frame {} {}x{} {}", frame.serial, frame.frame_id, frame.width, frame.height, frame.format);
        let spec = RigSpec::from_json(&json!({
            "cameras": [{
                "serial": frame.serial,
                "sensor": {"width": 128, "height": 96},
                "first_frame_id": frame.frame_id,
                // The policy never lets the pixel format be written: it is rig state.
                "pixel_format": frame.format,
            }],
        }))
        .expect("rig");
        let rig = ScriptedRig::with_options(&spec, &RigOptions::unpaced()).expect("rig");
        let system = rig.system();
        let raw = system.camera_by_serial(Discover::system(true, true), frame.serial).expect("discovery").expect("present");
        let mut cam = SimpleCam::new(raw);
        cam.init().expect("init");
        assert_eq!(cam.get("PixelFormat"), Ok(NodeValue::Str(frame.format.to_owned())));
        assert!(cam.set("PixelFormat", NodeValue::Str("Mono8".to_owned())).is_err(), "policy: never written");
        cam.set("Width", NodeValue::Int(frame.width)).expect("Width");
        cam.set("Height", NodeValue::Int(frame.height)).expect("Height");
        cam.start().expect("start");
        let mut stream = cam.raw().expect("handle").stream().expect("stream");
        let image = stream.next_image(GrabTimeout::After(std::time::Duration::from_secs(10))).expect("frame");
        assert_eq!(image.frame_id().unwrap() as i64, frame.frame_id, "{what}");
        assert_eq!(i64::from(image.width().unwrap()), frame.width);
        assert_eq!(i64::from(image.height().unwrap()), frame.height);
        let data = image.data().expect("data");
        assert_eq!(data.len(), frame.bytes, "{what}: byte count");
        assert_eq!(hex::encode(Sha256::digest(data)), frame.sha256, "{what}: content");

        let (width, height) = (frame.width as usize, frame.height as usize);
        let coded = frame.bytes == width * height && width >= pixel_code::BLOCK && height >= pixel_code::BLOCK;
        if coded {
            let code = pixel_code::decode(data, width, height, width, 1).expect("code");
            assert_eq!(code.serial_code, pixel_code::serial_code(frame.serial), "{what}");
            assert_eq!(i64::from(code.frame_id), frame.frame_id, "{what}");
            assert!(!pixel_code::is_placeholder(data, width, height, width, 1));
        } else if frame.bytes == width * height {
            assert_eq!(pixel_code::decode(data, width, height, width, 1), None, "{what}");
        }
        image.release().expect("release");
        drop(stream);
        cam.stop().expect("stop");
        cam.close().expect("close");
        drop(cam);
        system.release_instance().expect("release");
        assert!(rig.handle_balance().is_zero(), "{what}: {:?}", rig.handle_balance());
    }
}

#[test]
fn stamp_and_decode_round_trip_with_stride_and_channels() {
    let (width, height, stride) = (80, 72, 96);
    let mut data = vec![100u8; stride * height];
    assert!(pixel_code::stamp(&mut data, width, height, stride, "24000003", 123_456));
    let code = pixel_code::decode(&data, width, height, stride, 1).expect("code");
    assert_eq!((code.serial_code, code.frame_id), (24_000_003, 123_456));
    // Bytes outside the block are untouched.
    assert!(data[pixel_code::BLOCK..stride].iter().all(|&b| b == 100));
    assert!(data[stride * pixel_code::BLOCK..].iter().all(|&b| b == 100));
    // Every cell is LOW or HIGH.
    for row in 0..pixel_code::BLOCK {
        for col in 0..pixel_code::BLOCK {
            let value = data[row * stride + col];
            assert!(value == pixel_code::LOW || value == pixel_code::HIGH);
        }
    }
    // A black placeholder frame has no code and is recognised.
    let black = vec![0u8; stride * height];
    assert_eq!(pixel_code::decode(&black, width, height, stride, 1), None);
    assert!(pixel_code::is_placeholder(&black, width, height, stride, 1));
    // Too small to hold the block.
    let mut small = vec![0u8; 63 * 64];
    assert!(!pixel_code::stamp(&mut small, 63, 64, 63, "1", 1));
}
