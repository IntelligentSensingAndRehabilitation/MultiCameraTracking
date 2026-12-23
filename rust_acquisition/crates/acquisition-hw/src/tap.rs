//! `rs_engine encode-tap`: the offline Rust path of H6
//! (`harness/run_diff.py: DEFAULT_TAP_CMD`). No camera, no SDK, no gate.
//!
//! Input: `--raw`, an `.npy` of `(N, H, W) uint8` raw frames. Output:
//!
//! * `--bgr-dump`, an `.npy` of what the encoder is fed before the colour
//!   conversion: `(N, H, W, 3)` B, G, R from the bilinear demosaic for the
//!   Bayer formats, `(N, H, W)` unchanged for `Mono8` (the shapes
//!   `tools/equiv/video_equiv.py: check_bgr` reads);
//! * `--out`, an MKV of the same frames through the production encoder lane
//!   (the sink factory the engine records with), on the CPU encoder.

use std::path::{Path, PathBuf};

use encoder::capacity::{LaneAssignment, LaneEncoder};
use encoder::debayer::{cv_bilinear, BayerPattern};
use encoder::sink::{
    Codec, LaneSpec, RawFrame, RawPixelFormat, SegTag, SegmentRef, SinkFactory, TrialEnd,
};

/// The arguments of `encode-tap`.
#[derive(Debug, Clone, PartialEq)]
pub struct TapArgs {
    /// `--raw`.
    pub raw: PathBuf,
    /// `--pixel-format`.
    pub pixel_format: String,
    /// `--fps`.
    pub fps: f64,
    /// `--codec`.
    pub codec: Codec,
    /// `--bgr-dump`.
    pub bgr_dump: PathBuf,
    /// `--out`.
    pub out: PathBuf,
}

/// What `encode-tap` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapSummary {
    /// Frames read.
    pub frames: usize,
    /// Frame width.
    pub width: usize,
    /// Frame height.
    pub height: usize,
    /// Frames the encoder wrote to `--out`.
    pub frames_written: u64,
}

/// A `uint8` array in NumPy's `.npy` format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpyU8 {
    /// The dimensions.
    pub shape: Vec<usize>,
    /// The elements in C order.
    pub data: Vec<u8>,
}

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

impl NpyU8 {
    /// Parse an `.npy` file (format 1.0, 2.0 or 3.0; `|u1`, C order).
    ///
    /// # Errors
    ///
    /// What is wrong with the file, as text.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
            return Err("not an .npy file".to_owned());
        }
        let (header_len, start): (usize, usize) = match bytes[6] {
            1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
            2 | 3 if bytes.len() >= 12 => {
                (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
            }
            major => return Err(format!("unsupported .npy format version {major}")),
        };
        let end = start.checked_add(header_len).filter(|end| *end <= bytes.len());
        let Some(end) = end else { return Err("truncated .npy header".to_owned()) };
        let header = String::from_utf8_lossy(&bytes[start..end]).into_owned();
        let field = |key: &str| -> Option<&str> {
            let at = header.find(&format!("'{key}'"))?;
            Some(header[at + key.len() + 2..].trim_start().strip_prefix(':')?.trim_start())
        };
        let descr = field("descr").ok_or("no descr in the .npy header")?;
        if !(descr.starts_with("'|u1'") || descr.starts_with("'u1'") || descr.starts_with("'<u1'")) {
            return Err(format!("the array is not uint8 (descr {})", descr.split(',').next().unwrap_or("")));
        }
        if !field("fortran_order").ok_or("no fortran_order in the .npy header")?.starts_with("False") {
            return Err("the array is in Fortran order".to_owned());
        }
        let shape_text = field("shape")
            .and_then(|text| text.strip_prefix('('))
            .and_then(|text| text.split(')').next())
            .ok_or("no shape in the .npy header")?;
        let shape = shape_text
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(|part| part.parse::<usize>().map_err(|_| format!("bad dimension {part:?}")))
            .collect::<Result<Vec<_>, _>>()?;
        let count = shape.iter().try_fold(1_usize, |n, d| n.checked_mul(*d)).ok_or("the shape overflows")?;
        let data = &bytes[end..];
        if data.len() != count {
            return Err(format!("shape {shape:?} needs {count} bytes, the file holds {}", data.len()));
        }
        Ok(Self { shape, data: data.to_vec() })
    }

    /// The `.npy` bytes (format 1.0, header padded to 64 bytes as NumPy does).
    pub fn to_bytes(&self) -> Vec<u8> {
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        let shape = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
        let mut header = format!("{{'descr': '|u1', 'fortran_order': False, 'shape': {shape}, }}");
        let unpadded = 10 + header.len() + 1;
        header.push_str(&" ".repeat((64 - unpadded % 64) % 64));
        header.push('\n');
        let mut out = Vec::with_capacity(10 + header.len() + self.data.len());
        out.extend_from_slice(NPY_MAGIC);
        out.extend_from_slice(&[1, 0]);
        // A 1.0 header is at most 65535 bytes; this one is under 200.
        out.extend_from_slice(&u16::try_from(header.len()).unwrap_or(u16::MAX).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.data);
        out
    }
}

/// The pre-encode dump of `raw` (`(N, H, W)`): see the module docs.
///
/// # Errors
///
/// A shape other than `(N, H, W)`, or a demosaic error.
pub fn pre_encode_dump(raw: &NpyU8, format: RawPixelFormat) -> Result<NpyU8, String> {
    let [frames, height, width] = raw.shape[..] else {
        return Err(format!("--raw must have shape (N, H, W), not {:?}", raw.shape));
    };
    let Some(pattern) = BayerPattern::from_pixel_format(format) else {
        return Ok(raw.clone());
    };
    let frame_len = width * height;
    let mut data = vec![0_u8; frames * frame_len * 3];
    if frame_len > 0 {
        for (source, target) in raw.data.chunks_exact(frame_len).zip(data.chunks_exact_mut(frame_len * 3)) {
            cv_bilinear(source, width, width, height, pattern, target).map_err(|e| e.to_string())?;
        }
    }
    Ok(NpyU8 { shape: vec![frames, height, width, 3], data })
}

fn io(path: &Path, error: &std::io::Error) -> String {
    format!("{}: {error}", path.display())
}

/// Run `encode-tap`. `sinks` opens the encoder lane; `None` (a build without
/// FFmpeg) writes the dump and then fails.
///
/// # Errors
///
/// What failed, as one line.
pub fn encode_tap(args: &TapArgs, sinks: Option<&dyn SinkFactory>) -> Result<TapSummary, String> {
    let format = RawPixelFormat::parse(&args.pixel_format)
        .ok_or_else(|| format!("unsupported pixel format {:?}", args.pixel_format))?;
    let bytes = std::fs::read(&args.raw).map_err(|e| io(&args.raw, &e))?;
    let raw = NpyU8::parse(&bytes).map_err(|e| format!("{}: {e}", args.raw.display()))?;
    let dump = pre_encode_dump(&raw, format)?;
    let (frames, height, width) = (raw.shape[0], raw.shape[1], raw.shape[2]);
    std::fs::write(&args.bgr_dump, dump.to_bytes()).map_err(|e| io(&args.bgr_dump, &e))?;

    let Some(sinks) = sinks else {
        return Err("the MKV needs a build with the ffmpeg-nvenc feature (the BGR dump was written)".to_owned());
    };
    let dims = |n: usize| u32::try_from(n).map_err(|_| format!("dimension {n} is too large"));
    let serial = "tap".to_owned();
    let spec = LaneSpec {
        serial: serial.clone(),
        width: dims(width)?,
        height: dims(height)?,
        pixel_format: format,
        fps: args.fps,
    };
    let assignment = LaneAssignment { serial, encoder: LaneEncoder::Cpu, codec: args.codec };
    let directory = args.out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let base = directory.join(format!(".encode_tap_{}", std::process::id()));
    let segment = SegmentRef { tag: SegTag(0), base_filename: &base };
    let mut sink = sinks.open_lane(&spec, &assignment).map_err(|e| format!("open the encoder: {e}"))?;
    sink.begin_trial().map_err(|e| format!("begin: {e}"))?;
    let stride = spec.width;
    if width * height > 0 {
        for frame in raw.data.chunks_exact(width * height) {
            sink.push_frame(segment, RawFrame { data: frame, stride }).map_err(|e| format!("encode: {e}"))?;
        }
    }
    let summary = sink.end_trial(TrialEnd::Eos).map_err(|e| format!("finish: {e}"))?;
    drop(sink);
    let [file] = &summary.files[..] else {
        return Err(format!("the encoder wrote {} files, expected one", summary.files.len()));
    };
    std::fs::rename(file, &args.out).map_err(|e| io(&args.out, &e))?;
    if summary.frames_written != frames as u64 {
        return Err(format!("the encoder wrote {} of {frames} frames", summary.frames_written));
    }
    Ok(TapSummary { frames, width, height, frames_written: summary.frames_written })
}

#[cfg(test)]
mod tests {
    use super::*;
    use encoder::sink::{EncoderSink, LaneSummary, SinkError};

    /// Writes the raw bytes it is given to `{base}.{serial}.mkv`.
    struct CopySink {
        spec: LaneSpec,
        bytes: Vec<u8>,
        frames: u64,
        path: Option<PathBuf>,
    }

    impl EncoderSink for CopySink {
        fn lane(&self) -> &LaneSpec {
            &self.spec
        }
        fn begin_trial(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
        fn push_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
            self.path = Some(PathBuf::from(format!(
                "{}.{}.mkv",
                segment.base_filename.display(),
                self.spec.serial
            )));
            self.bytes.extend_from_slice(frame.data);
            self.frames += 1;
            Ok(())
        }
        fn push_placeholders(&mut self, _segment: SegmentRef<'_>, _count: u32) -> Result<(), SinkError> {
            Ok(())
        }
        fn end_trial(&mut self, _end: TrialEnd) -> Result<LaneSummary, SinkError> {
            let files: Vec<PathBuf> = self.path.take().into_iter().collect();
            for file in &files {
                std::fs::write(file, &self.bytes).unwrap();
            }
            Ok(LaneSummary { frames_pushed: self.frames, frames_written: self.frames, files, truncated: false })
        }
    }

    struct CopySinks;

    impl SinkFactory for CopySinks {
        fn open_lane(
            &self,
            spec: &LaneSpec,
            assignment: &LaneAssignment,
        ) -> Result<Box<dyn EncoderSink>, SinkError> {
            assert_eq!(assignment.encoder, LaneEncoder::Cpu);
            Ok(Box::new(CopySink { spec: spec.clone(), bytes: Vec::new(), frames: 0, path: None }))
        }
    }

    fn replaced(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        let at = bytes.windows(from.len()).position(|w| w == from).expect("the pattern is present");
        let mut out = bytes.to_vec();
        out[at..at + from.len()].copy_from_slice(to);
        out
    }

    #[test]
    fn npy_round_trips_and_reads_what_numpy_writes() {
        let array = NpyU8 { shape: vec![2, 3, 4], data: (0..24).collect() };
        let bytes = array.to_bytes();
        assert_eq!(bytes.len() % 64, 24, "the data starts on a 64-byte boundary");
        assert_eq!(NpyU8::parse(&bytes).unwrap(), array);
        // python3 -c "import numpy as np, sys; np.save(sys.stdout.buffer, np.arange(6, dtype=np.uint8).reshape(2, 3))"
        let mut numpy = b"\x93NUMPY\x01\x00\x76\x00{'descr': '|u1', 'fortran_order': False, 'shape': (2, 3), }".to_vec();
        numpy.resize(10 + 0x76 - 1, b' ');
        numpy.push(b'\n');
        numpy.extend_from_slice(&[0, 1, 2, 3, 4, 5]);
        assert_eq!(NpyU8::parse(&numpy).unwrap(), NpyU8 { shape: vec![2, 3], data: vec![0, 1, 2, 3, 4, 5] });
        let one = NpyU8 { shape: vec![3], data: vec![7, 8, 9] };
        assert!(String::from_utf8_lossy(&one.to_bytes()).contains("'shape': (3,)"));
        assert_eq!(NpyU8::parse(&one.to_bytes()).unwrap(), one);

        for (bytes, needle) in [
            (b"hello".to_vec(), "not an .npy"),
            (bytes[..bytes.len() - 1].to_vec(), "needs 24 bytes"),
            (replaced(&bytes, b"|u1", b"<f8"), "not uint8"),
            (replaced(&bytes, b"False", b"True "), "Fortran"),
        ] {
            let error = NpyU8::parse(&bytes).unwrap_err();
            assert!(error.contains(needle), "{error}");
        }
    }

    #[test]
    fn the_dump_is_the_demosaic_and_mono_passes_through() {
        let raw = NpyU8 { shape: vec![2, 6, 8], data: (0..96).map(|i| (i * 5 % 251) as u8).collect() };
        let dump = pre_encode_dump(&raw, RawPixelFormat::BayerRG8).unwrap();
        assert_eq!(dump.shape, [2, 6, 8, 3]);
        let mut first = vec![0_u8; 6 * 8 * 3];
        cv_bilinear(&raw.data[..48], 8, 8, 6, BayerPattern::Rg, &mut first).unwrap();
        assert_eq!(&dump.data[..144], &first[..]);
        assert_ne!(pre_encode_dump(&raw, RawPixelFormat::BayerBG8).unwrap().data, dump.data);
        assert_eq!(pre_encode_dump(&raw, RawPixelFormat::Mono8).unwrap(), raw);
        let flat = NpyU8 { shape: vec![6, 8], data: vec![0; 48] };
        assert!(pre_encode_dump(&flat, RawPixelFormat::Mono8).unwrap_err().contains("(N, H, W)"));
    }

    #[test]
    fn encode_tap_writes_the_dump_and_the_video() {
        let dir = tempfile::tempdir().unwrap();
        let raw = NpyU8 { shape: vec![3, 4, 6], data: (0..72).collect() };
        let args = TapArgs {
            raw: dir.path().join("a.raw.npy"),
            pixel_format: "BayerRG8".to_owned(),
            fps: 29.08,
            codec: Codec::H265,
            bgr_dump: dir.path().join("rust.bgr.npy"),
            out: dir.path().join("rust.mkv"),
        };
        std::fs::write(&args.raw, raw.to_bytes()).unwrap();

        let error = encode_tap(&args, None).unwrap_err();
        assert!(error.contains("ffmpeg-nvenc"), "{error}");
        let dump = NpyU8::parse(&std::fs::read(&args.bgr_dump).unwrap()).unwrap();
        assert_eq!(dump.shape, [3, 4, 6, 3]);
        assert!(!args.out.exists());

        let summary = encode_tap(&args, Some(&CopySinks)).unwrap();
        assert_eq!(summary, TapSummary { frames: 3, width: 6, height: 4, frames_written: 3 });
        assert_eq!(std::fs::read(&args.out).unwrap(), raw.data);
        let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left.len(), 3, "no temporary file is left: {left:?}");

        let bad = TapArgs { pixel_format: "RGB8".to_owned(), ..args.clone() };
        assert!(encode_tap(&bad, Some(&CopySinks)).unwrap_err().contains("unsupported pixel format"));
        let missing = TapArgs { raw: dir.path().join("none.npy"), ..args };
        assert!(encode_tap(&missing, Some(&CopySinks)).unwrap_err().contains("none.npy"));
    }
}
