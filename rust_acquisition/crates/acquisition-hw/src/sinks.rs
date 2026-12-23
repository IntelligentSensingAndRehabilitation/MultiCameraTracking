//! The encoder sinks of a run, observed: [`RunSinks`] wraps the sink factory
//! the engine records with (the libav encoders, or `--video none`).
//!
//! * Each lane reports to the run's [`Meter`]: its assignment and geometry,
//!   the frames and placeholders that reach the sink, and the moment each
//!   frame arrives (lane lag).
//! * NVENC sessions are counted against the session pool: a lane open that
//!   raises the pool's held count opened that many sessions; what the pool no
//!   longer holds at the end of the run was closed (`nvenc_sessions`).
//! * `rs_engine record --raw-tap N` (H6): the first and the last `N` raw
//!   frames of every lane, exactly as the encoder was given them, are kept
//!   and written at the end of the trial as `raw_tap/<serial>.raw.npy`
//!   (`(frames, H, W) uint8`; `2N` frames, fewer if the trial was shorter).
//!   `harness/run_diff.py` runs them through both video paths offline.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use encoder::capacity::{LaneAssignment, LaneEncoder};
use encoder::sink::{
    EncoderSink, LaneHealth, LaneSpec, LaneSummary, RawFrame, SegmentRef, SinkError, SinkFactory, TrialEnd,
};
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::meter::{CamMeter, LaneInfo, Meter};
use crate::tap::NpyU8;

/// The directory of the raw tap inside the run directory.
pub const RAW_TAP_DIR: &str = "raw_tap";

/// `--raw-tap N`: where the tap is written and how many frames each end keeps.
#[derive(Debug)]
pub struct RawTap {
    /// `<run>/raw_tap`.
    pub directory: PathBuf,
    /// `N`.
    pub frames: usize,
    written: Mutex<Vec<Value>>,
}

impl RawTap {
    /// A tap of `frames` frames per end into `directory`.
    pub fn new(directory: PathBuf, frames: usize) -> Arc<Self> {
        Arc::new(Self { directory, frames: frames.max(1), written: Mutex::default() })
    }

    /// The taps written so far: `{serial, file, frames, first, last, width,
    /// height, pixel_format, fps, frames_seen}` per lane.
    pub fn written(&self) -> Vec<Value> {
        self.written.lock().clone()
    }

    /// Write `raw_tap/tap.json` (`{"pixel_format", "fps"}` of the lanes, as
    /// `harness/run_diff.py` reads it, plus the per-lane list).
    ///
    /// # Errors
    ///
    /// The lanes disagree on the pixel format, no lane was tapped, or the
    /// file cannot be written.
    pub fn write_index(&self) -> Result<PathBuf, String> {
        let lanes = self.written();
        let first = lanes.first().ok_or("no lane was tapped")?;
        if let Some(other) = lanes.iter().find(|lane| lane["pixel_format"] != first["pixel_format"]) {
            return Err(format!(
                "the lanes differ in pixel format ({} on {}, {} on {})",
                first["pixel_format"], first["serial"], other["pixel_format"], other["serial"]
            ));
        }
        let document = json!({
            "pixel_format": first["pixel_format"], "fps": first["fps"],
            "frames_per_end": self.frames, "lanes": lanes,
        });
        let path = self.directory.join("tap.json");
        std::fs::write(&path, serde_json::to_string_pretty(&document).unwrap_or_default() + "\n")
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(path)
    }
}

/// The frames one lane keeps for the tap.
struct LaneTap {
    tap: Arc<RawTap>,
    frame_len: usize,
    /// The first `N` frames, concatenated.
    first: Vec<u8>,
    /// The last `N` frames that are not among the first, as a ring.
    ring: Vec<u8>,
    seen: usize,
}

impl LaneTap {
    fn new(tap: Arc<RawTap>, spec: &LaneSpec) -> Self {
        Self { tap, frame_len: spec.width as usize * spec.height as usize, first: Vec::new(), ring: Vec::new(), seen: 0 }
    }

    fn begin(&mut self) {
        self.first.clear();
        self.ring.clear();
        self.seen = 0;
    }

    /// Append the `width` leading bytes of each row of `frame` to `out` at
    /// `at` (frames), growing it as needed.
    fn store(out: &mut Vec<u8>, at: usize, frame: RawFrame<'_>, spec: &LaneSpec, frame_len: usize) {
        let (width, stride) = (spec.width as usize, (frame.stride as usize).max(spec.width as usize));
        let start = at * frame_len;
        if out.len() < start + frame_len {
            out.resize(start + frame_len, 0);
        }
        let target = &mut out[start..start + frame_len];
        if width == 0 {
            return;
        }
        for (row, line) in target.chunks_exact_mut(width).enumerate() {
            match frame.data.get(row * stride..row * stride + width) {
                Some(source) => line.copy_from_slice(source),
                None => break,
            }
        }
    }

    fn push(&mut self, frame: RawFrame<'_>, spec: &LaneSpec) {
        let n = self.tap.frames;
        if self.seen < n {
            Self::store(&mut self.first, self.seen, frame, spec, self.frame_len);
        } else {
            Self::store(&mut self.ring, (self.seen - n) % n, frame, spec, self.frame_len);
        }
        self.seen += 1;
    }

    /// Write `<serial>.raw.npy` and record it.
    fn finish(&mut self, spec: &LaneSpec) -> Result<(), String> {
        let n = self.tap.frames;
        let first = self.seen.min(n);
        let last = self.seen.saturating_sub(n).min(n);
        let mut data = Vec::with_capacity((first + last) * self.frame_len);
        data.extend_from_slice(&self.first[..first * self.frame_len]);
        // The ring holds the frames after the first N; its oldest entry is
        // at `(seen - n) % n` once it has wrapped.
        let oldest = if self.seen - first > n { (self.seen - n) % n } else { 0 };
        for index in 0..last {
            let at = (oldest + index) % n;
            data.extend_from_slice(&self.ring[at * self.frame_len..(at + 1) * self.frame_len]);
        }
        std::fs::create_dir_all(&self.tap.directory).map_err(|e| format!("{}: {e}", self.tap.directory.display()))?;
        let path = self.tap.directory.join(format!("{}.raw.npy", spec.serial));
        let array = NpyU8 { shape: vec![first + last, spec.height as usize, spec.width as usize], data };
        std::fs::write(&path, array.to_bytes()).map_err(|e| format!("{}: {e}", path.display()))?;
        let entry = json!({
            "serial": spec.serial, "file": path.file_name().map(|n| n.to_string_lossy().into_owned()),
            "frames": first + last, "first": first, "last": last, "frames_seen": self.seen,
            "width": spec.width, "height": spec.height,
            "pixel_format": spec.pixel_format.as_str(), "fps": spec.fps,
        });
        {
            let mut written = self.tap.written.lock();
            written.retain(|lane| lane["serial"] != json!(spec.serial));
            written.push(entry);
        }
        self.begin();
        Ok(())
    }
}

/// How many encoder sessions the pool holds now.
pub type SessionsHeld = Arc<dyn Fn() -> u32 + Send + Sync>;

/// See the module documentation.
pub struct RunSinks {
    inner: Arc<dyn SinkFactory>,
    meter: Arc<Meter>,
    tap: Option<Arc<RawTap>>,
    sessions: Option<SessionsHeld>,
    /// Serializes lane opens, so that a change of the pool's held count
    /// belongs to one lane.
    opening: Mutex<()>,
}

impl RunSinks {
    /// Observe the lanes `inner` opens.
    pub fn new(
        inner: Arc<dyn SinkFactory>,
        meter: Arc<Meter>,
        tap: Option<Arc<RawTap>>,
        sessions: Option<SessionsHeld>,
    ) -> Self {
        Self { inner, meter, tap, sessions, opening: Mutex::default() }
    }

    /// The encoder sessions held now (0 without a pool).
    pub fn sessions_held(&self) -> u32 {
        self.sessions.as_ref().map_or(0, |held| held())
    }
}

impl SinkFactory for RunSinks {
    fn open_lane(&self, spec: &LaneSpec, assignment: &LaneAssignment) -> Result<Box<dyn EncoderSink>, SinkError> {
        let _one_at_a_time = self.opening.lock();
        let before = self.sessions_held();
        let inner = self.inner.open_lane(spec, assignment)?;
        self.meter.sessions_opened(self.sessions_held().saturating_sub(before));
        let cam = self.meter.cam(&spec.serial);
        cam.set_lane(LaneInfo {
            assigned_encoder: match assignment.encoder {
                LaneEncoder::Nvenc { gpu } => format!("nvenc:{gpu}"),
                LaneEncoder::Cpu => "cpu".to_owned(),
                LaneEncoder::Vaapi => "vaapi".to_owned(),
            },
            codec: assignment.codec.as_str().to_owned(),
            fps: spec.fps,
            width: spec.width,
            height: spec.height,
            pixel_format: spec.pixel_format.as_str().to_owned(),
        });
        let tap = self.tap.as_ref().map(|tap| LaneTap::new(Arc::clone(tap), spec));
        Ok(Box::new(RunSink { inner, cam, tap }))
    }
}

struct RunSink {
    inner: Box<dyn EncoderSink>,
    cam: Arc<CamMeter>,
    tap: Option<LaneTap>,
}

impl EncoderSink for RunSink {
    fn lane(&self) -> &LaneSpec {
        self.inner.lane()
    }

    fn begin_trial(&mut self) -> Result<(), SinkError> {
        self.cam.sink_begin();
        if let Some(tap) = &mut self.tap {
            tap.begin();
        }
        self.inner.begin_trial()
    }

    fn push_frame(&mut self, segment: SegmentRef<'_>, frame: RawFrame<'_>) -> Result<(), SinkError> {
        self.cam.sink_frame(Instant::now());
        if let Some(tap) = &mut self.tap {
            tap.push(frame, self.inner.lane());
        }
        self.inner.push_frame(segment, frame)
    }

    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        self.cam.sink_placeholders(count);
        self.inner.push_placeholders(segment, count)
    }

    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
        let summary = self.inner.end_trial(end);
        if let Some(tap) = &mut self.tap {
            let spec = self.inner.lane().clone();
            if let Err(message) = tap.finish(&spec) {
                // The video is what the trial is for: a tap that cannot be
                // written fails the H6 step through its missing file.
                tracing::error!(serial = %spec.serial, %message, "the raw tap was not written");
                eprintln!("rs_engine: raw tap of {}: {message}", spec.serial);
            }
        }
        summary
    }

    fn health(&self) -> LaneHealth {
        self.inner.health()
    }

    fn quarantine_gpu(&mut self) {
        self.inner.quarantine_gpu();
    }

    fn deferred_sync(&mut self) -> Result<(), SinkError> {
        self.inner.deferred_sync()
    }
}

/// The path of a lane's tap file.
pub fn tap_file(directory: &Path, serial: &str) -> PathBuf {
    directory.join(format!("{serial}.raw.npy"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::NullSinks;
    use encoder::sink::{Codec, RawPixelFormat, SegTag};

    fn spec(serial: &str) -> LaneSpec {
        LaneSpec { serial: serial.into(), width: 4, height: 2, pixel_format: RawPixelFormat::BayerRG8, fps: 30.0 }
    }

    fn assignment(serial: &str, encoder: LaneEncoder) -> LaneAssignment {
        LaneAssignment { serial: serial.into(), encoder, codec: Codec::H265 }
    }

    /// Push `count` frames whose every pixel is the frame number, with a
    /// stride wider than the frame.
    fn record(sink: &mut dyn EncoderSink, count: u8) {
        let base = PathBuf::from("/nonexistent/base");
        let segment = SegmentRef { tag: SegTag(0), base_filename: &base };
        sink.begin_trial().unwrap();
        for value in 0..count {
            let mut data = vec![0xEE_u8; 6 * 2];
            for row in 0..2 {
                data[row * 6..row * 6 + 4].fill(value);
            }
            sink.push_frame(segment, RawFrame { data: &data, stride: 6 }).unwrap();
        }
        sink.end_trial(TrialEnd::Eos).unwrap();
    }

    /// The bytes of one `spec()` frame.
    fn frame_len() -> usize {
        let lane = spec("0");
        lane.width as usize * lane.height as usize
    }

    fn tapped(dir: &Path, serial: &str) -> NpyU8 {
        NpyU8::parse(&std::fs::read(tap_file(dir, serial)).unwrap()).unwrap()
    }

    #[test]
    fn the_raw_tap_keeps_the_first_and_last_n_frames_without_the_stride_padding() {
        let dir = tempfile::tempdir().unwrap();
        let tap = RawTap::new(dir.path().join(RAW_TAP_DIR), 3);
        let meter = Meter::new();
        let sinks = RunSinks::new(Arc::new(NullSinks), Arc::clone(&meter), Some(Arc::clone(&tap)), None);
        let mut sink = sinks.open_lane(&spec("24000001"), &assignment("24000001", LaneEncoder::Cpu)).unwrap();

        // 11 frames: the first 3 and the last 3 (the ring wrapped twice).
        record(sink.as_mut(), 11);
        let array = tapped(&tap.directory, "24000001");
        assert_eq!(array.shape, vec![6, 2, 4]);
        let frames: Vec<u8> = array.data.chunks_exact(frame_len()).map(|f| f[0]).collect();
        assert_eq!(frames, [0, 1, 2, 8, 9, 10]);
        assert!(array.data.chunks_exact(frame_len()).all(|f| f.iter().all(|p| *p == f[0])), "no stride padding");

        // Shorter trials: no frame twice, and the next trial starts empty.
        for (count, expected) in [(2_u8, vec![0, 1]), (3, vec![0, 1, 2]), (5, vec![0, 1, 2, 3, 4]), (6, vec![0, 1, 2, 3, 4, 5])] {
            record(sink.as_mut(), count);
            let array = tapped(&tap.directory, "24000001");
            let frames: Vec<u8> = array.data.chunks_exact(frame_len()).map(|f| f[0]).collect();
            assert_eq!(frames, expected, "{count} frames");
            assert_eq!(array.shape[0], expected.len());
        }
        let written = tap.written();
        assert_eq!(written.len(), 1, "one entry per lane: {written:?}");
        assert_eq!((written[0]["first"].as_u64(), written[0]["last"].as_u64()), (Some(3), Some(3)));

        let index: Value = serde_json::from_slice(&std::fs::read(tap.write_index().unwrap()).unwrap()).unwrap();
        assert_eq!(index["pixel_format"], "BayerRG8");
        assert_eq!(index["fps"], 30.0);
        assert_eq!(index["lanes"][0]["file"], "24000001.raw.npy");
        // The lane reported to the meter.
        let report = meter.report(&["24000001".to_owned()], &[0], true, 0);
        assert_eq!(report["lanes"][0]["assigned_encoder"], "cpu");
        assert_eq!(report["metrics"]["per_camera"]["24000001"]["sink_frames"], 6);
    }

    #[test]
    fn an_empty_tap_has_no_index() {
        let dir = tempfile::tempdir().unwrap();
        let tap = RawTap::new(dir.path().join(RAW_TAP_DIR), 2);
        assert!(tap.write_index().unwrap_err().contains("no lane was tapped"));
    }

    /// A factory whose "pool" gains one session per NVENC lane.
    struct Pooled(Arc<std::sync::atomic::AtomicU32>);

    impl SinkFactory for Pooled {
        fn open_lane(&self, spec: &LaneSpec, assignment: &LaneAssignment) -> Result<Box<dyn EncoderSink>, SinkError> {
            if matches!(assignment.encoder, LaneEncoder::Nvenc { .. }) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            NullSinks.open_lane(spec, assignment)
        }
    }

    #[test]
    fn nvenc_sessions_are_counted_from_the_pool() {
        let held = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let meter = Meter::new();
        let pool = Arc::clone(&held);
        let sinks = RunSinks::new(
            Arc::new(Pooled(Arc::clone(&held))),
            Arc::clone(&meter),
            None,
            Some(Arc::new(move || pool.load(std::sync::atomic::Ordering::SeqCst))),
        );
        let _a = sinks.open_lane(&spec("1"), &assignment("1", LaneEncoder::Nvenc { gpu: 0 })).unwrap();
        let _b = sinks.open_lane(&spec("2"), &assignment("2", LaneEncoder::Cpu)).unwrap();
        let _c = sinks.open_lane(&spec("3"), &assignment("3", LaneEncoder::Nvenc { gpu: 1 })).unwrap();
        assert_eq!(sinks.sessions_held(), 2);
        let serials = ["1".to_owned(), "2".to_owned(), "3".to_owned()];
        // Two still held: none closed yet. After the run the pool is empty.
        assert_eq!(meter.report(&serials, &[], true, 2)["nvenc_sessions"], json!({"opened": 2, "closed": 0}));
        assert_eq!(meter.report(&serials, &[], true, 0)["nvenc_sessions"], json!({"opened": 2, "closed": 2}));
        assert_eq!(meter.report(&serials, &[], true, 0)["lanes"][2]["assigned_encoder"], "nvenc:1");
    }
}
