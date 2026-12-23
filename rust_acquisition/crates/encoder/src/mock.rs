//! `MockEncoder` and its muxer: a [`LaneBackend`] without FFmpeg or GPU, used
//! by the segment-writer tests of this crate and by every engine test that
//! needs a video path (plan §6.4 "Tests", §8 L-A).
//!
//! * [`MockEncoder`] models an asynchronous encoder: a configurable **output
//!   delay** of `d` frames (plan: d ∈ {0, 1, 3, 8}, [`DELAYS`]); a packet comes
//!   out only once `d` later frames have been submitted, and the tail is
//!   released only at end of stream. One packet per frame, in order, keyframes
//!   where forced and every `gop` frames.
//! * A packet carries the **identity** of its frame ([`MockFrame`]): the id
//!   stored in the first 8 bytes of a raw frame ([`frame_bytes`]), or `Black`
//!   for a placeholder. The files therefore hold frame sequences that can be
//!   compared with the oracle's image-queue sequences.
//! * The **cost model** ([`MockCost`]): a real frame costs 1 unit, a
//!   placeholder `c_ph` units (a run `Zero{k}` costs `c_ph × k`; there is no
//!   skip-run injection in the first pass). The units are counted, and slept
//!   when `unit` is not zero, which is how the isolation and soak tests (T8,
//!   S12) make a lane slow.
//! * [`MockStore`] records every file the mux opened: frames, frame indices,
//!   keyframe flags, the number of `finalize` calls and the tags. With
//!   [`MockStore::on_disk`] it also writes each file as a small text file, so
//!   that file names, existence and real I/O errors can be checked.
//! * [`ScriptedIoFaults`] is the scripted [`IoFaults`] used for the DV19
//!   cases: an errno, a delay or a block at open, at a write or at finalize.
//! * [`MockControl`] injects encoder failures and a stalled encode call.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

use crate::capacity::LaneAssignment;
use crate::mux_stage::{
    start_writeback, EncodedPacket, FinalTags, IoFaults, IoPoint, MuxerOpener, SegmentMuxer,
};
use crate::segment::{
    EncodeError, FrameEncoder, FrameInput, LaneBackend, SegmentOptions, SegmentSinkFactory,
};
use crate::sink::{LaneSpec, SinkError};

/// The output delays the plan requires the segment-writer tests to cover.
pub const DELAYS: [usize; 4] = [0, 1, 3, 8];

/// The first line of a mock video file written by [`MockStore::on_disk`].
pub const MOCK_FILE_MAGIC: &str = "MCT-MOCK-VIDEO 1";

// ---------------------------------------------------------------------------
// Frames and packets
// ---------------------------------------------------------------------------

/// The identity of a frame as the mock encoder sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MockFrame {
    /// A real frame; `id` is read from its first 8 bytes (little endian).
    Real { id: u64 },
    /// A placeholder.
    Black,
}

impl MockFrame {
    /// The frame id, `None` for a placeholder: the notation of the oracle's
    /// image-queue sequences.
    pub fn id(self) -> Option<u64> {
        match self {
            Self::Real { id } => Some(id),
            Self::Black => None,
        }
    }
}

/// A raw frame for `spec` that carries `id` in its first 8 bytes. The rest is
/// a fixed pattern derived from the id.
pub fn frame_bytes(spec: &LaneSpec, id: u64) -> Vec<u8> {
    let mut data: Vec<u8> = (0..spec.frame_len())
        .map(|i| (i as u64).wrapping_add(id) as u8)
        .collect();
    let n = data.len().min(8);
    data[..n].copy_from_slice(&id.to_le_bytes()[..n]);
    data
}

/// Read the id [`frame_bytes`] stored (bytes beyond the frame count as 0).
pub fn frame_id(data: &[u8]) -> u64 {
    let mut raw = [0u8; 8];
    let n = data.len().min(8);
    raw[..n].copy_from_slice(&data[..n]);
    u64::from_le_bytes(raw)
}

/// The compressed packet of the mock encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockPacket {
    pub frame: MockFrame,
    pub keyframe: bool,
    /// The submission index of the frame within the trial, from 0.
    pub ordinal: u64,
    /// The size charged to the packet ring.
    pub bytes: usize,
}

impl EncodedPacket for MockPacket {
    fn byte_len(&self) -> usize {
        self.bytes
    }

    fn is_keyframe(&self) -> bool {
        self.keyframe
    }
}

// ---------------------------------------------------------------------------
// MockEncoder
// ---------------------------------------------------------------------------

/// The cost of encoding, in units of one real frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MockCost {
    /// Wall time slept per unit. Zero (the default) only counts.
    pub unit: Duration,
    /// `c_ph`: the cost of one placeholder. 1.0 by default, the figure the
    /// capacity check charges; libx265 measures 0.63 to 0.87.
    pub placeholder_units: f64,
}

impl Default for MockCost {
    fn default() -> Self {
        Self {
            unit: Duration::ZERO,
            placeholder_units: 1.0,
        }
    }
}

impl MockCost {
    /// The cost of one frame.
    pub fn of(&self, frame: MockFrame) -> f64 {
        match frame {
            MockFrame::Real { .. } => 1.0,
            MockFrame::Black => self.placeholder_units,
        }
    }

    /// The cost of a lane item: a real frame (`None`) or a run of `k`
    /// placeholders (`Some(k)`), encoded normally.
    pub fn of_item(&self, zero_run: Option<u32>) -> f64 {
        match zero_run {
            None => 1.0,
            Some(k) => self.placeholder_units * f64::from(k),
        }
    }
}

/// Settings of a [`MockEncoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MockEncoderConfig {
    /// Output delay in frames.
    pub delay: usize,
    /// A keyframe at least every `gop` frames (the real encoders use
    /// `round(fps)`); a forced keyframe restarts the count.
    pub gop: u64,
    /// Bytes charged to the packet ring per packet.
    pub packet_bytes: usize,
    pub cost: MockCost,
}

impl Default for MockEncoderConfig {
    fn default() -> Self {
        Self {
            delay: 0,
            gop: 30,
            packet_bytes: 1024,
            cost: MockCost::default(),
        }
    }
}

impl MockEncoderConfig {
    /// The default settings with output delay `delay`.
    pub fn with_delay(delay: usize) -> Self {
        Self {
            delay,
            ..Self::default()
        }
    }
}

/// Fault injection and counters of one [`MockEncoder`], shared with the test.
#[derive(Debug, Default)]
pub struct MockControl {
    fail_encode_at: Mutex<Option<u64>>,
    fail_finish: AtomicBool,
    fail_discard: AtomicBool,
    ignore_forced_keyframes: AtomicBool,
    drop_tail: AtomicBool,
    stalled: Mutex<bool>,
    resume: Condvar,
    in_encode: AtomicBool,
    frames: AtomicU64,
    forced_keyframes: AtomicU64,
    finishes: AtomicU64,
    discards: AtomicU64,
    /// Cost in millionths of a unit.
    cost_micro_units: AtomicU64,
}

impl MockControl {
    /// Make `encode` fail for the frame with this ordinal in each trial
    /// (`None` to clear).
    pub fn fail_encode_at(&self, ordinal: Option<u64>) {
        *self.fail_encode_at.lock() = ordinal;
    }

    /// Make `finish` fail.
    pub fn fail_finish(&self, on: bool) {
        self.fail_finish.store(on, Ordering::Release);
    }

    /// Make `discard` fail: the encoder cannot be reused.
    pub fn fail_discard(&self, on: bool) {
        self.fail_discard.store(on, Ordering::Release);
    }

    /// Model a broken encoder that does not honour forced keyframes.
    pub fn ignore_forced_keyframes(&self, on: bool) {
        self.ignore_forced_keyframes.store(on, Ordering::Release);
    }

    /// Model a broken encoder that loses its tail at end of stream.
    pub fn drop_tail(&self, on: bool) {
        self.drop_tail.store(on, Ordering::Release);
    }

    /// Block every following `encode` call inside the encoder until
    /// [`MockControl::resume`].
    pub fn stall(&self) {
        *self.stalled.lock() = true;
    }

    /// Release a stalled encoder.
    pub fn resume(&self) {
        *self.stalled.lock() = false;
        self.resume.notify_all();
    }

    /// `true` while a thread is inside `encode`.
    pub fn in_encode(&self) -> bool {
        self.in_encode.load(Ordering::Acquire)
    }

    /// Frames submitted since the encoder was created.
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Acquire)
    }

    /// Frames submitted with `force_keyframe`.
    pub fn forced_keyframes(&self) -> u64 {
        self.forced_keyframes.load(Ordering::Acquire)
    }

    /// Completed `finish` calls (end-of-stream drains).
    pub fn finishes(&self) -> u64 {
        self.finishes.load(Ordering::Acquire)
    }

    /// Completed `discard` calls.
    pub fn discards(&self) -> u64 {
        self.discards.load(Ordering::Acquire)
    }

    /// Total encode cost so far, in units of one real frame.
    pub fn cost_units(&self) -> f64 {
        self.cost_micro_units.load(Ordering::Acquire) as f64 / 1e6
    }
}

/// See the module documentation.
#[derive(Debug)]
pub struct MockEncoder {
    config: MockEncoderConfig,
    control: Arc<MockControl>,
    /// Encoded frames that have not come out yet.
    pending: VecDeque<MockPacket>,
    /// Frames submitted in this trial.
    ordinal: u64,
    since_keyframe: u64,
}

impl MockEncoder {
    pub fn new(config: MockEncoderConfig) -> Self {
        Self::with_control(config, Arc::default())
    }

    pub fn with_control(config: MockEncoderConfig, control: Arc<MockControl>) -> Self {
        Self {
            config,
            control,
            pending: VecDeque::new(),
            ordinal: 0,
            since_keyframe: 0,
        }
    }

    pub fn control(&self) -> Arc<MockControl> {
        Arc::clone(&self.control)
    }

    /// Frames inside the encoder.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    fn reset(&mut self) {
        self.pending.clear();
        self.ordinal = 0;
        self.since_keyframe = 0;
    }
}

impl FrameEncoder for MockEncoder {
    type Packet = MockPacket;

    fn encode(
        &mut self,
        frame: FrameInput<'_>,
        force_keyframe: bool,
        out: &mut Vec<MockPacket>,
    ) -> Result<(), EncodeError> {
        let control = Arc::clone(&self.control);
        control.in_encode.store(true, Ordering::Release);
        {
            let mut stalled = control.stalled.lock();
            while *stalled {
                control.resume.wait(&mut stalled);
            }
        }
        let ordinal = self.ordinal;
        let frame = match frame {
            FrameInput::Raw(raw) => MockFrame::Real {
                id: frame_id(raw.data),
            },
            FrameInput::Black => MockFrame::Black,
        };
        let units = self.config.cost.of(frame);
        if !self.config.cost.unit.is_zero() {
            std::thread::sleep(self.config.cost.unit.mul_f64(units));
        }
        control
            .cost_micro_units
            .fetch_add((units * 1e6).round() as u64, Ordering::AcqRel);
        control.frames.fetch_add(1, Ordering::AcqRel);
        control.in_encode.store(false, Ordering::Release);
        if *control.fail_encode_at.lock() == Some(ordinal) {
            return Err(EncodeError::new(format!(
                "mock encoder failure at frame {ordinal}"
            )));
        }
        if force_keyframe {
            control.forced_keyframes.fetch_add(1, Ordering::AcqRel);
        }
        let honoured = force_keyframe && !control.ignore_forced_keyframes.load(Ordering::Acquire);
        let keyframe = honoured || ordinal == 0 || self.since_keyframe >= self.config.gop.max(1);
        self.since_keyframe = if keyframe { 1 } else { self.since_keyframe + 1 };
        self.ordinal += 1;
        self.pending.push_back(MockPacket {
            frame,
            keyframe,
            ordinal,
            bytes: self.config.packet_bytes,
        });
        while self.pending.len() > self.config.delay {
            out.extend(self.pending.pop_front());
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<MockPacket>) -> Result<(), EncodeError> {
        if self.control.fail_finish.load(Ordering::Acquire) {
            self.reset();
            return Err(EncodeError::new("mock encoder failure at end of stream"));
        }
        if !self.control.drop_tail.load(Ordering::Acquire) {
            out.extend(self.pending.drain(..));
        }
        self.reset();
        self.control.finishes.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn discard(&mut self) -> Result<(), EncodeError> {
        if self.control.fail_discard.load(Ordering::Acquire) {
            return Err(EncodeError::new("mock encoder cannot be reset"));
        }
        self.reset();
        self.control.discards.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MockStore, MockOpener, MockMuxer
// ---------------------------------------------------------------------------

/// One packet as written to a mock file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MockWritten {
    /// The CFR frame index the mux assigned.
    pub frame_index: u64,
    pub frame: MockFrame,
    pub keyframe: bool,
}

/// One file opened by the mux. A path that is opened twice has two entries.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MockFile {
    pub path: PathBuf,
    pub frames: Vec<MockWritten>,
    /// Successful `finalize` calls; a correct mux makes exactly one.
    pub finalize_calls: u32,
    /// The tags passed to `finalize`.
    pub tags: Vec<(String, String)>,
}

impl MockFile {
    pub fn finalized(&self) -> bool {
        self.finalize_calls != 0
    }

    /// The frame sequence in image-queue notation (`None` = placeholder).
    pub fn frame_ids(&self) -> Vec<Option<u64>> {
        self.frames.iter().map(|w| w.frame.id()).collect()
    }

    /// The value of a tag.
    pub fn tag(&self, name: &str) -> Option<&str> {
        self.tags
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// The record of every file the mock muxers of a backend opened.
#[derive(Debug, Clone, Default)]
pub struct MockStore {
    files: Arc<Mutex<Vec<MockFile>>>,
    disk: bool,
}

impl MockStore {
    /// A store that keeps the files in memory only; nothing touches the disk.
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// A store whose muxers also write each file to its path as text (see
    /// [`read_mock_file`]), so real open errors (`ENOENT`, `ENOTDIR`, ...)
    /// occur as they would for a real muxer.
    pub fn on_disk() -> Self {
        Self {
            files: Arc::default(),
            disk: true,
        }
    }

    /// Every file, in the order the mux opened them.
    pub fn files(&self) -> Vec<MockFile> {
        self.files.lock().clone()
    }

    /// The files whose name ends with `.{serial}.{extension}`.
    pub fn files_of(&self, serial: &str) -> Vec<MockFile> {
        let marker = format!(".{serial}.");
        self.files()
            .into_iter()
            .filter(|f| {
                f.path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains(&marker))
            })
            .collect()
    }

    /// The latest file opened at `path`.
    pub fn file(&self, path: &Path) -> Option<MockFile> {
        self.files
            .lock()
            .iter()
            .rev()
            .find(|f| f.path == path)
            .cloned()
    }

    /// Forget every file.
    pub fn clear(&self) {
        self.files.lock().clear();
    }
}

/// The [`MuxerOpener`] of the mock backend.
#[derive(Debug)]
pub struct MockOpener {
    store: MockStore,
    extension: String,
}

impl MockOpener {
    pub fn new(store: MockStore) -> Self {
        Self {
            store,
            extension: "mkv".to_owned(),
        }
    }
}

/// The [`SegmentMuxer`] of the mock backend.
#[derive(Debug)]
pub struct MockMuxer {
    store: MockStore,
    slot: usize,
    file: Option<File>,
}

impl MuxerOpener for MockOpener {
    type Packet = MockPacket;
    type Muxer = MockMuxer;

    fn extension(&self) -> &str {
        &self.extension
    }

    fn open(&mut self, path: &Path) -> io::Result<MockMuxer> {
        let file = if self.store.disk {
            let mut file = File::create(path)?;
            writeln!(file, "{MOCK_FILE_MAGIC}")?;
            Some(file)
        } else {
            None
        };
        let mut files = self.store.files.lock();
        files.push(MockFile {
            path: path.to_owned(),
            ..MockFile::default()
        });
        Ok(MockMuxer {
            store: self.store.clone(),
            slot: files.len() - 1,
            file,
        })
    }
}

impl SegmentMuxer for MockMuxer {
    type Packet = MockPacket;

    fn write_packet(&mut self, frame_index: u64, packet: MockPacket) -> io::Result<()> {
        if let Some(file) = &mut self.file {
            let kind = if packet.keyframe { 'K' } else { 'P' };
            match packet.frame {
                MockFrame::Real { id } => writeln!(file, "F {frame_index} {kind} {id}")?,
                MockFrame::Black => writeln!(file, "F {frame_index} {kind} black")?,
            }
        }
        if let Some(entry) = self.store.files.lock().get_mut(self.slot) {
            entry.frames.push(MockWritten {
                frame_index,
                frame: packet.frame,
                keyframe: packet.keyframe,
            });
        }
        Ok(())
    }

    fn finalize(&mut self, tags: &FinalTags) -> io::Result<()> {
        let pairs: Vec<(String, String)> = tags
            .pairs()
            .into_iter()
            .map(|(n, v)| (n.to_owned(), v))
            .collect();
        if let Some(mut file) = self.file.take() {
            for (name, value) in &pairs {
                writeln!(file, "T {name}={value}")?;
            }
            let frames = self
                .store
                .files
                .lock()
                .get(self.slot)
                .map_or(0, |f| f.frames.len());
            writeln!(file, "END {frames}")?;
            file.flush()?;
            // As a real muxer: start writeback, no fsync.
            start_writeback(&file)?;
        }
        if let Some(entry) = self.store.files.lock().get_mut(self.slot) {
            entry.finalize_calls += 1;
            entry.tags = pairs;
        }
        Ok(())
    }
}

/// Read a file written by a [`MockStore::on_disk`] muxer. `finalize_calls` is
/// 1 if the `END` line is present and its count matches, otherwise 0.
pub fn read_mock_file(path: &Path) -> io::Result<MockFile> {
    let bad = |what: &str| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {what}", path.display()),
        )
    };
    let mut lines = io::BufReader::new(File::open(path)?).lines();
    if lines.next().transpose()?.as_deref() != Some(MOCK_FILE_MAGIC) {
        return Err(bad("not a mock video file"));
    }
    let mut out = MockFile {
        path: path.to_owned(),
        ..MockFile::default()
    };
    for line in lines {
        let line = line?;
        let mut parts = line.splitn(2, ' ');
        match (parts.next(), parts.next()) {
            (Some("F"), Some(rest)) => {
                let fields: Vec<&str> = rest.split(' ').collect();
                let [index, kind, id] = fields[..] else {
                    return Err(bad("malformed frame line"));
                };
                let frame = if id == "black" {
                    MockFrame::Black
                } else {
                    MockFrame::Real {
                        id: id.parse().map_err(|_| bad("malformed frame id"))?,
                    }
                };
                out.frames.push(MockWritten {
                    frame_index: index.parse().map_err(|_| bad("malformed frame index"))?,
                    frame,
                    keyframe: kind == "K",
                });
            }
            (Some("T"), Some(rest)) => {
                let (name, value) = rest
                    .split_once('=')
                    .ok_or_else(|| bad("malformed tag line"))?;
                out.tags.push((name.to_owned(), value.to_owned()));
            }
            (Some("END"), Some(count)) => {
                if count.parse::<usize>().ok() == Some(out.frames.len()) {
                    out.finalize_calls = 1;
                }
            }
            _ => return Err(bad("unknown line")),
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// MockBackend
// ---------------------------------------------------------------------------

/// The mock [`LaneBackend`]: one [`MockEncoder`] per lane, all muxers
/// recording into one [`MockStore`].
#[derive(Debug, Default)]
pub struct MockBackend {
    config: MockEncoderConfig,
    lane_configs: HashMap<String, MockEncoderConfig>,
    store: MockStore,
    controls: Mutex<HashMap<String, Arc<MockControl>>>,
    opened: Mutex<Vec<(LaneSpec, LaneAssignment)>>,
}

impl MockBackend {
    pub fn new(config: MockEncoderConfig, store: MockStore) -> Self {
        Self {
            config,
            store,
            ..Self::default()
        }
    }

    /// Use other encoder settings for one lane (a slow lane among fast ones).
    pub fn with_lane_config(mut self, serial: &str, config: MockEncoderConfig) -> Self {
        self.lane_configs.insert(serial.to_owned(), config);
        self
    }

    pub fn store(&self) -> &MockStore {
        &self.store
    }

    /// The control of a lane's encoder. It exists before the lane is opened
    /// and stays the same across re-opens, so faults can be armed up front.
    pub fn control(&self, serial: &str) -> Arc<MockControl> {
        Arc::clone(self.controls.lock().entry(serial.to_owned()).or_default())
    }

    /// The lanes opened so far, with the assignment each was opened with.
    pub fn opened(&self) -> Vec<(LaneSpec, LaneAssignment)> {
        self.opened.lock().clone()
    }
}

impl LaneBackend for MockBackend {
    type Packet = MockPacket;
    type Encoder = MockEncoder;
    type Opener = MockOpener;

    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<(MockEncoder, MockOpener), SinkError> {
        if spec.width == 0 || spec.height == 0 {
            return Err(SinkError::Encoder {
                serial: spec.serial.clone(),
                message: format!(
                    "cannot open an encoder for {}x{} frames",
                    spec.width, spec.height
                ),
            });
        }
        self.opened.lock().push((spec.clone(), assignment.clone()));
        let config = self
            .lane_configs
            .get(&spec.serial)
            .copied()
            .unwrap_or(self.config);
        let encoder = MockEncoder::with_control(config, self.control(&spec.serial));
        Ok((encoder, MockOpener::new(self.store.clone())))
    }
}

/// A ready-to-use mock [`SinkFactory`](crate::sink::SinkFactory) with an
/// in-memory store.
pub fn mock_factory(
    config: MockEncoderConfig,
    options: SegmentOptions,
) -> SegmentSinkFactory<MockBackend> {
    SegmentSinkFactory::new(MockBackend::new(config, MockStore::in_memory()), options)
}

// ---------------------------------------------------------------------------
// ScriptedIoFaults
// ---------------------------------------------------------------------------

/// Where a [`FaultRule`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultAt {
    Open,
    /// The write of the first packet of a file.
    FirstWrite,
    /// The write of the packet with this index within a file (mid-segment).
    Write(u64),
    /// Every packet write.
    AnyWrite,
    Finalize,
}

impl FaultAt {
    fn matches(self, point: IoPoint) -> bool {
        match (self, point) {
            (Self::Open, IoPoint::Open) | (Self::Finalize, IoPoint::Finalize) => true,
            (Self::FirstWrite, IoPoint::Write { frame_index }) => frame_index == 0,
            (Self::Write(n), IoPoint::Write { frame_index }) => frame_index == n,
            (Self::AnyWrite, IoPoint::Write { .. }) => true,
            _ => false,
        }
    }
}

/// What a [`FaultRule`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultAction {
    /// Fail with this errno (`libc::ENOSPC`, ...).
    Errno(i32),
    /// Sleep, then let the operation proceed: a slow disk.
    Delay(Duration),
    /// Wait until [`ScriptedIoFaults::release`]: a stalled disk.
    Block,
    /// Panic on the mux thread: a bug in a muxer.
    Panic,
}

/// One scripted fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultRule {
    /// Only paths containing this text (for example `.{serial}.`); `None`
    /// matches every path.
    pub path_contains: Option<String>,
    pub at: FaultAt,
    pub action: FaultAction,
    /// How many times the rule fires; `None` for every time.
    pub times: Option<u32>,
}

impl FaultRule {
    /// A rule that fails every matching operation with `errno`.
    pub fn errno(at: FaultAt, errno: i32) -> Self {
        Self {
            path_contains: None,
            at,
            action: FaultAction::Errno(errno),
            times: None,
        }
    }

    /// Restrict the rule to paths containing `text`.
    pub fn on_path(mut self, text: &str) -> Self {
        self.path_contains = Some(text.to_owned());
        self
    }

    /// Let the rule fire `n` times only.
    pub fn times(mut self, n: u32) -> Self {
        self.times = Some(n);
        self
    }
}

/// A scripted [`IoFaults`]: the first matching rule that still has shots left
/// decides.
#[derive(Debug, Default)]
pub struct ScriptedIoFaults {
    rules: Mutex<Vec<(FaultRule, u32)>>,
    released: Mutex<bool>,
    release: Condvar,
    blocked: AtomicU64,
}

impl ScriptedIoFaults {
    pub fn new(rules: impl IntoIterator<Item = FaultRule>) -> Arc<Self> {
        Arc::new(Self {
            rules: Mutex::new(rules.into_iter().map(|r| (r, 0)).collect()),
            ..Self::default()
        })
    }

    /// Replace the rules (for example to repair the "disk" between trials).
    pub fn set_rules(&self, rules: impl IntoIterator<Item = FaultRule>) {
        *self.rules.lock() = rules.into_iter().map(|r| (r, 0)).collect();
    }

    /// Let every operation blocked by [`FaultAction::Block`] proceed, now and
    /// in the future.
    pub fn release(&self) {
        *self.released.lock() = true;
        self.release.notify_all();
    }

    /// How many operations have entered a [`FaultAction::Block`].
    pub fn blocked(&self) -> u64 {
        self.blocked.load(Ordering::Acquire)
    }

    /// How often each rule fired, in rule order.
    pub fn hits(&self) -> Vec<u32> {
        self.rules.lock().iter().map(|(_, n)| *n).collect()
    }
}

impl IoFaults for ScriptedIoFaults {
    fn check(&self, path: &Path, point: IoPoint) -> io::Result<()> {
        let action = {
            let mut rules = self.rules.lock();
            let text = path.to_string_lossy();
            let hit = rules.iter_mut().find(|(rule, fired)| {
                rule.at.matches(point)
                    && rule.times.is_none_or(|n| *fired < n)
                    && rule
                        .path_contains
                        .as_deref()
                        .is_none_or(|t| text.contains(t))
            });
            match hit {
                Some((rule, fired)) => {
                    *fired += 1;
                    rule.action
                }
                None => return Ok(()),
            }
        };
        match action {
            FaultAction::Errno(code) => Err(io::Error::from_raw_os_error(code)),
            FaultAction::Delay(d) => {
                std::thread::sleep(d);
                Ok(())
            }
            FaultAction::Panic => panic!("injected muxer panic at {point:?} of {}", path.display()),
            FaultAction::Block => {
                self.blocked.fetch_add(1, Ordering::AcqRel);
                let mut released = self.released.lock();
                while !*released {
                    self.release.wait(&mut released);
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Instant;

    use proptest::prelude::*;
    use serde_json::Value;

    use super::*;
    use crate::capacity::LaneEncoder;
    use crate::mux_stage::{
        RingBudget, TAG_LANE_FAILED, TAG_RECORDER_DROPS, TAG_SINK_DROPPED, TAG_TRUNCATED,
    };
    use crate::segment::{model, segment_path, sink_dropped, Durability, SegmentSink};
    use crate::sink::{
        Codec, EncoderSink, LaneSummary, RawFrame, RawPixelFormat, SegTag, SegmentRef, SinkFactory,
        TrialEnd,
    };

    // -- helpers -----------------------------------------------------------

    fn spec(serial: &str) -> LaneSpec {
        LaneSpec {
            serial: serial.to_owned(),
            width: 8,
            height: 2,
            pixel_format: RawPixelFormat::BayerRG8,
            fps: 29.08,
        }
    }

    fn assignment(serial: &str) -> LaneAssignment {
        LaneAssignment {
            serial: serial.to_owned(),
            encoder: LaneEncoder::Cpu,
            codec: Codec::H265,
        }
    }

    /// One image-queue item: the segment it was put with and its frame id
    /// (`None` for a placeholder).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Item {
        tag: u32,
        base: PathBuf,
        id: Option<u64>,
    }

    fn item(tag: u32, base: &str, id: impl Into<Option<u64>>) -> Item {
        Item {
            tag,
            base: PathBuf::from(base),
            id: id.into(),
        }
    }

    /// `n` real frames with ids `first..`, in segment `tag` named `base`.
    fn frames(tag: u32, base: &str, first: u64, n: u64) -> Vec<Item> {
        (first..first + n).map(|id| item(tag, base, id)).collect()
    }

    struct Rig {
        factory: SegmentSinkFactory<MockBackend>,
        sink: SegmentSink<MockEncoder>,
        spec: LaneSpec,
    }

    impl Rig {
        fn new(config: MockEncoderConfig, options: SegmentOptions) -> Self {
            Self::with_store(config, options, MockStore::in_memory(), "24000001")
        }

        fn with_store(
            config: MockEncoderConfig,
            options: SegmentOptions,
            store: MockStore,
            serial: &str,
        ) -> Self {
            let factory = SegmentSinkFactory::new(MockBackend::new(config, store), options);
            let spec = spec(serial);
            let sink = factory
                .open_segment_sink(&spec, &assignment(serial))
                .unwrap();
            Self {
                factory,
                sink,
                spec,
            }
        }

        fn delay(delay: usize) -> Self {
            Self::new(
                MockEncoderConfig::with_delay(delay),
                SegmentOptions::default(),
            )
        }

        fn store(&self) -> &MockStore {
            self.factory.backend().store()
        }

        fn control(&self) -> Arc<MockControl> {
            self.factory.backend().control(&self.spec.serial)
        }

        fn push(&mut self, item: &Item) -> Result<(), SinkError> {
            push(&mut self.sink, &self.spec, item)
        }

        /// A whole clean trial: every push must succeed.
        fn trial(&mut self, items: &[Item]) -> LaneSummary {
            self.sink.begin_trial().unwrap();
            for it in items {
                self.push(it).unwrap();
            }
            self.sink.end_trial(TrialEnd::Eos).unwrap()
        }

        /// A trial in which pushes may fail: returns the index of the first
        /// failed push, the error of the last failed push, and the summary.
        fn faulty_trial(
            &mut self,
            items: &[Item],
        ) -> (Option<usize>, Option<SinkError>, LaneSummary) {
            self.faulty_trial_synced(items, None)
        }

        /// As `faulty_trial`. The mux reports a failure asynchronously, so a
        /// test that needs the pushes to see it passes `sync_after`: after
        /// that many pushes the feed waits until the lane's video stopped.
        fn faulty_trial_synced(
            &mut self,
            items: &[Item],
            sync_after: Option<usize>,
        ) -> (Option<usize>, Option<SinkError>, LaneSummary) {
            self.sink.begin_trial().unwrap();
            let control = self.sink.control();
            let mut first = None;
            let mut last = None;
            for (i, it) in items.iter().enumerate() {
                if sync_after == Some(i) {
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while !control.video_stopped() {
                        assert!(Instant::now() < deadline, "the lane's video did not stop");
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                match self.push(it) {
                    Ok(()) => assert!(first.is_none(), "push {i} succeeded after a failed push"),
                    Err(e) => {
                        first.get_or_insert(i);
                        last = Some(e);
                    }
                }
            }
            (first, last, self.sink.end_trial(TrialEnd::Eos).unwrap())
        }
    }

    fn push(sink: &mut dyn EncoderSink, spec: &LaneSpec, item: &Item) -> Result<(), SinkError> {
        let segment = SegmentRef {
            tag: SegTag(item.tag),
            base_filename: &item.base,
        };
        match item.id {
            Some(id) => {
                let data = frame_bytes(spec, id);
                sink.push_frame(
                    segment,
                    RawFrame {
                        data: &data,
                        stride: spec.width,
                    },
                )
            }
            None => sink.push_placeholders(segment, 1),
        }
    }

    fn options_with(faults: &Arc<ScriptedIoFaults>) -> SegmentOptions {
        SegmentOptions {
            io_faults: Some(Arc::clone(faults) as Arc<dyn IoFaults>),
            tick: Duration::from_millis(2),
            ..SegmentOptions::default()
        }
    }

    /// What O's fixed writer does with the items.
    fn expected(items: &[Item]) -> Vec<model::ModelFile<PathBuf, Option<u64>>> {
        model::write_image_queue(items.iter().map(|i| (i.base.clone(), i.id)))
    }

    /// The files of a clean trial must be exactly the model's: names, frame
    /// sequences, CFR indices, a keyframe first, one finalize, no tags.
    fn assert_clean(
        files: &[MockFile],
        summary: &LaneSummary,
        items: &[Item],
        serial: &str,
        ctx: &str,
    ) {
        let want = expected(items);
        assert_eq!(files.len(), want.len(), "{ctx}: number of files");
        for (got, want) in files.iter().zip(&want) {
            assert_eq!(
                got.path,
                segment_path(&want.base_filename, serial, "mkv"),
                "{ctx}: file name"
            );
            assert_eq!(
                got.frame_ids(),
                want.frames,
                "{ctx}: frame sequence of {}",
                got.path.display()
            );
            assert_eq!(
                got.finalize_calls,
                1,
                "{ctx}: {} finalized exactly once",
                got.path.display()
            );
            assert!(
                got.tags.is_empty(),
                "{ctx}: a clean file has no trial tags: {:?}",
                got.tags
            );
            assert!(
                got.frames[0].keyframe,
                "{ctx}: {} starts with a keyframe",
                got.path.display()
            );
            let indices: Vec<u64> = got.frames.iter().map(|w| w.frame_index).collect();
            assert_eq!(
                indices,
                (0..got.frames.len() as u64).collect::<Vec<_>>(),
                "{ctx}: CFR indices"
            );
        }
        assert_eq!(
            summary.frames_pushed,
            items.len() as u64,
            "{ctx}: frames_pushed"
        );
        assert_eq!(
            summary.frames_written,
            items.len() as u64,
            "{ctx}: every frame is written"
        );
        assert_eq!(
            summary.files,
            files.iter().map(|f| f.path.clone()).collect::<Vec<_>>(),
            "{ctx}"
        );
        assert!(!summary.truncated, "{ctx}");
        assert_eq!(sink_dropped(summary), 0, "{ctx}");
    }

    // -- the B3 goldens ----------------------------------------------------

    struct GoldenFile {
        file: String,
        frames: u64,
        sequence: Vec<Option<u64>>,
    }

    /// One camera of one recorded trial of the oracle.
    struct B3Camera {
        name: String,
        scenario: String,
        serial: String,
        /// The image-queue puts, with the segment each was put with.
        items: Vec<Item>,
        /// O's decoded mp4 files.
        golden: Vec<GoldenFile>,
        /// The §6.5 model applies to this camera in O (all its mp4 files were
        /// finalized and readable).
        model_pass: bool,
        decoded_per_file: Vec<u64>,
        expected_decoded: u64,
    }

    fn fixtures_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/engine")
    }

    fn read_json(path: &Path) -> Value {
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn read_json_gz(path: &Path) -> Value {
        let out = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .output()
            .expect("gzip is installed");
        assert!(out.status.success(), "gzip -dc {} failed", path.display());
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    fn sorted_dirs(dir: &Path) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
            .map(|e| e.unwrap().path())
            .collect();
        v.sort();
        v
    }

    fn id_sequence(v: &Value) -> Vec<Option<u64>> {
        v.as_array().unwrap().iter().map(Value::as_u64).collect()
    }

    /// Every camera of every recorded trial that has an image-queue sequence.
    fn load_b3() -> Vec<B3Camera> {
        let mut cameras = Vec::new();
        for scenario_dir in sorted_dirs(&fixtures_dir()) {
            let trials = scenario_dir.join("trials");
            if !trials.is_dir() {
                continue;
            }
            let scenario = scenario_dir
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            for trial in sorted_dirs(&trials) {
                let queue_dir = trial.join("image_queue");
                if !queue_dir.is_dir() {
                    continue;
                }
                // The trace gives, per put, the segment (`seg`) and whether it
                // was a placeholder, and per metadata item the base_filename
                // of its segment.
                let trace = read_json_gz(&trial.join("trace.json.gz"));
                let mut puts: HashMap<String, Vec<(u32, bool)>> = HashMap::new();
                let mut bases: HashMap<(String, u32), String> = HashMap::new();
                for event in trace["events"].as_array().unwrap() {
                    match event["kind"].as_str() {
                        Some("lane_put") => {
                            let serial = event["serial"].as_str().unwrap().to_owned();
                            let seg = event["seg"].as_u64().unwrap() as u32;
                            puts.entry(serial)
                                .or_default()
                                .push((seg, event["placeholder"].as_bool().unwrap()));
                        }
                        Some("meta_put") => {
                            let item = &event["item"];
                            if let (Some(seg), Some(base)) =
                                (item["seg"].as_u64(), item["base_filename"].as_str())
                            {
                                let key =
                                    (event["serial"].as_str().unwrap().to_owned(), seg as u32);
                                let prev = bases.insert(key, base.to_owned());
                                assert!(
                                    prev.is_none_or(|p| p == base),
                                    "{scenario}: one name per segment"
                                );
                            }
                        }
                        _ => {}
                    }
                }
                let count_model = trial.join("frame_count_model.json");
                let count_model = count_model.is_file().then(|| read_json(&count_model));
                // A camera that never put a frame has no image-queue file; it
                // is still a sequence (the empty one).
                let trial_info = read_json(&trial.join("trial.json"));
                let mut serials: Vec<String> = sorted_dirs(&queue_dir)
                    .iter()
                    .map(|f| f.file_stem().unwrap().to_string_lossy().into_owned())
                    .collect();
                for serial in trial_info["cam_serials"].as_array().into_iter().flatten() {
                    let serial = serial.as_str().unwrap();
                    if !serials.iter().any(|s| s == serial) {
                        serials.push(serial.to_owned());
                    }
                }
                for serial in serials {
                    let queue_file = queue_dir.join(format!("{serial}.json"));
                    let name = format!(
                        "{scenario}/{}/{serial}",
                        trial.file_name().unwrap().to_string_lossy()
                    );
                    let ids = if queue_file.is_file() {
                        id_sequence(&read_json(&queue_file))
                    } else {
                        Vec::new()
                    };
                    let video = trial.join("video").join(format!("{serial}.json"));
                    let golden: Vec<GoldenFile> = if video.is_file() {
                        read_json(&video)
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|f| GoldenFile {
                                file: f["file"].as_str().unwrap().to_owned(),
                                frames: f["frames"].as_u64().unwrap(),
                                sequence: id_sequence(&f["sequence"]),
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let lane_puts = puts.remove(&serial).unwrap_or_default();
                    assert_eq!(
                        lane_puts.len(),
                        ids.len(),
                        "{name}: one lane_put per image-queue item"
                    );
                    let items: Vec<Item> = lane_puts
                        .iter()
                        .zip(&ids)
                        .map(|(&(seg, placeholder), &id)| {
                            assert_eq!(
                                placeholder,
                                id.is_none(),
                                "{name}: placeholder flags agree"
                            );
                            let base = match bases.get(&(serial.clone(), seg)) {
                                Some(base) => base.clone(),
                                // A hang-class trial can block before the
                                // segment's first metadata put; O's own file
                                // list then names the segment.
                                None => {
                                    let file = &golden
                                        .get(seg as usize)
                                        .unwrap_or_else(|| {
                                            panic!("{name}: no base_filename for segment {seg}")
                                        })
                                        .file;
                                    let stem =
                                        file.strip_suffix(&format!(".{serial}.mp4")).unwrap();
                                    format!("/mct-fixture/rec/{stem}")
                                }
                            };
                            Item {
                                tag: seg,
                                base: PathBuf::from(base),
                                id,
                            }
                        })
                        .collect();
                    let cam = count_model
                        .as_ref()
                        .map(|m| &m["cameras"][&serial])
                        .filter(|c| c.is_object());
                    let u64s = |v: &Value| {
                        v.as_array()
                            .map(|a| a.iter().map(|x| x.as_u64().unwrap()).collect())
                    };
                    cameras.push(B3Camera {
                        name,
                        scenario: scenario.clone(),
                        serial,
                        items,
                        golden,
                        // A camera without puts is not listed in O's count
                        // model; its model is "no file", which holds when O
                        // recorded no video file for it.
                        model_pass: match cam {
                            Some(c) => c["status"] == "pass",
                            None => ids.is_empty() && !video.is_file(),
                        },
                        decoded_per_file: cam
                            .and_then(|c| u64s(&c["decoded_per_file"]))
                            .unwrap_or_default(),
                        expected_decoded: cam
                            .and_then(|c| c["expected_decoded"].as_u64())
                            .unwrap_or(0),
                    });
                }
            }
        }
        cameras
    }

    /// Acceptance (plan §11 WP32, §6.4 "Tests"): on **every** B3 image-queue
    /// sequence, at every output delay, the files the segment writer produces
    /// through `MockEncoder` equal what O's fixed `write_image_queue` wrote
    /// (file names, per-file frame sequences) and the §6.5 count model
    /// (per-file counts; total = image-queue puts; a file iff ≥ 1 frame).
    ///
    /// Where O never finalized a file (hang-class trials: the writer thread
    /// never got its end marker, so the last mp4 is unreadable; DV19 trials:
    /// cv2 silently wrote nothing), the files O did finalize must still be
    /// equal, and the Rust writer, which always gets end of stream, must hold
    /// every put (DV14a, DV1, DV2, DV23, DV25).
    #[test]
    fn b3_every_sequence_at_every_delay_equals_the_oracle_writer() {
        let cameras = load_b3();
        let listed = sorted_dirs(&fixtures_dir())
            .iter()
            .flat_map(|s| {
                if s.join("trials").is_dir() {
                    sorted_dirs(&s.join("trials"))
                } else {
                    Vec::new()
                }
            })
            .filter(|t| t.join("image_queue").is_dir())
            .map(|t| sorted_dirs(&t.join("image_queue")).len())
            .sum::<usize>();
        let with_puts = cameras.iter().filter(|c| !c.items.is_empty()).count();
        assert_eq!(with_puts, listed, "every image-queue sequence is loaded");
        assert!(
            cameras.len() >= 280,
            "the B3 matrix is present ({} sequences)",
            cameras.len()
        );

        let (mut full, mut prefix, mut zero, mut one, mut rollover, mut with_placeholders) =
            (0, 0, 0, 0, 0, 0);
        for cam in &cameras {
            let want = expected(&cam.items);
            zero += usize::from(cam.items.is_empty());
            one += usize::from(cam.items.len() == 1);
            rollover += usize::from(want.len() > 1);
            with_placeholders += usize::from(cam.items.iter().any(|i| i.id.is_none()));

            // The oracle's own files against the model and the inputs.
            if cam.model_pass {
                full += 1;
                assert_eq!(cam.golden.len(), want.len(), "{}: O's file count", cam.name);
                assert_eq!(
                    cam.decoded_per_file,
                    model::frames_per_file(&want),
                    "{}: §6.5 per-file counts",
                    cam.name
                );
                assert_eq!(
                    cam.expected_decoded,
                    cam.items.len() as u64,
                    "{}: §6.5 total",
                    cam.name
                );
            } else {
                prefix += 1;
            }
            for (k, golden) in cam.golden.iter().enumerate() {
                if !cam.model_pass && golden.frames == 0 {
                    continue; // not finalized by O: unreadable
                }
                let want = want
                    .get(k)
                    .unwrap_or_else(|| panic!("{}: O has more files than segments", cam.name));
                let stem = want.base_filename.file_name().unwrap().to_string_lossy();
                assert_eq!(
                    golden.file,
                    format!("{stem}.{}.mp4", cam.serial),
                    "{}: O's file name",
                    cam.name
                );
                assert_eq!(
                    golden.sequence, want.frames,
                    "{}: O's frames in {}",
                    cam.name, golden.file
                );
                assert_eq!(golden.frames, want.frames.len() as u64, "{}", cam.name);
            }

            // The Rust writer, at every delay.
            for delay in DELAYS {
                let ctx = format!("{} d={delay}", cam.name);
                let mut rig = Rig::with_store(
                    MockEncoderConfig::with_delay(delay),
                    SegmentOptions::default(),
                    MockStore::in_memory(),
                    &cam.serial,
                );
                let summary = rig.trial(&cam.items);
                let files = rig.store().files();
                assert_clean(&files, &summary, &cam.items, &cam.serial, &ctx);
                assert_eq!(
                    files.is_empty(),
                    cam.items.is_empty(),
                    "{ctx}: a file iff at least one frame"
                );
                // Directly against O's decoded files.
                for (k, golden) in cam.golden.iter().enumerate() {
                    if !cam.model_pass && golden.frames == 0 {
                        continue;
                    }
                    let got = &files[k];
                    let got_name = got.path.file_name().unwrap().to_string_lossy().into_owned();
                    assert_eq!(
                        got_name,
                        golden.file.replace(".mp4", ".mkv"),
                        "{ctx}: file name"
                    );
                    assert_eq!(
                        got.frame_ids(),
                        golden.sequence,
                        "{ctx}: frames of {}",
                        golden.file
                    );
                }
                if cam.model_pass {
                    let per_file: Vec<u64> = files.iter().map(|f| f.frames.len() as u64).collect();
                    assert_eq!(
                        per_file, cam.decoded_per_file,
                        "{ctx}: §6.5 per-file counts"
                    );
                    assert_eq!(
                        summary.frames_written, cam.expected_decoded,
                        "{ctx}: §6.5 total"
                    );
                }
            }
        }
        // The matrix must contain the cases the acceptance names.
        assert!(full >= 200, "cameras compared in full with O: {full}");
        assert!(prefix >= 10, "hang-class and DV19 cameras: {prefix}");
        assert!(zero >= 1, "a 0-frame camera");
        assert!(one >= 1, "a 1-frame camera");
        assert!(rollover >= 50, "rollover sequences: {rollover}");
        assert!(
            with_placeholders >= 10,
            "sequences with placeholders: {with_placeholders}"
        );
        println!(
            "B3: {} sequences x {} delays; {full} compared in full with O, {prefix} on O's finalized files; \
             {zero} zero-frame, {one} one-frame, {rollover} with rollover, {with_placeholders} with placeholders",
            cameras.len(),
            DELAYS.len()
        );
    }

    /// The round-3 cases by name: `zero-frame-camera` and `one-frame-camera`.
    #[test]
    fn b3_zero_and_one_frame_cameras() {
        let cameras = load_b3();
        let one: Vec<&B3Camera> = cameras
            .iter()
            .filter(|c| c.scenario == "one-frame-camera" && c.items.len() == 1)
            .collect();
        assert_eq!(
            one.len(),
            1,
            "one-frame-camera has one camera with a single put"
        );
        assert_eq!(one[0].golden.len(), 1);
        assert_eq!(one[0].golden[0].frames, 1, "O writes a 1-frame file");
        for delay in DELAYS {
            let mut rig = Rig::delay(delay);
            let summary = rig.trial(&one[0].items);
            assert_eq!((summary.frames_written, summary.files.len()), (1, 1));
        }
        // A camera that puts nothing (`zero-frame-camera-zero-rows`: alive, 0
        // frames, its writer thread received the end marker) has no file in O.
        let zero: Vec<&B3Camera> = cameras
            .iter()
            .filter(|c| c.scenario.starts_with("zero-frame-camera") && c.items.is_empty())
            .collect();
        assert_eq!(
            zero.len(),
            1,
            "the zero-frame scenarios have one live camera without a put"
        );
        assert!(
            zero[0].model_pass && zero[0].golden.is_empty(),
            "O opens no file for 0 frames"
        );
        for delay in DELAYS {
            let mut rig = Rig::delay(delay);
            let summary = rig.trial(&[]);
            assert_eq!(summary, LaneSummary::default());
            assert!(rig.store().files().is_empty(), "no file for 0 frames");
        }
    }

    /// DV19 on the oracle's two video-I/O-failure scenarios: the camera whose
    /// file cannot be opened loses its video and only its video; the frames
    /// are accounted as `sink_dropped`; the other camera equals O.
    #[test]
    fn b3_video_io_failure_scenarios_follow_dv19() {
        let cameras = load_b3();
        let mut seen = 0;
        for cam in cameras
            .iter()
            .filter(|c| c.scenario.starts_with("video-io-failure"))
        {
            seen += 1;
            // O could not write this camera's video iff the model is not `pass`.
            let fails = !cam.model_pass;
            for delay in DELAYS {
                let faults = ScriptedIoFaults::new(if fails {
                    vec![FaultRule::errno(FaultAt::Open, libc::ENOENT)]
                } else {
                    Vec::new()
                });
                let mut rig = Rig::with_store(
                    MockEncoderConfig::with_delay(delay),
                    options_with(&faults),
                    MockStore::in_memory(),
                    &cam.serial,
                );
                if fails {
                    let (_, last, summary) = rig.faulty_trial(&cam.items);
                    assert_eq!(summary.frames_pushed, cam.items.len() as u64);
                    assert_eq!(summary.frames_written, 0, "{}: no video", cam.name);
                    assert_eq!(sink_dropped(&summary), cam.items.len() as u64);
                    assert!(summary.files.is_empty() && rig.store().files().is_empty());
                    assert!(!summary.truncated);
                    // With no output delay the failure is only seen by the
                    // mux after the last push of a short trial may be gone.
                    if let Some(e) = last {
                        assert!(matches!(e, SinkError::Io { .. }), "{e}");
                    }
                } else {
                    let summary = rig.trial(&cam.items);
                    assert_clean(
                        &rig.store().files(),
                        &summary,
                        &cam.items,
                        &cam.serial,
                        &cam.name,
                    );
                }
            }
        }
        assert!(seen >= 3, "video-io-failure cameras found: {seen}");
    }

    // -- frame model on generated sequences --------------------------------

    /// A random lane history: segment lengths, placeholders, and how the
    /// placeholders are grouped into runs.
    fn history() -> impl Strategy<Value = Vec<(bool, bool)>> {
        // (starts a new segment, is a placeholder)
        proptest::collection::vec(
            (
                proptest::bool::weighted(0.2),
                proptest::bool::weighted(0.25),
            ),
            0..80,
        )
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]

        /// Any sequence, any delay, any GOP: the writer equals O's rule, and
        /// placeholder runs pushed as one `Zero{k}` equal k single pushes.
        #[test]
        fn any_sequence_equals_the_oracle_writer(
            history in history(),
            delay in 0usize..12,
            gop in 1u64..9,
            runs in any::<bool>(),
        ) {
            let mut items = Vec::new();
            let mut tag = 0u32;
            for (i, (new_segment, placeholder)) in history.iter().enumerate() {
                if *new_segment && i != 0 {
                    tag += 1;
                }
                let base = PathBuf::from(format!("/rec/t_{tag:03}"));
                items.push(Item { tag, base, id: (!placeholder).then_some(i as u64 + 1) });
            }
            let config = MockEncoderConfig { delay, gop, ..MockEncoderConfig::default() };
            let mut rig = Rig::new(config, SegmentOptions::default());
            rig.sink.begin_trial().unwrap();
            let mut i = 0;
            while i < items.len() {
                let it = &items[i];
                let mut run = 1;
                if runs && it.id.is_none() {
                    while i + run < items.len() && items[i + run].id.is_none() && items[i + run].tag == it.tag {
                        run += 1;
                    }
                    let segment = SegmentRef { tag: SegTag(it.tag), base_filename: &it.base };
                    rig.sink.push_placeholders(segment, run as u32).unwrap();
                } else {
                    rig.push(it).unwrap();
                }
                i += run;
            }
            let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
            let files = rig.store().files();
            assert_clean(&files, &summary, &items, "24000001", "generated");
            // Every segment start was a forced keyframe.
            prop_assert_eq!(rig.control().forced_keyframes(), files.len() as u64);
        }
    }

    #[test]
    fn frames_inside_the_encoder_at_a_rollover_land_in_their_own_file() {
        // Delay 8, segments of 2 and 3 frames: at each rollover every frame of
        // the old segment is still inside the encoder.
        let mut items = frames(0, "/rec/a", 1, 2);
        items.extend(frames(1, "/rec/b", 3, 3));
        items.extend(frames(2, "/rec/c", 6, 2));
        let mut rig = Rig::delay(8);
        rig.sink.begin_trial().unwrap();
        for it in &items {
            rig.push(it).unwrap();
        }
        assert!(
            rig.store().files().is_empty(),
            "nothing has left the encoder yet"
        );
        let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
        let files = rig.store().files();
        assert_clean(&files, &summary, &items, "24000001", "d=8");
        assert_eq!(files[1].frame_ids(), vec![Some(3), Some(4), Some(5)]);
    }

    #[test]
    fn a_new_tag_with_the_same_base_filename_is_the_same_file() {
        // O's rollover test is the name, not a counter.
        let items = vec![
            item(0, "/rec/a", 1),
            item(1, "/rec/a", 2),
            item(2, "/rec/b", 3),
        ];
        let mut rig = Rig::delay(1);
        let summary = rig.trial(&items);
        assert_clean(
            &rig.store().files(),
            &summary,
            &items,
            "24000001",
            "same name",
        );
        assert_eq!(summary.files.len(), 2);
    }

    #[test]
    fn the_sink_is_reused_across_trials() {
        let mut rig = Rig::delay(8);
        for trial in 0..3u64 {
            rig.store().clear();
            let base = format!("/rec/trial{trial}");
            let items = frames(0, &base, 100 * trial + 1, 5);
            let summary = rig.trial(&items);
            assert_clean(&rig.store().files(), &summary, &items, "24000001", "reuse");
        }
        assert_eq!(
            rig.control().finishes(),
            3,
            "one end-of-stream drain per trial"
        );
        assert_eq!(rig.control().discards(), 0, "a clean trial needs no reset");
    }

    // -- protocol ----------------------------------------------------------

    #[test]
    fn protocol_errors_are_reported_and_drop_only_that_frame() {
        let mut rig = Rig::delay(1);
        let a = item(0, "/rec/a", 1);
        assert!(
            matches!(rig.push(&a), Err(SinkError::Protocol { .. })),
            "frame outside a trial"
        );
        let seg = SegmentRef {
            tag: SegTag(0),
            base_filename: Path::new("/rec/a"),
        };
        assert!(matches!(
            rig.sink.push_placeholders(seg, 1),
            Err(SinkError::Protocol { .. })
        ));
        assert_eq!(
            rig.sink.end_trial(TrialEnd::Eos).unwrap(),
            LaneSummary::default(),
            "nothing began"
        );

        rig.sink.begin_trial().unwrap();
        assert!(
            matches!(rig.sink.begin_trial(), Err(SinkError::Protocol { .. })),
            "begin inside a trial"
        );
        rig.push(&item(1, "/rec/a", 1)).unwrap();
        // A tag that goes backwards.
        assert!(matches!(
            rig.push(&item(0, "/rec/a", 2)),
            Err(SinkError::Protocol { .. })
        ));
        // A new name under the same tag.
        assert!(matches!(
            rig.push(&item(1, "/rec/b", 3)),
            Err(SinkError::Protocol { .. })
        ));
        // A frame that is too short, and a stride below the width.
        let short = vec![0u8; 15];
        assert!(matches!(
            rig.sink.push_frame(
                seg_ref(1, "/rec/a"),
                RawFrame {
                    data: &short,
                    stride: 8
                }
            ),
            Err(SinkError::Protocol { .. })
        ));
        let data = vec![0u8; 16];
        assert!(matches!(
            rig.sink.push_frame(
                seg_ref(1, "/rec/a"),
                RawFrame {
                    data: &data,
                    stride: 7
                }
            ),
            Err(SinkError::Protocol { .. })
        ));
        // A padded frame (stride > width) is fine, and so is count 0.
        let padded = vec![0u8; 10 + 8];
        rig.sink
            .push_frame(
                seg_ref(1, "/rec/a"),
                RawFrame {
                    data: &padded,
                    stride: 10,
                },
            )
            .unwrap();
        rig.sink.push_placeholders(seg_ref(1, "/rec/a"), 0).unwrap();
        rig.push(&item(1, "/rec/a", 4)).unwrap();
        let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (7, 3));
        assert_eq!(
            rig.store().files()[0].frame_ids(),
            vec![Some(1), Some(0), Some(4)]
        );
    }

    fn seg_ref(tag: u32, base: &'static str) -> SegmentRef<'static> {
        SegmentRef {
            tag: SegTag(tag),
            base_filename: Path::new(base),
        }
    }

    // -- finalize is idempotent; DV14a --------------------------------------

    #[test]
    fn end_trial_is_idempotent() {
        let mut rig = Rig::delay(3);
        let mut items = frames(0, "/rec/a", 1, 4);
        items.extend(frames(1, "/rec/b", 5, 4));
        let first = rig.trial(&items);
        let second = rig.sink.end_trial(TrialEnd::Eos).unwrap();
        let third = rig.sink.end_trial(TrialEnd::Truncate).unwrap();
        assert_eq!(first, second);
        assert_eq!(first, third, "an ended trial is not truncated afterwards");
        assert_eq!(rig.sink.last_summary(), &first);
        let files = rig.store().files();
        assert_clean(&files, &first, &items, "24000001", "idempotent");
        assert_eq!(rig.control().finishes(), 1, "the encoder is drained once");
        // The sink is still usable.
        rig.store().clear();
        let again = rig.trial(&items);
        assert_clean(
            &rig.store().files(),
            &again,
            &items,
            "24000001",
            "after a double end",
        );
    }

    /// DV14a: when the trial fails elsewhere (teardown raises on a dead
    /// camera) the engine drops the lane or ends it late; either way the
    /// writer gets end of stream and every file is finalized with every frame.
    #[test]
    fn dv14a_dropping_the_sink_inside_a_trial_finalizes_every_file() {
        for delay in DELAYS {
            let mut items = frames(0, "/rec/a", 1, 5);
            items.extend(frames(1, "/rec/b", 6, 3));
            let mut rig = Rig::delay(delay);
            rig.sink.begin_trial().unwrap();
            for it in &items {
                rig.push(it).unwrap();
            }
            let store = rig.store().clone();
            drop(rig);
            let files = store.files();
            assert_eq!(files.len(), 2, "d={delay}");
            assert_eq!(
                files[0].frame_ids(),
                (1..=5).map(Some).collect::<Vec<_>>(),
                "d={delay}"
            );
            assert_eq!(
                files[1].frame_ids(),
                (6..=8).map(Some).collect::<Vec<_>>(),
                "d={delay}"
            );
            assert!(
                files
                    .iter()
                    .all(|f| f.finalize_calls == 1 && f.tags.is_empty()),
                "d={delay}"
            );
        }
    }

    #[test]
    fn dv14a_a_panic_on_the_encode_thread_still_finalizes() {
        let mut rig = Rig::delay(3);
        let store = rig.store().clone();
        let worker = std::thread::spawn(move || {
            rig.sink.begin_trial().unwrap();
            for it in &frames(0, "/rec/a", 1, 6) {
                rig.push(it).unwrap();
            }
            panic!("injected teardown failure");
        });
        assert!(worker.join().is_err());
        let files = store.files();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].frames.len(), 6);
        assert_eq!(files[0].finalize_calls, 1);
    }

    #[test]
    fn encoder_failure_stops_the_lane_and_finalizes_what_was_written() {
        let mut rig = Rig::delay(3);
        rig.control().fail_encode_at(Some(6));
        let items = frames(0, "/rec/a", 1, 12);
        let (first, last, summary) = rig.faulty_trial(&items);
        assert_eq!(first, Some(6), "the failing push reports the error");
        assert!(matches!(last, Some(SinkError::Encoder { .. })));
        // Frames 0..=5 were submitted; with delay 3, three had come out.
        assert_eq!((summary.frames_pushed, summary.frames_written), (12, 3));
        assert_eq!(sink_dropped(&summary), 9);
        assert_eq!(
            rig.control().frames(),
            7,
            "nothing is encoded after the failure"
        );
        let files = rig.store().files();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].frame_ids(), vec![Some(1), Some(2), Some(3)]);
        assert_eq!(files[0].finalize_calls, 1);
        let failed = files[0].tag(TAG_LANE_FAILED).unwrap();
        assert!(
            failed
                .starts_with("first_unencoded_frame=3;reason=encoder error: mock encoder failure"),
            "{failed}"
        );
        // The tag holds the count at finalize; the summary holds the final one.
        let at_finalize: u64 = files[0].tag(TAG_SINK_DROPPED).unwrap().parse().unwrap();
        assert!((4..=9).contains(&at_finalize), "{at_finalize}");
        // The next trial is clean.
        rig.control().fail_encode_at(None);
        rig.store().clear();
        let summary = rig.trial(&items);
        assert_clean(
            &rig.store().files(),
            &summary,
            &items,
            "24000001",
            "after an encoder failure",
        );
        assert!(rig.control().discards() >= 1, "the encoder was reset");
    }

    #[test]
    fn an_encoder_that_loses_its_tail_is_reported_not_asserted() {
        let mut rig = Rig::delay(3);
        rig.control().drop_tail(true);
        let items = frames(0, "/rec/a", 1, 10);
        let summary = rig.trial(&items);
        assert_eq!((summary.frames_pushed, summary.frames_written), (10, 7));
        let files = rig.store().files();
        assert_eq!(files[0].finalize_calls, 1);
        assert!(files[0]
            .tag(TAG_LANE_FAILED)
            .unwrap()
            .contains("3 frame(s) never came out of the encoder"));
        assert_eq!(files[0].tag(TAG_SINK_DROPPED), Some("3"));
    }

    #[test]
    fn end_of_stream_and_reset_failures() {
        // finish fails: the files are finalized, the loss is in the summary.
        let mut rig = Rig::delay(2);
        rig.control().fail_finish(true);
        let items = frames(0, "/rec/a", 1, 5);
        let summary = rig.trial(&items);
        assert_eq!((summary.frames_pushed, summary.frames_written), (5, 3));
        assert_eq!(rig.store().files()[0].finalize_calls, 1);
        // The encoder cannot be reset either: end_trial reports it, after the
        // files were finalized, and the summary stays available.
        rig.control().fail_discard(true);
        rig.store().clear();
        rig.sink.begin_trial().unwrap();
        for it in &items {
            rig.push(it).unwrap();
        }
        let err = rig.sink.end_trial(TrialEnd::Eos).unwrap_err();
        assert!(matches!(err, SinkError::Encoder { .. }), "{err}");
        assert_eq!(rig.store().files()[0].finalize_calls, 1);
        assert_eq!(rig.sink.last_summary().frames_written, 3);
        assert!(
            rig.sink.begin_trial().is_err(),
            "the sink is not reusable until the encoder resets"
        );
        rig.control().fail_discard(false);
        rig.control().fail_finish(false);
        rig.store().clear();
        let summary = rig.trial(&items);
        assert_clean(
            &rig.store().files(),
            &summary,
            &items,
            "24000001",
            "recovered",
        );
    }

    #[test]
    fn a_segment_that_does_not_start_with_a_keyframe_stops_the_lane() {
        let config = MockEncoderConfig {
            delay: 0,
            gop: 1000,
            ..MockEncoderConfig::default()
        };
        let mut rig = Rig::new(
            config,
            SegmentOptions {
                tick: Duration::from_millis(2),
                ..SegmentOptions::default()
            },
        );
        rig.control().ignore_forced_keyframes(true);
        let mut items = frames(0, "/rec/a", 1, 4);
        items.extend(frames(1, "/rec/b", 5, 400));
        // Segment b's first packet reaches the mux within the first 20 pushes.
        let (first, last, summary) = rig.faulty_trial_synced(&items, Some(20));
        assert!(first.is_some_and(|i| i >= 4), "{first:?}");
        assert!(matches!(last, Some(SinkError::Encoder { .. })));
        assert_eq!(summary.frames_written, 4);
        assert_eq!(summary.files, vec![PathBuf::from("/rec/a.24000001.mkv")]);
    }

    // -- DV19 ---------------------------------------------------------------

    /// DV19 (plan §8 L-A): `ENOENT`, `EACCES`, `ENOSPC` and `ENOTDIR` at open,
    /// first write, mid-segment and finalize. The camera's video stops for the
    /// rest of the trial even though the fault fires only once; the frames are
    /// accounted; the next trial is clean.
    #[test]
    fn dv19_io_failure_stops_that_cameras_video_for_the_rest_of_the_trial() {
        let mut items = frames(0, "/rec/a", 1, 6);
        items.extend(frames(1, "/rec/b", 7, 6));
        items.extend(frames(2, "/rec/c", 13, 600));
        for errno in [libc::ENOENT, libc::EACCES, libc::ENOSPC, libc::ENOTDIR] {
            for at in [
                FaultAt::Open,
                FaultAt::FirstWrite,
                FaultAt::Write(3),
                FaultAt::Finalize,
            ] {
                for delay in [0, 3] {
                    let ctx = format!("errno {errno} at {at:?} d={delay}");
                    let faults = ScriptedIoFaults::new([FaultRule::errno(at, errno).times(1)]);
                    let mut rig =
                        Rig::new(MockEncoderConfig::with_delay(delay), options_with(&faults));
                    // Every fault point is reached by the packets of the
                    // first 20 frames (segment a is finalized when segment
                    // b's first packet arrives).
                    let (first, last, summary) = rig.faulty_trial_synced(&items, Some(20));
                    assert_eq!(faults.hits(), vec![1], "{ctx}: the fault fired");

                    // The error reaches the encode side asynchronously, as a
                    // SinkError::Io with the errno, and stays.
                    assert!(
                        first.is_some_and(|i| i <= 20),
                        "{ctx}: a push reported the failure: {first:?}"
                    );
                    match last {
                        Some(SinkError::Io {
                            serial,
                            path,
                            source,
                        }) => {
                            assert_eq!(serial, "24000001", "{ctx}");
                            assert_eq!(path, PathBuf::from("/rec/a.24000001.mkv"), "{ctx}");
                            assert_eq!(source.raw_os_error(), Some(errno), "{ctx}");
                        }
                        other => panic!("{ctx}: expected an Io error, got {other:?}"),
                    }
                    // Encoding stopped: far fewer frames were encoded than pushed.
                    assert!(
                        rig.control().frames() < items.len() as u64,
                        "{ctx}: encoding stopped"
                    );

                    let files = rig.store().files();
                    let (written, listed): (u64, usize) = match at {
                        FaultAt::Open => {
                            assert!(files.is_empty(), "{ctx}: no file");
                            (0, 0)
                        }
                        FaultAt::FirstWrite | FaultAt::Write(_) => {
                            let n = if at == FaultAt::FirstWrite { 0 } else { 3 };
                            assert_eq!(
                                files.len(),
                                1,
                                "{ctx}: nothing is opened after the failure"
                            );
                            assert_eq!(files[0].frames.len(), n, "{ctx}");
                            assert_eq!(files[0].finalize_calls, 1, "{ctx}: the file is finalized");
                            let failed = files[0].tag(TAG_LANE_FAILED).unwrap();
                            assert!(
                                failed.starts_with(&format!(
                                    "first_unencoded_frame={n};reason=I/O error"
                                )),
                                "{ctx}: {failed}"
                            );
                            let dropped: u64 =
                                files[0].tag(TAG_SINK_DROPPED).unwrap().parse().unwrap();
                            assert!(
                                dropped >= 1 && dropped <= items.len() as u64 - n as u64,
                                "{ctx}: {dropped}"
                            );
                            (n as u64, 1)
                        }
                        _ => {
                            // The first file could not be finalized: it does
                            // not count, and nothing follows it.
                            assert_eq!(files.len(), 1, "{ctx}");
                            assert_eq!(files[0].frames.len(), 6, "{ctx}");
                            assert_eq!(files[0].finalize_calls, 0, "{ctx}");
                            (0, 0)
                        }
                    };
                    assert_eq!(summary.frames_pushed, items.len() as u64, "{ctx}");
                    assert_eq!(summary.frames_written, written, "{ctx}");
                    assert_eq!(
                        sink_dropped(&summary),
                        items.len() as u64 - written,
                        "{ctx}: frame model"
                    );
                    assert_eq!(summary.files.len(), listed, "{ctx}");
                    assert!(!summary.truncated, "{ctx}");

                    // The next trial starts clean on the same sink.
                    rig.store().clear();
                    let summary = rig.trial(&items);
                    assert_clean(&rig.store().files(), &summary, &items, "24000001", &ctx);
                }
            }
        }
    }

    /// DV19: a failed lane never blocks its feeder. With a ring of four
    /// packets and the file failing at open, 20,000 pushes return at once;
    /// if the mux stopped consuming after the error they would block forever.
    #[test]
    fn dv19_a_failed_lane_never_blocks_its_feeder() {
        let faults = ScriptedIoFaults::new([FaultRule::errno(FaultAt::Open, libc::ENOSPC)]);
        let options = SegmentOptions {
            ring: RingBudget {
                bytes: 4096,
                items: 4,
            },
            ..options_with(&faults)
        };
        let mut rig = Rig::new(MockEncoderConfig::with_delay(1), options);
        let (done_tx, done_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            rig.sink.begin_trial().unwrap();
            let data = frame_bytes(&rig.spec, 1);
            let mut errors = 0u64;
            for _ in 0..20_000 {
                let frame = RawFrame {
                    data: &data,
                    stride: 8,
                };
                errors += u64::from(rig.sink.push_frame(seg_ref(0, "/rec/a"), frame).is_err());
            }
            let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
            done_tx
                .send((errors, summary, rig.control().frames()))
                .unwrap();
        });
        let (errors, summary, encoded) = done_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("the feeder was blocked by a failed lane");
        worker.join().unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (20_000, 0));
        assert!(errors > 19_000, "pushes report the stop: {errors}");
        assert!(encoded < 1_000, "a stopped lane does not encode: {encoded}");
    }

    /// DV19 with real files: one camera's directory does not exist (`ENOENT`
    /// from the file system, as in the oracle scenario), another camera's path
    /// runs through a regular file (`ENOTDIR`), a third is fine.
    #[test]
    fn dv19_real_open_errors_affect_only_that_camera() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("plain"), b"x").unwrap();
        let store = MockStore::on_disk();
        let factory = SegmentSinkFactory::new(
            MockBackend::new(MockEncoderConfig::with_delay(1), store.clone()),
            SegmentOptions {
                tick: Duration::from_millis(2),
                ..SegmentOptions::default()
            },
        );
        let cases = [
            ("1", dir.path().join("missing/trial"), Some(libc::ENOENT)),
            ("2", dir.path().join("plain/trial"), Some(libc::ENOTDIR)),
            ("3", dir.path().join("trial"), None),
        ];
        for (serial, base, errno) in cases {
            let spec = spec(serial);
            let mut sink = factory.open_lane(&spec, &assignment(serial)).unwrap();
            sink.begin_trial().unwrap();
            let mut last = None;
            let control = factory.lane_control(serial).unwrap();
            for id in 1..=300u64 {
                if id == 10 && errno.is_some() {
                    // The mux reports the failure asynchronously.
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while !control.video_stopped() {
                        assert!(
                            Instant::now() < deadline,
                            "{serial}: the open error was not reported"
                        );
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                let it = Item {
                    tag: 0,
                    base: base.clone(),
                    id: Some(id),
                };
                if let Err(e) = push(sink.as_mut(), &spec, &it) {
                    last = Some(e);
                }
            }
            let summary = sink.end_trial(TrialEnd::Eos).unwrap();
            let path = segment_path(&base, serial, "mkv");
            match errno {
                Some(code) => {
                    let Some(SinkError::Io { source, .. }) = last else {
                        panic!("{serial}: {last:?}")
                    };
                    assert_eq!(source.raw_os_error(), Some(code), "{serial}");
                    assert_eq!(
                        (summary.frames_written, summary.files.len()),
                        (0, 0),
                        "{serial}"
                    );
                    assert!(!path.exists(), "{serial}");
                }
                None => {
                    assert!(last.is_none(), "{serial}: {last:?}");
                    assert_eq!(summary.frames_written, 300);
                    assert_eq!(summary.files, vec![path.clone()]);
                    let on_disk = read_mock_file(&path).unwrap();
                    assert_eq!(on_disk.frames.len(), 300);
                    assert_eq!(on_disk.finalize_calls, 1);
                    assert_eq!(
                        Some(on_disk),
                        store.file(&path),
                        "the disk copy equals the record"
                    );
                }
            }
        }
        assert_eq!(factory.backend().opened().len(), 3);
    }

    /// A panic on the mux thread (a muxer bug) must not hang the lane: the
    /// pushes and `end_trial` report it, and a new sink can be opened.
    #[test]
    fn a_dead_mux_thread_is_reported_and_never_waited_for() {
        for at in [FaultAt::Open, FaultAt::Write(2), FaultAt::Finalize] {
            let faults = ScriptedIoFaults::new([FaultRule {
                path_contains: None,
                at,
                action: FaultAction::Panic,
                times: None,
            }]);
            // A small ring, so that a feeder that kept waiting would block.
            let options = SegmentOptions {
                ring: RingBudget {
                    bytes: 2048,
                    items: 4,
                },
                ..options_with(&faults)
            };
            let mut rig = Rig::new(MockEncoderConfig::with_delay(1), options);
            let (done_tx, done_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                rig.sink.begin_trial().unwrap();
                let mut errors = 0;
                for it in &frames(0, "/rec/a", 1, 200) {
                    errors += usize::from(rig.push(it).is_err());
                }
                let end = rig.sink.end_trial(TrialEnd::Eos);
                let again = rig.sink.begin_trial();
                done_tx.send((errors, end, again)).unwrap();
            });
            let (errors, end, again) = done_rx
                .recv_timeout(Duration::from_secs(30))
                .unwrap_or_else(|_| panic!("{at:?}: the lane waits for a dead mux thread"));
            worker.join().unwrap();
            if at == FaultAt::Finalize {
                // The panic happens while the mux answers `End`.
                assert!(matches!(end, Err(SinkError::Io { .. })), "{at:?}: {end:?}");
            } else {
                assert!(errors > 100, "{at:?}: pushes report the dead mux: {errors}");
                assert!(end.is_err(), "{at:?}: {end:?}");
            }
            assert!(
                again.is_err(),
                "{at:?}: a sink without a mux thread starts no trial"
            );
        }
    }

    // -- truncation ---------------------------------------------------------

    #[test]
    fn truncate_finalizes_what_was_written_and_tags_the_file() {
        let mut rig = Rig::delay(3);
        let items = frames(0, "/rec/a", 1, 10);
        rig.sink.begin_trial().unwrap();
        for it in &items {
            rig.push(it).unwrap();
        }
        let summary = rig.sink.end_trial(TrialEnd::Truncate).unwrap();
        assert!(summary.truncated);
        assert_eq!(summary.frames_pushed, 10);
        assert!(
            summary.frames_written <= 7,
            "the three frames inside the encoder are not drained"
        );
        assert_eq!(rig.control().finishes(), 0);
        let files = rig.store().files();
        assert!(files.len() <= 1);
        if let Some(file) = files.first() {
            assert_eq!(file.finalize_calls, 1);
            assert_eq!(file.frames.len() as u64, summary.frames_written);
            let missing: u64 = file.tag(TAG_TRUNCATED).unwrap().parse().unwrap();
            assert_eq!(
                missing,
                10 - summary.frames_written,
                "MCT_TRUNCATED = frames_missing"
            );
            assert_eq!(
                file.frame_ids(),
                (1..=summary.frames_written).map(Some).collect::<Vec<_>>()
            );
        }
        assert_eq!(sink_dropped(&summary), 10 - summary.frames_written);
        // The latch is per trial.
        rig.store().clear();
        let summary = rig.trial(&items);
        assert_clean(
            &rig.store().files(),
            &summary,
            &items,
            "24000001",
            "after a truncation",
        );
    }

    /// A stalled disk is back-pressure, not an error: the encode side waits on
    /// the packet ring. The lane's `abort_finalize` (its shutdown bound) frees
    /// it; a mux that is stuck inside a write is reported as unresponsive, and
    /// finalizes with `MCT_TRUNCATED` once the disk lets go.
    #[test]
    fn abort_finalize_frees_a_lane_blocked_by_a_stalled_disk() {
        let faults = ScriptedIoFaults::new([FaultRule {
            path_contains: None,
            at: FaultAt::Write(2),
            action: FaultAction::Block,
            times: Some(1),
        }]);
        let options = SegmentOptions {
            ring: RingBudget {
                bytes: 3 * 1024,
                items: 64,
            },
            abort_reply_timeout: Duration::from_millis(100),
            ..options_with(&faults)
        };
        let mut rig = Rig::new(MockEncoderConfig::with_delay(0), options);
        let control = rig.factory.lane_control("24000001").unwrap();
        let store = rig.store().clone();
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            rig.sink.begin_trial().unwrap();
            for it in &frames(0, "/rec/a", 1, 50) {
                rig.push(it).unwrap();
                tx.send(()).unwrap();
            }
            let result = rig.sink.end_trial(TrialEnd::Eos);
            (rig, result)
        });
        // The worker stalls once the ring (3 packets) is full behind the
        // blocked write.
        let mut pushed = 0;
        while rx.recv_timeout(Duration::from_millis(300)).is_ok() {
            pushed += 1;
        }
        assert!(
            (3..=8).contains(&pushed),
            "the feeder is back-pressured by the ring: {pushed}"
        );
        assert_eq!(faults.blocked(), 1);
        assert!(!control.video_stopped(), "a stall is not a failure");
        assert!(control.ring_bytes_high_water() <= 3 * 1024);

        control.abort_finalize();
        let (rig, result) = worker.join().unwrap();
        let err = result.unwrap_err();
        assert!(
            matches!(&err, SinkError::Io { source, .. } if source.kind() == io::ErrorKind::TimedOut),
            "{err}"
        );
        assert!(rig.sink.last_summary().truncated);
        // The disk comes back: the mux finalizes what it has and exits.
        faults.release();
        drop(rig);
        let files = store.files();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].finalize_calls, 1);
        assert_eq!(
            files[0].frames.len(),
            3,
            "the blocked write completed, nothing after it"
        );
        assert_eq!(files[0].tag(TAG_TRUNCATED), Some("47"));
    }

    #[test]
    fn hard_abort_truncates_and_forbids_a_new_trial() {
        let hard = Arc::new(AtomicBool::new(false));
        let options = SegmentOptions {
            hard_abort: Arc::clone(&hard) as Arc<dyn crate::mux_stage::AbortProbe>,
            tick: Duration::from_millis(2),
            ..SegmentOptions::default()
        };
        let mut rig = Rig::new(MockEncoderConfig::with_delay(2), options);
        rig.sink.begin_trial().unwrap();
        for it in &frames(0, "/rec/a", 1, 5) {
            rig.push(it).unwrap();
        }
        hard.store(true, Ordering::Release);
        let encoded = rig.control().frames();
        for it in &frames(0, "/rec/a", 6, 5) {
            rig.push(it).unwrap();
        }
        assert_eq!(
            rig.control().frames(),
            encoded,
            "nothing is encoded after the hard abort"
        );
        let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
        assert!(summary.truncated);
        assert_eq!(summary.frames_pushed, 10);
        assert!(summary.frames_written <= 3);
        let files = rig.store().files();
        assert!(files
            .iter()
            .all(|f| f.finalize_calls == 1 && f.tag(TAG_TRUNCATED).is_some()));
        assert!(matches!(
            rig.sink.begin_trial(),
            Err(SinkError::Encoder { .. })
        ));
    }

    // -- lanes are independent ----------------------------------------------

    #[test]
    fn a_stalled_lane_does_not_delay_the_other_lanes() {
        let faults = ScriptedIoFaults::new([FaultRule {
            path_contains: Some(".B.".into()),
            at: FaultAt::FirstWrite,
            action: FaultAction::Block,
            times: None,
        }]);
        let options = SegmentOptions {
            ring: RingBudget {
                bytes: 2048,
                items: 8,
            },
            ..options_with(&faults)
        };
        let factory = Arc::new(mock_factory(MockEncoderConfig::with_delay(1), options));
        let mut workers = Vec::new();
        for serial in ["A", "B", "C"] {
            let factory = Arc::clone(&factory);
            workers.push((
                serial,
                std::thread::spawn(move || {
                    let spec = spec(serial);
                    let mut sink = factory.open_lane(&spec, &assignment(serial)).unwrap();
                    sink.begin_trial().unwrap();
                    for id in 1..=500u64 {
                        push(sink.as_mut(), &spec, &item(0, "/rec/t", id)).unwrap();
                    }
                    sink.end_trial(TrialEnd::Eos)
                }),
            ));
        }
        let started = Instant::now();
        let mut stalled = None;
        for (serial, worker) in workers {
            if serial == "B" {
                stalled = Some(worker);
                continue;
            }
            let summary = worker.join().unwrap().unwrap();
            assert_eq!(summary.frames_written, 500, "lane {serial}");
        }
        assert!(started.elapsed() < Duration::from_secs(20));
        let stalled = stalled.unwrap();
        assert!(!stalled.is_finished(), "lane B is held by its disk");
        // Lane B's shutdown bound: abort, then the disk recovers.
        factory.lane_control("B").unwrap().abort_finalize();
        faults.release();
        match stalled.join().unwrap() {
            Ok(summary) => assert!(summary.truncated && summary.frames_written < 500),
            Err(e) => assert!(matches!(e, SinkError::Io { .. }), "{e}"),
        }
        assert_eq!(factory.backend().store().files_of("A")[0].frames.len(), 500);
        assert_eq!(factory.backend().store().files_of("C")[0].frames.len(), 500);
    }

    // -- packet ring, cost model, tags, durability ---------------------------

    #[test]
    fn the_packet_ring_is_byte_accounted_and_loses_nothing() {
        let faults = ScriptedIoFaults::new([FaultRule {
            path_contains: None,
            at: FaultAt::AnyWrite,
            action: FaultAction::Delay(Duration::from_millis(1)),
            times: None,
        }]);
        let options = SegmentOptions {
            ring: RingBudget {
                bytes: 3000,
                items: 1024,
            },
            ..options_with(&faults)
        };
        let config = MockEncoderConfig {
            packet_bytes: 1000,
            ..MockEncoderConfig::with_delay(0)
        };
        let mut rig = Rig::new(config, options);
        let items = frames(0, "/rec/a", 1, 100);
        let summary = rig.trial(&items);
        assert_clean(
            &rig.store().files(),
            &summary,
            &items,
            "24000001",
            "slow disk",
        );
        let high = rig.sink.control().ring_bytes_high_water();
        assert!(
            high > 0 && high <= 3000,
            "ring bytes high-water mark {high}"
        );
    }

    #[test]
    fn cost_model_charges_frames_one_unit_and_placeholder_runs_c_ph_each() {
        let cost = MockCost {
            unit: Duration::ZERO,
            placeholder_units: 0.7,
        };
        assert_eq!(cost.of_item(None), 1.0);
        assert!((cost.of_item(Some(5)) - 3.5).abs() < 1e-12);
        let config = MockEncoderConfig {
            cost,
            ..MockEncoderConfig::with_delay(1)
        };
        let mut rig = Rig::new(config, SegmentOptions::default());
        rig.sink.begin_trial().unwrap();
        for it in &frames(0, "/rec/a", 1, 4) {
            rig.push(it).unwrap();
        }
        rig.sink.push_placeholders(seg_ref(0, "/rec/a"), 5).unwrap();
        let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!((summary.frames_pushed, summary.frames_written), (9, 9));
        assert!(
            (rig.control().cost_units() - 7.5).abs() < 1e-9,
            "{}",
            rig.control().cost_units()
        );
        let ids = rig.store().files()[0].frame_ids();
        assert_eq!(
            ids[4..],
            [None; 5],
            "placeholders are encoded as normal black frames"
        );
        // The default charges a placeholder as a full frame, as the capacity check does.
        assert_eq!(MockCost::default().of(MockFrame::Black), 1.0);
    }

    #[test]
    fn a_slow_encoder_takes_cost_times_unit() {
        let cost = MockCost {
            unit: Duration::from_millis(4),
            placeholder_units: 0.5,
        };
        let mut rig = Rig::new(
            MockEncoderConfig {
                cost,
                ..MockEncoderConfig::default()
            },
            SegmentOptions::default(),
        );
        let started = Instant::now();
        rig.sink.begin_trial().unwrap();
        for it in &frames(0, "/rec/a", 1, 5) {
            rig.push(it).unwrap();
        }
        rig.sink
            .push_placeholders(seg_ref(0, "/rec/a"), 10)
            .unwrap();
        rig.sink.end_trial(TrialEnd::Eos).unwrap();
        // 5 + 10 x 0.5 = 10 units of 4 ms.
        assert!(
            started.elapsed() >= Duration::from_millis(40),
            "{:?}",
            started.elapsed()
        );
        assert!((rig.control().cost_units() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn a_stalled_encode_call_is_visible_and_resumes() {
        let mut rig = Rig::delay(0);
        let control = rig.control();
        control.stall();
        let worker = std::thread::spawn(move || {
            let summary = rig.trial(&frames(0, "/rec/a", 1, 3));
            (rig, summary)
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while !control.in_encode() {
            assert!(Instant::now() < deadline, "the worker never entered encode");
            std::thread::yield_now();
        }
        assert_eq!(control.frames(), 0, "held inside the encode call");
        control.resume();
        let (_rig, summary) = worker.join().unwrap();
        assert_eq!(summary.frames_written, 3);
    }

    #[test]
    fn recorder_drops_are_written_as_a_tag() {
        let mut rig = Rig::delay(1);
        rig.sink.begin_trial().unwrap();
        for it in &frames(0, "/rec/a", 1, 3) {
            rig.push(it).unwrap();
        }
        rig.factory
            .lane_control("24000001")
            .unwrap()
            .set_recorder_drops(59);
        let summary = rig.sink.end_trial(TrialEnd::Eos).unwrap();
        assert_eq!(
            summary.frames_written, 3,
            "refused frames never reach the sink"
        );
        assert_eq!(rig.store().files()[0].tag(TAG_RECORDER_DROPS), Some("59"));
        // The count is per trial.
        rig.store().clear();
        rig.trial(&frames(0, "/rec/b", 1, 3));
        assert!(rig.store().files()[0].tags.is_empty());
    }

    #[test]
    fn deferred_sync_is_a_no_op_unless_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("trial").to_string_lossy().into_owned();
        for durability in [Durability::None, Durability::FdatasyncAfterIdle] {
            let options = SegmentOptions {
                durability,
                ..SegmentOptions::default()
            };
            let mut rig = Rig::with_store(
                MockEncoderConfig::with_delay(1),
                options,
                MockStore::on_disk(),
                "5",
            );
            let items = frames(0, &base, 1, 4);
            let summary = rig.trial(&items);
            assert_eq!(
                read_mock_file(&summary.files[0]).unwrap().frame_ids(),
                expected(&items)[0].frames
            );
            rig.sink.deferred_sync().unwrap();
            rig.sink.deferred_sync().unwrap();
            // A file that vanished before the post-Idle sync is an error only
            // when the sync is enabled.
            let summary = rig.trial(&items);
            std::fs::remove_file(&summary.files[0]).unwrap();
            let result = rig.sink.deferred_sync();
            match durability {
                Durability::None => result.unwrap(),
                Durability::FdatasyncAfterIdle => {
                    assert!(matches!(result, Err(SinkError::Io { .. })));
                }
            }
        }
    }

    // -- the mock itself ------------------------------------------------------

    #[test]
    fn mock_encoder_delays_output_and_releases_the_tail_only_at_eof() {
        for delay in DELAYS {
            let mut enc = MockEncoder::new(MockEncoderConfig {
                delay,
                gop: 4,
                ..MockEncoderConfig::default()
            });
            let spec = spec("1");
            let mut out = Vec::new();
            for id in 0..10u64 {
                let data = frame_bytes(&spec, id);
                let input = FrameInput::Raw(RawFrame {
                    data: &data,
                    stride: 8,
                });
                enc.encode(input, id == 6, &mut out).unwrap();
                assert_eq!(
                    out.len(),
                    (id as usize + 1).saturating_sub(delay),
                    "d={delay}"
                );
                assert_eq!(enc.pending(), delay.min(id as usize + 1));
            }
            enc.encode(FrameInput::Black, false, &mut out).unwrap();
            enc.finish(&mut out).unwrap();
            assert_eq!(enc.pending(), 0);
            assert_eq!(out.len(), 11, "one packet per frame");
            assert!(
                out.iter().enumerate().all(|(i, p)| p.ordinal == i as u64),
                "submission order"
            );
            let keys: Vec<u64> = out
                .iter()
                .filter(|p| p.keyframe)
                .map(|p| p.ordinal)
                .collect();
            assert_eq!(
                keys,
                vec![0, 4, 6, 10],
                "GOP of 4, restarted by the forced keyframe"
            );
            assert_eq!(out[10].frame, MockFrame::Black);
            assert_eq!(out[3].frame, MockFrame::Real { id: 3 });
            // The next trial starts at ordinal 0 with a keyframe.
            out.clear();
            enc.encode(FrameInput::Black, false, &mut out).unwrap();
            enc.finish(&mut out).unwrap();
            assert!(out[0].keyframe && out[0].ordinal == 0);
        }
    }

    #[test]
    fn frame_ids_survive_small_frames() {
        let tiny = LaneSpec {
            width: 2,
            height: 2,
            ..spec("1")
        };
        assert_eq!(frame_id(&frame_bytes(&tiny, 0x0403_0201)), 0x0403_0201);
        assert_eq!(
            frame_id(&frame_bytes(&spec("1"), u64::MAX - 5)),
            u64::MAX - 5
        );
        assert_eq!(frame_bytes(&spec("1"), 9).len(), 16);
    }

    #[test]
    fn factory_opens_boxed_sinks_and_rejects_empty_geometry() {
        let factory = mock_factory(MockEncoderConfig::default(), SegmentOptions::default());
        let sink: Box<dyn EncoderSink> = factory.open_lane(&spec("7"), &assignment("7")).unwrap();
        assert_eq!(sink.lane().serial, "7");
        assert!(factory.lane_control("7").is_some());
        assert!(factory.lane_control("8").is_none());
        assert_eq!(factory.backend().opened()[0].1, assignment("7"));
        let empty = LaneSpec {
            width: 0,
            ..spec("9")
        };
        assert!(matches!(
            factory.open_lane(&empty, &assignment("9")),
            Err(SinkError::Encoder { .. })
        ));
    }

    #[test]
    fn read_mock_file_rejects_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.mkv");
        std::fs::write(&path, b"\x1a\x45\xdf\xa3 not a mock").unwrap();
        assert!(read_mock_file(&path).is_err());
        std::fs::write(
            &path,
            format!("{MOCK_FILE_MAGIC}\nF 0 K 7\nF 1 P black\nT MCT_TRUNCATED=2\n"),
        )
        .unwrap();
        let file = read_mock_file(&path).unwrap();
        assert_eq!(file.frame_ids(), vec![Some(7), None]);
        assert_eq!(file.tag(TAG_TRUNCATED), Some("2"));
        assert!(!file.finalized(), "no END line: not finalized");
    }
}
