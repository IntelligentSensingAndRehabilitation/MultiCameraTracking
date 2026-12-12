//! The segment writer: the Rust port of the oracle's fixed
//! `write_image_queue` (`fra:` `write_image_queue` in O, plan Appendix D.6
//! B-49 to B-51), written against an asynchronous encoder.
//!
//! [`SegmentSink`] is the [`EncoderSink`] of one lane. It runs on the lane's
//! `enc-{serial}` thread, owns the lane's encoder and feeds the lane's mux
//! thread ([`crate::mux_stage`]).
//!
//! # What O does, and what this does
//!
//! O's writer opens `{base_filename}.{serial}.mp4` at the first frame, writes
//! **every** frame, and opens a new file whenever a frame's `base_filename`
//! differs from the current one. With no frame it opens nothing. [`model`]
//! holds that rule as a pure function; the tests compare the two.
//!
//! The Rust writer follows the same rule (the rollover test is the
//! `base_filename` comparison) with these additions for an encoder that
//! returns packets several frames late (plan §6.4):
//!
//! 1. every submitted frame pushes the tag of its segment onto a FIFO;
//! 2. the first frame of each segment is a forced keyframe;
//! 3. every packet the encoder returns pops one tag and travels to the mux
//!    with it, so a frame that is still inside the encoder at a rollover
//!    lands in its own segment's file. A rollover needs no drain and no flush;
//! 4. at end of stream the encoder is drained, the FIFO must be empty, and the
//!    mux finalizes every file.
//!
//! # Outcomes other than a clean trial
//!
//! | Event | Outcome |
//! |---|---|
//! | File open, write or finalize error (DV19) | That camera's video stops for the rest of the trial. `push_*` returns [`SinkError::Io`] from then on, at once and without encoding. Nothing blocks: the mux keeps draining. The next trial starts clean. |
//! | Encoder error (v1 behaviour of DV16) | The same, with [`SinkError::Encoder`]; the open file is finalized with `MCT_LANE_FAILED` and `MCT_SINK_DROPPED`. |
//! | [`TrialEnd::Truncate`], the lane's `abort_finalize` ([`LaneControl`]) or the hard abort | The mux finalizes what it has written and tags it `MCT_TRUNCATED`; [`LaneSummary::truncated`] is set. |
//! | The sink is dropped inside a trial, or `end_trial` is called after a failure elsewhere in the engine (DV14a) | The encoder is drained and every file is finalized. |
//!
//! `end_trial` is idempotent: a second call returns the same summary and
//! touches no file.
//!
//! # Frame-count model (plan §6.5)
//!
//! Per lane and trial, `frames_written = frames_pushed − sink_dropped`, where
//! `sink_dropped` counts, in frames, everything pushed after or lost by a
//! stop, and is 0 on a healthy lane. [`sink_dropped`] computes it from a
//! [`LaneSummary`].
//!
//! # For encoder backends (WP31)
//!
//! A backend implements [`LaneBackend`], which opens a [`FrameEncoder`] and a
//! [`MuxerOpener`] for a lane; [`SegmentSinkFactory`] turns it into the
//! engine's [`SinkFactory`]. The encoder converts the raw frame itself
//! (`csc::FrameConverter`) and returns exactly one packet per frame, in
//! submission order.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use crate::capacity::LaneAssignment;
use crate::mux_stage::{
    fdatasync_path, AbortProbe, EncodedPacket, FaultyOpener, IoFaults, LaneShared, MuxConfig,
    MuxEndError, MuxMsg, MuxStage, MuxerOpener, NeverAbort, RingBudget, SendOutcome, StopCause,
};
use crate::sink::{
    EncoderSink, LaneSpec, LaneSummary, PacketKind, RawFrame, SegTag, SegmentRef, SinkError,
    SinkFactory, TrialEnd,
};

// ---------------------------------------------------------------------------
// Encoder backend traits
// ---------------------------------------------------------------------------

/// One frame handed to a [`FrameEncoder`].
#[derive(Debug, Clone, Copy)]
pub enum FrameInput<'a> {
    /// A raw sensor frame; the encoder demosaics and converts it before it
    /// returns.
    Raw(RawFrame<'a>),
    /// A placeholder: a black frame (`Y = 16`, `U = V = 128`).
    Black,
}

/// An error from a [`FrameEncoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeError {
    pub message: String,
}

impl EncodeError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EncodeError {}

/// The encoder of one lane, held from configure to reset.
///
/// Contract: one packet per submitted frame, in submission order (`bf=0`, no
/// frame dropping); a frame submitted with `force_keyframe` comes out as a
/// keyframe. Packets may come out any number of frames late.
pub trait FrameEncoder: Send {
    type Packet: EncodedPacket;

    /// Submit one frame and append every packet that is ready to `out`.
    fn encode(
        &mut self,
        frame: FrameInput<'_>,
        force_keyframe: bool,
        out: &mut Vec<Self::Packet>,
    ) -> Result<(), EncodeError>;

    /// End of stream: append the remaining packets to `out` and leave the
    /// encoder ready for the next trial (flush, or free and reopen).
    fn finish(&mut self, out: &mut Vec<Self::Packet>) -> Result<(), EncodeError>;

    /// Throw away whatever is inside the encoder and leave it ready for the
    /// next trial. Called after a failure or a truncation.
    fn discard(&mut self) -> Result<(), EncodeError>;
}

/// Opens the encoder and the muxer side of a lane. Implemented by the libav
/// backends (WP31) and by `MockBackend`.
pub trait LaneBackend: Send + Sync {
    type Packet: EncodedPacket;
    type Encoder: FrameEncoder<Packet = Self::Packet> + 'static;
    type Opener: MuxerOpener<Packet = Self::Packet>;

    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<(Self::Encoder, Self::Opener), SinkError>;
}

// ---------------------------------------------------------------------------
// Options and the per-lane control handle
// ---------------------------------------------------------------------------

/// What happens to finalized files after the engine published `Idle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Durability {
    /// Nothing, as Python (the first-pass behaviour, plan §14 X9).
    #[default]
    None,
    /// [`EncoderSink::deferred_sync`] runs `fdatasync` on every file the last
    /// trial finalized.
    FdatasyncAfterIdle,
}

/// Settings shared by the lanes of a [`SegmentSinkFactory`].
#[derive(Clone)]
pub struct SegmentOptions {
    /// The packet ring between the encode and the mux thread.
    pub ring: RingBudget,
    /// The period of every timed wait.
    pub tick: Duration,
    /// How long `end_trial` waits for the mux after an abort was requested.
    pub abort_reply_timeout: Duration,
    /// The process-level hard abort (never cleared once set).
    pub hard_abort: Arc<dyn AbortProbe>,
    pub durability: Durability,
    /// Fault injection on the muxer file layer (tests).
    pub io_faults: Option<Arc<dyn IoFaults>>,
}

impl Default for SegmentOptions {
    fn default() -> Self {
        let mux = MuxConfig::default();
        Self {
            ring: mux.ring,
            tick: mux.tick,
            abort_reply_timeout: mux.abort_reply_timeout,
            hard_abort: Arc::new(NeverAbort),
            durability: Durability::None,
            io_faults: None,
        }
    }
}

impl fmt::Debug for SegmentOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentOptions")
            .field("ring", &self.ring)
            .field("tick", &self.tick)
            .field("abort_reply_timeout", &self.abort_reply_timeout)
            .field("hard_abort", &self.hard_abort.is_set())
            .field("durability", &self.durability)
            .field("io_faults", &self.io_faults.is_some())
            .finish()
    }
}

/// The handle through which the engine reaches a lane's video path from
/// another thread than the one that owns the sink.
#[derive(Debug, Clone)]
pub struct LaneControl {
    shared: Arc<LaneShared>,
}

impl LaneControl {
    /// Set the lane's `abort_finalize` latch: the lane's shutdown bound
    /// expired. The mux finalizes what it has written (`MCT_TRUNCATED`), and a
    /// blocked `push_*` or `end_trial` returns. The latch is cleared by the
    /// next `begin_trial`.
    pub fn abort_finalize(&self) {
        self.shared.set_abort_finalize();
    }

    /// Tell the lane how many frames the recorder has refused at admission so
    /// far in this trial; files finalized afterwards carry it as
    /// `MCT_RECORDER_DROPS`.
    pub fn set_recorder_drops(&self, frames: u64) {
        self.shared.set_recorder_drops(frames);
    }

    /// Frames pushed to the sink in the current trial.
    pub fn frames_pushed(&self) -> u64 {
        self.shared.frames_pushed()
    }

    /// Packets written to files in the current trial.
    pub fn packets_written(&self) -> u64 {
        self.shared.packets_written()
    }

    /// `true` once the lane's video stopped in the current trial.
    pub fn video_stopped(&self) -> bool {
        self.shared.stopped()
    }

    /// The largest number of packet bytes that waited in the ring at once.
    pub fn ring_bytes_high_water(&self) -> usize {
        self.shared.ring_bytes_high_water()
    }
}

/// Frames of a trial that were pushed to a lane but are in no file (plan
/// §6.5: decoded frames = `total_acquired − sink_dropped`).
pub fn sink_dropped(summary: &LaneSummary) -> u64 {
    summary.frames_pushed.saturating_sub(summary.frames_written)
}

/// `{base_filename}.{serial}.{extension}`, built without touching dots that
/// are part of `base_filename`.
pub fn segment_path(base_filename: &Path, serial: &str, extension: &str) -> PathBuf {
    let mut name = OsString::from(base_filename.as_os_str());
    name.push(".");
    name.push(serial);
    name.push(".");
    name.push(extension);
    PathBuf::from(name)
}

// ---------------------------------------------------------------------------
// SegmentSink
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrialState {
    /// No trial since the sink was opened, or `begin_trial` failed.
    Idle,
    Active,
    /// `end_trial` ran; the summary is cached.
    Ended,
}

/// The file the lane is currently submitting frames for.
struct CurrentSegment {
    /// The tag of the file: the tag of its first frame.
    tag: SegTag,
    /// The tag of the latest frame.
    last_tag: SegTag,
    base_filename: PathBuf,
    frames: u64,
}

/// The segment writer of one lane. See the module documentation.
pub struct SegmentSink<E: FrameEncoder> {
    spec: LaneSpec,
    encoder: E,
    mux: MuxStage<E::Packet>,
    shared: Arc<LaneShared>,
    hard_abort: Arc<dyn AbortProbe>,
    durability: Durability,
    extension: String,
    state: TrialState,
    current: Option<CurrentSegment>,
    /// The tags of the frames inside the encoder, as runs of equal tags.
    tag_fifo: VecDeque<(SegTag, u64)>,
    scratch: Vec<E::Packet>,
    frames_pushed: u64,
    /// The encoder must be cleared before the next trial.
    encoder_dirty: bool,
    last_summary: LaneSummary,
    /// Files of the last trial that still wait for `deferred_sync`.
    unsynced: Vec<PathBuf>,
}

impl<E: FrameEncoder + 'static> SegmentSink<E> {
    /// Open the sink of one lane and spawn its `mux-{serial}` thread.
    pub fn open<O>(
        spec: LaneSpec,
        encoder: E,
        opener: O,
        options: &SegmentOptions,
    ) -> Result<Self, SinkError>
    where
        O: MuxerOpener<Packet = E::Packet>,
    {
        let shared = LaneShared::new();
        let opener = FaultyOpener::new(opener, options.io_faults.clone());
        let extension = opener.extension().to_owned();
        let config = MuxConfig {
            ring: options.ring,
            tick: options.tick,
            abort_reply_timeout: options.abort_reply_timeout,
            hard_abort: Arc::clone(&options.hard_abort),
        };
        let mux =
            MuxStage::spawn(&spec.serial, opener, config, Arc::clone(&shared)).map_err(|e| {
                SinkError::Encoder {
                    serial: spec.serial.clone(),
                    message: format!("cannot start the mux thread: {e}"),
                }
            })?;
        Ok(Self {
            spec,
            encoder,
            mux,
            shared,
            hard_abort: Arc::clone(&options.hard_abort),
            durability: options.durability,
            extension,
            state: TrialState::Idle,
            current: None,
            tag_fifo: VecDeque::new(),
            scratch: Vec::new(),
            frames_pushed: 0,
            encoder_dirty: false,
            last_summary: LaneSummary::default(),
            unsynced: Vec::new(),
        })
    }

    /// The handle for other threads (shutdown bound, overflow counter).
    pub fn control(&self) -> LaneControl {
        LaneControl {
            shared: Arc::clone(&self.shared),
        }
    }

    /// The summary of the last ended trial. Also available after an
    /// `end_trial` that returned an error.
    pub fn last_summary(&self) -> &LaneSummary {
        &self.last_summary
    }

    fn serial(&self) -> String {
        self.spec.serial.clone()
    }

    fn protocol(&self, message: impl Into<String>) -> SinkError {
        SinkError::Protocol {
            serial: self.serial(),
            message: message.into(),
        }
    }

    fn aborting(&self) -> bool {
        self.shared.abort_finalize() || self.hard_abort.is_set()
    }

    /// The [`SinkError`] for the recorded stop cause.
    fn stop_error(&self) -> SinkError {
        let serial = self.serial();
        let Some(cause) = self.shared.stop_cause() else {
            return SinkError::Encoder {
                serial,
                message: "the lane's video stopped".into(),
            };
        };
        match cause.io_parts() {
            Some((path, source)) => SinkError::Io {
                serial,
                path,
                source,
            },
            None => SinkError::Encoder {
                serial,
                message: cause.to_string(),
            },
        }
    }

    /// Stop the lane's video from the encode side and tell the mux.
    fn stop_from_encoder(&mut self, message: String) -> SinkError {
        self.encoder_dirty = true;
        self.tag_fifo.clear();
        self.scratch.clear();
        if self.shared.stop(StopCause::Encoder {
            message: message.clone(),
        }) {
            tracing::error!(serial = %self.spec.serial, %message, "encoder failed; lane video stopped");
        }
        // The mux finalizes what it has; if it cannot be told (aborting or
        // gone) it finalizes on its own path.
        let _ = self.mux.send_control(MuxMsg::Fail { reason: message });
        self.stop_error()
    }

    fn mux_gone(&mut self) -> SinkError {
        self.stop_from_encoder("the mux thread exited".into())
    }

    /// Common entry of `push_frame` and `push_placeholders`: `Ok(true)` to
    /// encode, `Ok(false)` to skip silently (the lane is being truncated).
    fn admit(&mut self, frames: u64) -> Result<bool, SinkError> {
        if self.state != TrialState::Active {
            return Err(self.protocol("frame pushed outside a trial"));
        }
        self.frames_pushed += frames;
        self.shared.add_frames_pushed(frames);
        if self.shared.stopped() {
            self.encoder_dirty = true;
            return Err(self.stop_error());
        }
        if self.aborting() {
            self.encoder_dirty = true;
            return Ok(false);
        }
        Ok(true)
    }

    /// O's rollover rule. Returns the tag of the file the frame goes to and
    /// whether the frame starts that file.
    fn route(&mut self, segment: SegmentRef<'_>) -> Result<(SegTag, bool), SinkError> {
        if let Some(cur) = &mut self.current {
            if segment.tag < cur.last_tag {
                let message = format!(
                    "segment tag went backwards ({} after {})",
                    segment.tag.0, cur.last_tag.0
                );
                return Err(self.protocol(message));
            }
            if segment.base_filename.as_os_str() == cur.base_filename.as_os_str() {
                cur.last_tag = segment.tag;
                return Ok((cur.tag, false));
            }
            if segment.tag == cur.last_tag {
                let message = format!(
                    "base_filename changed to {} within segment tag {}",
                    segment.base_filename.display(),
                    segment.tag.0
                );
                return Err(self.protocol(message));
            }
            let seal = MuxMsg::Seal {
                tag: cur.tag,
                frames: cur.frames,
            };
            if self.mux.send_control(seal) == SendOutcome::Gone {
                return Err(self.mux_gone());
            }
        }
        let path = segment_path(segment.base_filename, &self.spec.serial, &self.extension);
        self.current = Some(CurrentSegment {
            tag: segment.tag,
            last_tag: segment.tag,
            base_filename: segment.base_filename.to_owned(),
            frames: 0,
        });
        if self.mux.send_control(MuxMsg::Segment {
            tag: segment.tag,
            path,
        }) == SendOutcome::Gone
        {
            return Err(self.mux_gone());
        }
        Ok((segment.tag, true))
    }

    /// Submit one frame to the encoder and forward what comes out.
    fn submit(
        &mut self,
        tag: SegTag,
        input: FrameInput<'_>,
        force_keyframe: bool,
    ) -> Result<(), SinkError> {
        match self.tag_fifo.back_mut() {
            Some((last, n)) if *last == tag => *n += 1,
            _ => self.tag_fifo.push_back((tag, 1)),
        }
        if let Some(cur) = &mut self.current {
            cur.frames += 1;
        }
        self.encoder_dirty = true;
        if let Err(e) = self
            .encoder
            .encode(input, force_keyframe, &mut self.scratch)
        {
            return Err(self.stop_from_encoder(e.message));
        }
        self.forward()
    }

    /// Send the packets in `scratch` to the mux, each with the tag of the
    /// frame it encodes.
    fn forward(&mut self) -> Result<(), SinkError> {
        let mut packets = std::mem::take(&mut self.scratch);
        let mut result = Ok(());
        for packet in packets.drain(..) {
            if result.is_err() {
                continue;
            }
            let Some((tag, left)) = self.tag_fifo.front_mut() else {
                result = Err(self.stop_from_encoder(
                    "the encoder returned more packets than frames were submitted".into(),
                ));
                continue;
            };
            let tag = *tag;
            *left -= 1;
            if *left == 0 {
                self.tag_fifo.pop_front();
            }
            match self.mux.send_packet(tag, PacketKind::Encoded(packet)) {
                SendOutcome::Sent | SendOutcome::Dropped => {}
                SendOutcome::Gone => result = Err(self.mux_gone()),
            }
        }
        // Keep the allocation for the next frame.
        self.scratch = packets;
        result?;
        if self.shared.stopped() {
            // The mux failed (DV19) while this frame was being encoded.
            return Err(self.stop_error());
        }
        Ok(())
    }

    fn check_frame(&self, frame: &RawFrame<'_>) -> Result<(), SinkError> {
        let (w, h) = (self.spec.width as usize, self.spec.height as usize);
        let stride = frame.stride as usize;
        let needed = if h == 0 { 0 } else { stride * (h - 1) + w };
        if stride < w || frame.data.len() < needed {
            return Err(self.protocol(format!(
                "frame of {} bytes with stride {stride} does not hold {w}x{h} pixels",
                frame.data.len()
            )));
        }
        Ok(())
    }

    /// Bring the encoder back to a clean state between trials.
    fn clear_encoder(&mut self) -> Result<(), SinkError> {
        self.tag_fifo.clear();
        self.scratch.clear();
        if self.encoder_dirty {
            self.encoder.discard().map_err(|e| SinkError::Encoder {
                serial: self.serial(),
                message: format!("cannot reset the encoder: {}", e.message),
            })?;
            self.encoder_dirty = false;
        }
        Ok(())
    }
}

impl<E: FrameEncoder + 'static> EncoderSink for SegmentSink<E> {
    fn lane(&self) -> &LaneSpec {
        &self.spec
    }

    fn begin_trial(&mut self) -> Result<(), SinkError> {
        if self.state == TrialState::Active {
            return Err(self.protocol("begin_trial inside a trial"));
        }
        if self.hard_abort.is_set() {
            // A process past its SIGTERM bound starts no new trial.
            return Err(SinkError::Encoder {
                serial: self.serial(),
                message: "the process is shutting down (hard abort)".into(),
            });
        }
        self.clear_encoder()?;
        self.shared.begin_trial();
        self.frames_pushed = 0;
        self.current = None;
        self.unsynced.clear();
        match self.mux.send_control(MuxMsg::Begin) {
            SendOutcome::Sent => {}
            SendOutcome::Dropped => {
                return Err(SinkError::Encoder {
                    serial: self.serial(),
                    message: "the mux thread did not accept a new trial".into(),
                });
            }
            SendOutcome::Gone => {
                return Err(SinkError::Encoder {
                    serial: self.serial(),
                    message: "the mux thread exited".into(),
                });
            }
        }
        self.state = TrialState::Active;
        Ok(())
    }

    fn push_frame(
        &mut self,
        segment: SegmentRef<'_>,
        frame: RawFrame<'_>,
    ) -> Result<(), SinkError> {
        if !self.admit(1)? {
            return Ok(());
        }
        self.check_frame(&frame)?;
        let (tag, first) = self.route(segment)?;
        self.submit(tag, FrameInput::Raw(frame), first)
    }

    fn push_placeholders(&mut self, segment: SegmentRef<'_>, count: u32) -> Result<(), SinkError> {
        if count == 0 {
            return if self.state == TrialState::Active {
                Ok(())
            } else {
                Err(self.protocol("placeholders pushed outside a trial"))
            };
        }
        if !self.admit(u64::from(count))? {
            return Ok(());
        }
        // v1 (plan §14 X1): placeholders are encoded as normal black frames.
        let (tag, mut first) = self.route(segment)?;
        for _ in 0..count {
            self.submit(tag, FrameInput::Black, first)?;
            first = false;
            if self.aborting() {
                break;
            }
        }
        Ok(())
    }

    fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
        match self.state {
            TrialState::Idle => return Ok(LaneSummary::default()),
            TrialState::Ended => return Ok(self.last_summary.clone()),
            TrialState::Active => {}
        }
        if end == TrialEnd::Truncate {
            self.shared.set_abort_finalize();
        }
        if !self.shared.stopped() && !self.aborting() {
            if let Some(cur) = &self.current {
                let seal = MuxMsg::Seal {
                    tag: cur.tag,
                    frames: cur.frames,
                };
                if self.mux.send_control(seal) == SendOutcome::Gone {
                    let _ = self.mux_gone();
                }
            }
            // End of stream: release the encoder's tail and route it by tag.
            match self.encoder.finish(&mut self.scratch) {
                Ok(()) => {
                    self.encoder_dirty = false;
                    if self.forward().is_ok() && !self.tag_fifo.is_empty() && !self.aborting() {
                        let left: u64 = self.tag_fifo.iter().map(|(_, n)| n).sum();
                        let _ = self.stop_from_encoder(format!(
                            "{left} frame(s) never came out of the encoder"
                        ));
                    }
                }
                Err(e) => {
                    let _ = self.stop_from_encoder(e.message);
                }
            }
        }
        let reset = self.clear_encoder();
        self.current = None;
        self.state = TrialState::Ended;
        let report = match self.mux.end(end) {
            Ok(report) => report,
            Err(e) => {
                self.last_summary = LaneSummary {
                    frames_pushed: self.frames_pushed,
                    frames_written: 0,
                    files: Vec::new(),
                    truncated: true,
                };
                let source = match e {
                    MuxEndError::Gone => std::io::Error::other(e.to_string()),
                    MuxEndError::Unresponsive => {
                        std::io::Error::new(std::io::ErrorKind::TimedOut, e.to_string())
                    }
                };
                return Err(SinkError::Io {
                    serial: self.serial(),
                    path: PathBuf::new(),
                    source,
                });
            }
        };
        let summary = LaneSummary {
            frames_pushed: self.frames_pushed,
            frames_written: report.frames_written,
            files: report.files,
            truncated: report.truncated,
        };
        let dropped = sink_dropped(&summary);
        if dropped != 0 {
            // The run-log record of the loss (plan §6.5, queue design R4).
            tracing::error!(
                serial = %self.spec.serial,
                frames_pushed = summary.frames_pushed,
                frames_written = summary.frames_written,
                sink_dropped = dropped,
                truncated = summary.truncated,
                cause = %report.stop_cause.as_ref().map(ToString::to_string).unwrap_or_default(),
                "lane video is incomplete"
            );
        }
        self.unsynced = summary.files.clone();
        self.last_summary = summary.clone();
        reset?;
        Ok(summary)
    }

    fn deferred_sync(&mut self) -> Result<(), SinkError> {
        let files = std::mem::take(&mut self.unsynced);
        if self.durability == Durability::None {
            return Ok(());
        }
        for path in files {
            fdatasync_path(&path).map_err(|source| SinkError::Io {
                serial: self.serial(),
                path,
                source,
            })?;
        }
        Ok(())
    }
}

impl<E: FrameEncoder> Drop for SegmentSink<E> {
    /// A sink dropped inside a trial (teardown failure, a panic unwinding the
    /// encode thread) still drains its encoder and lets the mux finalize every
    /// file (DV14a). The mux thread finalizes when its sender goes away.
    fn drop(&mut self) {
        if self.state != TrialState::Active || self.shared.stopped() {
            return;
        }
        if self.shared.abort_finalize() || self.hard_abort.is_set() {
            return;
        }
        if let Some(cur) = &self.current {
            let _ = self.mux.send_control(MuxMsg::Seal {
                tag: cur.tag,
                frames: cur.frames,
            });
        }
        if self.encoder.finish(&mut self.scratch).is_ok() {
            for packet in self.scratch.drain(..) {
                let Some((tag, left)) = self.tag_fifo.front_mut() else {
                    break;
                };
                let tag = *tag;
                *left -= 1;
                if *left == 0 {
                    self.tag_fifo.pop_front();
                }
                let _ = self.mux.send_packet(tag, PacketKind::Encoded(packet));
            }
        }
        if !self.tag_fifo.is_empty() {
            // Frames are missing: do not let the mux assert the sealed count.
            let _ = self.mux.send_control(MuxMsg::Fail {
                reason: "the sink was dropped with frames inside the encoder".into(),
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

/// The engine's [`SinkFactory`] over any [`LaneBackend`].
pub struct SegmentSinkFactory<B: LaneBackend> {
    backend: B,
    options: SegmentOptions,
    lanes: Mutex<HashMap<String, LaneControl>>,
}

impl<B: LaneBackend> SegmentSinkFactory<B> {
    pub fn new(backend: B, options: SegmentOptions) -> Self {
        Self {
            backend,
            options,
            lanes: Mutex::new(HashMap::new()),
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn options(&self) -> &SegmentOptions {
        &self.options
    }

    /// The control handle of the sink most recently opened for `serial`.
    pub fn lane_control(&self, serial: &str) -> Option<LaneControl> {
        self.lanes.lock().get(serial).cloned()
    }

    /// Open a lane and return the concrete sink.
    pub fn open_segment_sink(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<SegmentSink<B::Encoder>, SinkError> {
        let (encoder, opener) = self.backend.open_lane(spec, assignment)?;
        let sink = SegmentSink::open(spec.clone(), encoder, opener, &self.options)?;
        self.lanes
            .lock()
            .insert(spec.serial.clone(), sink.control());
        Ok(sink)
    }
}

impl<B: LaneBackend> SinkFactory for SegmentSinkFactory<B> {
    fn open_lane(
        &self,
        spec: &LaneSpec,
        assignment: &LaneAssignment,
    ) -> Result<Box<dyn EncoderSink>, SinkError> {
        Ok(Box::new(self.open_segment_sink(spec, assignment)?))
    }
}

// ---------------------------------------------------------------------------
// The oracle's rule as a pure function
// ---------------------------------------------------------------------------

/// O's fixed `write_image_queue` as a pure function over the image-queue
/// items, and the §6.5 count model derived from it. The tests hold
/// [`SegmentSink`] to this model and the model to O's recorded output.
pub mod model {
    /// One `cv2.VideoWriter` opened by the writer.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ModelFile<B, T> {
        /// The `base_filename` the writer was opened for.
        pub base_filename: B,
        /// The frames written to it, in order.
        pub frames: Vec<T>,
    }

    /// Run O's writer loop over `(base_filename, frame)` items:
    ///
    /// ```text
    /// if out_video is None or frame["base_filename"] != base_filename:
    ///     release the current writer, open one for frame["base_filename"]
    /// out_video.write(im)
    /// ```
    ///
    /// Every item is written; no item opens no file. The result lists the
    /// writers in the order they were opened.
    pub fn write_image_queue<B: PartialEq, T>(
        items: impl IntoIterator<Item = (B, T)>,
    ) -> Vec<ModelFile<B, T>> {
        let mut files: Vec<ModelFile<B, T>> = Vec::new();
        for (base_filename, frame) in items {
            match files.last_mut() {
                Some(open) if open.base_filename == base_filename => open.frames.push(frame),
                _ => files.push(ModelFile {
                    base_filename,
                    frames: vec![frame],
                }),
            }
        }
        files
    }

    /// The §6.5 frame-count model of one camera: the decoded frames per file,
    /// which sum to the number of image-queue puts (`total_acquired`, plus the
    /// frames put before a `bad_frames` exception), and a file iff ≥ 1 frame.
    pub fn frames_per_file<B, T>(files: &[ModelFile<B, T>]) -> Vec<u64> {
        files.iter().map(|f| f.frames.len() as u64).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::model::{frames_per_file, write_image_queue, ModelFile};
    use super::*;

    #[test]
    fn model_writes_every_frame_and_rolls_over_on_base_filename() {
        let items = [("a", 1), ("a", 2), ("b", 3), ("b", 4), ("b", 5), ("c", 6)];
        let files = write_image_queue(items);
        assert_eq!(
            files,
            vec![
                ModelFile {
                    base_filename: "a",
                    frames: vec![1, 2]
                },
                ModelFile {
                    base_filename: "b",
                    frames: vec![3, 4, 5]
                },
                ModelFile {
                    base_filename: "c",
                    frames: vec![6]
                },
            ]
        );
        assert_eq!(frames_per_file(&files), vec![2, 3, 1]);
    }

    #[test]
    fn model_zero_and_one_frame_cameras() {
        // Round 3 (D2): a 0-frame camera has no file, a 1-frame camera has a
        // 1-frame file; the unfixed writer crashed on both.
        assert!(write_image_queue(Vec::<(&str, u8)>::new()).is_empty());
        let one = write_image_queue([("a", 7u8)]);
        assert_eq!(frames_per_file(&one), vec![1]);
    }

    #[test]
    fn model_reopens_a_name_it_returns_to() {
        // O compares with the current name only, so A, B, A opens A twice
        // (the second open overwrites the first on disk).
        let files = write_image_queue([("a", 1), ("b", 2), ("a", 3)]);
        assert_eq!(frames_per_file(&files), vec![1, 1, 1]);
    }

    #[test]
    fn segment_path_keeps_dots_of_the_base_filename() {
        assert_eq!(
            segment_path(
                Path::new("/data/p1/trial.v2_20260101_120000"),
                "21212121",
                "mkv"
            ),
            PathBuf::from("/data/p1/trial.v2_20260101_120000.21212121.mkv")
        );
    }

    #[test]
    fn sink_dropped_is_pushed_minus_written() {
        let s = LaneSummary {
            frames_pushed: 10,
            frames_written: 7,
            ..LaneSummary::default()
        };
        assert_eq!(sink_dropped(&s), 3);
        assert_eq!(sink_dropped(&LaneSummary::default()), 0);
    }

    #[test]
    fn default_options_follow_the_first_pass_scope() {
        let o = SegmentOptions::default();
        assert_eq!(o.durability, Durability::None, "no fsync, as Python (X9)");
        assert_eq!(o.ring.bytes, RingBudget::MIN_BYTES);
        assert!(!o.hard_abort.is_set());
        assert!(o.io_faults.is_none());
        assert!(format!("{o:?}").contains("durability: None"));
    }
}
