//! Owning wrappers for a libavcodec video encoder and its input frame.

use std::ptr;

use super::hw::{DeviceFrame, HwFrames};
use super::{check, cstring, init, sys, AvError, Dict};
use crate::csc::{chroma_dims, ChromaLayout, ChromaMut, ColorRange, Yuv420Mut};

/// Everything needed to open one encoder context. Built by
/// [`x265_cpu`](crate::x265_cpu) for the CPU encoders and by
/// [`mkv_nvenc`](crate::mkv_nvenc) for NVENC, so that both follow the one
/// stream contract of plan §6.4.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderParams {
    /// The libavcodec encoder name (`libx265`, `hevc_nvenc`, ...).
    pub name: String,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Input layout: I420 (`yuv420p`) or NV12.
    pub layout: ChromaLayout,
    /// The frame rate as a reduced rational `(num, den)`; the context's time
    /// base is its inverse, so frame `i` has PTS `i`.
    pub fps: (u32, u32),
    /// Keyframe interval in frames (`g`).
    pub gop: u32,
    /// The sample range tagged in the stream.
    pub color_range: ColorRange,
    /// Fixed quantiser (`q:v`) for encoders without a private quality option
    /// (mpeg4).
    pub qscale: Option<u32>,
    /// `threads`: `Some(0)` lets the encoder choose, `None` keeps libavcodec's
    /// default of one.
    pub threads: Option<u32>,
    /// Encoder options (generic and private), applied through
    /// `avcodec_open2`. An option the encoder does not know is an error.
    pub options: Vec<(String, String)>,
}

/// What [`Encoder::receive`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Received {
    /// One packet is in [`Encoder::packet`]; it is valid until the next
    /// `receive`.
    Packet {
        /// `AV_PKT_FLAG_KEY`: the packet starts with a keyframe.
        key: bool,
        /// Payload size in bytes.
        size: usize,
    },
    /// The encoder needs more input before it can output a packet.
    Again,
    /// The encoder is fully drained (only after [`Encoder::send_eof`]).
    Eof,
}

/// One open encoder context and its output packet.
pub struct Encoder {
    ctx: *mut sys::AVCodecContext,
    packet: *mut sys::AVPacket,
    name: String,
    supports_flush: bool,
}

// SAFETY: the context and packet are owned exclusively; libavcodec contexts
// may move between threads as long as one thread uses them at a time, which
// `&mut self` guarantees.
unsafe impl Send for Encoder {}

impl Encoder {
    /// Open an encoder. Fails if the encoder is not in this FFmpeg build, an
    /// option is unknown, or the encoder refuses the parameters (for NVENC:
    /// also if the driver library or a session is unavailable).
    pub fn open(params: &EncoderParams) -> Result<Self, AvError> {
        Self::open_with(params, None)
    }

    /// [`Encoder::open`] with device frames as input: the context gets the
    /// device's pixel format (`pix_fmt = CUDA` or `VAAPI`), `sw_pix_fmt` from `params.layout` and its own
    /// reference to `frames` as `hw_frames_ctx`, so the encoder runs in that frames
    /// context's device. Frames are then sent with
    /// [`Encoder::send_device`].
    pub fn open_with(params: &EncoderParams, frames: Option<HwFrames<'_>>) -> Result<Self, AvError> {
        init();
        let name = cstring(&params.name, "avcodec_find_encoder_by_name")?;
        let invalid = |what: String| AvError::new(sys::AVERROR(libc::EINVAL), what);
        let to_int = |value: u32, what: &str| {
            libc::c_int::try_from(value).map_err(|_| invalid(format!("{what} {value} out of range")))
        };
        let (width, height) = (to_int(params.width, "width")?, to_int(params.height, "height")?);
        let (num, den) = (to_int(params.fps.0, "fps numerator")?, to_int(params.fps.1, "fps denominator")?);
        if width == 0 || height == 0 || num == 0 || den == 0 {
            return Err(invalid(format!(
                "{}: invalid geometry {}x{} or frame rate {}/{}",
                params.name, params.width, params.height, params.fps.0, params.fps.1
            )));
        }
        let gop = to_int(params.gop.max(1), "gop")?;

        // SAFETY: plain libavcodec calls on pointers checked for null; the
        // context is owned by `this` from the moment it exists, so every
        // early return frees it through `Drop`.
        unsafe {
            let codec = sys::avcodec_find_encoder_by_name(name.as_ptr());
            if codec.is_null() {
                return Err(AvError::new(
                    sys::AVERROR_ENCODER_NOT_FOUND,
                    format!("encoder {} is not in this FFmpeg build", params.name),
                ));
            }
            let ctx = sys::avcodec_alloc_context3(codec);
            let packet = sys::av_packet_alloc();
            let this = Self {
                ctx,
                packet,
                name: params.name.clone(),
                supports_flush: ((*codec).capabilities as u32) & sys::AV_CODEC_CAP_ENCODER_FLUSH != 0,
            };
            if ctx.is_null() || packet.is_null() {
                return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "avcodec_alloc_context3"));
            }

            (*ctx).width = width;
            (*ctx).height = height;
            (*ctx).pix_fmt = pixel_format(params.layout);
            if let Some(frames) = frames {
                (*ctx).sw_pix_fmt = pixel_format(params.layout);
                (*ctx).pix_fmt = frames.pixel_format();
                (*ctx).hw_frames_ctx = sys::av_buffer_ref(frames.frames_ref());
                if (*ctx).hw_frames_ctx.is_null() {
                    return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_buffer_ref(hw_frames_ctx)"));
                }
            }
            (*ctx).time_base = sys::AVRational { num: den, den: num };
            (*ctx).framerate = sys::AVRational { num, den };
            (*ctx).gop_size = gop;
            (*ctx).max_b_frames = 0;
            (*ctx).color_range = match params.color_range {
                ColorRange::Limited => sys::AVColorRange::AVCOL_RANGE_MPEG,
                ColorRange::Full => sys::AVColorRange::AVCOL_RANGE_JPEG,
            };
            (*ctx).colorspace = sys::AVColorSpace::AVCOL_SPC_SMPTE170M;
            (*ctx).color_primaries = sys::AVColorPrimaries::AVCOL_PRI_SMPTE170M;
            (*ctx).color_trc = sys::AVColorTransferCharacteristic::AVCOL_TRC_SMPTE170M;
            // Matroska needs the parameter sets in the track header.
            (*ctx).flags |= sys::AV_CODEC_FLAG_GLOBAL_HEADER as libc::c_int;
            if let Some(q) = params.qscale {
                (*ctx).flags |= sys::AV_CODEC_FLAG_QSCALE as libc::c_int;
                (*ctx).global_quality = to_int(q, "qscale")? * sys::FF_QP2LAMBDA;
            }
            if let Some(threads) = params.threads {
                (*ctx).thread_count = to_int(threads, "threads")?;
            }

            let mut options = Dict::new();
            for (key, value) in &params.options {
                options.set(key, value)?;
            }
            check(
                sys::avcodec_open2(ctx, codec, &mut options.0),
                &format!("avcodec_open2({})", params.name),
            )?;
            let unknown = options.keys();
            if !unknown.is_empty() {
                return Err(invalid(format!(
                    "{}: unknown encoder option(s) {unknown:?}",
                    params.name
                )));
            }
            if (*ctx).extradata.is_null() || (*ctx).extradata_size <= 0 {
                return Err(invalid(format!(
                    "{}: the encoder produced no global header",
                    params.name
                )));
            }
            Ok(this)
        }
    }

    /// The libavcodec encoder name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `true` if the encoder advertises `AV_CODEC_CAP_ENCODER_FLUSH`, i.e. it
    /// can be reused after an EOF drain with [`Encoder::flush`]. In FFmpeg
    /// 4.4.2 the NVENC encoders do and libx265, libx264 and mpeg4 do not
    /// (gate G1, `gates/RESULTS.md`).
    pub fn supports_flush(&self) -> bool {
        self.supports_flush
    }

    /// Reset the encoder after a drain so that it accepts frames again.
    /// Only valid when [`Encoder::supports_flush`] is `true`.
    pub fn flush(&mut self) {
        debug_assert!(self.supports_flush, "{} cannot be flushed", self.name);
        // SAFETY: the context is open.
        unsafe { sys::avcodec_flush_buffers(self.ctx) };
    }

    /// Submit one frame with the given PTS (in frames). `force_idr` asks for
    /// an IDR frame (`pict_type = I`; the encoders are opened with
    /// `forced-idr=1` where that option exists).
    ///
    /// Returns `Ok(false)` if the encoder's output must be read first
    /// (`EAGAIN`); the frame was not consumed and the call must be repeated
    /// after [`Encoder::receive`].
    pub fn send(&mut self, frame: &mut VideoFrame, pts: i64, force_idr: bool) -> Result<bool, AvError> {
        self.send_raw(frame.frame, pts, force_idr)
    }

    /// [`Encoder::send`] for an encoder opened with device frames
    /// ([`Encoder::open_with`]). The encoder takes its own reference to the
    /// device frame; the caller must not write its memory again.
    pub fn send_device(&mut self, frame: &mut DeviceFrame, pts: i64, force_idr: bool) -> Result<bool, AvError> {
        self.send_raw(frame.frame, pts, force_idr)
    }

    fn send_raw(&mut self, frame: *mut sys::AVFrame, pts: i64, force_idr: bool) -> Result<bool, AvError> {
        // SAFETY: both pointers are valid; the encoder takes its own
        // reference to (or a copy of) the frame data.
        let ret = unsafe {
            (*frame).pts = pts;
            // With a fixed quantiser libavcodec's MPEG-4 Part 2 encoder takes the
            // quantiser from each frame's `quality`, not from the context: left at
            // 0 it encodes at qmin (2) whatever `global_quality` says. The ffmpeg
            // CLI copies `global_quality` into every frame; so do we.
            if (*self.ctx).flags & sys::AV_CODEC_FLAG_QSCALE as libc::c_int != 0 {
                (*frame).quality = (*self.ctx).global_quality;
            }
            (*frame).pict_type = if force_idr {
                sys::AVPictureType::AV_PICTURE_TYPE_I
            } else {
                sys::AVPictureType::AV_PICTURE_TYPE_NONE
            };
            sys::avcodec_send_frame(self.ctx, frame)
        };
        if ret == sys::AVERROR(libc::EAGAIN) {
            return Ok(false);
        }
        check(ret, &format!("avcodec_send_frame({})", self.name))?;
        Ok(true)
    }

    /// Signal end of stream. Afterwards [`Encoder::receive`] returns the
    /// remaining packets and then [`Received::Eof`].
    pub fn send_eof(&mut self) -> Result<(), AvError> {
        // SAFETY: a null frame is the documented EOF signal.
        let ret = unsafe { sys::avcodec_send_frame(self.ctx, ptr::null()) };
        // A second EOF is reported as AVERROR_EOF; the drain state is the same.
        if ret == sys::AVERROR_EOF {
            return Ok(());
        }
        check(ret, &format!("avcodec_send_frame({}, EOF)", self.name))?;
        Ok(())
    }

    /// Read the next packet, if one is ready.
    pub fn receive(&mut self) -> Result<Received, AvError> {
        // SAFETY: the packet is ours; receive_packet unrefs it first.
        let ret = unsafe { sys::avcodec_receive_packet(self.ctx, self.packet) };
        if ret == sys::AVERROR(libc::EAGAIN) {
            return Ok(Received::Again);
        }
        if ret == sys::AVERROR_EOF {
            return Ok(Received::Eof);
        }
        check(ret, &format!("avcodec_receive_packet({})", self.name))?;
        // SAFETY: a successful receive filled the packet.
        let (flags, size) = unsafe { ((*self.packet).flags, (*self.packet).size) };
        Ok(Received::Packet {
            key: flags & sys::AV_PKT_FLAG_KEY != 0,
            size: usize::try_from(size).unwrap_or(0),
        })
    }

    /// The packet of the last [`Received::Packet`], for the muxer.
    pub(crate) fn packet(&mut self) -> *mut sys::AVPacket {
        self.packet
    }

    /// The open context, for `avcodec_parameters_from_context`.
    pub(crate) fn context(&self) -> *const sys::AVCodecContext {
        self.ctx
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: frees what `open` allocated; both functions accept a
        // pointer to null.
        unsafe {
            sys::av_packet_free(&mut self.packet);
            sys::avcodec_free_context(&mut self.ctx);
        }
    }
}

fn pixel_format(layout: ChromaLayout) -> sys::AVPixelFormat {
    match layout {
        ChromaLayout::Planar => sys::AVPixelFormat::AV_PIX_FMT_YUV420P,
        ChromaLayout::Nv12 => sys::AVPixelFormat::AV_PIX_FMT_NV12,
    }
}

/// One reference-counted 4:2:0 input frame (`AVFrame`).
pub struct VideoFrame {
    pub(super) frame: *mut sys::AVFrame,
    width: usize,
    height: usize,
    layout: ChromaLayout,
}

// SAFETY: the frame is owned exclusively; its buffers are plain memory.
unsafe impl Send for VideoFrame {}

impl VideoFrame {
    /// Allocate a frame of the given geometry and layout. The contents are
    /// unspecified until written.
    pub fn new(width: u32, height: u32, layout: ChromaLayout) -> Result<Self, AvError> {
        let invalid = || AvError::new(sys::AVERROR(libc::EINVAL), format!("frame size {width}x{height}"));
        let (w, h) = (
            libc::c_int::try_from(width).map_err(|_| invalid())?,
            libc::c_int::try_from(height).map_err(|_| invalid())?,
        );
        if w == 0 || h == 0 {
            return Err(invalid());
        }
        // SAFETY: allocation calls; the frame is owned by `this` before the
        // fallible buffer allocation, so an error frees it.
        unsafe {
            let frame = sys::av_frame_alloc();
            if frame.is_null() {
                return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_frame_alloc"));
            }
            let this = Self { frame, width: width as usize, height: height as usize, layout };
            (*frame).format = pixel_format(layout) as libc::c_int;
            (*frame).width = w;
            (*frame).height = h;
            check(sys::av_frame_get_buffer(frame, 0), "av_frame_get_buffer")?;
            Ok(this)
        }
    }

    /// The planes as a conversion destination.
    ///
    /// The frame is made writable first: if an encoder still holds a
    /// reference to the previous contents (mpeg4 keeps its input), libav
    /// gives this frame fresh buffers instead of overwriting them.
    pub fn planes_mut(&mut self) -> Result<Yuv420Mut<'_>, AvError> {
        let (_, chroma_rows) = chroma_dims(self.width, self.height);
        // SAFETY: after av_frame_make_writable the frame owns its buffers
        // exclusively. av_frame_get_buffer allocates at least
        // `linesize * height` bytes per plane (the height is padded up), with
        // positive line sizes, and the planes do not overlap. The slices
        // borrow `self` mutably, so nothing else touches the frame meanwhile.
        unsafe {
            check(sys::av_frame_make_writable(self.frame), "av_frame_make_writable")?;
            let f = &*self.frame;
            let stride = |i: usize| f.linesize[i] as usize;
            let y = std::slice::from_raw_parts_mut(f.data[0], stride(0) * self.height);
            let chroma = match self.layout {
                ChromaLayout::Planar => ChromaMut::Planar {
                    u: std::slice::from_raw_parts_mut(f.data[1], stride(1) * chroma_rows),
                    v: std::slice::from_raw_parts_mut(f.data[2], stride(2) * chroma_rows),
                    stride: stride(1),
                },
                ChromaLayout::Nv12 => ChromaMut::Nv12 {
                    uv: std::slice::from_raw_parts_mut(f.data[1], stride(1) * chroma_rows),
                    stride: stride(1),
                },
            };
            Ok(Yuv420Mut { y, y_stride: stride(0), chroma })
        }
    }
}

impl Drop for VideoFrame {
    fn drop(&mut self) {
        // SAFETY: frees the frame we own.
        unsafe { sys::av_frame_free(&mut self.frame) };
    }
}
