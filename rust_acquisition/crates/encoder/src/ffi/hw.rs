//! CUDA device frames for the NVENC encoders: an `AVHWDeviceContext`
//! (`AV_HWDEVICE_TYPE_CUDA`) on the lane's GPU, an `AVHWFramesContext` of NV12
//! device frames, and the [`CopyEngine`] that uploads into them from pinned
//! host memory in the device context's own CUDA context.
//!
//! The encoder is opened with this frames context (`pix_fmt = CUDA`,
//! `sw_pix_fmt = NV12`, `hw_frames_ctx`), so NVENC runs in the same CUDA
//! context as the copies and reads its input from device memory; the host
//! memory traffic is only what the paced upload issues.
//!
//! [`VaapiFrames`] is the same for the VAAPI encoders, without the paced
//! upload: an integrated GPU shares the host's memory.

use std::ffi::c_void;
use std::ptr;

use super::enc::VideoFrame;
use super::{check, sys, AvError};
use crate::csc::{chroma_dims, ChromaMut, Yuv420Mut};
use crate::cuda::driver::{CuContext, CudaError, PinnedBuffer, Stream};
use crate::cuda::upload::{CopyEngine, Region};

/// `AVCUDADeviceContext` of FFmpeg 4.4 (`libavutil/hwcontext_cuda.h`), which
/// the generated bindings do not include (it needs `cuda.h`).
#[repr(C)]
struct AvCudaDeviceContext {
    cuda_ctx: CuContext,
    stream: *mut c_void,
    internal: *mut c_void,
}

/// Frames in the pool before it grows. The pool is dynamic; this only avoids
/// allocations during the first frames of a trial.
const INITIAL_POOL: libc::c_int = 4;

/// The device frames an encoder is opened on.
#[derive(Clone, Copy)]
pub enum HwFrames<'a> {
    /// CUDA frames (NVENC).
    Cuda(&'a CudaFrames),
    /// VAAPI surfaces.
    Vaapi(&'a VaapiFrames),
}

impl HwFrames<'_> {
    pub(crate) fn pixel_format(self) -> sys::AVPixelFormat {
        match self {
            Self::Cuda(_) => sys::AVPixelFormat::AV_PIX_FMT_CUDA,
            Self::Vaapi(_) => sys::AVPixelFormat::AV_PIX_FMT_VAAPI,
        }
    }

    pub(crate) fn frames_ref(self) -> *mut sys::AVBufferRef {
        match self {
            Self::Cuda(frames) => frames.frames_ref(),
            Self::Vaapi(frames) => frames.frames,
        }
    }
}

/// The VAAPI device and NV12 surface pool of one lane.
pub struct VaapiFrames {
    frames: *mut sys::AVBufferRef,
    height: usize,
}

// SAFETY: the buffer reference is owned exclusively and libav reference
// counting is thread-safe.
unsafe impl Send for VaapiFrames {}
// SAFETY: the pointer is immutable; libav's frame pool locks internally, and
// libva calls on one display are thread-safe.
unsafe impl Sync for VaapiFrames {}

impl VaapiFrames {
    /// Open the render node `device` and create an NV12 surface pool of
    /// `width x height`.
    pub fn new(device: &str, width: u32, height: u32) -> Result<Self, AvError> {
        super::init();
        let invalid = |what: String| AvError::new(sys::AVERROR(libc::EINVAL), what);
        let (w, h) = (
            libc::c_int::try_from(width).map_err(|_| invalid(format!("width {width}")))?,
            libc::c_int::try_from(height).map_err(|_| invalid(format!("height {height}")))?,
        );
        let name = super::cstring(device, "av_hwdevice_ctx_create")?;
        // SAFETY: libav allocation calls with checked results. The frames
        // context takes its own device reference, so ours is dropped at once;
        // `this` owns the frames reference before the fallible init.
        unsafe {
            let mut device_ref: *mut sys::AVBufferRef = ptr::null_mut();
            check(
                sys::av_hwdevice_ctx_create(
                    &mut device_ref,
                    sys::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                    name.as_ptr(),
                    ptr::null_mut(),
                    0,
                ),
                &format!("av_hwdevice_ctx_create(vaapi, {device})"),
            )?;
            let this = Self { frames: sys::av_hwframe_ctx_alloc(device_ref), height: height as usize };
            sys::av_buffer_unref(&mut device_ref);
            if this.frames.is_null() {
                return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_hwframe_ctx_alloc"));
            }
            let frames_ctx = (*this.frames).data.cast::<sys::AVHWFramesContext>();
            (*frames_ctx).format = sys::AVPixelFormat::AV_PIX_FMT_VAAPI;
            (*frames_ctx).sw_format = sys::AVPixelFormat::AV_PIX_FMT_NV12;
            (*frames_ctx).width = w;
            (*frames_ctx).height = h;
            // initial_pool_size stays 0: a VAAPI pool with an initial size is
            // fixed, and the encoder may hold several surfaces.
            check(sys::av_hwframe_ctx_init(this.frames), "av_hwframe_ctx_init(vaapi nv12)")?;
            Ok(this)
        }
    }

    /// Copy an NV12 software frame of the pool's geometry into a new surface.
    pub fn upload(&self, frame: &VideoFrame) -> Result<DeviceFrame, AvError> {
        // SAFETY: allocation; the frame is owned by `surface` before the
        // fallible calls, so an error frees it. Both frames are valid.
        unsafe {
            let raw = sys::av_frame_alloc();
            if raw.is_null() {
                return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_frame_alloc"));
            }
            let surface = DeviceFrame { frame: raw, height: self.height };
            check(sys::av_hwframe_get_buffer(self.frames, raw, 0), "av_hwframe_get_buffer(vaapi)")?;
            check(sys::av_hwframe_transfer_data(raw, frame.frame, 0), "av_hwframe_transfer_data(vaapi)")?;
            Ok(surface)
        }
    }
}

impl Drop for VaapiFrames {
    fn drop(&mut self) {
        // SAFETY: drops the reference we own; null is accepted.
        unsafe { sys::av_buffer_unref(&mut self.frames) };
    }
}

/// The device and frames contexts of one lane.
pub struct CudaFrames {
    device: *mut sys::AVBufferRef,
    frames: *mut sys::AVBufferRef,
    cuda_ctx: CuContext,
    width: usize,
    height: usize,
}

// SAFETY: the buffer references are owned exclusively (libav reference
// counting is thread-safe) and CUDA contexts may be used from any thread.
unsafe impl Send for CudaFrames {}
// SAFETY: shared access only reads the immutable pointers.
unsafe impl Sync for CudaFrames {}

impl CudaFrames {
    /// Create a CUDA device context on GPU `gpu` (the CUDA device index,
    /// which is also NVENC's `gpu` index) and an NV12 frames context of
    /// `width x height`.
    pub fn new(gpu: u32, width: u32, height: u32) -> Result<Self, AvError> {
        super::init();
        let invalid = |what: String| AvError::new(sys::AVERROR(libc::EINVAL), what);
        let (w, h) = (
            libc::c_int::try_from(width).map_err(|_| invalid(format!("width {width}")))?,
            libc::c_int::try_from(height).map_err(|_| invalid(format!("height {height}")))?,
        );
        let device_name = super::cstring(&gpu.to_string(), "av_hwdevice_ctx_create")?;
        // SAFETY: libav allocation calls with checked results; `this` owns
        // each reference as soon as it exists, so early returns free them.
        unsafe {
            let mut this = Self { device: ptr::null_mut(), frames: ptr::null_mut(), cuda_ctx: ptr::null_mut(), width: width as usize, height: height as usize };
            check(
                sys::av_hwdevice_ctx_create(
                    &mut this.device,
                    sys::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
                    device_name.as_ptr(),
                    ptr::null_mut(),
                    0,
                ),
                &format!("av_hwdevice_ctx_create(cuda, {gpu})"),
            )?;
            let device_ctx = (*this.device).data.cast::<sys::AVHWDeviceContext>();
            let cuda = (*device_ctx).hwctx.cast::<AvCudaDeviceContext>();
            this.cuda_ctx = (*cuda).cuda_ctx;

            this.frames = sys::av_hwframe_ctx_alloc(this.device);
            if this.frames.is_null() {
                return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_hwframe_ctx_alloc"));
            }
            let frames_ctx = (*this.frames).data.cast::<sys::AVHWFramesContext>();
            (*frames_ctx).format = sys::AVPixelFormat::AV_PIX_FMT_CUDA;
            (*frames_ctx).sw_format = sys::AVPixelFormat::AV_PIX_FMT_NV12;
            (*frames_ctx).width = w;
            (*frames_ctx).height = h;
            (*frames_ctx).initial_pool_size = INITIAL_POOL;
            check(sys::av_hwframe_ctx_init(this.frames), "av_hwframe_ctx_init(cuda nv12)")?;
            Ok(this)
        }
    }

    /// The CUDA context of the device (`AVCUDADeviceContext.cuda_ctx`).
    pub fn cuda_ctx(&self) -> CuContext {
        self.cuda_ctx
    }

    /// The frames context, for `AVCodecContext.hw_frames_ctx` (the caller
    /// takes its own reference).
    pub(crate) fn frames_ref(&self) -> *mut sys::AVBufferRef {
        self.frames
    }

    /// A new reference to the device context.
    fn device_ref(&self) -> Result<DeviceRef, AvError> {
        // SAFETY: the device reference is valid while `self` lives.
        let r = unsafe { sys::av_buffer_ref(self.device) };
        if r.is_null() {
            return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_buffer_ref(device)"));
        }
        Ok(DeviceRef(r))
    }

    /// A device frame from the pool.
    pub fn get(&self) -> Result<DeviceFrame, AvError> {
        // SAFETY: allocation; the frame is owned by `frame` before the
        // fallible call, so an error frees it.
        unsafe {
            let raw = sys::av_frame_alloc();
            if raw.is_null() {
                return Err(AvError::new(sys::AVERROR(libc::ENOMEM), "av_frame_alloc"));
            }
            let frame = DeviceFrame { frame: raw, height: self.height };
            check(sys::av_hwframe_get_buffer(self.frames, raw, 0), "av_hwframe_get_buffer(cuda)")?;
            Ok(frame)
        }
    }

    /// The pinned staging buffer and stream of the paced upload, in this
    /// device's context, with a staging layout that matches the pool's
    /// frames (same line sizes), so that each plane is one linear copy. The
    /// buffer holds two frames (the uploader's two slots).
    pub fn copy_engine(&self) -> Result<(CudaCopyEngine, StagingLayout), String> {
        let probe = self.get().map_err(|e| e.to_string())?;
        let layout = probe.staging_layout(self.width);
        let device = self.device_ref().map_err(|e| e.to_string())?;
        let cuda = |e: CudaError| e.to_string();
        // SAFETY: the context belongs to `device`, which the engine keeps
        // alive (declared after the buffer and stream, so dropped after them).
        let (staging, stream) = unsafe {
            (PinnedBuffer::new(self.cuda_ctx, 2 * layout.len).map_err(cuda)?, Stream::new(self.cuda_ctx).map_err(cuda)?)
        };
        Ok((CudaCopyEngine { staging, stream, _device: device }, layout))
    }
}

impl Drop for CudaFrames {
    fn drop(&mut self) {
        // SAFETY: drops the references we own; null is accepted.
        unsafe {
            sys::av_buffer_unref(&mut self.frames);
            sys::av_buffer_unref(&mut self.device);
        }
    }
}

/// An owned reference to a device context, so that its CUDA context lives as
/// long as the holder.
struct DeviceRef(*mut sys::AVBufferRef);

// SAFETY: libav buffer references are thread-safe to drop.
unsafe impl Send for DeviceRef {}
// SAFETY: never accessed through `&self`.
unsafe impl Sync for DeviceRef {}

impl Drop for DeviceRef {
    fn drop(&mut self) {
        // SAFETY: drops our reference.
        unsafe { sys::av_buffer_unref(&mut self.0) };
    }
}

/// Where the planes of an NV12 frame sit in the staging buffer: the luma
/// plane at 0, the interleaved chroma at `uv_offset`, both with the device
/// frames' line sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingLayout {
    /// Luma line size (bytes).
    pub y_stride: usize,
    /// Rows of the luma plane.
    pub y_rows: usize,
    /// Offset of the chroma plane.
    pub uv_offset: usize,
    /// Chroma line size.
    pub uv_stride: usize,
    /// Rows of the chroma plane.
    pub uv_rows: usize,
    /// Total bytes.
    pub len: usize,
}

impl StagingLayout {
    /// The staging buffer as a conversion destination.
    pub fn planes<'a>(&self, staging: &'a mut [u8]) -> Yuv420Mut<'a> {
        let (y, rest) = staging[..self.len].split_at_mut(self.uv_offset);
        Yuv420Mut {
            y: &mut y[..self.y_stride * self.y_rows],
            y_stride: self.y_stride,
            chroma: ChromaMut::Nv12 { uv: &mut rest[..self.uv_stride * self.uv_rows], stride: self.uv_stride },
        }
    }
}

/// One NV12 device frame from a [`CudaFrames`] pool.
pub struct DeviceFrame {
    pub(crate) frame: *mut sys::AVFrame,
    height: usize,
}

// SAFETY: the frame is owned exclusively; its buffer is device memory.
unsafe impl Send for DeviceFrame {}

impl DeviceFrame {
    fn staging_layout(&self, width: usize) -> StagingLayout {
        let (_, uv_rows) = chroma_dims(width, self.height);
        // SAFETY: a pool frame has valid line sizes for planes 0 and 1.
        let (y_stride, uv_stride) = unsafe { ((*self.frame).linesize[0] as usize, (*self.frame).linesize[1] as usize) };
        let uv_offset = y_stride * self.height;
        StagingLayout { y_stride, y_rows: self.height, uv_offset, uv_stride, uv_rows, len: uv_offset + uv_stride * uv_rows }
    }

    /// The copies that move a staging buffer of `layout` into this frame:
    /// one region per plane, or one for both if the planes are adjacent in
    /// device memory as they are in staging.
    pub fn regions(&self, layout: &StagingLayout) -> Vec<Region> {
        // SAFETY: a pool frame has device pointers in data[0] and data[1].
        let (y, uv) = unsafe { ((*self.frame).data[0] as u64, (*self.frame).data[1] as u64) };
        if uv == y + layout.uv_offset as u64 {
            return vec![Region { dst: y, offset: 0, len: layout.len }];
        }
        vec![
            Region { dst: y, offset: 0, len: layout.y_stride * layout.y_rows },
            Region { dst: uv, offset: layout.uv_offset, len: layout.uv_stride * layout.uv_rows },
        ]
    }
}

impl Drop for DeviceFrame {
    fn drop(&mut self) {
        // SAFETY: frees our frame (and returns its buffer to the pool once
        // the encoder dropped its references).
        unsafe { sys::av_frame_free(&mut self.frame) };
    }
}

/// The real [`CopyEngine`]: pinned staging memory and a non-blocking stream
/// in the device's CUDA context.
pub struct CudaCopyEngine {
    staging: PinnedBuffer,
    stream: Stream,
    /// Keeps the CUDA context alive; dropped last.
    _device: DeviceRef,
}

impl CopyEngine for CudaCopyEngine {
    fn staging(&self) -> (*mut u8, usize) {
        (self.staging.as_ptr(), self.staging.len())
    }

    unsafe fn copy(&self, dst: u64, src: *const u8, len: usize) -> Result<(), String> {
        // SAFETY: the trait's contract; `src` is in the pinned buffer.
        unsafe { self.stream.copy_htod_async(dst, src, len) }.map_err(|e| e.to_string())
    }

    fn finish(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(|e| e.to_string())
    }
}
