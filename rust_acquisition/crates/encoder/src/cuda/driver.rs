//! A minimal binding of the CUDA driver API (`libcuda.so.1`), loaded with
//! `dlopen` at first use.
//!
//! Only what the paced upload needs: push/pop of a context, pinned host
//! memory, a non-blocking stream, asynchronous host-to-device copies and a
//! stream synchronize. The contexts themselves are created by libavutil's
//! CUDA `AVHWDeviceContext` (the same context NVENC then encodes in); this
//! module never creates one.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::fmt;
use std::sync::OnceLock;

/// `CUresult`.
pub type CuResult = c_int;
/// `CUcontext`.
pub type CuContext = *mut c_void;
/// `CUstream`.
pub type CuStream = *mut c_void;
/// `CUdeviceptr` (64-bit builds).
pub type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
/// `CU_STREAM_NON_BLOCKING`: no implicit synchronisation with the legacy
/// default stream (which libavcodec's NVENC path may use).
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
/// `CU_MEMHOSTALLOC_PORTABLE`: pinned for every context.
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;

/// A failed driver call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    /// The `CUresult`, or -1 if the library could not be loaded.
    pub code: CuResult,
    /// The call and the driver's name for the code.
    pub message: String,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

impl std::error::Error for CudaError {}

#[allow(non_snake_case)]
struct Api {
    cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    cuGetErrorName: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
    cuCtxPushCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxPopCurrent: unsafe extern "C" fn(*mut CuContext) -> CuResult,
    cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cuStreamDestroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cuMemcpyHtoDAsync: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
}

fn load() -> Result<Api, String> {
    // SAFETY: dlopen/dlsym with valid NUL-terminated names. The handle is
    // never closed, so the function pointers stay valid for the process.
    unsafe {
        let handle = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            return Err("cannot load libcuda.so.1".to_owned());
        }
        let sym = |name: &CStr| {
            let p = libc::dlsym(handle, name.as_ptr());
            if p.is_null() {
                Err(format!("libcuda.so.1 has no {}", name.to_string_lossy()))
            } else {
                Ok(p)
            }
        };
        /// A symbol as the function pointer type of the field it is stored in.
        unsafe fn cast<F: Copy>(p: *mut c_void) -> F {
            assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
            // SAFETY: F is a function pointer type of the same size (checked);
            // the caller names the symbol's real signature.
            unsafe { std::mem::transmute_copy(&p) }
        }
        macro_rules! f {
            ($name:literal) => {
                cast(sym($name)?)
            };
        }
        Ok(Api {
            cuInit: f!(c"cuInit"),
            cuGetErrorName: f!(c"cuGetErrorName"),
            cuCtxPushCurrent: f!(c"cuCtxPushCurrent_v2"),
            cuCtxPopCurrent: f!(c"cuCtxPopCurrent_v2"),
            cuMemHostAlloc: f!(c"cuMemHostAlloc"),
            cuMemFreeHost: f!(c"cuMemFreeHost"),
            cuStreamCreate: f!(c"cuStreamCreate"),
            cuStreamDestroy: f!(c"cuStreamDestroy_v2"),
            cuStreamSynchronize: f!(c"cuStreamSynchronize"),
            cuMemcpyHtoDAsync: f!(c"cuMemcpyHtoDAsync_v2"),
        })
    }
}

fn api() -> Result<&'static Api, CudaError> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let api = load()?;
        // SAFETY: cuInit may be called any number of times.
        let ret = unsafe { (api.cuInit)(0) };
        if ret != CUDA_SUCCESS {
            return Err(format!("cuInit failed ({ret})"));
        }
        Ok(api)
    })
    .as_ref()
    .map_err(|message| CudaError { code: -1, message: message.clone() })
}

fn check(api: &Api, ret: CuResult, call: &str) -> Result<(), CudaError> {
    if ret == CUDA_SUCCESS {
        return Ok(());
    }
    let mut name: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorName writes a pointer to a static string, or fails.
    let text = unsafe {
        if (api.cuGetErrorName)(ret, &mut name) == CUDA_SUCCESS && !name.is_null() {
            CStr::from_ptr(name).to_string_lossy().into_owned()
        } else {
            "unknown CUDA error".to_owned()
        }
    };
    Err(CudaError { code: ret, message: format!("{call}: {text}") })
}

/// `true` if `libcuda.so.1` loads and initialises.
pub fn available() -> bool {
    api().is_ok()
}

/// `ctx` is current on this thread while the guard lives.
struct Current<'a> {
    api: &'a Api,
}

impl<'a> Current<'a> {
    fn push(api: &'a Api, ctx: CuContext) -> Result<Self, CudaError> {
        // SAFETY: `ctx` is a live context (the caller's invariant).
        check(api, unsafe { (api.cuCtxPushCurrent)(ctx) }, "cuCtxPushCurrent")?;
        Ok(Self { api })
    }
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut popped: CuContext = std::ptr::null_mut();
        // SAFETY: pops the context pushed in `push` on this thread.
        unsafe { (self.api.cuCtxPopCurrent)(&mut popped) };
    }
}

/// Run `work` with `ctx` current on this thread.
fn with_ctx<T>(ctx: CuContext, work: impl FnOnce(&Api) -> Result<T, CudaError>) -> Result<T, CudaError> {
    let api = api()?;
    let _current = Current::push(api, ctx)?;
    work(api)
}

/// Page-locked host memory of one context, freed on drop.
pub struct PinnedBuffer {
    ctx: CuContext,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the buffer is plain memory owned exclusively; the context handle is
// only used to free it, which the driver allows from any thread.
unsafe impl Send for PinnedBuffer {}
// SAFETY: shared access only hands out the raw pointer; readers and writers
// are kept apart by the uploader's protocol (see `upload`).
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    /// Allocate `len` bytes of pinned memory in `ctx`.
    ///
    /// # Safety
    ///
    /// `ctx` must be a live CUDA context that outlives the buffer.
    pub unsafe fn new(ctx: CuContext, len: usize) -> Result<Self, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        with_ctx(ctx, |api| {
            // SAFETY: valid out pointer; the context is current.
            check(
                api,
                unsafe { (api.cuMemHostAlloc)(&mut ptr, len.max(1), CU_MEMHOSTALLOC_PORTABLE) },
                "cuMemHostAlloc",
            )
        })?;
        Ok(Self { ctx, ptr: ptr.cast(), len })
    }

    /// Start of the buffer.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` for an empty buffer.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let ptr = self.ptr.cast();
        // SAFETY: frees what `new` allocated, in its context.
        let _ = with_ctx(self.ctx, |api| check(api, unsafe { (api.cuMemFreeHost)(ptr) }, "cuMemFreeHost"));
    }
}

/// A non-blocking stream of one context, destroyed on drop.
pub struct Stream {
    ctx: CuContext,
    raw: CuStream,
}

// SAFETY: CUDA streams may be used from any thread with their context current.
unsafe impl Send for Stream {}
// SAFETY: as above; the driver serialises calls on one stream.
unsafe impl Sync for Stream {}

impl Stream {
    /// Create a stream in `ctx`.
    ///
    /// # Safety
    ///
    /// `ctx` must be a live CUDA context that outlives the stream.
    pub unsafe fn new(ctx: CuContext) -> Result<Self, CudaError> {
        let mut raw: CuStream = std::ptr::null_mut();
        with_ctx(ctx, |api| {
            // SAFETY: valid out pointer; the context is current.
            check(api, unsafe { (api.cuStreamCreate)(&mut raw, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")
        })?;
        Ok(Self { ctx, raw })
    }

    /// Enqueue a copy of `len` bytes from pinned host memory at `src` to
    /// device memory at `dst`.
    ///
    /// # Safety
    ///
    /// `src..src+len` must be pinned host memory and `dst..dst+len` device
    /// memory of this context, both valid until the copy completed (after
    /// [`Stream::synchronize`]).
    pub unsafe fn copy_htod_async(&self, dst: CuDevicePtr, src: *const u8, len: usize) -> Result<(), CudaError> {
        with_ctx(self.ctx, |api| {
            // SAFETY: the caller's contract.
            check(
                api,
                unsafe { (api.cuMemcpyHtoDAsync)(dst, src.cast(), len, self.raw) },
                "cuMemcpyHtoDAsync",
            )
        })
    }

    /// Wait until every operation enqueued on the stream has completed.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        // SAFETY: the stream is live.
        with_ctx(self.ctx, |api| check(api, unsafe { (api.cuStreamSynchronize)(self.raw) }, "cuStreamSynchronize"))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let raw = self.raw;
        // SAFETY: destroys the stream created in `new`, in its context; the
        // driver lets pending work finish first.
        let _ = with_ctx(self.ctx, |api| {
            check(api, unsafe { (api.cuStreamSynchronize)(raw) }, "cuStreamSynchronize")?;
            check(api, unsafe { (api.cuStreamDestroy)(raw) }, "cuStreamDestroy")
        });
    }
}
