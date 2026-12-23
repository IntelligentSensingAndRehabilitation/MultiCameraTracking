//! [`Image`]: one grabbed image (`ImagePtr`), the FFI implementation of
//! `spin_api::ImageOps`.
//!
//! The pixel buffer belongs to the SDK until `spinImageRelease`. The image
//! borrows the stream it came from, and [`Image::data`] borrows the image, so
//! neither the handle nor the pixels can be used after the release
//! (`tests/ui`). Dropping an image releases it, ignoring the SDK's result;
//! [`ImageOps::release`] reports it.
//!
//! Every call on an image handle is a **hot-path** call (see
//! [`crate::err_lock`]): made without `ERR_LOCK` and classified from the
//! returned code. Only `spinImageGetStatusDescription`, which takes no handle
//! and runs on the rare incomplete-image path, is an ordinary locked call.

use std::fmt;
use std::marker::PhantomData;
use std::os::raw::c_void;

use spin_api::{ImageOps, ImageStatus, SpinResult};
use spinnaker_sys::{bool8_t, spinError, spinImage, spinImageStatus, spinPixelFormatEnums};

use crate::err_lock::{hot, locked_string};
use crate::node::{c_name, truthy};
use crate::streaming::GrabStream;
use crate::system::sdk::Sdk;

/// The chunk that carries the camera's absolute frame counter
/// (`GetChunkData().GetFrameID()`).
const CHUNK_FRAME_ID: &str = "ChunkFrameID";

/// One grabbed image. See the [module documentation](self).
pub struct Image<'s> {
    sdk: &'static Sdk,
    handle: spinImage,
    /// The exclusive borrow of the stream: one outstanding image per stream.
    _stream: PhantomData<&'s mut GrabStream>,
}

impl fmt::Debug for Image<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image").finish_non_exhaustive()
    }
}

impl Image<'_> {
    /// Take ownership of an image handle `spinCameraGetNextImageEx` returned.
    pub(crate) fn adopt(sdk: &'static Sdk, handle: spinImage) -> Self {
        Self {
            sdk,
            handle,
            _stream: PhantomData,
        }
    }

    fn size(
        &self,
        call: unsafe extern "C" fn(spinImage, *mut usize) -> spinError,
    ) -> SpinResult<usize> {
        let mut value = 0usize;
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe { call(self.handle, &mut value) })?;
        Ok(value)
    }

    fn dimension(
        &self,
        call: unsafe extern "C" fn(spinImage, *mut usize) -> spinError,
    ) -> SpinResult<u32> {
        // An image dimension beyond u32 does not exist; saturate rather than wrap.
        self.size(call)
            .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
    }

    /// `GetBufferSize()` in bytes.
    pub fn buffer_size(&self) -> SpinResult<usize> {
        self.size(self.sdk.spinImageGetBufferSize)
    }

    /// `GetPixelFormat()` as the raw `spinPixelFormatEnums` value.
    pub fn pixel_format(&self) -> SpinResult<u32> {
        let mut value: spinPixelFormatEnums = 0;
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageGetPixelFormat)(self.handle, &mut value)
        })?;
        Ok(value)
    }

    /// An integer chunk value by name (`spinImageChunkDataGetIntValue`).
    pub fn chunk_int(&self, name: &str) -> SpinResult<i64> {
        let name = c_name(name)?;
        let mut value = 0i64;
        // SAFETY: live image handle, NUL-terminated name, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageChunkDataGetIntValue)(self.handle, name.as_ptr(), &mut value)
        })?;
        Ok(value)
    }

    /// `spinImageRelease`, once.
    fn release_handle(&mut self) -> SpinResult<()> {
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if handle.is_null() {
            return Ok(());
        }
        // SAFETY: `handle` is a live image handle and is not used again.
        hot(self.sdk, unsafe { (self.sdk.spinImageRelease)(handle) })
    }
}

impl ImageOps for Image<'_> {
    fn is_incomplete(&self) -> SpinResult<bool> {
        let mut value: bool8_t = 0;
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageIsIncomplete)(self.handle, &mut value)
        })?;
        Ok(truthy(value))
    }

    fn status(&self) -> SpinResult<ImageStatus> {
        let mut value = spinImageStatus(0);
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageGetStatus)(self.handle, &mut value)
        })?;
        Ok(ImageStatus(value.0))
    }

    fn status_description(&self, status: ImageStatus) -> String {
        let sdk = self.sdk;
        // SAFETY: the function takes no handle; the closure gets a buffer of `*len` bytes.
        locked_string(sdk, |buf, len| unsafe {
            (sdk.spinImageGetStatusDescription)(spinImageStatus(status.0), buf, len)
        })
        .unwrap_or_else(|_| format!("Unknown image status {}", status.0))
    }

    fn timestamp(&self) -> SpinResult<u64> {
        let mut value = 0u64;
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageGetTimeStamp)(self.handle, &mut value)
        })?;
        Ok(value)
    }

    fn frame_id(&self) -> SpinResult<u64> {
        let mut value = 0u64;
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageGetFrameID)(self.handle, &mut value)
        })?;
        Ok(value)
    }

    fn chunk_frame_id(&self) -> SpinResult<i64> {
        self.chunk_int(CHUNK_FRAME_ID)
    }

    fn width(&self) -> SpinResult<u32> {
        self.dimension(self.sdk.spinImageGetWidth)
    }

    fn height(&self) -> SpinResult<u32> {
        self.dimension(self.sdk.spinImageGetHeight)
    }

    fn stride(&self) -> SpinResult<u32> {
        self.dimension(self.sdk.spinImageGetStride)
    }

    fn data(&self) -> SpinResult<&[u8]> {
        let mut pixels: *mut c_void = std::ptr::null_mut();
        // SAFETY: live image handle, valid out storage.
        hot(self.sdk, unsafe {
            (self.sdk.spinImageGetData)(self.handle, &mut pixels)
        })?;
        let buffer = self.buffer_size()?;
        if pixels.is_null() || buffer == 0 {
            return Ok(&[]);
        }
        // With `ChunkModeActive` the buffer is the pixels followed by the
        // chunk data (hardware 2026-12-09, BFS-PGE-31S4C 2048x1536 BayerRG8
        // with the FrameID and SerialData chunks: 3145908 = 3145728 + 180
        // bytes). `GetNDArray()` yields `height` rows of `stride` bytes, so
        // the pixel bytes are the first `stride * height` of the buffer; the
        // buffer size only bounds them.
        let rows = usize::try_from(self.height()?).unwrap_or(usize::MAX);
        let stride = usize::try_from(self.stride()?).unwrap_or(usize::MAX);
        let len = match stride.checked_mul(rows) {
            Some(pixel_bytes) if pixel_bytes > 0 && pixel_bytes <= buffer => pixel_bytes,
            _ => buffer,
        };
        // SAFETY: the SDK guarantees `len` readable bytes at `pixels` until
        // the image is released, and the returned slice borrows `self`, which
        // must be consumed or dropped to release it.
        Ok(unsafe { std::slice::from_raw_parts(pixels.cast::<u8>(), len) })
    }

    fn release(mut self) -> SpinResult<()> {
        self.release_handle()
    }
}

impl Drop for Image<'_> {
    fn drop(&mut self) {
        // After `release()` the handle is null and this is a no-op.
        if let Err(error) = self.release_handle() {
            tracing::warn!(target: "spinnaker", %error, "spinImageRelease failed on drop");
        }
    }
}
