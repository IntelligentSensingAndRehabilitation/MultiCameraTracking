//! Image streams: [`GrabStream`] (the `spin_api::StreamOps` implementation a
//! grab thread owns) and the typestate [`Streaming`].
//!
//! `spinCameraGetNextImageEx` is a **hot-path** call: it is made without
//! `ERR_LOCK`, a failure is classified from the returned code alone, and the
//! message is fetched best-effort afterwards (see [`crate::err_lock`]).
//!
//! An [`Image`] mutably borrows the stream it came from, so at most one image
//! per stream is outstanding and an image cannot outlive its stream
//! (`tests/ui`).

use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use spin_api::{surface, GrabTimeout, RawCamera, SpinErrorCode, SpinResult, StreamOps};
use spinnaker_sys::spinImage;

use crate::camera::{Camera, CameraCore, Init};
use crate::err_lock::hot;
use crate::image::Image;

/// `EVENT_TIMEOUT_INFINITE` (`SpinnakerDefs.h`; PySpin's `GetNextImage` default): wait without limit.
pub const EVENT_TIMEOUT_INFINITE: u64 = u64::MAX;

/// The `grabTimeout` argument of `spinCameraGetNextImageEx`, in milliseconds.
/// A finite timeout is rounded **up** to a whole millisecond so that a
/// sub-millisecond request never becomes a busy loop, and can never collide
/// with the infinite marker.
#[must_use]
pub fn timeout_millis(timeout: GrabTimeout) -> u64 {
    match timeout {
        GrabTimeout::Infinite => EVENT_TIMEOUT_INFINITE,
        GrabTimeout::After(duration) => {
            let millis = duration.as_nanos().div_ceil(1_000_000);
            u64::try_from(millis)
                .unwrap_or(u64::MAX - 1)
                .min(u64::MAX - 1)
        }
    }
}

/// The image stream of one camera, for that camera's grab thread: the FFI
/// implementation of `spin_api::StreamOps`.
///
/// It is `Send` (it moves to the grab thread) and not `Sync`. It shares the
/// camera handle with the [`RawCam`](crate::camera::RawCam) it came from, so
/// the handle stays alive until both are dropped. `next_image` fails with the
/// SDK's error while the camera is not streaming.
pub struct GrabStream {
    core: Arc<CameraCore>,
    _not_sync: PhantomData<Cell<()>>,
}

impl fmt::Debug for GrabStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrabStream")
            .field("serial", &self.core.serial)
            .finish_non_exhaustive()
    }
}

impl GrabStream {
    pub(crate) fn new(core: Arc<CameraCore>) -> Self {
        Self {
            core,
            _not_sync: PhantomData,
        }
    }

    /// The serial of the camera this stream belongs to, if known.
    #[must_use]
    pub fn serial(&self) -> Option<&str> {
        self.core.serial.as_deref()
    }
}

impl StreamOps for GrabStream {
    type Image<'a> = Image<'a>;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<Image<'_>> {
        let sdk = self.core.sys.sdk;
        let mut image: spinImage = std::ptr::null_mut();
        // Hot path: no ERR_LOCK around the call (it may block for the whole
        // timeout); the returned code alone decides the outcome.
        // SAFETY: live camera handle (kept alive by `self.core`), valid out storage.
        let returned = unsafe {
            (sdk.spinCameraGetNextImageEx)(self.core.handle, timeout_millis(timeout), &mut image)
        };
        hot(sdk, returned)?;
        if image.is_null() {
            return Err(surface::fallback_error(SpinErrorCode::INVALID_BUFFER));
        }
        Ok(Image::adopt(sdk, image))
    }
}

/// A camera that is acquiring (typestate view). `EndAcquisition()` is called
/// by [`Streaming::end`] or, failing that, when the value is dropped.
///
/// Not `Sync`: it lives on the thread that grabs (plan §4.3).
pub struct Streaming {
    /// `None` only after [`Streaming::end`] took the camera back.
    camera: Option<Camera<Init>>,
    stream: GrabStream,
}

impl fmt::Debug for Streaming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Streaming")
            .field("serial", &self.stream.serial())
            .finish_non_exhaustive()
    }
}

impl Streaming {
    pub(crate) fn new(camera: Camera<Init>) -> Self {
        let stream = camera.as_raw().grab_stream();
        Self {
            camera: Some(camera),
            stream,
        }
    }

    /// The camera, for node access while streaming.
    #[must_use]
    pub fn camera(&self) -> &Camera<Init> {
        self.camera
            .as_ref()
            .expect("the camera is present until end()")
    }

    /// `GetNextImage(timeout)`. The image borrows this stream.
    pub fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<Image<'_>> {
        self.stream.next_image(timeout)
    }

    /// `EndAcquisition()`, returning the camera together with the SDK's
    /// verdict. The camera is handed back even when the call failed (for
    /// example because the camera was unplugged), so that it can be released.
    pub fn end(mut self) -> (Camera<Init>, SpinResult<()>) {
        let camera = self
            .camera
            .take()
            .expect("the camera is present until end()");
        let mut raw = camera.into_raw();
        let result = raw.end_acquisition();
        (Camera::assume_init(raw), result)
    }
}

impl Drop for Streaming {
    fn drop(&mut self) {
        if let Some(camera) = self.camera.take() {
            let mut raw = camera.into_raw();
            if let Err(error) = raw.end_acquisition() {
                tracing::warn!(
                    target: "spinnaker",
                    serial = raw.serial().unwrap_or("?"),
                    %error,
                    "EndAcquisition failed while dropping a Streaming"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn timeouts_map_to_whole_milliseconds() {
        assert_eq!(timeout_millis(GrabTimeout::Infinite), u64::MAX);
        assert_eq!(timeout_millis(GrabTimeout::ENGINE), 1000);
        assert_eq!(timeout_millis(GrabTimeout::After(Duration::ZERO)), 0);
        assert_eq!(
            timeout_millis(GrabTimeout::After(Duration::from_micros(1))),
            1
        );
        assert_eq!(
            timeout_millis(GrabTimeout::After(Duration::from_micros(1500))),
            2
        );
        // The largest finite timeout never equals the infinite marker.
        assert_eq!(
            timeout_millis(GrabTimeout::After(Duration::MAX)),
            u64::MAX - 1
        );
    }
}
