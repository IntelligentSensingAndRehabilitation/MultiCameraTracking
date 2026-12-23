//! libav FFI helpers behind the `ffmpeg-nvenc` feature (plan §6.4, WP31).
//!
//! The encoders and the Matroska muxer run in process through
//! libavcodec/libavformat (the system FFmpeg 4.4.2, bound by `ffmpeg-next`).
//! This module is the only place in the crate that calls libav. It wraps the
//! raw API in three owning types with safe methods:
//!
//! * [`Encoder`](enc::Encoder): one `AVCodecContext` opened for encoding
//!   (libx265, libx264, mpeg4, hevc_nvenc or h264_nvenc), with the
//!   send-frame / receive-packet protocol, the EOF drain and the
//!   flush-or-reopen question (`AV_CODEC_CAP_ENCODER_FLUSH`).
//! * [`VideoFrame`](enc::VideoFrame): one writable 4:2:0 `AVFrame` (I420 or
//!   NV12) whose planes are exposed as a [`Yuv420Mut`](crate::csc::Yuv420Mut),
//!   so the fused converter writes straight into the encoder's input.
//! * [`MkvMuxer`](mux::MkvMuxer): one Matroska file written through a custom
//!   `AVIOContext` onto any `Write + Seek` object, which is how I/O faults are
//!   injected in tests and how the original `std::io::Error` of a failed write
//!   reaches the caller.
//!
//! Without the feature the module is empty, so the default build has no
//! FFmpeg requirement.
//!
//! # Safety conventions
//!
//! Every wrapper owns its libav object exclusively and frees it in `Drop`.
//! The wrappers are `Send` (a lane's encode thread owns them) and not `Sync`.
//! libav contexts may be opened on one thread and used on another, as long as
//! only one thread uses them at a time; the wrappers' `&mut self` methods
//! enforce that.

#[cfg(feature = "ffmpeg-nvenc")]
pub mod enc;
#[cfg(feature = "ffmpeg-nvenc")]
pub mod hw;
#[cfg(feature = "ffmpeg-nvenc")]
pub mod mux;
#[cfg(all(test, feature = "ffmpeg-nvenc"))]
pub(crate) mod testkit;

#[cfg(feature = "ffmpeg-nvenc")]
pub use self::av::*;

#[cfg(feature = "ffmpeg-nvenc")]
mod av {
    use std::ffi::{CStr, CString};
    use std::fmt;
    use std::ptr;
    use std::sync::Once;

    pub(crate) use ffmpeg_next::ffi as sys;

    /// One-time process setup: libav logs errors only. (Encoders are chatty
    /// at the default level, and libx265 prints its banner through libav.)
    pub fn init() {
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            // SAFETY: sets a global integer inside libavutil.
            unsafe { sys::av_log_set_level(sys::AV_LOG_ERROR) };
        });
    }

    /// Run `work` with libav's log silenced, for an operation whose failure
    /// is expected and reported by the caller (the NVENC startup probe). The
    /// log level is process-wide, so this is for startup, not for lanes.
    pub fn with_quiet_log<T>(work: impl FnOnce() -> T) -> T {
        init();
        // SAFETY: sets a global integer inside libavutil.
        unsafe { sys::av_log_set_level(sys::AV_LOG_QUIET) };
        let result = work();
        // SAFETY: as above.
        unsafe { sys::av_log_set_level(sys::AV_LOG_ERROR) };
        result
    }

    /// A libav error code with the call that returned it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct AvError {
        /// The negative `AVERROR` code.
        pub code: i32,
        /// What was being done, for example `avcodec_open2(libx265)`.
        pub context: String,
    }

    impl AvError {
        /// An error for `code` returned by `context`.
        pub fn new(code: i32, context: impl Into<String>) -> Self {
            Self { code, context: context.into() }
        }

        /// libav's text for the code.
        pub fn description(&self) -> String {
            let mut buf = [0 as libc::c_char; 128];
            // SAFETY: the buffer is valid for its length and av_strerror
            // always NUL-terminates within it.
            unsafe {
                sys::av_strerror(self.code, buf.as_mut_ptr(), buf.len());
                CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
            }
        }
    }

    impl fmt::Display for AvError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{}: {} ({})", self.context, self.description(), self.code)
        }
    }

    impl std::error::Error for AvError {}

    /// Turn a libav return value into a `Result`.
    pub(crate) fn check(ret: libc::c_int, context: &str) -> Result<libc::c_int, AvError> {
        if ret < 0 {
            Err(AvError::new(ret, context))
        } else {
            Ok(ret)
        }
    }

    /// A C string from text that cannot contain NUL in practice (encoder and
    /// option names, tag values); a NUL is reported as an invalid argument.
    pub(crate) fn cstring(text: &str, context: &str) -> Result<CString, AvError> {
        CString::new(text).map_err(|_| {
            AvError::new(sys::AVERROR(libc::EINVAL), format!("{context}: NUL byte in {text:?}"))
        })
    }

    /// An owned `AVDictionary`.
    pub(crate) struct Dict(pub(crate) *mut sys::AVDictionary);

    impl Dict {
        pub(crate) fn new() -> Self {
            Self(ptr::null_mut())
        }

        pub(crate) fn set(&mut self, key: &str, value: &str) -> Result<(), AvError> {
            let k = cstring(key, "av_dict_set")?;
            let v = cstring(value, "av_dict_set")?;
            // SAFETY: both strings are valid; libav copies them.
            check(unsafe { sys::av_dict_set(&mut self.0, k.as_ptr(), v.as_ptr(), 0) }, "av_dict_set")?;
            Ok(())
        }

        /// The keys still in the dictionary (after `avcodec_open2`: the
        /// options no one recognised).
        pub(crate) fn keys(&self) -> Vec<String> {
            let mut keys = Vec::new();
            let mut entry: *mut sys::AVDictionaryEntry = ptr::null_mut();
            loop {
                // SAFETY: iterating a valid (or null) dictionary with the
                // documented empty-key / IGNORE_SUFFIX idiom.
                entry = unsafe {
                    sys::av_dict_get(self.0, c"".as_ptr(), entry, sys::AV_DICT_IGNORE_SUFFIX)
                };
                if entry.is_null() {
                    return keys;
                }
                // SAFETY: a non-null entry has a valid NUL-terminated key.
                keys.push(unsafe { CStr::from_ptr((*entry).key) }.to_string_lossy().into_owned());
            }
        }
    }

    impl Drop for Dict {
        fn drop(&mut self) {
            // SAFETY: frees the dictionary we own; null is accepted.
            unsafe { sys::av_dict_free(&mut self.0) };
        }
    }
}
