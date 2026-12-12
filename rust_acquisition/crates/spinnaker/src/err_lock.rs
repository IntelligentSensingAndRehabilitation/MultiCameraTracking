//! `ERR_LOCK` and the construction of [`SpinError`] from returned codes
//! (plan §7.2, Appendix E "FFI rules").
//!
//! `libSpinnaker_C` keeps its last-error state (`spinErrorGetLast`,
//! `spinErrorGetLastMessage`) **per process, not per thread**. A message
//! fetched after a failed call therefore belongs to that call only if no other
//! thread failed in between. The rules this module implements:
//!
//! 1. **The code always comes from the failing function's return value**,
//!    never from `spinErrorGetLast()`.
//! 2. **Every non-hot-path call and its message fetch run inside one hold of
//!    [`ERR_LOCK`]** ([`locked`]), so the message belongs to the call.
//! 3. **Hot-path calls** (`spinCameraGetNextImageEx`, `spinImageRelease` and
//!    the image getters, on grab threads) are made **without** the lock; only
//!    after a failure is the lock taken to fetch the message ([`hot`]). The
//!    message may then be another call's, so it is used only when it can be
//!    attributed to the returned code
//!    ([`spin_api::surface::attributed_error`]); otherwise the fixed per-code
//!    text is used. The code, and so the classification, is always right.
//!
//! Because hot-path calls do not take the lock, a hot-path failure can also
//! land between a locked call and its fetch. [`locked`] therefore attributes
//! its message with the same check instead of trusting it blindly.
//!
//! `spinErrorGetLastFullMessage` (an `Error Trace: …` blob) is fetched only
//! when `DEBUG` logging is enabled for this module, and only logged.

use std::os::raw::c_char;

use parking_lot::RwLock;
use spin_api::surface::attributed_error;
use spin_api::{SpinError, SpinErrorCode, SpinResult};
use spinnaker_sys::spinError;

use crate::system::sdk::Sdk;

/// The process-wide lock that ties a failed SDK call to its last-error
/// message. Exclusive for [`locked`] calls (and for the message fetch of a
/// failed hot-path call), shared for [`read`] calls. Not re-entrant: the
/// closure given to [`locked`] or [`read`] must not call back into this
/// module.
pub static ERR_LOCK: RwLock<()> = RwLock::new(());

/// `SPINNAKER_ERR_INVALID_BUFFER`: what libSpinnaker_C 4.2.0.46 returns for a
/// string buffer that is too small (message `Buffer is too Small`).
const INVALID_BUFFER: i32 = SpinErrorCode::INVALID_BUFFER.0;
/// `SPINNAKER_ERR_BUFFER_TOO_SMALL`: accepted as the same condition, in case
/// another SDK build reports it that way.
const BUFFER_TOO_SMALL: i32 = SpinErrorCode::BUFFER_TOO_SMALL.0;
/// Upper bound on a string read from the SDK (a corrupt length is refused).
const MAX_BUFFER: usize = 1 << 20;
/// How often the size query is repeated when the string grew between the
/// query and the read.
const ATTEMPTS: usize = 3;

/// Run one non-hot-path SDK call under [`ERR_LOCK`] and turn a failure into a
/// [`SpinError`] whose code is the returned code and whose message was
/// fetched under the same hold of the lock.
///
/// `call` makes exactly one SDK call and returns its `spinError`.
#[track_caller]
pub fn locked(sdk: &Sdk, call: impl FnOnce() -> spinError) -> SpinResult<()> {
    let asked = trace_enabled().then(std::time::Instant::now);
    let _guard = ERR_LOCK.write();
    let got = asked.map(|_| std::time::Instant::now());
    let returned = call();
    let timing = asked.zip(got).map(|(asked, got)| (got - asked, got.elapsed()));
    trace_call(sdk, std::panic::Location::caller(), returned, timing);
    if returned.is_success() {
        Ok(())
    } else {
        Err(error_for(sdk, returned))
    }
}

/// Whether `MCT_SPIN_TRACE` asks for a line per SDK call on stderr.
fn trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MCT_SPIN_TRACE").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// With `MCT_SPIN_TRACE=1`: one stderr line per locked SDK call (call site,
/// thread, returned code) and, for a failure, the SDK's full error trace.
/// **Must be called with [`ERR_LOCK`] held** (shared or exclusive).
fn trace_call(
    sdk: &Sdk,
    at: &std::panic::Location<'_>,
    returned: spinError,
    timing: Option<(std::time::Duration, std::time::Duration)>,
) {
    if !trace_enabled() {
        return;
    }
    let thread = std::thread::current();
    // `t_ns`: CLOCK_MONOTONIC (the write log's clock); `wait_us`: time spent
    // waiting for ERR_LOCK; `call_us`: the SDK call itself.
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is valid storage for clock_gettime.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    let t_ns = i128::from(ts.tv_sec) * 1_000_000_000 + i128::from(ts.tv_nsec);
    let (wait_us, call_us) = timing.map_or((0, 0), |(w, c)| (w.as_micros(), c.as_micros()));
    eprintln!(
        "[spin-trace] {}:{} thread={:?} rc={} t_ns={t_ns} wait_us={wait_us} call_us={call_us}",
        at.file(),
        at.line(),
        thread.name().unwrap_or("?"),
        returned.code()
    );
    if !returned.is_success() {
        // SAFETY: out-parameters point to live storage for the call.
        let full = read_string(|buf, len| unsafe { (sdk.spinErrorGetLastFullMessage)(buf, len) })
            .unwrap_or_default();
        eprintln!("[spin-trace]   full: {full}");
    }
}

/// Turn the code a **hot-path** call returned (made without the lock) into a
/// result. On failure the lock is taken only to fetch the message, which is
/// used only if it is attributable to `returned`.
pub fn hot(sdk: &Sdk, returned: spinError) -> SpinResult<()> {
    if returned.is_success() {
        return Ok(());
    }
    let _guard = ERR_LOCK.write();
    Err(error_for(sdk, returned))
}

/// Run one **read-only** SDK call (a nodemap lookup or walk, a node's name,
/// type, access mode or value) under a **shared** hold of [`ERR_LOCK`].
///
/// Configure reads thousands of nodes per camera (the `SimpleCam` index walk
/// is 3320 nodes × 3 calls on a BFS-PGE, ~2 ms each) on one thread per
/// camera. With every call exclusive those walks ran one camera at a time,
/// which made a 12-camera configure ~2× slower than Python's (hw-20261210
/// task 1). Reads of different cameras' nodemaps now run concurrently with
/// each other, but never between an exclusive ([`locked`]) call and its
/// message fetch, so the messages of writes, `Init` and command executes are
/// still exact. A failed read fetches its message under the same shared
/// hold; since another read may fail in between, the message is used only
/// when attributable to the returned code (rule 3), and the code is always
/// the returned one.
#[track_caller]
pub fn read(sdk: &Sdk, call: impl FnOnce() -> spinError) -> SpinResult<()> {
    let asked = trace_enabled().then(std::time::Instant::now);
    let _guard = ERR_LOCK.read();
    let got = asked.map(|_| std::time::Instant::now());
    let returned = call();
    let timing = asked.zip(got).map(|(asked, got)| (got - asked, got.elapsed()));
    trace_call(sdk, std::panic::Location::caller(), returned, timing);
    if returned.is_success() {
        Ok(())
    } else {
        Err(error_for(sdk, returned))
    }
}

/// [`read`] for a string out-parameter: the two-call size protocol under a
/// shared hold of [`ERR_LOCK`].
pub fn read_string_unlocked(
    sdk: &Sdk,
    call: impl FnMut(*mut c_char, *mut usize) -> spinError,
) -> SpinResult<String> {
    let _guard = ERR_LOCK.read();
    read_string(call).map_err(|returned| error_for(sdk, returned))
}

/// Read a string out-parameter under [`ERR_LOCK`] with the two-call size
/// protocol (a size query with a null buffer, then the read).
///
/// `call(buffer, len)` makes the SDK call; `len` holds the buffer capacity on
/// input and the string length on output. It is called at least twice.
pub fn locked_string(
    sdk: &Sdk,
    call: impl FnMut(*mut c_char, *mut usize) -> spinError,
) -> SpinResult<String> {
    let _guard = ERR_LOCK.write();
    read_string(call).map_err(|returned| error_for(sdk, returned))
}

/// The two-call size protocol for string out-parameters (Appendix E rule 4),
/// without locking or error construction.
///
/// 1. `call(NULL, &mut len)` asks for the size: the SDK stores the length
///    including the terminator and returns success without touching its
///    last-error state.
/// 2. `call(buffer, &mut len)` reads into a buffer of that size.
///
/// The size is **never guessed**. libSpinnaker_C 4.2.0.46 answers a buffer
/// that is too small with `SPINNAKER_ERR_INVALID_BUFFER`, leaves `len`
/// unchanged, and **replaces the last error** with `Buffer is too Small`; a
/// guessed buffer in the message fetch would therefore destroy the very
/// message being fetched (observed with null-handle calls, see
/// `tests/link_spinnaker.rs`).
///
/// If the string grew between the two calls, both are repeated, up to
/// [`ATTEMPTS`] times. The bytes up to the first NUL are decoded as UTF-8 with
/// lossy replacement, like PySpin's `str`.
pub(crate) fn read_string(
    mut call: impl FnMut(*mut c_char, *mut usize) -> spinError,
) -> Result<String, spinError> {
    let mut last = spinError(INVALID_BUFFER);
    for _ in 0..ATTEMPTS {
        let mut needed = 0usize;
        let returned = call(std::ptr::null_mut(), &mut needed);
        if !returned.is_success() {
            return Err(returned);
        }
        if needed > MAX_BUFFER {
            return Err(spinError(INVALID_BUFFER));
        }
        // One spare byte, so that a length reported without the terminator
        // still fits.
        let mut buffer = vec![0u8; needed + 1];
        let mut len = buffer.len();
        let returned = call(buffer.as_mut_ptr().cast::<c_char>(), &mut len);
        if matches!(returned.code(), INVALID_BUFFER | BUFFER_TOO_SMALL) {
            last = returned;
            continue;
        }
        if !returned.is_success() {
            return Err(returned);
        }
        let text = &buffer[..len.min(buffer.len())];
        let text = text
            .iter()
            .position(|&b| b == 0)
            .map_or(text, |nul| &text[..nul]);
        return Ok(String::from_utf8_lossy(text).into_owned());
    }
    Err(last)
}

/// Build the error for `returned` from the last-error state.
/// **Must be called with [`ERR_LOCK`] held** (shared or exclusive).
fn error_for(sdk: &Sdk, returned: spinError) -> SpinError {
    // SAFETY (all three fetches): the functions take only out-parameters that
    // point to live, correctly sized storage for the duration of the call.
    let message = read_string(|buf, len| unsafe { (sdk.spinErrorGetLastMessage)(buf, len) }).ok();
    let mut last = spinError(0);
    let last_code = unsafe { (sdk.spinErrorGetLast)(&mut last) }
        .is_success()
        .then_some(SpinErrorCode(last.code()));
    if tracing::enabled!(target: "spinnaker::err", tracing::Level::DEBUG) {
        let full = read_string(|buf, len| unsafe { (sdk.spinErrorGetLastFullMessage)(buf, len) })
            .unwrap_or_default();
        tracing::debug!(
            target: "spinnaker::err",
            returned = returned.code(),
            last = last.code(),
            full = full.as_str(),
            "SDK call failed"
        );
    }
    attributed_error(
        SpinErrorCode(returned.code()),
        message.as_deref(),
        last_code,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A string source with the semantics observed on libSpinnaker_C
    /// 4.2.0.46: NULL buffer = size query; a short buffer is refused with
    /// INVALID_BUFFER and `len` left alone; success fills the buffer and
    /// reports the length including the terminator.
    fn sdk_string<'a>(
        text: &'a Cell<&'static [u8]>,
        log: &'a Cell<(usize, usize)>,
    ) -> impl FnMut(*mut c_char, *mut usize) -> spinError + 'a {
        move |buf, len| {
            let current = text.get();
            let needed = current.len() + 1;
            let (queries, reads) = log.get();
            // SAFETY: the caller passes a buffer of `*len` bytes, or NULL.
            unsafe {
                if buf.is_null() {
                    log.set((queries + 1, reads));
                    *len = needed;
                    return spinError(0);
                }
                log.set((queries, reads + 1));
                if *len < needed {
                    return spinError(INVALID_BUFFER);
                }
                std::ptr::write_bytes(buf, 0, *len);
                std::ptr::copy_nonoverlapping(
                    current.as_ptr().cast::<c_char>(),
                    buf,
                    current.len(),
                );
                *len = needed;
            }
            spinError(0)
        }
    }

    #[test]
    fn every_string_takes_one_query_and_one_read() {
        static LONG: [u8; 5000] = [b'x'; 5000];
        for text in [&b""[..], b"ExposureTime", &LONG] {
            let (cell, log) = (Cell::new(text), Cell::new((0, 0)));
            let read = read_string(sdk_string(&cell, &log)).unwrap();
            assert_eq!(read.as_bytes(), text);
            assert_eq!(log.get(), (1, 1), "the size is asked for, never guessed");
        }
    }

    #[test]
    fn a_string_that_grows_between_the_calls_is_read_again() {
        let (cell, log) = (Cell::new(&b"short"[..]), Cell::new((0, 0)));
        let mut inner = sdk_string(&cell, &log);
        let mut calls = 0;
        let read = read_string(|buf, len| {
            calls += 1;
            if calls == 2 {
                // Between the query and the read the value became longer.
                cell.set(b"a considerably longer value");
            }
            inner(buf, len)
        })
        .unwrap();
        assert_eq!(read, "a considerably longer value");
        assert_eq!(log.get(), (2, 2));
    }

    #[test]
    fn a_string_that_never_fits_is_an_invalid_buffer_error() {
        let mut calls = 0;
        let err = read_string(|buf, len| {
            calls += 1;
            if buf.is_null() {
                unsafe { *len = 4 };
                spinError(0)
            } else {
                spinError(INVALID_BUFFER)
            }
        })
        .unwrap_err();
        assert_eq!(err.code(), INVALID_BUFFER);
        assert_eq!(calls, 2 * ATTEMPTS);
    }

    #[test]
    fn length_without_terminator_and_invalid_utf8() {
        // The SDK reports the length without the NUL, and the bytes are not UTF-8.
        let text = read_string(|buf, len| unsafe {
            if !buf.is_null() {
                assert!(*len >= 3, "one spare byte beyond the reported length");
                *buf = 0xFFu8 as c_char;
                *buf.add(1) = b'A' as c_char;
            }
            *len = 2;
            spinError(0)
        })
        .unwrap();
        assert_eq!(text, "\u{FFFD}A");
    }

    #[test]
    fn errors_of_either_call_are_returned_unchanged() {
        assert_eq!(
            read_string(|_, _| spinError(-1006)).unwrap_err().code(),
            -1006
        );
        let err = read_string(|buf, len| {
            if buf.is_null() {
                unsafe { *len = 8 };
                spinError(0)
            } else {
                spinError(-2006)
            }
        })
        .unwrap_err();
        assert_eq!(err.code(), -2006);
    }

    #[test]
    fn a_runaway_length_is_refused_without_allocating() {
        let mut calls = 0;
        let err = read_string(|_, len| unsafe {
            calls += 1;
            *len = usize::MAX;
            spinError(0)
        })
        .unwrap_err();
        assert_eq!(err.code(), INVALID_BUFFER);
        assert_eq!(calls, 1);
    }
}
