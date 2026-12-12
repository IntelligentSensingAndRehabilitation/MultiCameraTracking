//! Tests against the real `libSpinnaker_C` (feature `link-spinnaker`,
//! self-hosted job). **No system is opened and no camera is touched**: every
//! SDK call here is made with a null handle, which the library refuses
//! immediately, or is one of the last-error getters.
//!
//! Run it under the socket-denying runner so that the claim is enforced by
//! the kernel rather than trusted (see `tests/support/nosock.c`):
//!
//! ```text
//! cc -O2 -o /tmp/nosock crates/spinnaker/tests/support/nosock.c
//! CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER=/tmp/nosock \
//!   cargo test -p spinnaker --features link-spinnaker --test link_spinnaker
//! ```
//!
//! What is tested (plan §7.2, "M5 unit test (no camera)"): the SDK's
//! last-error state is process-global, so two threads that provoke different
//! errors concurrently must each get a `SpinError` with their own returned
//! code and a message consistent with it.
//!
//! The plan names `spinCameraInit(NULL)` and `spinNodeMapGetNode(NULL, …)` as
//! the two provocations. On libSpinnaker_C 4.2.0.46 both return -1006, and
//! the GenApi function does not record a last error at all (see
//! `genapi_null_handles_record_no_last_error`), so that pair cannot show a
//! mix-up. The second provocation used here is
//! `spinImageGetStatusDescription(status, buf, NULL)`, which takes no handle
//! and fails with -1009 `Parameter is NULL`.
//!
//! The tests also pin the SDK behaviours the wrapper's error handling relies
//! on: the string size protocol, that a short buffer replaces the last error,
//! and that a successful call clears it.
#![cfg(feature = "link-spinnaker")]

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::Barrier;

use spin_api::policy::SafetyPolicy;
use spin_api::surface::fallback_message;
use spin_api::{PolicyOp, SpinError, SpinErrorCode};
use spinnaker::err_lock::{hot, locked, locked_string, ERR_LOCK};
use spinnaker::system::sdk::Sdk;
use spinnaker::system::System;
use spinnaker_sys::{spinError, spinImageStatus};

const ROUNDS: usize = 10_000;

/// The tests of this file share the library's one last-error state, and some
/// of them read it raw or make deliberately unlocked calls: one at a time.
static ONE_AT_A_TIME: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// `spinCameraInit(NULL)`.
fn raw_init_null(sdk: &Sdk) -> spinError {
    // SAFETY: the SDK checks the handle and refuses a null one.
    unsafe { (sdk.spinCameraInit)(std::ptr::null_mut()) }
}

/// `spinNodeMapGetNode(NULL, "Width", &node)`.
fn raw_get_node_null(sdk: &Sdk) -> spinError {
    let name = CString::new("Width").unwrap();
    let mut node = std::ptr::null_mut();
    // SAFETY: the SDK checks the handle and refuses a null one; the name is
    // NUL-terminated and `node` is valid storage.
    unsafe { (sdk.spinNodeMapGetNode)(std::ptr::null_mut(), name.as_ptr(), &mut node) }
}

/// `spinImageGetStatusDescription(0, buf, NULL)`: no handle involved.
fn raw_description_null_len(sdk: &Sdk) -> spinError {
    let mut buffer = [0 as c_char; 16];
    // SAFETY: the SDK checks the length pointer and refuses a null one.
    unsafe {
        (sdk.spinImageGetStatusDescription)(
            spinImageStatus(0),
            buffer.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    }
}

/// A handle-free call that succeeds (and so clears the last error).
fn succeed(sdk: &Sdk) -> String {
    // SAFETY: no handle; the closure gets a buffer of `*len` bytes or NULL.
    locked_string(sdk, |buf, len| unsafe {
        (sdk.spinImageGetStatusDescription)(spinImageStatus(0), buf, len)
    })
    .expect("describing status 0 succeeds")
}

/// The last-error state, read raw. Call with `ERR_LOCK` held.
fn last_error(sdk: &Sdk) -> (i32, String) {
    let mut code = spinError(0);
    let mut buffer = [0 as c_char; 512];
    let mut len = buffer.len();
    // SAFETY: valid out storage of the stated sizes.
    unsafe {
        assert!((sdk.spinErrorGetLast)(&mut code).is_success());
        assert!((sdk.spinErrorGetLastMessage)(buffer.as_mut_ptr(), &mut len).is_success());
        (
            code.code(),
            CStr::from_ptr(buffer.as_ptr())
                .to_string_lossy()
                .into_owned(),
        )
    }
}

fn init_null(sdk: &Sdk) -> SpinError {
    locked(sdk, || raw_init_null(sdk)).expect_err("a null camera handle is refused")
}

fn description_null_len(sdk: &Sdk) -> SpinError {
    locked(sdk, || raw_description_null_len(sdk)).expect_err("a null length pointer is refused")
}

/// `true` if this process runs under a seccomp filter (the `nosock` runner).
fn seccomp_filter_active() -> bool {
    std::fs::read_to_string("/proc/self/status")
        .map(|status| {
            status
                .lines()
                .any(|l| l.starts_with("Seccomp:") && l.trim_end().ends_with('2'))
        })
        .unwrap_or(false)
}

/// The two errors as a single thread sees them. They must differ in code or
/// message, otherwise the concurrent test could not detect a mix-up.
fn baseline(sdk: &Sdk) -> (SpinError, SpinError) {
    let a = init_null(sdk);
    let b = description_null_len(sdk);
    // Stable when repeated and alternated.
    assert_eq!(init_null(sdk), a);
    assert_eq!(description_null_len(sdk), b);
    assert_eq!(init_null(sdk), a);
    assert_ne!(
        a.code(),
        b.code(),
        "the two provocations must differ in code"
    );
    let (SpinError::Spinnaker { message: ma, .. }, SpinError::Spinnaker { message: mb, .. }) =
        (&a, &b)
    else {
        panic!("both are SpinnakerExceptions");
    };
    assert_ne!(ma, mb, "the two provocations must differ in message");
    (a, b)
}

#[test]
fn the_real_table_points_into_the_linked_library() {
    let _exclusive = ONE_AT_A_TIME.lock();
    let sdk = Sdk::real();
    assert!(sdk.is_real());
    const { assert!(spinnaker_sys::LINKED) };
    println!(
        "seccomp filter active (nosock runner): {}",
        seccomp_filter_active()
    );
}

#[test]
fn null_handle_errors_have_the_pyspin_shape() {
    let _exclusive = ONE_AT_A_TIME.lock();
    let sdk = Sdk::real();
    let (a, b) = baseline(sdk);
    println!("spinCameraInit(NULL)                       -> {a}");
    println!("spinImageGetStatusDescription(0, buf, NULL) -> {b}");
    // Plan §7.2: spinCameraInit(NULL) returns SPINNAKER_ERR_INVALID_HANDLE.
    assert_eq!(a.to_string(), "Spinnaker: Handle is NULL [-1006]");
    assert_eq!(b.to_string(), "Spinnaker: Parameter is NULL [-1009]");
    assert_eq!(a.code(), Some(SpinErrorCode::INVALID_HANDLE));
    assert_eq!(b.code(), Some(SpinErrorCode::INVALID_PARAMETER));
    for error in [&a, &b] {
        let code = error.code().expect("a SpinnakerException");
        assert!(!code.is_success());
        let text = error.to_string();
        // `Spinnaker: {message} [{code}]`, the code being the returned one,
        // exactly once.
        assert!(text.starts_with("Spinnaker: "), "{text}");
        let suffix = format!(" [{code}]");
        assert!(text.ends_with(&suffix), "{text}");
        assert_eq!(text.matches(&suffix).count(), 1, "{text}");
        assert_eq!(error.python_type_name(), "SpinnakerException");
        let SpinError::Spinnaker { message, .. } = error else {
            unreachable!()
        };
        assert!(!message.trim().is_empty());
        // The message came from the library, not from the fallback table.
        assert_ne!(message, fallback_message(code));
    }
}

#[test]
fn genapi_null_handles_record_no_last_error() {
    let _exclusive = ONE_AT_A_TIME.lock();
    // Why the plan's second provocation is not used: the GenApi C functions
    // return -1006 for a null handle without touching the last error.
    let sdk = Sdk::real();
    let _guard = ERR_LOCK.write();
    // (ERR_LOCK is held for the whole test, so the raw calls below are not
    // disturbed; `locked` is not used, it would deadlock.)
    assert_eq!(raw_init_null(sdk).code(), -1006);
    assert_eq!(last_error(sdk), (-1006, "Handle is NULL".to_owned()));
    // The GenApi call fails with the same code and leaves the core call's
    // message in place...
    assert_eq!(raw_get_node_null(sdk).code(), -1006);
    assert_eq!(last_error(sdk), (-1006, "Handle is NULL".to_owned()));
    // ... and after a success has cleared the state, it records nothing.
    let mut buffer = [0 as c_char; 512];
    let mut len = buffer.len();
    // SAFETY: no handle; valid buffer of the stated size.
    let ok = unsafe {
        (sdk.spinImageGetStatusDescription)(spinImageStatus(0), buffer.as_mut_ptr(), &mut len)
    };
    assert!(ok.is_success());
    assert_eq!(
        last_error(sdk),
        (0, String::new()),
        "a successful call clears the last error"
    );
    assert_eq!(raw_get_node_null(sdk).code(), -1006);
    assert_eq!(last_error(sdk), (0, String::new()));
    // The wrapper then reports the returned code with the fixed text, never
    // an empty or foreign message.
    drop(_guard);
    succeed(sdk);
    let error = locked(sdk, || raw_get_node_null(sdk)).unwrap_err();
    assert_eq!(
        error,
        spin_api::surface::fallback_error(SpinErrorCode::INVALID_HANDLE)
    );
}

#[test]
fn the_string_size_protocol_of_the_library() {
    let _exclusive = ONE_AT_A_TIME.lock();
    let sdk = Sdk::real();
    // Through the wrapper's protocol: whole strings, whatever their length.
    assert_eq!(
        succeed(sdk),
        "Image is returned from GetNextImage() call without any errors."
    );
    let incomplete = locked_string(sdk, |buf, len| unsafe {
        (sdk.spinImageGetStatusDescription)(spinImageStatus(9), buf, len)
    })
    .unwrap();
    assert!(
        incomplete.starts_with("Image data is incomplete."),
        "{incomplete}"
    );
    assert!(
        incomplete.len() > 200,
        "a long string arrives whole: {}",
        incomplete.len()
    );

    // The raw behaviour the protocol is built on.
    let _guard = ERR_LOCK.write();
    let describe = |buf: *mut c_char, len: *mut usize| unsafe {
        (sdk.spinImageGetStatusDescription)(spinImageStatus(9), buf, len)
    };
    // 1. A NULL buffer is a size query: success, length including the NUL,
    //    last error untouched.
    assert_eq!(raw_init_null(sdk).code(), -1006);
    let mut needed = 0usize;
    assert!(describe(std::ptr::null_mut(), &mut needed).is_success());
    assert_eq!(needed, incomplete.len() + 1);
    // 2. A short buffer is refused with INVALID_BUFFER (-1013, not -1016),
    //    the length is left alone and nothing is written ...
    let mut short = [0x55 as c_char; 8];
    let mut len = short.len();
    assert_eq!(describe(short.as_mut_ptr(), &mut len).code(), -1013);
    assert_eq!(len, short.len());
    assert!(short.iter().all(|&c| c == 0x55));
    // ... and the refusal REPLACES the last error. The same happens inside
    // spinErrorGetLastMessage itself, which is why the wrapper always asks
    // for the size first.
    assert_eq!(last_error(sdk), (-1013, "Buffer is too Small".to_owned()));
    assert_eq!(raw_init_null(sdk).code(), -1006);
    let mut tiny = [0 as c_char; 4];
    let mut len = tiny.len();
    // SAFETY: valid buffer of the stated size.
    let fetched = unsafe { (sdk.spinErrorGetLastMessage)(tiny.as_mut_ptr(), &mut len) };
    assert_eq!(fetched.code(), -1013);
    assert_eq!(
        last_error(sdk),
        (-1013, "Buffer is too Small".to_owned()),
        "the message is gone"
    );
    // 3. The size query of the message getter does not disturb the message.
    assert_eq!(raw_init_null(sdk).code(), -1006);
    let mut needed = 0usize;
    // SAFETY: a NULL buffer with valid length storage is the size query.
    assert!(
        unsafe { (sdk.spinErrorGetLastMessage)(std::ptr::null_mut(), &mut needed) }.is_success()
    );
    assert_eq!(needed, "Handle is NULL".len() + 1);
    assert_eq!(last_error(sdk), (-1006, "Handle is NULL".to_owned()));
}

#[test]
fn two_threads_provoking_different_errors_never_swap_them() {
    let _exclusive = ONE_AT_A_TIME.lock();
    let sdk = Sdk::real();
    let (expect_a, expect_b) = baseline(sdk);
    let barrier = &Barrier::new(2);
    std::thread::scope(|scope| {
        let (expect_a, expect_b) = (&expect_a, &expect_b);
        let a = scope.spawn(move || {
            barrier.wait();
            for round in 0..ROUNDS {
                assert_eq!(&init_null(sdk), expect_a, "round {round}");
            }
        });
        let b = scope.spawn(move || {
            barrier.wait();
            for round in 0..ROUNDS {
                assert_eq!(&description_null_len(sdk), expect_b, "round {round}");
            }
        });
        a.join().unwrap();
        b.join().unwrap();
    });
}

#[test]
fn hot_path_errors_keep_their_code_when_the_message_is_someone_elses() {
    let _exclusive = ONE_AT_A_TIME.lock();
    // The calls are made WITHOUT the lock (as on a grab thread) while another
    // thread fails under the lock. The code is always the returned one; the
    // message is the call's own or the fixed text for its code.
    let sdk = Sdk::real();
    let (expect_a, expect_b) = baseline(sdk);
    let code_a = expect_a.code().unwrap();
    let fixed_a = SpinError::spinnaker(code_a, fallback_message(code_a));
    let barrier = &Barrier::new(2);
    let (mut own, mut fixed) = (0usize, 0usize);
    std::thread::scope(|scope| {
        let expect_b = &expect_b;
        let other = scope.spawn(move || {
            barrier.wait();
            for _ in 0..ROUNDS {
                // A locked call can still lose its message to a hot-path
                // failure; its code never changes.
                assert_eq!(description_null_len(sdk).code(), expect_b.code());
            }
        });
        barrier.wait();
        for round in 0..ROUNDS {
            let returned = raw_init_null(sdk);
            let error = hot(sdk, returned).unwrap_err();
            assert_eq!(error.code(), Some(code_a), "round {round}");
            if error == expect_a {
                own += 1;
            } else {
                assert_eq!(
                    error, fixed_a,
                    "round {round}: a foreign message was attributed"
                );
                fixed += 1;
            }
        }
        other.join().unwrap();
    });
    println!("hot path: {own} own messages, {fixed} fixed-text fallbacks");
    assert_eq!(own + fixed, ROUNDS);
}

#[test]
fn opening_the_real_system_is_refused_without_calling_the_sdk() {
    let _exclusive = ONE_AT_A_TIME.lock();
    // Both refusals happen before spinSystemGetInstance. They are exercised
    // only under the socket-denying runner, where a regression could not
    // reach the network either.
    if !seccomp_filter_active() {
        println!("skipped: not running under tests/support/nosock.c");
        return;
    }
    // 1. The parity policy never runs on the SDK.
    let error = System::open(std::sync::Arc::new(SafetyPolicy::parity())).unwrap_err();
    assert!(
        matches!(
            error,
            SpinError::PolicyDenied {
                op: PolicyOp::Call,
                ..
            }
        ),
        "{error}"
    );
    // 2. The no-hardware guard.
    std::env::set_var(spinnaker::system::ENV_NO_HW, "1");
    let error = System::open(std::sync::Arc::new(SafetyPolicy::production())).unwrap_err();
    match &error {
        SpinError::PolicyDenied {
            op: PolicyOp::Call,
            target,
            reason,
            ..
        } => {
            assert_eq!(target, "spinSystemGetInstance");
            assert!(reason.contains("MCT_NO_HW=1"), "{reason}");
        }
        other => panic!("expected the no-hardware guard, got {other}"),
    }
}
