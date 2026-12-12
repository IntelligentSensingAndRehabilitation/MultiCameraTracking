//! `SpinError` construction and `ERR_LOCK` (plan §7.2), against the C-level
//! fake, whose last-error state is process-global like the SDK's.
//!
//! * The code of an error is always the value the failing function returned.
//! * A non-hot-path call and its message fetch share one hold of `ERR_LOCK`,
//!   so two threads failing concurrently never see each other's message.
//! * Hot-path calls run without the lock; their message is used only when it
//!   can be attributed to the returned code, otherwise the fixed per-code
//!   text is used. Classification never depends on the message.
//!
//! The same two-thread test against the real library (null handles, no
//! system, no camera) is `tests/link_spinnaker.rs`.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Barrier;

use common::fake_sdk::{self, FakeNode, Frame, FAKE, RO};
use common::{one_camera_world, open, production_policy, SERIAL};
use spin_api::surface::fallback_message;
use spin_api::{
    Discover, GrabTimeout, ImageOps, ImageStatus, Node, NodeMap, NodeMapKind, RawCamera, SpinApi,
    SpinError, SpinErrorCode, StreamOps,
};
use spinnaker::err_lock::{hot, locked, ERR_LOCK};
use spinnaker_sys::spinError;

const OTHER: &str = "24122966";
const ROUNDS: usize = 10_000;

#[test]
fn display_is_message_then_the_returned_code() {
    let mut world = one_camera_world();
    world.fail(
        "spinCameraBeginAcquisition",
        SERIAL,
        -1014,
        "No Stream Available",
    );
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut camera = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .unwrap();
    camera.init().unwrap();

    // The observed PySpin text (plan §7.2).
    let error = camera.begin_acquisition().unwrap_err();
    assert_eq!(error.to_string(), "Spinnaker: No Stream Available [-1014]");
    assert_eq!(error.code(), Some(SpinErrorCode::NOT_AVAILABLE));
    assert_eq!(error.python_type_name(), "SpinnakerException");

    // If the SDK's message already carries the suffix, it is not doubled.
    session.with(|w| w.suffix_messages = true);
    let error = camera.begin_acquisition().unwrap_err();
    assert_eq!(error.to_string(), "Spinnaker: No Stream Available [-1014]");
    drop((camera, system));
    session.assert_clean();
}

#[test]
fn the_code_is_the_returned_one_never_the_last_error() {
    let session = fake_sdk::session(one_camera_world());
    // Leave a stale last error behind: -1002 with its message.
    let stale = locked(&FAKE, || unsafe { (FAKE.spinCameraInit)(0x1234 as *mut _) }).unwrap_err();
    assert_eq!(stale.to_string(), "Spinnaker: Invalid handle. [-1006]");

    // A hot-path code that arrives with someone else's last error keeps its
    // own code and gets the fixed text for that code, not the stale message.
    let error = hot(&FAKE, spinError(-1012)).unwrap_err();
    assert_eq!(error.code(), Some(SpinErrorCode::ABORT));
    assert_eq!(
        error,
        SpinError::spinnaker(SpinErrorCode::ABORT, fallback_message(SpinErrorCode::ABORT))
    );
    // The classifier substrings survive through the `[code]` suffix.
    assert!(error.to_string().to_lowercase().contains("-1012"));
    assert!(hot(&FAKE, spinError(-1002))
        .unwrap_err()
        .to_string()
        .contains("-1002"));
    assert!(hot(&FAKE, spinError(0)).is_ok());
    assert!(locked(&FAKE, || spinError(0)).is_ok());
    session.assert_clean();
}

#[test]
fn two_threads_never_see_each_others_message() {
    // Thread A fails Init on one camera, thread B fails a node read on another,
    // ROUNDS times each, concurrently. The fake yields between recording a
    // failure and returning, so without ERR_LOCK the messages would cross.
    let mut world = one_camera_world();
    world.plug(0, OTHER);
    world
        .camera_map(OTHER, NodeMapKind::TlDevice)
        .push(FakeNode::int("GevDeviceIPAddress", RO, 1));
    world.fail(
        "spinCameraInit",
        SERIAL,
        -1005,
        "Access denied: camera is controlled elsewhere.",
    );
    world.fail(
        "spinIntegerGetValue",
        "GevDeviceIPAddress",
        -2006,
        "Node is not readable.",
    );
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL, OTHER]));
    let mut cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    let reader = cameras.pop().unwrap();
    let mut initer = cameras.pop().unwrap();
    assert_eq!(
        (initer.serial(), reader.serial()),
        (Some(SERIAL), Some(OTHER))
    );

    // The cameras move into their threads: a camera handle is Send, not Sync.
    let barrier = &Barrier::new(2);
    std::thread::scope(|scope| {
        let a = scope.spawn(move || {
            barrier.wait();
            for round in 0..ROUNDS {
                let error = initer.init().unwrap_err();
                assert_eq!(
                    error.to_string(),
                    "Spinnaker: Access denied: camera is controlled elsewhere. [-1005]",
                    "round {round}"
                );
            }
        });
        let b = scope.spawn(move || {
            barrier.wait();
            let map = reader.node_map(NodeMapKind::TlDevice).unwrap();
            let node = map.node("GevDeviceIPAddress").unwrap().unwrap();
            for round in 0..ROUNDS {
                let error = node.get_value().unwrap_err();
                assert_eq!(
                    error.to_string(),
                    "Spinnaker: Node is not readable. [-2006]",
                    "round {round}"
                );
            }
        });
        a.join().unwrap();
        b.join().unwrap();
    });
    session.with(|w| {
        assert_eq!(w.count("spinCameraInit"), ROUNDS as u64);
        assert_eq!(w.count("spinIntegerGetValue"), ROUNDS as u64);
        // Every failure fetched its message with the two-call protocol (size
        // query, then read), and all of it under the lock (assert_clean).
        assert_eq!(w.count("spinErrorGetLastMessage"), 2 * 2 * ROUNDS as u64);
    });
    drop(system);
    session.assert_clean();
}

#[test]
fn without_the_lock_the_fake_does_cross_messages() {
    // Control experiment for the test above: the same two failures made
    // straight through the function table, with the message fetched outside
    // ERR_LOCK, interleaved deterministically. This is the hazard itself,
    // shown on the fake, so the locked test is known to be able to fail.
    let mut world = one_camera_world();
    world.fail("spinSystemGetInstance", "", -1005, "message of call A");
    world.fail("spinCameraListCreateEmpty", "", -2006, "message of call B");
    let session = fake_sdk::session(world);
    let mut handle = std::ptr::null_mut();
    let code_a = unsafe { (FAKE.spinSystemGetInstance)(&mut handle) };
    // "Another thread" fails before A's message is fetched.
    let b = locked(&FAKE, || unsafe {
        (FAKE.spinCameraListDestroy)(std::ptr::null_mut())
    });
    assert_eq!(
        b.unwrap_err().to_string(),
        "Spinnaker: Invalid handle. [-1006]"
    );
    let mut buffer = [0 as std::os::raw::c_char; 64];
    let mut len = buffer.len();
    unsafe { (FAKE.spinErrorGetLastMessage)(buffer.as_mut_ptr(), &mut len) };
    let fetched = unsafe { std::ffi::CStr::from_ptr(buffer.as_ptr()) }
        .to_str()
        .unwrap();
    assert_eq!(code_a.code(), -1005);
    assert_eq!(
        fetched, "Invalid handle.",
        "A would have been given B's message"
    );
    // The wrapper's hot-path rule refuses that message and keeps A's code.
    let error = hot(&FAKE, code_a).unwrap_err();
    assert_eq!(
        error,
        spin_api::surface::fallback_error(SpinErrorCode::ACCESS_DENIED)
    );
    // The two unlocked calls above are the only lock violations recorded.
    session.with(|w| {
        assert_eq!(
            w.violations,
            [
                "spinSystemGetInstance was called without ERR_LOCK",
                "spinErrorGetLastMessage was called without ERR_LOCK"
            ]
        );
    });
}

#[test]
fn the_hot_path_runs_without_the_lock_and_classifies_from_the_code() {
    let mut world = one_camera_world();
    world.plug(0, OTHER);
    for i in 0..3 {
        world
            .camera(SERIAL)
            .frames
            .push_back(Frame::new(i, 8, 4, 0));
    }
    world.fail(
        "spinCameraIsStreaming",
        OTHER,
        -1002,
        "Camera is no longer valid.",
    );
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL, OTHER]));
    let mut cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    let control = cameras.pop().unwrap();
    let mut camera = cameras.pop().unwrap();
    camera.init().unwrap();
    camera.begin_acquisition().unwrap();
    let mut stream = camera.stream().unwrap();

    // 1. With ERR_LOCK held by this thread, a grab thread still grabs, reads
    //    and releases an image: no hot-path call waits for the lock.
    {
        let (done, finished) = std::sync::mpsc::channel();
        let grab_stream = &mut stream;
        std::thread::scope(|scope| {
            let held = ERR_LOCK.write();
            scope.spawn(move || {
                let image = grab_stream.next_image(GrabTimeout::ENGINE).unwrap();
                assert_eq!(image.frame_id().unwrap(), 0);
                assert_eq!(image.timestamp().unwrap(), 0);
                assert_eq!(image.chunk_frame_id().unwrap(), 100);
                assert!(!image.is_incomplete().unwrap());
                assert_eq!(image.status().unwrap(), ImageStatus(0));
                assert_eq!(
                    (
                        image.width().unwrap(),
                        image.height().unwrap(),
                        image.stride().unwrap()
                    ),
                    (8, 4, 8)
                );
                assert_eq!(image.pixel_format().unwrap(), 0x0108_0009);
                let pixels = image.data().unwrap();
                assert_eq!(pixels.len(), 32);
                assert_eq!(pixels[..4], [0, 1, 2, 3]);
                image.release().unwrap();
                done.send(()).unwrap();
            });
            let outcome = finished.recv_timeout(std::time::Duration::from_secs(20));
            // Release the lock before judging, so that a grab thread that
            // (wrongly) waits for it ends and the test fails instead of hanging.
            drop(held);
            outcome.expect("the grab thread finished while ERR_LOCK was held elsewhere");
        });
    }
    session.with(|w| {
        assert_eq!(w.count("spinImageRelease"), 1);
        // All of those hot-path calls were made while the lock was held by
        // someone else, i.e. none of them took it.
        // (`data()` makes four of them: GetData, GetBufferSize, GetHeight, GetStride.)
        assert_eq!(w.hot_calls_under_lock, 15);
        w.hot_calls_under_lock = 0;
    });

    // 2. Single-threaded: no hot-path call is made under the lock.
    let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
    assert_eq!(image.frame_id().unwrap(), 1);
    // The status description takes no handle and is an ordinary locked call.
    assert_eq!(
        image.status_description(ImageStatus(9)),
        "Image data is incomplete."
    );
    assert_eq!(
        image.status_description(ImageStatus(77)),
        "Unknown image status 77"
    );
    drop(image);
    session.with(|w| assert_eq!(w.hot_calls_under_lock, 0));

    // 3. Grab timeouts race with control-thread failures. Every timeout keeps
    //    code -1011 and carries either its own message or the fixed text for
    //    -1011, never the control thread's message.
    stream
        .next_image(GrabTimeout::ENGINE)
        .unwrap()
        .release()
        .unwrap();
    let own = "Failed waiting for EventData on NEW_BUFFER_DATA event.";
    assert_eq!(
        fallback_message(SpinErrorCode::TIMEOUT),
        own,
        "provisional table (H2)"
    );
    session.with(|w| {
        // Make the two acceptable texts distinguishable.
        w.failures.push(fake_sdk::ScriptedFailure {
            function: "spinCameraGetNextImageEx",
            key: SERIAL.to_owned(),
            code: -1011,
            message: "grab timed out (own message)".to_owned(),
        });
    });
    let done = &AtomicBool::new(false);
    let mut own_seen = 0usize;
    std::thread::scope(|scope| {
        scope.spawn(move || {
            // The control call is locked, but a hot-path failure does not
            // take the lock and can land between this call and its fetch.
            // The code is still this call's, and the message is this call's
            // or the fixed text for -1002, never the grab thread's.
            let fixed = format!(
                "Spinnaker: {} [-1002]",
                fallback_message(SpinErrorCode::NOT_INITIALIZED)
            );
            let mut own_seen = false;
            while !done.load(Ordering::Relaxed) {
                let error = control.is_streaming().unwrap_err();
                assert!(error.is_code(SpinErrorCode::NOT_INITIALIZED), "{error}");
                match error.to_string() {
                    text if text == "Spinnaker: Camera is no longer valid. [-1002]" => {
                        own_seen = true;
                    }
                    text => assert_eq!(text, fixed),
                }
            }
            assert!(
                own_seen,
                "an undisturbed locked failure keeps its own message"
            );
        });
        for round in 0..ROUNDS {
            let error = stream
                .next_image(GrabTimeout::ENGINE)
                .map(|_| ())
                .unwrap_err();
            assert!(
                error.is_code(SpinErrorCode::TIMEOUT),
                "round {round}: {error}"
            );
            match error.to_string().as_str() {
                "Spinnaker: grab timed out (own message) [-1011]" => own_seen += 1,
                text => assert_eq!(text, format!("Spinnaker: {own} [-1011]"), "round {round}"),
            }
        }
        done.store(true, Ordering::Relaxed);
    });
    assert!(
        own_seen > 0,
        "an undisturbed hot-path failure keeps its own message"
    );

    session.with(|w| w.failures.clear());
    drop((stream, camera, system));
    session.assert_clean();
}
