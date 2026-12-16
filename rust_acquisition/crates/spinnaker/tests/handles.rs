//! RAII ownership graph and handle balance (plan §7.2, Appendix E rule 3),
//! against the counting C-level fake.
//!
//! Every test ends with `Session::assert_clean`: zero live handles of every
//! type, the system singleton closed, and no violation recorded by the fake
//! (a list destroyed without `Clear`, a camera released under a live image,
//! an SDK call outside `ERR_LOCK`, a use after release).

mod common;

use std::sync::Arc;

use common::fake_sdk::{self, Frame, FAKE};
use common::{one_camera_world, open, production_policy, test_policy, SERIAL};
use spin_api::policy::SafetyPolicy;
use spin_api::{
    Discover, GrabTimeout, ImageOps, InterfaceOps, NodeMap, PolicyOp, RawCamera, SpinApi,
    SpinError, SpinErrorCode, StreamOps,
};
use spinnaker::camera::Camera;
use spinnaker::system::System;

fn frames(world: &mut fake_sdk::World, n: u64) {
    for i in 0..n {
        world
            .camera(SERIAL)
            .frames
            .push_back(Frame::new(i, 4, 2, i as u8));
    }
}

#[test]
fn full_lifecycle_releases_everything_in_reverse_order() {
    let mut world = one_camera_world();
    frames(&mut world, 2);
    let session = fake_sdk::session(world);
    {
        let (system, _events) = open(production_policy(&[SERIAL]));
        let interfaces = system.interface_list().unwrap();
        assert_eq!(interfaces.len().unwrap(), 1);
        let interface = interfaces.get(0).unwrap();
        let cameras = interface.camera_list(Discover::PYSPIN_INTERFACE).unwrap();
        assert_eq!(cameras.len().unwrap(), 1);
        let camera: Camera = cameras.get(0).unwrap().into();
        session.with(|w| {
            let live = w.live();
            assert_eq!(live["system"], 1);
            assert_eq!(live["interface_list"], 1);
            assert_eq!(live["interface"], 1);
            assert_eq!(live["camera_list"], 1);
            assert_eq!(live["camera"], 1);
        });

        let camera = camera.init().unwrap();
        assert!(camera.is_initialized().unwrap());
        let mut streaming = camera.begin().unwrap();
        assert!(streaming.camera().is_streaming().unwrap());
        {
            let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
            assert_eq!(image.frame_id().unwrap(), 0);
            session.with(|w| assert_eq!(w.live()["image"], 1));
            // Dropped without release(): the buffer still goes back.
        }
        session.with(|w| assert!(!w.live().contains_key("image")));
        let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
        assert_eq!(image.frame_id().unwrap(), 1);
        image.release().unwrap();
        // Everything else is dropped here, in declaration-reverse order:
        // streaming (EndAcquisition, camera), cameras, interface, interfaces, system.
    }
    session.assert_clean();
    session.with(|w| {
        assert_eq!(
            w.releases,
            [
                "image",
                "image",
                "end_acquisition",
                "camera",
                "camera_list",
                "interface",
                "interface_list",
                "system"
            ]
        );
        assert_eq!(
            w.count("spinCameraListClear"),
            w.count("spinCameraListDestroy")
        );
        assert_eq!(w.count("spinInterfaceListClear"), 1);
        assert_eq!(
            w.count("spinImageRelease"),
            2,
            "release() then drop releases once"
        );
        assert_eq!(w.count("spinCameraEndAcquisition"), 1);
        assert_eq!(w.count("spinCameraDeInit"), 0, "a drop never calls DeInit");
        assert_eq!(w.count("spinSystemReleaseInstance"), 1);
    });
}

#[test]
fn the_system_outlives_every_handle_whatever_the_drop_order() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let interface = system.interfaces().unwrap().remove(0);
    let camera = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .unwrap();
    let stream = camera.stream().unwrap();
    // The list is gone already (it is a snapshot); the handles are alive.
    session.with(|w| {
        assert!(!w.live().contains_key("camera_list"));
        assert_eq!(w.live()["camera"], 1);
    });

    drop(system);
    session.with(|w| assert_eq!(w.count("spinSystemReleaseInstance"), 0));
    // The handles still work without the `System` value.
    assert!(camera.is_valid());
    assert!(!interface.is_in_use().unwrap());

    drop(camera);
    // The grab stream keeps the camera handle alive.
    session.with(|w| assert_eq!(w.count("spinCameraRelease"), 0));
    drop(stream);
    session.with(|w| {
        assert_eq!(w.count("spinCameraRelease"), 1);
        assert_eq!(w.count("spinSystemReleaseInstance"), 0);
    });
    drop(interface);
    session.with(|w| assert_eq!(w.count("spinSystemReleaseInstance"), 1));
    session.assert_clean();
    session.with(|w| assert_eq!(w.releases.last().map(String::as_str), Some("system")));
}

#[test]
fn release_instance_reports_the_sdk_verdict_and_is_never_forced() {
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let camera = system
        .camera_by_index(Discover::PYSPIN_SYSTEM, 0)
        .unwrap()
        .unwrap();
    assert!(system
        .camera_by_index(Discover::PYSPIN_SYSTEM, 1)
        .unwrap()
        .is_none());

    let refused = SpinApi::release_instance(&system).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "Spinnaker: Can't clear a camera because something still holds a reference to the \
         camera [-1004]"
    );
    // Still open and usable.
    assert_eq!(system.library_version().unwrap().to_string(), "4.2.0.46");

    drop(camera);
    system.release_instance().unwrap();
    // Python's text for a missing system; no further SDK call is made.
    let calls = session.with(|w| w.calls.values().sum::<u64>());
    for error in [
        system.library_version().unwrap_err(),
        system.interfaces().unwrap_err(),
        system.cameras(Discover::PYSPIN_SYSTEM).unwrap_err(),
        system.tl_node_map().map(|_| ()).unwrap_err(),
        system.release_instance().unwrap_err(),
    ] {
        assert_eq!(
            error.to_string(),
            "'NoneType' object has no attribute 'GetInterfaces'"
        );
        assert_eq!(error, SpinError::missing_system());
    }
    assert_eq!(session.with(|w| w.calls.values().sum::<u64>()), calls);
    drop(system);
    session.with(|w| {
        assert_eq!(
            w.count("spinSystemReleaseInstance"),
            2,
            "one refused, one done"
        )
    });
    session.assert_clean();
}

#[test]
fn two_systems_share_the_singleton() {
    let session = fake_sdk::session(one_camera_world());
    let (first, _e1) = open(production_policy(&[SERIAL]));
    let (second, _e2) = open(test_policy(&[SERIAL]));
    let clone = first.clone();
    drop(first);
    session.with(|w| assert_eq!(w.count("spinSystemReleaseInstance"), 0, "a clone is alive"));
    drop(clone);
    session.with(|w| assert_eq!(w.count("spinSystemReleaseInstance"), 1));
    assert_eq!(second.cameras(Discover::PYSPIN_SYSTEM).unwrap().len(), 1);
    drop(second);
    session.assert_clean();
}

#[test]
fn a_version_mismatch_closes_the_instance_again() {
    let mut world = one_camera_world();
    world.version = (4, 1, 0, 172);
    let session = fake_sdk::session(world);
    let error = System::open_with(&FAKE, production_policy(&[]), None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "libSpinnaker_C version mismatch: bindings were generated from 4.2.0.46, the loaded \
         library reports 4.1.0.172"
    );
    session.with(|w| assert_eq!(w.count("spinSystemReleaseInstance"), 1));
    session.assert_clean();
}

#[test]
fn the_parity_policy_never_reaches_the_sdk() {
    let session = fake_sdk::session(one_camera_world());
    let error = System::open_with(&FAKE, Arc::new(SafetyPolicy::parity()), None).unwrap_err();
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
    session.with(|w| assert!(w.calls.is_empty(), "{:?}", w.calls));
    session.assert_clean();
}

#[test]
fn failures_do_not_leak_handles() {
    let mut world = one_camera_world();
    world.fail(
        "spinSystemGetCamerasEx",
        "",
        -1010,
        "GigE enumeration failed.",
    );
    world.fail(
        "spinCameraBeginAcquisition",
        SERIAL,
        -1004,
        "Resource is in use.",
    );
    world.fail("spinSystemGetInstance", "", -1001, "No licence.");
    let session = fake_sdk::session(world);

    // GetInstance fails: nothing to release.
    let error = System::open_with(&FAKE, production_policy(&[SERIAL]), None).unwrap_err();
    assert_eq!(error.to_string(), "Spinnaker: No licence. [-1001]");
    session.assert_clean();
    session.with(|w| w.failures.retain(|f| f.function != "spinSystemGetInstance"));

    let (system, _events) = open(production_policy(&[SERIAL]));
    // The discovery fails after the list was created: the list is destroyed.
    let error = system.cameras(Discover::PYSPIN_SYSTEM).unwrap_err();
    assert_eq!(
        error.to_string(),
        "Spinnaker: GigE enumeration failed. [-1010]"
    );
    session.with(|w| {
        assert!(!w.live().contains_key("camera_list"));
        assert_eq!(w.count("spinCameraListDestroy"), 1);
        w.failures
            .retain(|f| f.function != "spinSystemGetCamerasEx");
    });

    // A refused transition hands the camera back in its previous state.
    let camera: Camera = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .unwrap()
        .into();
    let camera = camera.init().unwrap();
    let refused = camera.begin().unwrap_err();
    assert!(refused.error.is_code(SpinErrorCode::RESOURCE_IN_USE));
    assert_eq!(
        refused.to_string(),
        "Spinnaker: Resource is in use. [-1004]"
    );
    let camera = refused.handle;
    assert!(!camera.is_streaming().unwrap());
    assert!(camera.node_map().unwrap().node("Width").unwrap().is_some());
    let camera = camera.deinit().unwrap();
    assert!(!camera.is_initialized().unwrap());
    drop(camera);
    drop(system);
    session.assert_clean();
    session.with(|w| assert_eq!(w.count("spinCameraEndAcquisition"), 0));
}

/// Regression (hardware, 2026-12-09): with chunk data enabled the image
/// buffer is the pixels followed by the chunk trailer (3145908 bytes for a
/// 3145728-byte frame), and every frame was refused as a bad frame because
/// `data()` returned the whole buffer.
#[test]
fn image_data_is_the_pixels_without_the_chunk_trailer() {
    let mut world = one_camera_world();
    let mut with_chunks = Frame::new(0, 4, 2, 10);
    with_chunks.data.extend_from_slice(&[0xEE; 5]);
    // A buffer shorter than stride * height is returned as it is.
    let mut short = Frame::new(1, 4, 2, 20);
    short.data.truncate(6);
    world.camera(SERIAL).frames.extend([with_chunks, short]);
    let session = fake_sdk::session(world);
    {
        let (system, _events) = open(production_policy(&[SERIAL]));
        let camera: Camera = system
            .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
            .unwrap()
            .unwrap()
            .into();
        let mut streaming = camera.init().unwrap().begin().unwrap();
        let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
        assert_eq!(image.buffer_size().unwrap(), 13);
        assert_eq!(image.data().unwrap(), [10, 11, 12, 13, 14, 15, 16, 17]);
        image.release().unwrap();
        let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
        assert_eq!(image.data().unwrap().len(), 6);
        image.release().unwrap();
        let (camera, ended) = streaming.end();
        ended.unwrap();
        camera.deinit().unwrap();
    }
    session.assert_clean();
}

#[test]
fn streaming_ends_acquisition_on_drop_and_on_end() {
    let mut world = one_camera_world();
    frames(&mut world, 1);
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL]));
    let open_camera = || -> Camera {
        system
            .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
            .unwrap()
            .unwrap()
            .into()
    };

    // end(): the camera comes back, still initialised, and can stream again.
    let streaming = open_camera().init().unwrap().begin().unwrap();
    let (camera, ended) = streaming.end();
    ended.unwrap();
    assert!(!camera.is_streaming().unwrap());
    session.with(|w| assert_eq!(w.count("spinCameraEndAcquisition"), 1));

    // Drop: EndAcquisition without being asked.
    let mut streaming = camera.begin().unwrap();
    streaming
        .next_image(GrabTimeout::ENGINE)
        .unwrap()
        .release()
        .unwrap();
    // An empty queue is a timeout, classified from the returned code.
    let timeout = streaming.next_image(GrabTimeout::ENGINE).unwrap_err();
    assert!(timeout.is_code(SpinErrorCode::TIMEOUT));
    drop(streaming);
    session.with(|w| {
        assert_eq!(w.count("spinCameraEndAcquisition"), 2);
        assert!(!w.camera(SERIAL).streaming);
        assert_eq!(w.camera(SERIAL).last_timeout, Some(1000));
    });

    // end() hands the camera back even when the SDK refuses.
    let streaming = open_camera().init().unwrap().begin().unwrap();
    session.with(|w| {
        w.fail(
            "spinCameraEndAcquisition",
            SERIAL,
            -1002,
            "Camera is no longer valid.",
        )
    });
    let (camera, ended) = streaming.end();
    assert_eq!(
        ended.unwrap_err().to_string(),
        "Spinnaker: Camera is no longer valid. [-1002]"
    );
    session.with(|w| {
        // Not called a second time by a drop.
        assert_eq!(w.count("spinCameraEndAcquisition"), 3);
        w.failures.clear();
    });
    drop(camera);
    drop(system);
    session.assert_clean();
}

#[test]
fn raw_camera_drop_never_ends_or_deinits() {
    // `del cam` in Python releases the handle and nothing else.
    let session = fake_sdk::session(one_camera_world());
    let (system, _events) = open(production_policy(&[SERIAL]));
    let mut camera = system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .unwrap();
    camera.init().unwrap();
    camera.begin_acquisition().unwrap();
    let mut stream = camera.stream().unwrap();
    assert!(stream
        .next_image(GrabTimeout::ENGINE)
        .unwrap_err()
        .is_code(SpinErrorCode::TIMEOUT));
    drop(stream);
    drop(camera);
    drop(system);
    session.with(|w| {
        assert_eq!(w.count("spinCameraEndAcquisition"), 0);
        assert_eq!(w.count("spinCameraDeInit"), 0);
        assert_eq!(w.count("spinCameraRelease"), 1);
        assert!(
            w.camera(SERIAL).streaming,
            "the device was left as Python leaves it"
        );
    });
    session.assert_clean();
}
