//! Discovery calls (plan §7.2 "Discovery calls", Appendix E rule 6).
//!
//! PySpin's `GetCameras()` defaults make every call a full GigE discovery, so
//! the wrapper must call `spinSystemGetCamerasEx(h, 1, 1, list)` /
//! `spinInterfaceGetCamerasEx(h, 1, list)` with explicit flags at every call
//! site, never serve a cached list, and report one `Discover` event per call.
//! The counting fake logs the flags of every `...GetCamerasEx` call it
//! receives; the non-`Ex` functions are not in the wrapper's function table
//! at all (unit test `forbidden_functions_are_not_in_the_table`).

mod common;

use common::fake_sdk::{self, DiscoveryRecord, World};
use common::{one_camera_world, open, production_policy, test_policy, SERIAL};
use spin_api::{
    Discover, DiscoverScope, InterfaceOps, NodeMapKind, PolicyOp, RawCamera, SpinApi, SpinError,
};
use spinnaker::system::WrapperEvent;

const OTHER: &str = "24122966";

fn discoveries(session: &fake_sdk::Session) -> Vec<DiscoveryRecord> {
    session.with(|w| std::mem::take(&mut w.discoveries))
}

fn discover_events(events: &common::Events) -> Vec<WrapperEvent> {
    events
        .take()
        .into_iter()
        .filter(|e| matches!(e, WrapperEvent::Discover(_)))
        .collect()
}

#[test]
fn every_system_call_site_is_one_discovery_with_flags_1_1() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));

    // SpinApi::cameras: `system.GetCameras()`.
    let cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    assert_eq!(cameras.len(), 1);
    assert_eq!(discoveries(&session), [("system", Some(1), 1)]);
    assert_eq!(
        discover_events(&events),
        [WrapperEvent::Discover(Discover::PYSPIN_SYSTEM)]
    );

    // SpinApi::camera_by_serial: what `simple_pyspin.Camera(serial)` does for
    // every construction (B-11): one discovery each, never a reused list.
    for _ in 0..3 {
        let camera = system
            .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
            .unwrap();
        assert_eq!(camera.unwrap().serial(), Some(SERIAL));
    }
    assert_eq!(discoveries(&session), [("system", Some(1), 1); 3]);
    assert_eq!(discover_events(&events).len(), 3);

    // SpinApi::camera_by_index: `simple_pyspin.Camera(index)`.
    assert!(system
        .camera_by_index(Discover::PYSPIN_SYSTEM, 0)
        .unwrap()
        .is_some());
    assert_eq!(discoveries(&session), [("system", Some(1), 1)]);
    assert_eq!(discover_events(&events).len(), 1);

    // System::camera_list: the list-level call.
    assert_eq!(
        system
            .camera_list(Discover::PYSPIN_SYSTEM)
            .unwrap()
            .len()
            .unwrap(),
        1
    );
    assert_eq!(discoveries(&session), [("system", Some(1), 1)]);
    assert_eq!(discover_events(&events).len(), 1);

    session.with(|w| {
        assert_eq!(w.count("spinSystemGetCamerasEx"), 6);
        assert_eq!(w.count("spinInterfaceGetCamerasEx"), 0);
    });
    drop((cameras, system));
    session.assert_clean();
}

#[test]
fn every_interface_call_site_is_one_discovery_with_flag_1() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));
    let mut interface = system.interfaces().unwrap().remove(0);
    // GetInterfaces is not a camera discovery.
    assert_eq!(discoveries(&session), []);
    events.take();

    // InterfaceOps::cameras: `iface.GetCameras()`.
    assert_eq!(
        interface.cameras(Discover::PYSPIN_INTERFACE).unwrap().len(),
        1
    );
    assert_eq!(discoveries(&session), [("iface", None, 1)]);
    assert_eq!(
        discover_events(&events),
        [WrapperEvent::Discover(Discover::PYSPIN_INTERFACE)]
    );

    // Interface::camera_list.
    assert_eq!(
        interface
            .camera_list(Discover::PYSPIN_INTERFACE)
            .unwrap()
            .len()
            .unwrap(),
        1
    );
    assert_eq!(discoveries(&session), [("iface", None, 1)]);
    assert_eq!(discover_events(&events).len(), 1);

    // `iface.UpdateCameras()` is its own operation: policy-checked, reported
    // as UpdateCameras, and not a `...GetCamerasEx` call.
    assert!(!interface.update_cameras().unwrap());
    assert_eq!(discoveries(&session), []);
    assert_eq!(events.take(), [WrapperEvent::UpdateCameras]);
    session.with(|w| {
        assert_eq!(w.count("spinInterfaceUpdateCameras"), 1);
        assert_eq!(w.count("spinInterfaceGetCamerasEx"), 2);
        assert_eq!(w.count("spinSystemGetCamerasEx"), 0);
    });
    drop((interface, system));
    session.assert_clean();
}

#[test]
fn explicit_flags_are_passed_through_unchanged() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));
    let interface = system.interfaces().unwrap().remove(0);
    for (ifaces, cams) in [(false, false), (true, false), (false, true), (true, true)] {
        system.cameras(Discover::system(ifaces, cams)).unwrap();
        assert_eq!(
            discoveries(&session),
            [("system", Some(u8::from(ifaces)), u8::from(cams))]
        );
    }
    for cams in [false, true] {
        interface.cameras(Discover::interface(cams)).unwrap();
        assert_eq!(discoveries(&session), [("iface", None, u8::from(cams))]);
    }
    assert_eq!(discover_events(&events).len(), 6);
    drop((interface, system));
    session.assert_clean();
}

#[test]
fn no_list_is_cached_between_calls() {
    let mut world = World::new();
    world.plug(0, SERIAL);
    let session = fake_sdk::session(world);
    let (system, _events) = open(production_policy(&[SERIAL, OTHER]));
    let serials = |discover| -> Vec<String> {
        system
            .cameras(discover)
            .unwrap()
            .iter()
            .map(|c| c.serial().unwrap().to_owned())
            .collect()
    };
    assert_eq!(serials(Discover::PYSPIN_SYSTEM), [SERIAL]);

    // A camera is plugged in: the next default-flag call sees it.
    session.with(|w| w.plug(0, OTHER));
    // A non-updating enumeration is the SDK's stale view, by request only.
    assert_eq!(serials(Discover::system(false, false)), [SERIAL]);
    assert_eq!(serials(Discover::PYSPIN_SYSTEM), [SERIAL, OTHER]);
    assert!(system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, OTHER)
        .unwrap()
        .is_some());

    // A camera is removed: it disappears from the next default-flag call.
    session.with(|w| w.unplug(SERIAL));
    assert!(system
        .camera_by_serial(Discover::PYSPIN_SYSTEM, SERIAL)
        .unwrap()
        .is_none());
    assert_eq!(serials(Discover::PYSPIN_SYSTEM), [OTHER]);
    assert!(system
        .camera_by_index(Discover::PYSPIN_SYSTEM, 1)
        .unwrap()
        .is_none());

    // Same on the interface, including UpdateCameras' "changed" result.
    let mut interface = system.interfaces().unwrap().remove(0);
    session.with(|w| w.plug(0, SERIAL));
    assert!(
        interface.update_cameras().unwrap(),
        "a non-zero bool8_t that is not 1 is true"
    );
    assert!(!interface.update_cameras().unwrap());
    assert_eq!(
        interface.cameras(Discover::PYSPIN_INTERFACE).unwrap().len(),
        2
    );
    drop((interface, system));
    session.assert_clean();
}

#[test]
fn a_descriptor_of_the_wrong_scope_is_refused_before_the_sdk() {
    let session = fake_sdk::session(one_camera_world());
    let (system, events) = open(production_policy(&[SERIAL]));
    let interface = system.interfaces().unwrap().remove(0);
    events.take();

    let denied = |error: SpinError| match error {
        SpinError::PolicyDenied {
            op: PolicyOp::Discover,
            kind,
            target,
            ..
        } => (kind, target),
        other => panic!("expected a discovery denial, got {other}"),
    };
    let (kind, target) = denied(system.cameras(Discover::PYSPIN_INTERFACE).unwrap_err());
    assert_eq!(
        (kind, target.as_str()),
        (NodeMapKind::SystemTl, "discover(iface, 0, 1)")
    );
    let (kind, target) = denied(interface.cameras(Discover::PYSPIN_SYSTEM).unwrap_err());
    assert_eq!(
        (kind, target.as_str()),
        (NodeMapKind::IfaceTl, "discover(system, 1, 1)")
    );
    // An interface-scope descriptor cannot carry updateInterfaces.
    let malformed = Discover {
        scope: DiscoverScope::Interface,
        update_interfaces: true,
        update_cameras: true,
    };
    denied(interface.cameras(malformed).unwrap_err());

    assert_eq!(discoveries(&session), []);
    session.with(|w| {
        assert_eq!(
            w.count("spinCameraListCreateEmpty"),
            0,
            "refused before any SDK call"
        );
    });
    let events = events.take();
    assert_eq!(events.len(), 3);
    assert!(events.iter().all(|e| matches!(
        e,
        WrapperEvent::Denied {
            op: PolicyOp::Discover,
            ..
        }
    )));
    drop((interface, system));
    session.assert_clean();
}

#[test]
fn discovery_is_allowed_in_test_mode_and_lists_foreign_cameras_read_only() {
    // Enumeration changes no camera state, so a test may list cameras that
    // are not on its allowlist; it can read their TL-device nodes but not
    // Init them.
    let mut world = one_camera_world();
    world.plug(0, OTHER);
    let session = fake_sdk::session(world);
    let (system, _events) = open(test_policy(&[SERIAL]));
    let mut cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
    assert_eq!(cameras.len(), 2);
    let mut foreign = cameras.pop().unwrap();
    assert_eq!(foreign.serial(), Some(OTHER));
    let error = foreign.init().unwrap_err();
    assert!(
        matches!(
            error,
            SpinError::PolicyDenied {
                op: PolicyOp::Init,
                ..
            }
        ),
        "{error}"
    );
    let mut allowed = cameras.pop().unwrap();
    allowed.init().unwrap();
    session.with(|w| {
        assert_eq!(w.camera(OTHER).init_calls, 0);
        assert_eq!(w.camera(SERIAL).init_calls, 1);
    });
    drop((foreign, allowed, system));
    session.assert_clean();
}
