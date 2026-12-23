//! The intended use of both views compiles.
use spin_api::policy::SafetyPolicy;
use spin_api::simple_cam::SimpleCam;
use spin_api::{
    Discover, GrabTimeout, ImageOps, InterfaceOps, Node, NodeMap, NodeMapKind, NodeValue,
    RawCamera, SimpleCamOps, SpinApi, SpinResult, StreamOps,
};
use spinnaker::camera::{Camera, RawCam, Refused};
use spinnaker::streaming::GrabStream;
use spinnaker::system::sdk::Sdk;
use spinnaker::system::System;
use std::sync::Arc;

fn send<T: Send>(_: &T) {}

/// The typestate view.
fn typestate(system: &System) -> SpinResult<Vec<u8>> {
    let list = system.camera_list(Discover::PYSPIN_SYSTEM)?;
    let camera: Camera = list.get(0)?.into();
    drop(list); // a camera outlives the list it came from
    let serial = camera.tl_device_node_map()?.node("DeviceSerialNumber")?.map(|n| n.get_value());
    let camera = camera.init().map_err(|Refused { error, .. }| error)?;
    {
        let map = camera.node_map()?;
        if let Some(node) = map.node("ExposureTime")? {
            node.set_value(&NodeValue::Float(15000.0), true)?;
        }
    }
    let mut streaming = camera.begin().map_err(|refused| refused.error)?;
    send(&streaming);
    let image = streaming.next_image(GrabTimeout::ENGINE)?;
    // Copy the pixels out, then release: the copy outlives the image.
    let pixels = image.data()?.to_vec();
    image.release()?;
    // Node access while streaming, between images.
    let _temperature = streaming.camera().node_map()?.node("DeviceTemperature")?;
    let (camera, ended) = streaming.end();
    ended?;
    let camera = camera.deinit().map_err(|refused| refused.error)?;
    drop((camera, serial));
    Ok(pixels)
}

/// The `CameraPtr`-level view: `SimpleCam` plus a grab thread.
fn engine(system: System) -> SpinResult<()> {
    let interface = system.interfaces()?.remove(0);
    let raw: RawCam = system.camera_by_serial(Discover::PYSPIN_SYSTEM, "1")?.expect("found");
    let stream: GrabStream = raw.stream()?;
    let mut cam = SimpleCam::new(raw);
    cam.init()?;
    cam.set("GainAuto", "Off".into())?;
    cam.start()?;
    let grab = std::thread::spawn(move || {
        let mut stream = stream;
        let image = stream.next_image(GrabTimeout::ENGINE)?;
        let id = image.frame_id()?;
        image.release()?;
        Ok::<u64, spin_api::SpinError>(id)
    });
    // The control thread keeps using the camera while the grab thread runs.
    let _status = cam.get("DeviceTemperature")?;
    let _ = cam.raw().expect("open").node_map(NodeMapKind::TlStream)?;
    let _ = interface.tl_node_map()?.node("ActionCommand")?;
    grab.join().expect("no panic")?;
    cam.close()?;
    // A system moves across threads and is shared by reference.
    send(&system);
    std::thread::scope(|scope| {
        scope.spawn(|| system.library_version());
    });
    system.release_instance()
}

fn open(sdk: &'static Sdk) -> SpinResult<System> {
    System::open_with(sdk, Arc::new(SafetyPolicy::production()), None)
}

fn main() {
    let _ = (typestate, engine, open);
}
