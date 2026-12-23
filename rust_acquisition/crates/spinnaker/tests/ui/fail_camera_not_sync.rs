use spin_api::RawCamera;
use spinnaker::camera::RawCam;

fn camera() -> RawCam {
    unimplemented!()
}

fn main() {
    let camera = camera();
    // A camera handle is Send but not Sync: two threads cannot use it at
    // once without the engine's per-camera lock.
    std::thread::scope(|scope| {
        scope.spawn(|| camera.is_valid());
        scope.spawn(|| camera.is_valid());
    });
}
