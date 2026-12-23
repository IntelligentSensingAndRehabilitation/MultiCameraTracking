use spinnaker::camera::{Camera, Uninit};

fn camera() -> Camera<Uninit> {
    unimplemented!()
}

fn main() {
    let camera = camera();
    let initialised = camera.init();
    // The uninitialised handle was consumed by init().
    let _ = camera.is_valid();
    let _ = initialised;
}
