use spinnaker::camera::{Camera, Uninit};

fn camera() -> Camera<Uninit> {
    unimplemented!()
}

fn main() {
    let camera = camera();
    // BeginAcquisition needs an initialised camera.
    let _ = camera.begin();
}
