use spinnaker::camera::{Camera, Uninit};

fn camera() -> Camera<Uninit> {
    unimplemented!()
}

fn main() {
    let camera = camera();
    // The GenICam device nodemap exists only after Init().
    let _ = camera.node_map();
}
