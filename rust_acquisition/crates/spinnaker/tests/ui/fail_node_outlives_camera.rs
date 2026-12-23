use spin_api::{Node, NodeMap};
use spinnaker::camera::{Camera, Init};

fn camera() -> Camera<Init> {
    unimplemented!()
}

fn main() {
    let camera = camera();
    let map = camera.node_map().unwrap();
    let node = map.node("ExposureTime").unwrap().unwrap();
    // Releasing the camera while a node of its nodemap is still in use.
    drop(camera);
    let _ = node.get_value();
}
