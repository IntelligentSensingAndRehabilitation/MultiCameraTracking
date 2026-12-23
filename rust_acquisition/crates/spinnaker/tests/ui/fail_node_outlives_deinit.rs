use spin_api::{Node, NodeMap};
use spinnaker::camera::{Camera, Init};

fn camera() -> Camera<Init> {
    unimplemented!()
}

fn main() {
    let camera = camera();
    let map = camera.node_map().unwrap();
    let node = map.node("ExposureTime").unwrap().unwrap();
    // DeInit invalidates the camera nodemap.
    let _camera = camera.deinit();
    let _ = node.get_value();
}
