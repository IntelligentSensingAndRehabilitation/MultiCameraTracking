use spin_api::{NodeMap, NodeMapKind, RawCamera};
use spinnaker::camera::RawCam;
use spinnaker::node::NodeMapRef;

fn camera() -> RawCam {
    unimplemented!()
}

fn leak<'a>() -> NodeMapRef<'a> {
    let camera = camera();
    // The nodemap would outlive the camera handle it belongs to.
    camera.node_map(NodeMapKind::Camera).unwrap()
}

fn main() {
    let _ = leak().node("Width");
}
