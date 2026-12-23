use spin_api::{InterfaceOps, Node, NodeMap};
use spinnaker::interface::Interface;

fn interface() -> Interface {
    unimplemented!()
}

fn main() {
    let interface = interface();
    let map = interface.tl_node_map().unwrap();
    let node = map.node("ActionCommand").unwrap().unwrap();
    // spinInterfaceRelease while a node of its nodemap is still in use.
    drop(interface);
    let _ = node.execute();
}
