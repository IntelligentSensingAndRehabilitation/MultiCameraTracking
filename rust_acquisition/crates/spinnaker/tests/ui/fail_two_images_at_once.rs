use spin_api::{GrabTimeout, ImageOps};
use spinnaker::streaming::Streaming;

fn streaming() -> Streaming {
    unimplemented!()
}

fn main() {
    let mut streaming = streaming();
    let first = streaming.next_image(GrabTimeout::ENGINE).unwrap();
    // One outstanding image per stream.
    let second = streaming.next_image(GrabTimeout::ENGINE).unwrap();
    let _ = (first.frame_id(), second.frame_id());
}
