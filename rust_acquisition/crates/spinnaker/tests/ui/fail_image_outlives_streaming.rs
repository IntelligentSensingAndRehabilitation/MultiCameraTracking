use spin_api::{GrabTimeout, ImageOps};
use spinnaker::streaming::Streaming;

fn streaming() -> Streaming {
    unimplemented!()
}

fn main() {
    let mut streaming = streaming();
    let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
    // EndAcquisition (by drop) while the image is still in use.
    drop(streaming);
    let _ = image.frame_id();
}
