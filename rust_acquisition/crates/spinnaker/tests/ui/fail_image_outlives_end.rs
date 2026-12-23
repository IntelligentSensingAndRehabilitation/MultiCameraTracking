use spin_api::{GrabTimeout, ImageOps};
use spinnaker::streaming::Streaming;

fn streaming() -> Streaming {
    unimplemented!()
}

fn main() {
    let mut streaming = streaming();
    let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
    // EndAcquisition (explicit) while the image is still in use.
    let (_camera, _result) = streaming.end();
    let _ = image.frame_id();
}
