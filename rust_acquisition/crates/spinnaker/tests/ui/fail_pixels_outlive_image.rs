use spin_api::{GrabTimeout, ImageOps};
use spinnaker::streaming::Streaming;

fn streaming() -> Streaming {
    unimplemented!()
}

fn main() {
    let mut streaming = streaming();
    let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
    let pixels = image.data().unwrap();
    // The buffer goes back to the SDK here.
    image.release().unwrap();
    let _ = pixels[0];
}
