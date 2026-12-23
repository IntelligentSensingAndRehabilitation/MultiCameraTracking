use spin_api::{GrabTimeout, ImageOps};
use spinnaker::streaming::Streaming;

fn streaming() -> Streaming {
    unimplemented!()
}

fn main() {
    let mut streaming = streaming();
    let image = streaming.next_image(GrabTimeout::ENGINE).unwrap();
    // An image stays on the grab thread that owns its stream.
    std::thread::scope(|scope| {
        scope.spawn(move || image.release());
    });
}
