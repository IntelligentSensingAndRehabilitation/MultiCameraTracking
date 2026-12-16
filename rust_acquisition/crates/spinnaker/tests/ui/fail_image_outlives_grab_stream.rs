use spin_api::{GrabTimeout, ImageOps, StreamOps};
use spinnaker::image::Image;
use spinnaker::streaming::GrabStream;

fn stream() -> GrabStream {
    unimplemented!()
}

fn leak<'a>() -> Image<'a> {
    let mut stream = stream();
    // The image would outlive the stream it was grabbed from.
    stream.next_image(GrabTimeout::ENGINE).unwrap()
}

fn main() {
    let _ = leak().frame_id();
}
