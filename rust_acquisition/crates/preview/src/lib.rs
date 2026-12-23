//! `preview`: the `/video_ws` JPEG renderer (plan §7.10 "/video_ws preview").
//!
//! Module stubs declared by WP00; implemented by WP42:
//!
//! * [`compositor`] - grid (`gw = ceil(sqrt n)`, 1080 tall) and single-camera
//!   (1080 wide) layouts; superpixel half-resolution grid (D24).
//! * [`resize`] - the resize used by the compositor.
//! * [`hershey`] - Hershey Simplex label, black outline then white.
//! * [`jpeg`] - JPEG quality 95 (`jpeg-encoder`, or libjpeg-turbo with the
//!   `turbojpeg` feature).
//! * [`cv01`] - the `CV01` envelope of H.264 preview packets
//!   (`/video_ws?codec=h264|auto`, issue #155, DV29).

pub mod compositor;
pub mod cv01;
pub mod hershey;
pub mod jpeg;
pub mod resize;
