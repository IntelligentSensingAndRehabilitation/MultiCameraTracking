//! CUDA support of the NVENC lanes.
//!
//! * [`upload`]: the paced, chunked host-to-GPU upload of a lane's NV12
//!   frames (what NVENC encodes from). Pure scheduling logic over a
//!   [`CopyEngine`](upload::CopyEngine); it builds in the default build and is
//!   unit-tested there with a fake engine.
//! * [`driver`]: the few CUDA driver API calls that the real engine needs
//!   (`libcuda.so.1`, loaded with `dlopen` at first use, so nothing links
//!   against CUDA): pinned host memory, a stream, asynchronous copies.
//!
//! CUDA demosaic and CSC (WP30b) are still deferred (plan §14.2 X12): the
//! frames are converted on the CPU and only uploaded here.

pub mod driver;
pub mod upload;
