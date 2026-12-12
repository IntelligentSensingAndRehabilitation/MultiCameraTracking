//! `SynthSpin`: the full-rate synthetic camera source (plan WP27, QA §6.3).
//!
//! `SynthSpin` is a [`SpinApi`] backend that delivers realistic sensor frames
//! at camera rate without any camera, socket or vendor library. It is what the
//! synthetic soak (S12), the encoder benches (G1x) and the encoder-equivalence
//! tests run on. Three parts:
//!
//! * [`SynthBank`]: a bank of **pre-generated BayerRG8 frames**. The built-in
//!   generator renders a band-limited colour scene with periodic motion,
//!   samples it through an RGGB colour filter array (so the frames are
//!   demosaic-consistent) and adds temporally independent sensor noise from a
//!   Poisson-Gaussian model at an auto-gain level ([`NoiseModel`]). A bank can
//!   also be built from recorded frames ([`SynthBank::from_frames`],
//!   [`SynthBank::from_raw_file`]).
//! * [`BufferPool`]: the **simulated Spinnaker stream buffer pool**
//!   (`StreamBufferCount` buffers, `StreamBufferHandlingMode = OldestFirst`):
//!   when every buffer is filled or held by the user, the *incoming* frame is
//!   discarded and counted.
//! * [`SynthRig`] / [`SynthSpin`]: the backend. Control (discovery, nodemaps,
//!   `Init`, `BeginAcquisition`, the action command, the safety policy) is
//!   delegated to a [`ScriptedRig`], so the engine and `SimpleCam` run on it
//!   unchanged. Only the image stream is replaced: [`SynthStream`] delivers
//!   bank frames through the buffer pool, each carrying the §6.5 pixel code
//!   for its `(serial, frame_id)` in the top-left 64x64 block
//!   ([`pixel_code`]).
//!
//! # Provenance of the built-in bank (provisional)
//!
//! No consented calibration recording is available (owner decisions D7/D11
//! are open), so the built-in bank is a **rendered scene plus modelled
//! noise**. The noise parameters are nominal figures assumed for a
//! 3.45 um global-shutter sensor of the rig's class, at an assumed auto-gain
//! level ([`NoiseModel::default`]); they were not measured on the rig. Every
//! throughput or bitrate figure obtained on this bank is provisional until it
//! is replaced by a bank derived from a real recording, or its bitrate is
//! shown to be within 2x of the G2 corpus bitrate
//! (`rust_acquisition/harness/synth_bank/`).
//!
//! # How the stream is simulated
//!
//! There is no producer thread. Sensor frame `n` (1-based per acquisition)
//! *arrives* at `t1 + (n - 1) * period`, where `t1` is the moment the first
//! frame was delivered and `period = round(1e9 / AcquisitionFrameRate)` ns.
//! Because arrivals are a function of time only, the pool is advanced lazily,
//! under the camera's lock, whenever it is looked at: in `GetNextImage`, in
//! `Release`, at `EndAcquisition` and in [`SynthRig::stats`]. The result is
//! exactly what a producer thread would give, with no timer jitter and no CPU
//! spent between frames.
//!
//! Delivery is **zero-copy**. The bank lives in a sealed anonymous memory
//! file (`memfd`); every stream maps it privately, copy-on-write
//! ([`BankView`]). Delivering a frame stamps the 64x64 pixel code into the
//! stream's own mapping, which copies only the pages under the block (32 of
//! 768 per full-size frame, once per bank frame), and hands out that slice.
//! The cost of the source is therefore a few microseconds per delivered
//! frame on the grabbing thread, and discarded frames cost nothing. Memory:
//! the bank once (about 100 MB), plus about 4 MB of private pages per
//! stream. Note that `RSS` counts the shared bank pages once per mapping
//! that touched them; `PSS` is the real figure.
//!
//! The start of the frame clock is taken from the scripted camera: the first
//! `GetNextImage` of an acquisition asks the wrapped scripted stream for its
//! frame 1, which blocks until `BeginAcquisition` has taken effect (for a
//! trigger-armed camera: until the action command) and gives the first
//! timestamp, frame id and chunk frame id. From then on frame ids and
//! timestamps advance by one and by `period` per sensor frame, discarded
//! frames included, so a pool overflow shows as a frame-id gap exactly as on
//! hardware.
//!
//! The stream configuration is read from the nodemaps at `BeginAcquisition`:
//! `Width`, `Height` and `PixelFormat` must match the bank,
//! `AcquisitionFrameRate` sets the period, and the TL-stream nodes
//! `StreamBufferCountManual` / `StreamBufferCountMode` set the pool size
//! (`Auto` uses [`SynthOptions::auto_buffer_count`]). A handling mode other
//! than `OldestFirst` is refused: no other mode is simulated.
//!
//! # Limits
//!
//! * The scripted camera's frame-script events (drops, stalls, errors, id
//!   jumps) apply to its frame 1 only; `SynthSpin` scripts no faults of its
//!   own except [`SynthRig::kill`], [`SynthRig::remove`] and
//!   [`SynthRig::restore`]. Fault scenarios belong to `ScriptedSpin`.
//! * The serial chunk nodes keep the value of frame 1.
//! * The pool's drop counter is reported by [`SynthRig::stats`]. The scripted
//!   TL-stream nodes `StreamDroppedFrameCount` / `StreamLostFrameCount` do not
//!   follow it.
//! * The node-op log of the wrapped rig is **disabled** by default
//!   ([`SynthOptions::node_op_log`]): at 12 x 29.08 fps it would grow without
//!   bound. When enabled it also shows the configuration reads this module
//!   makes at `BeginAcquisition` and one `GetNextImage`/`Release` pair per
//!   acquisition (the frame-1 probe) instead of one per frame.
//! * Deferred to a later pass (plan §14.3): the `recvmmsg` receive stand-ins
//!   and the DES harness. [`BufferPool`] is public and free of clocks so that
//!   the DES can reuse it.
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use acquisition_core::synth::{BankSpec, SynthBank, SynthRig};
//! use spin_api::{Discover, GrabTimeout, ImageOps, RawCamera, SpinApi, StreamOps};
//!
//! let bank = Arc::new(SynthBank::generate(&BankSpec::default()).unwrap());
//! let rig = SynthRig::new(12, bank).unwrap();
//! let system = rig.system();
//! let mut cameras = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
//! let cam = &mut cameras[0];
//! cam.init().unwrap();
//! cam.begin_acquisition().unwrap();
//! let mut stream = cam.stream().unwrap();
//! let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
//! assert_eq!(image.data().unwrap().len(), 2048 * 1536);
//! image.release().unwrap();
//! println!("{:?}", rig.stats());
//! ```

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use memmap2::{Mmap, MmapMut, MmapOptions};
use nix::fcntl::{fcntl, FcntlArg, SealFlag};
use nix::sys::memfd::{memfd_create, MemFdCreateFlag};
use parking_lot::{Condvar, Mutex};
use serde_json::json;
use sha2::{Digest, Sha256};

use spin_api::{
    Discover, GrabTimeout, ImageOps, ImageStatus, InterfaceOps, LibraryVersion, Node, NodeMap,
    NodeMapKind, NodeValue, RawCamera, SpinApi, SpinError, SpinErrorCode, SpinResult, StreamOps,
};

use crate::scripted::{
    pixel_code, CameraSpec, PacingMode, PacingSpec, RigOptions, RigSpec, ScriptedCamera,
    ScriptedError, ScriptedInterface, ScriptedNodeMap, ScriptedRig, ScriptedSpin, ScriptedStream,
};

// ---------------------------------------------------------------------------
// Errors and constants
// ---------------------------------------------------------------------------

/// An error building a bank or a synthetic rig.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthError(String);

impl SynthError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SynthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SynthError {}

impl From<ScriptedError> for SynthError {
    fn from(error: ScriptedError) -> Self {
        Self(error.message().to_owned())
    }
}

/// Result alias of this module's constructors.
pub type SynthResult<T> = Result<T, SynthError>;

/// Sensor width of the rig's cameras in pixels.
pub const DEFAULT_WIDTH: usize = 2048;
/// Sensor height of the rig's cameras in pixels.
pub const DEFAULT_HEIGHT: usize = 1536;
/// The rig's frame rate in Hz.
pub const DEFAULT_FRAME_RATE: f64 = 29.08;
/// Spinnaker's usual `StreamBufferCountResult` (QA §3; the real value comes
/// from the H1 nodemap dump).
pub const DEFAULT_STREAM_BUFFER_COUNT: usize = 10;
/// Number of frames in the built-in bank (about 100 MB at full resolution).
pub const DEFAULT_BANK_FRAMES: usize = 32;
/// The only pixel format a bank holds.
pub const PIXEL_FORMAT: &str = "BayerRG8";
/// Bank frames between the phases of two neighbouring cameras, so that the
/// cameras of a rig do not deliver identical pictures at the same instant.
pub const CAMERA_PHASE_STEP: usize = 5;
/// Serial of the first camera of [`SynthRig::new`]; later cameras count up.
pub const FIRST_SERIAL: u32 = 24_100_001;

// The texts of the wrapped scripted cameras' nodemap fixture
// (`fixtures/nodemap/synthetic_bfs.json`, `errors`), for the three failures
// this module raises itself. A test compares them with the fixture.
const MSG_TIMEOUT: &str = "Failed waiting for EventData on NEW_BUFFER_DATA event.";
const MSG_ABORTED: &str = "Stream has been aborted.";
const MSG_DEAD: &str = "Camera is no longer valid.";
const MSG_NOT_STARTED: &str = "Camera is not started.";

fn err_timeout() -> SpinError {
    SpinError::spinnaker(SpinErrorCode::TIMEOUT, MSG_TIMEOUT)
}

fn err_aborted() -> SpinError {
    SpinError::spinnaker(SpinErrorCode::ABORT, MSG_ABORTED)
}

fn err_dead() -> SpinError {
    SpinError::spinnaker(SpinErrorCode::NOT_INITIALIZED, MSG_DEAD)
}

fn err_not_started() -> SpinError {
    SpinError::spinnaker(SpinErrorCode::IO, MSG_NOT_STARTED)
}

// ---------------------------------------------------------------------------
// The noise model
// ---------------------------------------------------------------------------

/// Poisson-Gaussian sensor noise in 8-bit output units.
///
/// With conversion gain `K = 255 / full_well_e * 10^(gain_db / 20)` DN per
/// electron, a photosite whose noise-free value is `s` DN above the black
/// level has temporal variance `K * s + (K * read_noise_e)^2` DN^2 (shot noise
/// plus read noise); rounding to 8 bits adds the quantisation noise. Noise is
/// independent between photosites and between frames.
///
/// The defaults are **assumptions, not measurements** (see the module
/// documentation): nominal full well and read noise for a 3.45 um
/// global-shutter sensor, and 18 dB as the level `GainAuto = Continuous`
/// settles at with the recorder's short fixed exposure under room light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseModel {
    /// Analogue gain in dB.
    pub gain_db: f64,
    /// Full-well capacity in electrons at 0 dB.
    pub full_well_e: f64,
    /// Read noise in electrons (RMS).
    pub read_noise_e: f64,
}

impl Default for NoiseModel {
    fn default() -> Self {
        Self { gain_db: 18.0, full_well_e: 10_700.0, read_noise_e: 2.3 }
    }
}

impl NoiseModel {
    /// Conversion gain in DN per electron.
    pub fn dn_per_electron(&self) -> f64 {
        255.0 / self.full_well_e * 10f64.powf(self.gain_db / 20.0)
    }

    /// Standard deviation in DN, before quantisation, of a photosite whose
    /// noise-free value is `signal_dn` above the black level.
    pub fn sigma_dn(&self, signal_dn: f64) -> f64 {
        let k = self.dn_per_electron();
        (k * signal_dn.max(0.0) + (k * self.read_noise_e).powi(2)).sqrt()
    }

    fn validate(&self) -> SynthResult<()> {
        let ok = self.gain_db.is_finite()
            && (0.0..=48.0).contains(&self.gain_db)
            && self.full_well_e.is_finite()
            && self.full_well_e > 0.0
            && self.read_noise_e.is_finite()
            && self.read_noise_e >= 0.0;
        if ok {
            Ok(())
        } else {
            Err(SynthError::new(format!("invalid noise model {self:?}")))
        }
    }
}

/// Number of entries of the normal quantile table: 12 random bits per sample.
const NORMAL_TABLE: usize = 4096;

/// The inverse of the standard normal distribution function (Acklam's
/// rational approximation, relative error below 1.2e-9).
#[allow(clippy::excessive_precision)] // the published coefficients, digit for digit
fn inverse_normal_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] =
        [7.784_695_709_041_462e-3, 3.224_671_290_700_398e-1, 2.445_134_137_142_996, 3.754_408_661_907_416];
    const LOW: f64 = 0.024_25;
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

/// The midpoint quantiles of the standard normal distribution: a uniformly
/// drawn entry is a normal sample truncated at about +-3.7 sigma.
fn normal_table() -> Vec<f32> {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    (0..NORMAL_TABLE)
        .map(|i| inverse_normal_cdf((i as f64 + 0.5) / NORMAL_TABLE as f64) as f32)
        .collect()
}

/// SplitMix64, handing out 12-bit indices (five per 64-bit word).
struct NoiseRng {
    state: u64,
    bits: u64,
    left: u32,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl NoiseRng {
    fn new(seed: u64, frame: usize) -> Self {
        let mut state = seed ^ (frame as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
        // Decorrelate neighbouring seeds.
        let _ = splitmix64(&mut state);
        Self { state, bits: 0, left: 0 }
    }

    #[inline]
    fn index(&mut self) -> usize {
        if self.left == 0 {
            self.bits = splitmix64(&mut self.state);
            self.left = 5;
        }
        #[allow(clippy::cast_possible_truncation)]
        let index = (self.bits & 0xFFF) as usize;
        self.bits >>= 12;
        self.left -= 1;
        index
    }
}

// ---------------------------------------------------------------------------
// The rendered scene
// ---------------------------------------------------------------------------

/// The colour channel (0 red, 1 green, 2 blue) of photosite `(x, y)` of a
/// `BayerRG8` frame: `R G` on even rows, `G B` on odd rows.
#[inline]
pub const fn cfa_channel(x: usize, y: usize) -> usize {
    match (y & 1, x & 1) {
        (0, 0) => 0,
        (1, 1) => 2,
        _ => 1,
    }
}

type Rgb = [f32; 3];
/// A position or a half-size, in height units.
type Point = (f32, f32);

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
fn scale(a: Rgb, s: f32) -> Rgb {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// A lattice hash in `[0, 1)`.
#[inline]
fn lattice(ix: i32, iy: i32, seed: u32) -> f32 {
    #[allow(clippy::cast_sign_loss)]
    let mut h = (ix as u32).wrapping_mul(0x8DA6_B343)
        ^ (iy as u32).wrapping_mul(0xD816_3841)
        ^ seed.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    #[allow(clippy::cast_precision_loss)]
    let unit = (h >> 8) as f32 / 16_777_216.0;
    unit
}

/// Smoothly interpolated value noise in `[0, 1)` with a lattice pitch of 1.
fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    #[allow(clippy::cast_possible_truncation)]
    let (ix, iy) = (fx as i32, fy as i32);
    let (tx, ty) = (x - fx, y - fy);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let top = lattice(ix, iy, seed) + (lattice(ix + 1, iy, seed) - lattice(ix, iy, seed)) * sx;
    let bottom =
        lattice(ix, iy + 1, seed) + (lattice(ix + 1, iy + 1, seed) - lattice(ix, iy + 1, seed)) * sx;
    top + (bottom - top) * sy
}

/// Four octaves of value noise with lattice pitches of 64, 32, 16 and 8
/// pixels, in about `[-0.5, 0.5]`. The finest pitch keeps the texture well
/// below the colour filter array's Nyquist limit.
fn texture(px: f32, py: f32, seed: u32) -> f32 {
    const OCTAVES: [(f32, f32); 4] = [(64.0, 0.45), (32.0, 0.25), (16.0, 0.18), (8.0, 0.12)];
    let mut sum = 0.0;
    for (octave, (pitch, gain)) in OCTAVES.into_iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let seed = seed.wrapping_add(octave as u32 * 101);
        sum += gain * (value_noise(px / pitch, py / pitch, seed) - 0.5);
    }
    sum
}

/// A soft-edged capsule (a disc when both ends coincide) of the moving
/// subject, in height units.
#[derive(Debug, Clone, Copy)]
struct Capsule {
    a: (f32, f32),
    b: (f32, f32),
    radius: f32,
    colour: Rgb,
    /// Amplitude of the stripe pattern that moves with the part.
    stripes: f32,
}

impl Capsule {
    /// Signed distance from `p` to the capsule surface (negative inside).
    #[inline]
    fn distance(&self, p: (f32, f32)) -> f32 {
        let (pax, pay) = (p.0 - self.a.0, p.1 - self.a.1);
        let (bax, bay) = (self.b.0 - self.a.0, self.b.1 - self.a.1);
        let len2 = bax * bax + bay * bay;
        let h = if len2 > 0.0 { ((pax * bax + pay * bay) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let (dx, dy) = (pax - bax * h, pay - bay * h);
        (dx * dx + dy * dy).sqrt() - self.radius
    }
}

/// The rendered scene: a room (textured wall and floor, posters, a
/// checkerboard panel, a ceiling light, lens vignetting) with a walking
/// figure and a ball whose motion is periodic over the bank, so the bank
/// loops without a scene cut.
///
/// Coordinates are in units of the image height (`x` in `[0, width/height]`,
/// `y` in `[0, 1]`, origin top-left); colours are linear in `[0, 1]` and map
/// to `BLACK_LEVEL + SCENE_GAIN * value` DN. Every edge is a smooth transition
/// about five pixels wide and every texture has a wavelength of at least
/// eight pixels, so the image is band-limited with respect to the colour
/// filter array: demosaicing the mosaic gives the colour image back, as with
/// a real lens.
#[derive(Debug, Clone, Copy)]
struct Scene {
    width: f32,
    height: f32,
    /// Half-width of an edge transition, in height units (2.5 pixels).
    aa: f32,
    seed: u32,
    frames: usize,
}

/// Black level in DN.
const BLACK_LEVEL: f32 = 4.0;
/// DN per unit of scene value.
const SCENE_GAIN: f32 = 215.0;

impl Scene {
    fn new(width: usize, height: usize, frames: usize, seed: u64) -> Self {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        Self {
            width: width as f32,
            height: height as f32,
            aa: 2.5 / height as f32,
            seed: (seed ^ (seed >> 32)) as u32,
            frames,
        }
    }

    #[inline]
    fn aspect(&self) -> f32 {
        self.width / self.height
    }

    /// Coverage of an axis-aligned rectangle with soft edges.
    #[inline]
    fn rect(&self, p: (f32, f32), centre: (f32, f32), half: (f32, f32)) -> f32 {
        let dx = (p.0 - centre.0).abs() - half.0;
        let dy = (p.1 - centre.1).abs() - half.1;
        smoothstep(self.aa, -self.aa, dx.max(dy))
    }

    /// The static part of the scene at pixel-centre coordinates `(px, py)`.
    fn background(&self, px: f32, py: f32) -> Rgb {
        let p = (px / self.height, py / self.height);
        let (x, y) = p;
        let asp = self.aspect();
        let horizon = 0.60;

        // Wall: lit from above, with plaster-like texture.
        let wall_tex = texture(px, py, self.seed);
        let wall = scale([0.66, 0.64, 0.60], 0.78 + 0.22 * (1.0 - y / horizon) + 0.10 * wall_tex);

        // Floor: brighter towards the camera, wood-like grain along x and
        // darker joints between planks.
        let floor_tex = texture(px * 0.25, py, self.seed.wrapping_add(7));
        let depth = ((y - horizon) / (1.0 - horizon)).clamp(0.0, 1.0);
        let plank = 0.085;
        let across = ((y - horizon) / plank).rem_euclid(1.0);
        let joint = (across - 0.5).abs() * plank; // 0 at a plank centre
        let joints = 1.0 - 0.28 * smoothstep(plank * 0.5 - 3.0 * self.aa, plank * 0.5 - self.aa, joint);
        let floor = scale([0.44, 0.37, 0.30], (0.62 + 0.45 * depth + 0.30 * floor_tex) * joints);

        let mut c = mix(wall, floor, smoothstep(horizon - self.aa, horizon + self.aa, y));

        // Posters on the wall.
        let posters: [(Point, Point, Rgb); 3] = [
            ((0.20 * asp, 0.22), (0.085, 0.12), [0.70, 0.20, 0.16]),
            ((0.82 * asp, 0.30), (0.10, 0.075), [0.16, 0.42, 0.62]),
            ((0.63 * asp, 0.13), (0.055, 0.06), [0.80, 0.72, 0.22]),
        ];
        for (centre, half, colour) in posters {
            let cover = self.rect(p, centre, half);
            if cover > 0.0 {
                let shade = 0.92 + 0.25 * texture(px, py, self.seed.wrapping_add(31));
                c = mix(c, scale(colour, shade), cover);
            }
        }

        // A checkerboard panel (the kind of target a calibration recording
        // shows): 8 x 6 squares with soft edges.
        let square = 0.036;
        let centre = (0.40 * asp, 0.34);
        let half = (4.0 * square, 3.0 * square);
        let cover = self.rect(p, centre, (half.0 + 0.012, half.1 + 0.012));
        if cover > 0.0 {
            let edge = |t: f32| {
                // Signed distance to the nearest square boundary, alternating
                // sign from square to square.
                let phase = (t / square).rem_euclid(2.0);
                let d = if phase < 1.0 { phase.min(1.0 - phase) } else { -(phase - 1.0).min(2.0 - phase) };
                2.0 * smoothstep(-self.aa, self.aa, d * square) - 1.0
            };
            let inside = self.rect(p, centre, half);
            let check = 0.5 + 0.5 * edge(x - centre.0 + half.0) * edge(y - centre.1 + half.1);
            let board = 0.10 + 0.74 * check;
            let panel = mix([0.86, 0.86, 0.84], [board, board, board], inside);
            c = mix(c, panel, cover);
        }

        // A ceiling light: bright enough to clip.
        let (lx, ly) = (x - 0.56 * asp, y - 0.035);
        let glow = (-(lx * lx / 0.012 + ly * ly / 0.0012)).exp();
        c = [c[0] + 1.1 * glow, c[1] + 1.1 * glow, c[2] + 1.0 * glow];

        // Lens vignetting.
        let (vx, vy) = (x - 0.5 * asp, y - 0.5);
        let r2 = (vx * vx + vy * vy) / (0.25 * asp * asp + 0.25);
        scale(c, 1.0 - 0.30 * r2)
    }

    /// The parts of the moving subject in bank frame `frame`, back to front.
    fn subject(&self, frame: usize) -> Vec<Capsule> {
        #[allow(clippy::cast_precision_loss)]
        let phase = std::f32::consts::TAU * (frame % self.frames.max(1)) as f32 / self.frames.max(1) as f32;
        let asp = self.aspect();
        // A figure pacing left and right with two strides per loop.
        let cx = 0.56 * asp + 0.10 * phase.sin();
        let stride = (2.0 * phase).sin();
        let bob = 0.008 * (4.0 * phase).cos();
        let hip = (cx, 0.60 + bob);
        let shoulder = (cx, 0.37 + bob);
        let skin = [0.74, 0.55, 0.44];
        let shirt = [0.18, 0.30, 0.62];
        let trousers = [0.13, 0.13, 0.16];
        let part = |a, b, radius, colour, stripes| Capsule { a, b, radius, colour, stripes };
        vec![
            // Far arm and leg.
            part((cx, 0.40 + bob), (cx - 0.07 * stride, 0.56 + bob), 0.020, shirt, 0.0),
            part(hip, (cx - 0.075 * stride, 0.90), 0.030, trousers, 0.0),
            // Torso and head.
            part(shoulder, (cx, 0.57 + bob), 0.062, shirt, 0.18),
            part((cx, 0.265 + bob), (cx, 0.275 + bob), 0.042, skin, 0.0),
            // Near leg and arm.
            part(hip, (cx + 0.075 * stride, 0.90), 0.032, trousers, 0.0),
            part((cx, 0.40 + bob), (cx + 0.07 * stride, 0.56 + bob), 0.022, shirt, 0.10),
            // A ball on a closed path.
            part(
                (0.22 * asp + 0.06 * phase.cos(), 0.72 + 0.05 * (2.0 * phase).sin()),
                (0.22 * asp + 0.06 * phase.cos(), 0.72 + 0.05 * (2.0 * phase).sin()),
                0.035,
                [0.86, 0.46, 0.12],
                0.12,
            ),
        ]
    }

    /// Composite the subject over a background colour at `(px, py)`.
    #[inline]
    fn composite(&self, parts: &[Capsule], px: f32, py: f32, mut c: Rgb) -> Rgb {
        let p = (px / self.height, py / self.height);
        for part in parts {
            let cover = smoothstep(self.aa, -self.aa, part.distance(p));
            if cover > 0.0 {
                // Stripes fixed to the part (wavelength 0.03 heights).
                let wave = ((p.1 - part.a.1) * std::f32::consts::TAU / 0.03).sin();
                c = mix(c, scale(part.colour, 1.0 + part.stripes * wave), cover);
            }
        }
        c
    }

    /// The pixel rectangle `(x0, y0, x1, y1)`, half-open, that the subject
    /// can touch.
    fn subject_bounds(&self, parts: &[Capsule], width: usize, height: usize) -> (usize, usize, usize, usize) {
        let mut bounds = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for part in parts {
            let reach = part.radius + 2.0 * self.aa;
            bounds.0 = bounds.0.min(part.a.0.min(part.b.0) - reach);
            bounds.1 = bounds.1.min(part.a.1.min(part.b.1) - reach);
            bounds.2 = bounds.2.max(part.a.0.max(part.b.0) + reach);
            bounds.3 = bounds.3.max(part.a.1.max(part.b.1) + reach);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let to_px = |v: f32, limit: usize, up: bool| {
            let px = v * self.height;
            let px = if up { px.ceil() + 1.0 } else { px.floor() - 1.0 };
            (px.max(0.0) as usize).min(limit)
        };
        (
            to_px(bounds.0, width, false),
            to_px(bounds.1, height, false),
            to_px(bounds.2, width, true),
            to_px(bounds.3, height, true),
        )
    }

    /// The noise-free colour, in DN, of pixel `(x, y)` in bank frame `frame`:
    /// the reference the tests compare the mosaic and its demosaic with.
    #[cfg(test)]
    fn rgb_dn(&self, frame: usize, x: usize, y: usize) -> Rgb {
        #[allow(clippy::cast_precision_loss)]
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let c = self.composite(&self.subject(frame), px, py, self.background(px, py));
        [to_dn(c[0]), to_dn(c[1]), to_dn(c[2])]
    }
}

#[inline]
fn to_dn(value: f32) -> f32 {
    BLACK_LEVEL + SCENE_GAIN * value
}

// ---------------------------------------------------------------------------
// The bank
// ---------------------------------------------------------------------------

/// What to generate ([`SynthBank::generate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BankSpec {
    /// Frame width in pixels (even, at least 64).
    pub width: usize,
    /// Frame height in pixels (even, at least 64).
    pub height: usize,
    /// Number of frames; also the period of the scene's motion.
    pub frames: usize,
    /// Seed of the textures and of the noise.
    pub seed: u64,
    /// The sensor noise; `None` renders the noise-free scene.
    pub noise: Option<NoiseModel>,
    /// Worker threads used to generate (frames are independent).
    pub threads: usize,
}

impl Default for BankSpec {
    /// The rig's geometry: 32 frames of 2048 x 1536 with the default noise.
    fn default() -> Self {
        Self {
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            frames: DEFAULT_BANK_FRAMES,
            seed: 0x5EED_BA5E,
            noise: Some(NoiseModel::default()),
            threads: 4,
        }
    }
}

impl BankSpec {
    /// A small bank for tests: `frames` frames of `width` x `height`.
    pub fn small(width: usize, height: usize, frames: usize) -> Self {
        Self { width, height, frames, threads: 2, ..Self::default() }
    }

    /// The same bank without noise.
    pub fn noise_free(mut self) -> Self {
        self.noise = None;
        self
    }
}

/// Where a bank's frames come from.
#[derive(Debug, Clone, PartialEq)]
pub enum BankProvenance {
    /// Rendered scene plus modelled noise: provisional (module documentation).
    Rendered(BankSpec),
    /// Frames supplied by the caller, with the caller's description (for
    /// example a consented calibration recording).
    External(String),
}

impl BankProvenance {
    /// `true` for a bank whose figures need confirmation against real sensor
    /// content.
    pub fn is_provisional(&self) -> bool {
        matches!(self, Self::Rendered(_))
    }
}

impl fmt::Display for BankProvenance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rendered(spec) => match spec.noise {
                Some(noise) => write!(
                    f,
                    "rendered scene + modelled noise (gain {} dB, full well {} e-, read noise {} e-, seed {:#x}); provisional",
                    noise.gain_db, noise.full_well_e, noise.read_noise_e, spec.seed
                ),
                None => write!(f, "rendered scene, noise-free (seed {:#x}); provisional", spec.seed),
            },
            Self::External(text) => write!(f, "external: {text}"),
        }
    }
}

/// The frames of a bank: a sealed anonymous memory file and a read-only
/// mapping of it.
struct BankStore {
    /// Kept for the streams' private mappings.
    file: File,
    map: Mmap,
}

impl BankStore {
    /// An unsealed memory file of `len` bytes, to be filled with
    /// `write_all_at` and then passed to [`BankStore::seal`].
    fn create(len: usize) -> SynthResult<File> {
        let flags = MemFdCreateFlag::MFD_CLOEXEC | MemFdCreateFlag::MFD_ALLOW_SEALING;
        let fd = memfd_create(c"mct-synth-bank", flags)
            .map_err(|e| SynthError::new(format!("memfd_create for the bank failed: {e}")))?;
        let file = File::from(fd);
        file.set_len(len as u64)
            .map_err(|e| SynthError::new(format!("cannot reserve {len} bytes for the bank: {e}")))?;
        Ok(file)
    }

    /// Seal the filled file against any further change and map it.
    fn seal(file: File, len: usize) -> SynthResult<Self> {
        let seals =
            SealFlag::F_SEAL_WRITE | SealFlag::F_SEAL_SHRINK | SealFlag::F_SEAL_GROW | SealFlag::F_SEAL_SEAL;
        fcntl(file.as_raw_fd(), FcntlArg::F_ADD_SEALS(seals))
            .map_err(|e| SynthError::new(format!("cannot seal the bank: {e}")))?;
        // SAFETY: the file is an anonymous memory file that only this struct
        // holds, sealed against writes and resizing, so the mapped bytes can
        // never change or go away while the mapping lives.
        let map = unsafe { MmapOptions::new().len(len).map(&file) }
            .map_err(|e| SynthError::new(format!("cannot map the bank: {e}")))?;
        Ok(Self { file, map })
    }

    /// A private, writable, copy-on-write mapping of the frames.
    fn private_copy(&self) -> SynthResult<MmapMut> {
        // SAFETY: as in `seal`: the sealed file never changes. Writes through
        // this mapping go to private pages and never reach the file.
        unsafe { MmapOptions::new().len(self.map.len()).map_copy(&self.file) }
            .map_err(|e| SynthError::new(format!("cannot map a private view of the bank: {e}")))
    }
}

/// A bank of pre-generated `BayerRG8` frames, shared by every camera of a
/// rig. Frames are stored back to back without row padding, in a sealed
/// anonymous memory file, so that streams can map them copy-on-write
/// ([`SynthBank::view`]).
pub struct SynthBank {
    width: usize,
    height: usize,
    frames: usize,
    store: BankStore,
    provenance: BankProvenance,
}

impl fmt::Debug for SynthBank {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthBank")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("frames", &self.frames)
            .field("provenance", &self.provenance.to_string())
            .finish()
    }
}

fn check_geometry(width: usize, height: usize, frames: usize) -> SynthResult<usize> {
    if width < pixel_code::BLOCK || height < pixel_code::BLOCK || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(SynthError::new(format!(
            "a BayerRG8 bank needs even dimensions of at least {0}x{0}, not {width}x{height}",
            pixel_code::BLOCK
        )));
    }
    if frames == 0 {
        return Err(SynthError::new("a bank needs at least one frame"));
    }
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(frames))
        .ok_or_else(|| SynthError::new(format!("bank of {frames} x {width}x{height} is too large")))
}

impl SynthBank {
    /// Render the built-in scene and add the modelled noise. Deterministic in
    /// `spec` (apart from `threads`, which never changes the result). The
    /// default bank takes about a second in a release build.
    pub fn generate(spec: &BankSpec) -> SynthResult<Self> {
        let total = check_geometry(spec.width, spec.height, spec.frames)?;
        if let Some(noise) = &spec.noise {
            noise.validate()?;
        }
        let (width, height) = (spec.width, spec.height);
        let frame_len = width * height;
        let scene = Scene::new(width, height, spec.frames, spec.seed);
        let threads = spec.threads.clamp(1, 16);

        // The static background, already sampled through the colour filter
        // array, in DN.
        let mut background = vec![0f32; frame_len];
        let rows_per_chunk = height.div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk, rows) in background.chunks_mut(rows_per_chunk * width).enumerate() {
                let scene = &scene;
                scope.spawn(move || {
                    for (row, line) in rows.chunks_mut(width).enumerate() {
                        let y = chunk * rows_per_chunk + row;
                        for (x, value) in line.iter_mut().enumerate() {
                            #[allow(clippy::cast_precision_loss)]
                            let c = scene.background(x as f32 + 0.5, y as f32 + 0.5);
                            *value = c[cfa_channel(x, y)];
                        }
                    }
                });
            }
        });

        // Noise tables: standard deviation per quarter DN of clean signal.
        let normal = normal_table();
        let sigma: Option<Vec<f32>> = spec.noise.map(|noise| {
            #[allow(clippy::cast_possible_truncation)]
            (0..=SIGMA_LUT_MAX)
                .map(|i| noise.sigma_dn(f64::from(i) / 4.0 - f64::from(BLACK_LEVEL)) as f32)
                .collect()
        });

        let file = BankStore::create(total)?;
        let frames_per_chunk = spec.frames.div_ceil(threads);
        let written: std::io::Result<()> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..spec.frames)
                .step_by(frames_per_chunk)
                .map(|first| {
                    let (scene, background, normal, sigma) = (&scene, &background, &normal, sigma.as_deref());
                    let file = &file;
                    scope.spawn(move || -> std::io::Result<()> {
                        let mut clean = vec![0f32; frame_len];
                        let mut out = vec![0u8; frame_len];
                        for frame in first..(first + frames_per_chunk).min(spec.frames) {
                            render_clean(scene, background, frame, width, height, &mut clean);
                            match sigma {
                                Some(sigma) => {
                                    let mut rng = NoiseRng::new(spec.seed, frame);
                                    for (pixel, &value) in out.iter_mut().zip(clean.iter()) {
                                        *pixel = quantise(value + sigma_of(sigma, value) * normal[rng.index()]);
                                    }
                                }
                                None => {
                                    for (pixel, &value) in out.iter_mut().zip(clean.iter()) {
                                        *pixel = quantise(value);
                                    }
                                }
                            }
                            file.write_all_at(&out, (frame * frame_len) as u64)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|worker| match worker.join() {
                Ok(result) => result,
                Err(panic) => std::panic::resume_unwind(panic),
            })
        });
        written.map_err(|e| SynthError::new(format!("cannot write the bank: {e}")))?;
        let store = BankStore::seal(file, total)?;
        Ok(Self { width, height, frames: spec.frames, store, provenance: BankProvenance::Rendered(*spec) })
    }

    /// A bank from caller-supplied frames: `data` holds whole `BayerRG8`
    /// frames of `width` x `height` back to back. This is how a bank derived
    /// from a consented recording replaces the rendered one.
    pub fn from_frames(
        width: usize,
        height: usize,
        data: Vec<u8>,
        description: impl Into<String>,
    ) -> SynthResult<Self> {
        let frame_len = check_geometry(width, height, 1)?;
        if data.is_empty() || !data.len().is_multiple_of(frame_len) {
            return Err(SynthError::new(format!(
                "{} bytes are not a whole number of {width}x{height} frames",
                data.len()
            )));
        }
        let frames = data.len() / frame_len;
        let file = BankStore::create(data.len())?;
        file.write_all_at(&data, 0).map_err(|e| SynthError::new(format!("cannot write the bank: {e}")))?;
        let store = BankStore::seal(file, data.len())?;
        Ok(Self { width, height, frames, store, provenance: BankProvenance::External(description.into()) })
    }

    /// [`SynthBank::from_frames`] on a headerless raw file (the format
    /// [`SynthBank::write_raw`] writes and `ffmpeg -f rawvideo -pix_fmt
    /// bayer_rggb8` reads).
    pub fn from_raw_file(
        path: impl AsRef<Path>,
        width: usize,
        height: usize,
        description: impl Into<String>,
    ) -> SynthResult<Self> {
        let path = path.as_ref();
        let mut data = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut file| file.read_to_end(&mut data))
            .map_err(|e| SynthError::new(format!("cannot read bank {}: {e}", path.display())))?;
        Self::from_frames(width, height, data, description)
    }

    /// Frame width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of frames.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Bytes per frame (`width * height`).
    pub fn frame_len(&self) -> usize {
        self.width * self.height
    }

    /// Where the frames come from.
    pub fn provenance(&self) -> &BankProvenance {
        &self.provenance
    }

    /// Bank frame `index` (taken modulo the number of frames).
    pub fn frame(&self, index: usize) -> &[u8] {
        let at = (index % self.frames) * self.frame_len();
        &self.store.map[at..at + self.frame_len()]
    }

    /// A private copy-on-write view of the bank, for zero-copy delivery with
    /// the pixel code stamped in place. One per stream.
    pub fn view(self: &Arc<Self>) -> SynthResult<BankView> {
        Ok(BankView { map: self.store.private_copy()?, bank: Arc::clone(self) })
    }

    /// The bank index shown by camera number `camera` (its position in the
    /// rig) for its sensor frame `sensor_frame` (1-based per acquisition).
    pub fn index_for(&self, camera: usize, sensor_frame: u64) -> usize {
        let frames = self.frames as u64;
        let phase = (camera as u64).wrapping_mul(CAMERA_PHASE_STEP as u64) % frames;
        #[allow(clippy::cast_possible_truncation)]
        let index = ((sensor_frame.wrapping_sub(1) % frames + phase) % frames) as usize;
        index
    }

    /// Copy the frame a camera delivers into `dst`: the bank frame for
    /// `(camera, sensor_frame)` with the pixel code of `(serial, frame_id)`
    /// in the top-left block. `dst` is resized to one frame. The streams use
    /// [`BankView::deliver`] instead, which does not copy.
    pub fn render_into(&self, camera: usize, sensor_frame: u64, serial: &str, frame_id: i64, dst: &mut Vec<u8>) {
        let source = self.frame(self.index_for(camera, sensor_frame));
        dst.clear();
        dst.extend_from_slice(source);
        pixel_code::stamp(dst, self.width, self.height, self.width, serial, frame_id);
    }

    /// Write every frame, headerless, to `writer`.
    pub fn write_raw(&self, mut writer: impl Write) -> std::io::Result<()> {
        writer.write_all(&self.store.map)
    }

    /// SHA-256 of the frames, in hex: identifies the content a figure was
    /// measured on.
    pub fn sha256(&self) -> String {
        hex::encode(Sha256::digest(&self.store.map[..]))
    }
}

/// A private, copy-on-write mapping of a bank's frames. Stamping the pixel
/// code writes to this view only: the bank and every other view keep their
/// bytes, and only the pages under the 64x64 block are ever copied.
pub struct BankView {
    bank: Arc<SynthBank>,
    map: MmapMut,
}

impl fmt::Debug for BankView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BankView").field("bank", &self.bank).finish()
    }
}

impl BankView {
    /// The bank this view maps.
    pub fn bank(&self) -> &Arc<SynthBank> {
        &self.bank
    }

    /// Bank frame `index` (modulo the number of frames) as this view holds
    /// it: the bank's pixels, with whatever code was last stamped on it.
    pub fn frame(&self, index: usize) -> &[u8] {
        let len = self.bank.frame_len();
        let at = (index % self.bank.frames()) * len;
        &self.map[at..at + len]
    }

    /// Stamp the pixel code of `(serial, frame_id)` on bank frame `index`.
    pub fn stamp(&mut self, index: usize, serial: &str, frame_id: i64) {
        let (width, height, len) = (self.bank.width(), self.bank.height(), self.bank.frame_len());
        let at = (index % self.bank.frames()) * len;
        pixel_code::stamp(&mut self.map[at..at + len], width, height, width, serial, frame_id);
    }

    /// The frame a camera delivers, without copying it: the bank frame for
    /// `(camera, sensor_frame)` with the pixel code of `(serial, frame_id)`.
    /// Byte for byte what [`SynthBank::render_into`] writes.
    pub fn deliver(&mut self, camera: usize, sensor_frame: u64, serial: &str, frame_id: i64) -> &[u8] {
        let index = self.bank.index_for(camera, sensor_frame);
        self.stamp(index, serial, frame_id);
        self.frame(index)
    }
}

/// Largest index of the sigma table: clean values are clamped to 300 DN.
const SIGMA_LUT_MAX: u16 = 1200;

#[inline]
fn sigma_of(table: &[f32], clean_dn: f32) -> f32 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let index = (clean_dn.max(0.0) * 4.0 + 0.5) as usize;
    table[index.min(SIGMA_LUT_MAX as usize)]
}

#[inline]
fn quantise(value_dn: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let level = (value_dn + 0.5).clamp(0.0, 255.0) as u8;
    level
}

/// The noise-free mosaic of bank frame `frame`, in DN: the cached background
/// with the subject composited inside its bounding box.
fn render_clean(scene: &Scene, background: &[f32], frame: usize, width: usize, height: usize, clean: &mut [f32]) {
    for (out, &value) in clean.iter_mut().zip(background) {
        *out = to_dn(value);
    }
    let parts = scene.subject(frame);
    let (x0, y0, x1, y1) = scene.subject_bounds(&parts, width, height);
    for y in y0..y1 {
        for x in x0..x1 {
            let channel = cfa_channel(x, y);
            // Only this photosite's channel is needed; the other two are
            // composited with the same weights and discarded.
            let mut c = [0f32; 3];
            c[channel] = background[y * width + x];
            #[allow(clippy::cast_precision_loss)]
            let c = scene.composite(&parts, x as f32 + 0.5, y as f32 + 0.5, c);
            clean[y * width + x] = to_dn(c[channel]);
        }
    }
}

// ---------------------------------------------------------------------------
// The buffer pool
// ---------------------------------------------------------------------------

/// The simulated Spinnaker stream buffer pool of one camera, for
/// `StreamBufferHandlingMode = OldestFirst`.
///
/// The pool has `capacity` buffers (`StreamBufferCount`). An arriving frame
/// takes a free buffer and joins the output queue; if no buffer is free,
/// because all are queued or held by the user, the **incoming** frame is
/// discarded and counted. `GetNextImage` hands out the oldest queued frame;
/// its buffer returns to the pool at `Release`.
///
/// The pool knows no clock: the caller says how many frames have arrived.
/// Frames are identified by their 1-based sensor frame number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferPool {
    capacity: usize,
    queue: VecDeque<u64>,
    in_use: usize,
    arrived: u64,
    delivered: u64,
    dropped: u64,
    /// `dropped` as it stood when the last frame was taken.
    dropped_at_take: u64,
    high_water: usize,
}

impl BufferPool {
    /// A pool of `capacity` buffers (at least one).
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            queue: VecDeque::with_capacity(capacity),
            in_use: 0,
            arrived: 0,
            delivered: 0,
            dropped: 0,
            dropped_at_take: 0,
            high_water: 0,
        }
    }

    /// Sensor frames up to and including number `last` have arrived. Frames
    /// already accounted for are ignored, so the call is idempotent.
    pub fn arrive_until(&mut self, last: u64) {
        if last <= self.arrived {
            return;
        }
        let incoming = last - self.arrived;
        let free = self.capacity.saturating_sub(self.queue.len() + self.in_use) as u64;
        let accepted = incoming.min(free);
        for n in 1..=accepted {
            self.queue.push_back(self.arrived + n);
        }
        // With no buffer free, every later arrival is discarded: no loop, so
        // a long stall costs nothing.
        self.dropped += incoming - accepted;
        self.arrived = last;
        self.high_water = self.high_water.max(self.queue.len() + self.in_use);
    }

    /// `GetNextImage`: the oldest queued frame, now held by the user.
    pub fn take(&mut self) -> Option<u64> {
        let frame = self.queue.pop_front()?;
        self.in_use += 1;
        self.delivered += 1;
        self.dropped_at_take = self.dropped;
        Some(frame)
    }

    /// `Release`: one held buffer returns to the pool.
    pub fn release(&mut self) {
        self.in_use = self.in_use.saturating_sub(1);
    }

    /// `StreamBufferCount`.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Frames waiting in the output queue.
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Buffers held by the user (delivered, not yet released).
    pub fn in_use(&self) -> usize {
        self.in_use
    }

    /// Sensor frames that have arrived, delivered or not.
    pub fn arrived(&self) -> u64 {
        self.arrived
    }

    /// Frames handed out by [`BufferPool::take`].
    pub fn delivered(&self) -> u64 {
        self.delivered
    }

    /// Frames discarded on arrival because no buffer was free.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Of [`BufferPool::dropped`], the frames discarded since the last
    /// [`BufferPool::take`]: so far nobody has asked for a frame after them.
    /// At the end of an acquisition these are the frames that arrived after
    /// the user's last `GetNextImage` and found every buffer filled: they
    /// left no gap between two delivered frames.
    pub fn dropped_tail(&self) -> u64 {
        self.dropped - self.dropped_at_take
    }

    /// The largest number of buffers ever occupied (queued plus held).
    pub fn high_water(&self) -> usize {
        self.high_water
    }
}

// ---------------------------------------------------------------------------
// Per-camera stream state
// ---------------------------------------------------------------------------

/// When frames arrive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SynthPacing {
    /// At the camera's frame rate, in real time: the soak configuration.
    #[default]
    Realtime,
    /// A frame arrives whenever one is asked for; nothing is ever discarded.
    /// For tests and unpaced benches.
    Unpaced,
}

/// Options of a [`SynthRig`].
#[derive(Debug, Clone)]
pub struct SynthOptions {
    /// When frames arrive.
    pub pacing: SynthPacing,
    /// Pool size used when `StreamBufferCountMode` is `Auto`, or when the
    /// TL-stream nodes cannot be read.
    pub auto_buffer_count: usize,
    /// Keep the wrapped rig's node-op log (off by default: unbounded growth
    /// at full rate).
    pub node_op_log: bool,
    /// Options of the wrapped [`ScriptedRig`]. Its `pacing` is overridden to
    /// follow [`SynthOptions::pacing`].
    pub scripted: RigOptions,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            pacing: SynthPacing::Realtime,
            auto_buffer_count: DEFAULT_STREAM_BUFFER_COUNT,
            node_op_log: false,
            scripted: RigOptions::default(),
        }
    }
}

impl SynthOptions {
    /// Options for a run that must not wait for frames.
    pub fn unpaced() -> Self {
        Self { pacing: SynthPacing::Unpaced, ..Self::default() }
    }
}

/// The stream configuration fixed at `BeginAcquisition`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StreamConfig {
    /// Frame period in nanoseconds: `round(1e9 / rate)`; 0 when unpaced.
    arrival_period_ns: u64,
    /// Timestamp increment per sensor frame in nanoseconds.
    timestamp_period_ns: i64,
    capacity: usize,
}

/// What the frame-1 probe of the scripted stream reported.
#[derive(Debug, Clone)]
struct Probe {
    timestamp: i64,
    frame_id: i64,
    chunk_frame_id: i64,
    status_text: String,
}

/// A running acquisition.
#[derive(Debug)]
struct Run {
    config: StreamConfig,
    /// Arrival time of sensor frame 1.
    t1: Instant,
    first_timestamp: i64,
    first_frame_id: i64,
    chunk_offset: i64,
    pool: BufferPool,
}

impl Run {
    /// Account for every frame that has arrived by `now`.
    fn advance(&mut self, now: Instant) {
        if self.config.arrival_period_ns == 0 {
            return;
        }
        if let Some(elapsed) = now.checked_duration_since(self.t1) {
            let frames = elapsed.as_nanos() / u128::from(self.config.arrival_period_ns) + 1;
            self.pool.arrive_until(u64::try_from(frames).unwrap_or(u64::MAX));
        }
    }

    /// Arrival time of sensor frame `n`; `None` when unpaced.
    fn arrival(&self, n: u64) -> Option<Instant> {
        if self.config.arrival_period_ns == 0 {
            return None;
        }
        let offset = n.saturating_sub(1).saturating_mul(self.config.arrival_period_ns);
        Some(self.t1 + Duration::from_nanos(offset))
    }

    /// Take the oldest queued frame, if any.
    fn take(&mut self, now: Instant) -> Option<u64> {
        if self.config.arrival_period_ns == 0 {
            // Unpaced: the next frame arrives on demand.
            if self.pool.queued() == 0 {
                self.pool.arrive_until(self.pool.arrived() + 1);
            }
        } else {
            self.advance(now);
        }
        self.pool.take()
    }
}

#[derive(Debug)]
enum Phase {
    /// Not streaming.
    Idle,
    /// `BeginAcquisition` done; the frame clock starts with the first
    /// `GetNextImage`.
    Armed(StreamConfig),
    Running(Run),
}

/// Counters of one synthetic camera ([`SynthRig::stats`]). The frame counters
/// are cumulative over the camera's acquisitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SynthCameraStats {
    /// `BeginAcquisition` calls that succeeded.
    pub acquisitions: u64,
    /// `true` between `BeginAcquisition` and `EndAcquisition`.
    pub streaming: bool,
    /// Sensor frames that arrived at the buffer pool.
    pub arrived: u64,
    /// Frames returned by `GetNextImage`.
    pub delivered: u64,
    /// **The drop counter**: frames discarded on arrival because no stream
    /// buffer was free.
    pub dropped: u64,
    /// Of `dropped`, the frames discarded after the last frame their
    /// acquisition delivered ([`BufferPool::dropped_tail`]): the camera kept
    /// streaming between the user's last `GetNextImage` and
    /// `EndAcquisition`, as a real camera does while a trial is torn down.
    /// `dropped - dropped_tail` is what a recording lost between two of its
    /// frames.
    pub dropped_tail: u64,
    /// Queued frames discarded by `EndAcquisition`, `DeInit` or a restart.
    pub flushed: u64,
    /// Frames waiting in the pool now.
    pub queued: usize,
    /// Images delivered and not yet released.
    pub in_use: usize,
    /// The largest number of buffers ever occupied.
    pub high_water: usize,
    /// `StreamBufferCount` of the current (or last) acquisition.
    pub buffer_count: usize,
}

#[derive(Debug)]
struct CamState {
    dead: bool,
    /// Incremented by every `BeginAcquisition`.
    epoch: u64,
    phase: Phase,
    /// Counters of finished acquisitions.
    totals: SynthCameraStats,
    status_text: String,
}

impl CamState {
    /// End the acquisition: count what arrived until now, fold the pool's
    /// counters into the totals and discard what is queued, as
    /// `EndAcquisition` does.
    fn stop(&mut self, now: Instant) {
        if let Phase::Running(run) = &mut self.phase {
            run.advance(now);
            self.totals.arrived += run.pool.arrived();
            self.totals.delivered += run.pool.delivered();
            self.totals.dropped += run.pool.dropped();
            self.totals.dropped_tail += run.pool.dropped_tail();
            self.totals.flushed += run.pool.queued() as u64;
            self.totals.high_water = self.totals.high_water.max(run.pool.high_water());
        }
        self.phase = Phase::Idle;
    }

    fn snapshot(&mut self, now: Instant) -> SynthCameraStats {
        let mut stats = self.totals;
        match &mut self.phase {
            Phase::Idle => {}
            Phase::Armed(_) => stats.streaming = true,
            Phase::Running(run) => {
                run.advance(now);
                stats.streaming = true;
                stats.arrived += run.pool.arrived();
                stats.delivered += run.pool.delivered();
                stats.dropped += run.pool.dropped();
                stats.dropped_tail += run.pool.dropped_tail();
                stats.queued = run.pool.queued();
                stats.in_use = run.pool.in_use();
                stats.high_water = stats.high_water.max(run.pool.high_water());
            }
        }
        stats
    }
}

/// Everything about one synthetic camera that its handles share.
struct CamShared {
    serial: String,
    /// Position in the rig: selects the bank phase.
    index: usize,
    state: Mutex<CamState>,
    cond: Condvar,
}

struct RigShared {
    bank: Arc<SynthBank>,
    options: SynthOptions,
    cameras: HashMap<String, Arc<CamShared>>,
    order: Vec<String>,
}

// ---------------------------------------------------------------------------
// The rig
// ---------------------------------------------------------------------------

/// The synthetic rig: a [`ScriptedRig`] for control plus the bank and the
/// per-camera buffer pools. Cheap to clone; clones share one rig.
#[derive(Clone)]
pub struct SynthRig {
    scripted: ScriptedRig,
    shared: Arc<RigShared>,
}

impl fmt::Debug for SynthRig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthRig")
            .field("serials", &self.shared.order)
            .field("bank", &self.shared.bank)
            .field("pacing", &self.shared.options.pacing)
            .finish()
    }
}

impl SynthRig {
    /// A rig of `cameras` cameras at 29.08 fps with 10 stream buffers each,
    /// paced in real time, with serials counting up from [`FIRST_SERIAL`].
    pub fn new(cameras: usize, bank: Arc<SynthBank>) -> SynthResult<Self> {
        let spec = Self::rig_spec(cameras, &bank, DEFAULT_FRAME_RATE, DEFAULT_STREAM_BUFFER_COUNT);
        Self::with_spec(&spec, bank, &SynthOptions::default())
    }

    /// The scripted rig description for `cameras` synthetic cameras that
    /// match `bank`: its geometry, `BayerRG8`, `frame_rate`, and
    /// `stream_buffer_count` buffers in `OldestFirst` mode. Callers may edit
    /// it (interfaces, node values, serials) before [`SynthRig::with_spec`].
    pub fn rig_spec(cameras: usize, bank: &SynthBank, frame_rate: f64, stream_buffer_count: usize) -> RigSpec {
        let mut spec = RigSpec::default();
        for index in 0..cameras {
            let serial = u64::from(FIRST_SERIAL) + index as u64;
            let mut camera = CameraSpec::new(serial.to_string());
            #[allow(clippy::cast_possible_wrap)]
            {
                camera.sensor = Some((bank.width() as i64, bank.height() as i64));
            }
            camera.pixel_format = Some(PIXEL_FORMAT.to_owned());
            camera.frame_rate = Some(frame_rate);
            camera.tl_stream_nodes = vec![
                ("StreamBufferHandlingMode".to_owned(), json!("OldestFirst")),
                ("StreamBufferCountMode".to_owned(), json!("Manual")),
                ("StreamBufferCountManual".to_owned(), json!(stream_buffer_count.max(1))),
            ];
            spec.cameras.push(camera);
        }
        spec
    }

    /// A rig for a scripted rig description. Every camera of `spec` becomes a
    /// synthetic camera; its frame-script events are not used beyond frame 1.
    pub fn with_spec(spec: &RigSpec, bank: Arc<SynthBank>, options: &SynthOptions) -> SynthResult<Self> {
        if spec.cameras.is_empty() {
            return Err(SynthError::new("a synthetic rig needs at least one camera"));
        }
        let mut scripted_options = options.scripted.clone();
        scripted_options.pacing = Some(PacingSpec {
            mode: match options.pacing {
                SynthPacing::Realtime => PacingMode::Realtime,
                SynthPacing::Unpaced => PacingMode::Unpaced,
            },
            rate_hz: spec.pacing.rate_hz,
            start_delay_s: spec.pacing.start_delay_s,
        });
        let scripted = ScriptedRig::with_options(spec, &scripted_options)?;
        scripted.oplog().set_enabled(options.node_op_log);
        let mut cameras = HashMap::new();
        let mut order = Vec::new();
        for (index, camera) in spec.cameras.iter().enumerate() {
            let shared = Arc::new(CamShared {
                serial: camera.serial.clone(),
                index,
                state: Mutex::new(CamState {
                    dead: false,
                    epoch: 0,
                    phase: Phase::Idle,
                    totals: SynthCameraStats::default(),
                    status_text: String::new(),
                }),
                cond: Condvar::new(),
            });
            if cameras.insert(camera.serial.clone(), shared).is_some() {
                return Err(SynthError::new(format!("camera {} appears twice in the rig", camera.serial)));
            }
            order.push(camera.serial.clone());
        }
        let shared = Arc::new(RigShared { bank, options: options.clone(), cameras, order });
        Ok(Self { scripted, shared })
    }

    /// `System.GetInstance()`: a system handle on this rig.
    pub fn system(&self) -> SynthSpin {
        SynthSpin { inner: self.scripted.system(), rig: Arc::clone(&self.shared) }
    }

    /// The wrapped scripted rig: node-op log, safety policy, handle counts.
    /// Use [`SynthRig::kill`], [`SynthRig::remove`] and [`SynthRig::restore`]
    /// instead of its camera interventions, so that the synthetic stream
    /// sees them.
    pub fn scripted(&self) -> &ScriptedRig {
        &self.scripted
    }

    /// The bank the cameras deliver.
    pub fn bank(&self) -> &Arc<SynthBank> {
        &self.shared.bank
    }

    /// Camera serials in rig order.
    pub fn serials(&self) -> &[String] {
        &self.shared.order
    }

    fn camera(&self, serial: &str) -> SynthResult<&Arc<CamShared>> {
        self.shared.cameras.get(serial).ok_or_else(|| SynthError::new(format!("no camera {serial} in the rig")))
    }

    fn mark_dead(&self, serial: &str) -> SynthResult<()> {
        let camera = self.camera(serial)?;
        camera.state.lock().dead = true;
        camera.cond.notify_all();
        Ok(())
    }

    /// The camera goes dead (cable pulled): a blocked or later `GetNextImage`
    /// fails with `[-1002]`, as does every other access. `Init` revives it.
    pub fn kill(&self, serial: &str) -> SynthResult<()> {
        self.scripted.camera(serial)?.kill();
        self.mark_dead(serial)
    }

    /// Unplug: dead, and absent from the next updating enumeration.
    pub fn remove(&self, serial: &str) -> SynthResult<()> {
        self.scripted.camera(serial)?.remove();
        self.mark_dead(serial)
    }

    /// Plug back in: visible after an updating enumeration; `Init` revives
    /// the camera.
    pub fn restore(&self, serial: &str) -> SynthResult<()> {
        self.camera(serial)?;
        self.scripted.camera(serial)?.restore();
        Ok(())
    }

    /// Per-camera counters by serial, current as of the call: frames that
    /// arrived while nobody was grabbing are counted (and discarded) here.
    pub fn stats(&self) -> BTreeMap<String, SynthCameraStats> {
        let now = Instant::now();
        self.shared
            .cameras
            .iter()
            .map(|(serial, camera)| (serial.clone(), camera.state.lock().snapshot(now)))
            .collect()
    }

    /// The drop counter summed over the rig.
    pub fn total_dropped(&self) -> u64 {
        self.stats().values().map(|s| s.dropped).sum()
    }
}

// ---------------------------------------------------------------------------
// SpinApi
// ---------------------------------------------------------------------------

/// The synthetic system handle. Everything except the cameras' image streams
/// is the wrapped [`ScriptedSpin`]'s behaviour.
pub struct SynthSpin {
    inner: ScriptedSpin,
    rig: Arc<RigShared>,
}

impl fmt::Debug for SynthSpin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthSpin").finish_non_exhaustive()
    }
}

fn wrap(rig: &Arc<RigShared>, inner: ScriptedCamera) -> SpinResult<SynthCamera> {
    match rig.cameras.get(inner.serial()) {
        Some(shared) => Ok(SynthCamera { inner, shared: Arc::clone(shared), rig: Arc::clone(rig) }),
        // Cannot happen: the scripted rig was built from the same spec.
        None => Err(SpinError::spinnaker(SpinErrorCode::INVALID_HANDLE, "camera is not part of the synthetic rig")),
    }
}

fn wrap_all(rig: &Arc<RigShared>, cameras: Vec<ScriptedCamera>) -> SpinResult<Vec<SynthCamera>> {
    cameras.into_iter().map(|camera| wrap(rig, camera)).collect()
}

impl SpinApi for SynthSpin {
    type Camera = SynthCamera;
    type Interface = SynthInterface;
    type NodeMap<'a> = ScriptedNodeMap<'a>;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        self.inner.library_version()
    }

    fn interfaces(&self) -> SpinResult<Vec<SynthInterface>> {
        Ok(self
            .inner
            .interfaces()?
            .into_iter()
            .map(|inner| SynthInterface { inner, rig: Arc::clone(&self.rig) })
            .collect())
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<SynthCamera>> {
        wrap_all(&self.rig, self.inner.cameras(discover)?)
    }

    fn camera_by_serial(&self, discover: Discover, serial: &str) -> SpinResult<Option<SynthCamera>> {
        self.inner.camera_by_serial(discover, serial)?.map(|camera| wrap(&self.rig, camera)).transpose()
    }

    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<SynthCamera>> {
        self.inner.camera_by_index(discover, index)?.map(|camera| wrap(&self.rig, camera)).transpose()
    }

    fn tl_node_map(&self) -> SpinResult<ScriptedNodeMap<'_>> {
        self.inner.tl_node_map()
    }

    fn release_instance(&self) -> SpinResult<()> {
        self.inner.release_instance()
    }
}

/// A network interface of the synthetic rig.
pub struct SynthInterface {
    inner: ScriptedInterface,
    rig: Arc<RigShared>,
}

impl fmt::Debug for SynthInterface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthInterface").field("id", &self.inner.id()).finish()
    }
}

impl InterfaceOps for SynthInterface {
    type Camera = SynthCamera;
    type NodeMap<'a> = ScriptedNodeMap<'a>;

    fn update_cameras(&mut self) -> SpinResult<bool> {
        self.inner.update_cameras()
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<SynthCamera>> {
        wrap_all(&self.rig, self.inner.cameras(discover)?)
    }

    fn is_in_use(&self) -> SpinResult<bool> {
        self.inner.is_in_use()
    }

    fn tl_node_map(&self) -> SpinResult<ScriptedNodeMap<'_>> {
        self.inner.tl_node_map()
    }
}

/// A synthetic camera handle (`CameraPtr`).
pub struct SynthCamera {
    inner: ScriptedCamera,
    shared: Arc<CamShared>,
    rig: Arc<RigShared>,
}

impl fmt::Debug for SynthCamera {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthCamera").field("serial", &self.shared.serial).finish()
    }
}

fn read_node(map: &ScriptedNodeMap<'_>, name: &str) -> Option<NodeValue> {
    map.node(name).ok().flatten()?.get_value().ok()
}

fn read_text(map: &ScriptedNodeMap<'_>, name: &str) -> Option<String> {
    map.node(name).ok().flatten()?.to_string_value().ok()
}

fn refuse(serial: &str, what: impl fmt::Display) -> SpinError {
    SpinError::spinnaker(SpinErrorCode::INVALID_PARAMETER, format!("SynthSpin camera {serial}: {what}"))
}

impl SynthCamera {
    /// The camera's serial, without a node access.
    pub fn serial(&self) -> &str {
        &self.shared.serial
    }

    /// Read the stream configuration from the nodemaps and check it against
    /// the bank. `Ok(None)` when the camera nodemap cannot be read (the
    /// camera is dead or not initialized): `BeginAcquisition` then reports
    /// the reason itself.
    fn stream_config(&self) -> SpinResult<Option<StreamConfig>> {
        let bank = &self.rig.bank;
        let options = &self.rig.options;
        let Ok(camera) = self.inner.node_map(NodeMapKind::Camera) else {
            return Ok(None);
        };
        let (Some(width), Some(height), Some(format)) = (
            read_node(&camera, "Width").and_then(|v| v.as_int()),
            read_node(&camera, "Height").and_then(|v| v.as_int()),
            read_text(&camera, "PixelFormat"),
        ) else {
            return Ok(None);
        };
        let matches = usize::try_from(width).is_ok_and(|w| w == bank.width())
            && usize::try_from(height).is_ok_and(|h| h == bank.height())
            && format == PIXEL_FORMAT;
        if !matches {
            return Err(refuse(
                &self.shared.serial,
                format_args!(
                    "configured for {width}x{height} {format}, but the bank holds {}x{} {PIXEL_FORMAT}",
                    bank.width(),
                    bank.height()
                ),
            ));
        }
        let rate = match read_node(&camera, "AcquisitionFrameRate") {
            Some(NodeValue::Float(rate)) => rate,
            #[allow(clippy::cast_precision_loss)]
            Some(NodeValue::Int(rate)) => rate as f64,
            _ => DEFAULT_FRAME_RATE,
        };
        if !(rate.is_finite() && rate > 0.0) {
            return Err(refuse(&self.shared.serial, format_args!("AcquisitionFrameRate is {rate}")));
        }
        // Python's int(round(1e9 / rate)), as the scripted camera computes
        // its timestamps.
        #[allow(clippy::cast_possible_truncation)]
        let period_ns = (1e9 / rate).round_ties_even().max(1.0) as i64;

        let mut capacity = options.auto_buffer_count.max(1);
        if let Ok(stream) = self.inner.node_map(NodeMapKind::TlStream) {
            if let Some(mode) = read_text(&stream, "StreamBufferHandlingMode") {
                if mode != "OldestFirst" {
                    return Err(refuse(
                        &self.shared.serial,
                        format_args!("StreamBufferHandlingMode {mode} is not simulated (only OldestFirst)"),
                    ));
                }
            }
            let manual = read_text(&stream, "StreamBufferCountMode").is_none_or(|mode| mode == "Manual");
            if manual {
                if let Some(count) = read_node(&stream, "StreamBufferCountManual").and_then(|v| v.as_int()) {
                    capacity = usize::try_from(count).unwrap_or(1).max(1);
                }
            }
        }
        #[allow(clippy::cast_sign_loss)]
        let arrival_period_ns = match options.pacing {
            SynthPacing::Realtime => period_ns as u64,
            SynthPacing::Unpaced => 0,
        };
        Ok(Some(StreamConfig { arrival_period_ns, timestamp_period_ns: period_ns, capacity }))
    }

    /// Stop the synthetic stream and wake a blocked `GetNextImage`.
    fn stop_stream(&self) {
        self.shared.state.lock().stop(Instant::now());
        self.shared.cond.notify_all();
    }
}

impl RawCamera for SynthCamera {
    type NodeMap<'a> = ScriptedNodeMap<'a>;
    type Stream = SynthStream;

    fn is_valid(&self) -> bool {
        self.inner.is_valid()
    }

    fn is_initialized(&self) -> SpinResult<bool> {
        self.inner.is_initialized()
    }

    fn is_streaming(&self) -> SpinResult<bool> {
        self.inner.is_streaming()
    }

    fn init(&mut self) -> SpinResult<()> {
        self.inner.init()?;
        let mut state = self.shared.state.lock();
        if state.dead {
            // A revived camera powers up idle.
            state.dead = false;
            state.stop(Instant::now());
        }
        Ok(())
    }

    fn deinit(&mut self) -> SpinResult<()> {
        self.inner.deinit()?;
        self.stop_stream();
        Ok(())
    }

    fn begin_acquisition(&mut self) -> SpinResult<()> {
        let streaming = self.inner.is_streaming().unwrap_or(false);
        // An already streaming camera is refused by the scripted camera
        // below; its configuration must not be re-read or replaced.
        let config = if streaming { None } else { self.stream_config()? };
        self.inner.begin_acquisition()?;
        let config = config.unwrap_or(StreamConfig {
            arrival_period_ns: 0,
            timestamp_period_ns: 0,
            capacity: self.rig.options.auto_buffer_count.max(1),
        });
        let mut state = self.shared.state.lock();
        state.stop(Instant::now());
        state.epoch += 1;
        state.totals.acquisitions += 1;
        state.totals.buffer_count = config.capacity;
        state.phase = Phase::Armed(config);
        drop(state);
        self.shared.cond.notify_all();
        Ok(())
    }

    fn end_acquisition(&mut self) -> SpinResult<()> {
        self.inner.end_acquisition()?;
        self.stop_stream();
        Ok(())
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<ScriptedNodeMap<'_>> {
        self.inner.node_map(kind)
    }

    fn stream(&self) -> SpinResult<SynthStream> {
        let view = self
            .rig
            .bank
            .view()
            .map_err(|e| SpinError::spinnaker(SpinErrorCode::OUT_OF_MEMORY, format!("SynthSpin: {e}")))?;
        Ok(SynthStream { inner: self.inner.stream()?, shared: Arc::clone(&self.shared), view })
    }
}

// ---------------------------------------------------------------------------
// The image stream
// ---------------------------------------------------------------------------

/// What `GetNextImage` delivered.
#[derive(Debug, Clone, Copy)]
struct Delivered {
    epoch: u64,
    sensor_frame: u64,
    frame_id: i64,
    timestamp: i64,
    chunk_frame_id: i64,
}

/// The image stream of a synthetic camera, for that camera's grab thread.
pub struct SynthStream {
    /// The scripted stream: start detection and canonical errors.
    inner: ScriptedStream,
    shared: Arc<CamShared>,
    /// This stream's copy-on-write mapping of the bank: the "buffers" the
    /// delivered images point into.
    view: BankView,
}

impl fmt::Debug for SynthStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthStream").field("serial", &self.shared.serial).finish()
    }
}

fn deadline_of(timeout: GrabTimeout) -> Option<Instant> {
    match timeout {
        GrabTimeout::Infinite => None,
        // The SDK takes whole milliseconds.
        GrabTimeout::After(wait) => {
            Some(Instant::now() + Duration::from_millis(u64::try_from(wait.as_millis()).unwrap_or(u64::MAX)))
        }
    }
}

impl SynthStream {
    /// Ask the scripted stream for its next frame: blocks until the
    /// acquisition has started, and fails with the scripted camera's own
    /// error when it is not streaming, dead, aborted or timed out.
    fn probe(&mut self, deadline: Option<Instant>) -> SpinResult<Probe> {
        let timeout = match deadline {
            None => GrabTimeout::Infinite,
            Some(deadline) => GrabTimeout::After(deadline.saturating_duration_since(Instant::now())),
        };
        let image = self.inner.next_image(timeout)?;
        #[allow(clippy::cast_possible_wrap)]
        let probe = Probe {
            timestamp: image.timestamp()? as i64,
            frame_id: image.frame_id()? as i64,
            chunk_frame_id: image.chunk_frame_id()?,
            status_text: image.status_description(ImageStatus(0)),
        };
        image.release()?;
        Ok(probe)
    }

    /// Block until the pool has a frame for this stream.
    fn wait_frame(&mut self, deadline: Option<Instant>) -> SpinResult<Delivered> {
        let shared = Arc::clone(&self.shared);
        let mut waited_in_pool = false;
        loop {
            let mut state = shared.state.lock();
            if state.dead {
                return Err(err_dead());
            }
            let epoch = state.epoch;
            match &mut state.phase {
                Phase::Running(run) => {
                    let now = Instant::now();
                    if let Some(sensor_frame) = run.take(now) {
                        let ahead = i64::try_from(sensor_frame - 1).unwrap_or(i64::MAX);
                        let frame_id = run.first_frame_id.wrapping_add(ahead);
                        return Ok(Delivered {
                            epoch,
                            sensor_frame,
                            frame_id,
                            timestamp: run
                                .first_timestamp
                                .wrapping_add(ahead.wrapping_mul(run.config.timestamp_period_ns)),
                            chunk_frame_id: frame_id.wrapping_add(run.chunk_offset),
                        });
                    }
                    let next = run.arrival(run.pool.arrived() + 1);
                    if deadline.is_some_and(|deadline| deadline <= now) {
                        return Err(err_timeout());
                    }
                    waited_in_pool = true;
                    match (next, deadline) {
                        (Some(next), Some(deadline)) => {
                            shared.cond.wait_until(&mut state, next.min(deadline));
                        }
                        (Some(wake), None) | (None, Some(wake)) => {
                            shared.cond.wait_until(&mut state, wake);
                        }
                        // Unpaced with every buffer held: until a release.
                        (None, None) => shared.cond.wait(&mut state),
                    }
                }
                // The acquisition ended while this call was waiting for a
                // frame.
                Phase::Idle if waited_in_pool => return Err(err_aborted()),
                Phase::Idle | Phase::Armed(_) => {
                    drop(state);
                    let probe = self.probe(deadline)?;
                    let mut state = shared.state.lock();
                    if state.epoch != epoch {
                        continue; // restarted meanwhile: look again
                    }
                    match state.phase {
                        Phase::Armed(config) => {
                            state.status_text.clone_from(&probe.status_text);
                            state.phase = Phase::Running(Run {
                                config,
                                t1: Instant::now(),
                                first_timestamp: probe.timestamp,
                                first_frame_id: probe.frame_id,
                                chunk_offset: probe.chunk_frame_id.wrapping_sub(probe.frame_id),
                                pool: BufferPool::new(config.capacity),
                            });
                        }
                        // Another stream of this camera started the clock.
                        Phase::Running(_) => {}
                        // The scripted camera streams but was not started
                        // through a synthetic handle.
                        Phase::Idle => return Err(err_not_started()),
                    }
                }
            }
        }
    }
}

impl StreamOps for SynthStream {
    type Image<'a> = SynthImage<'a>;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<SynthImage<'_>> {
        let frame = self.wait_frame(deadline_of(timeout))?;
        let index = self.view.bank().index_for(self.shared.index, frame.sensor_frame);
        self.view.stamp(index, &self.shared.serial, frame.frame_id);
        Ok(SynthImage { stream: self, frame, bank_index: index, released: false })
    }
}

/// One delivered synthetic image. It borrows its stream, whose bank view holds
/// the pixels; the pool buffer it occupies returns at `release` or on drop.
pub struct SynthImage<'a> {
    stream: &'a SynthStream,
    frame: Delivered,
    /// Which frame of the stream's bank view holds the pixels.
    bank_index: usize,
    released: bool,
}

impl fmt::Debug for SynthImage<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthImage").field("frame_id", &self.frame.frame_id).finish()
    }
}

impl SynthImage<'_> {
    fn release_once(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let shared = &self.stream.shared;
        let mut state = shared.state.lock();
        if state.epoch == self.frame.epoch {
            if let Phase::Running(run) = &mut state.phase {
                // Frames that arrived while this image was held saw one
                // buffer fewer.
                run.advance(Instant::now());
                run.pool.release();
            }
        }
        drop(state);
        shared.cond.notify_all();
    }

    /// The 1-based sensor frame number within the acquisition (discarded
    /// frames included).
    pub fn sensor_frame(&self) -> u64 {
        self.frame.sensor_frame
    }
}

impl Drop for SynthImage<'_> {
    fn drop(&mut self) {
        self.release_once();
    }
}

fn dimension(value: usize) -> SpinResult<u32> {
    u32::try_from(value).map_err(|_| SpinError::spinnaker(SpinErrorCode::INVALID_VALUE, "dimension out of range"))
}

impl ImageOps for SynthImage<'_> {
    fn is_incomplete(&self) -> SpinResult<bool> {
        Ok(false)
    }

    fn status(&self) -> SpinResult<ImageStatus> {
        Ok(ImageStatus(0))
    }

    fn status_description(&self, status: ImageStatus) -> String {
        if status.0 == 0 {
            self.stream.shared.state.lock().status_text.clone()
        } else {
            format!("Unknown image status {}.", status.0)
        }
    }

    fn timestamp(&self) -> SpinResult<u64> {
        #[allow(clippy::cast_sign_loss)]
        Ok(self.frame.timestamp as u64)
    }

    fn frame_id(&self) -> SpinResult<u64> {
        #[allow(clippy::cast_sign_loss)]
        Ok(self.frame.frame_id as u64)
    }

    fn chunk_frame_id(&self) -> SpinResult<i64> {
        Ok(self.frame.chunk_frame_id)
    }

    fn width(&self) -> SpinResult<u32> {
        dimension(self.stream.view.bank().width())
    }

    fn height(&self) -> SpinResult<u32> {
        dimension(self.stream.view.bank().height())
    }

    fn stride(&self) -> SpinResult<u32> {
        dimension(self.stream.view.bank().width())
    }

    fn data(&self) -> SpinResult<&[u8]> {
        Ok(self.stream.view.frame(self.bank_index))
    }

    fn release(mut self) -> SpinResult<()> {
        self.release_once();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use proptest::prelude::*;
    use serde_json::Value;

    use encoder::debayer::{cv_bilinear, BayerPattern};
    use spin_api::simple_cam::SimpleCam;
    use spin_api::SimpleCamOps;

    use super::*;
    use crate::scripted::default_nodemap_dir;

    const W: usize = 192;
    const H: usize = 128;

    fn small_bank() -> Arc<SynthBank> {
        Arc::new(SynthBank::generate(&BankSpec::small(W, H, 8)).expect("bank"))
    }

    fn rig_with(cameras: usize, rate: f64, buffers: usize, options: &SynthOptions) -> SynthRig {
        let bank = small_bank();
        let spec = SynthRig::rig_spec(cameras, &bank, rate, buffers);
        SynthRig::with_spec(&spec, bank, options).expect("rig")
    }

    fn serial(index: usize) -> String {
        (u64::from(FIRST_SERIAL) + index as u64).to_string()
    }

    fn open(system: &SynthSpin, serial: &str) -> SimpleCam<SynthCamera> {
        let raw = system.camera_by_serial(Discover::PYSPIN_SYSTEM, serial).expect("discovery").expect("present");
        let mut cam = SimpleCam::new(raw);
        cam.init().expect("init");
        cam
    }

    fn code_of(error: &SpinError) -> i32 {
        match error {
            SpinError::Spinnaker { code, .. } => code.0,
            other => panic!("not a Spinnaker error: {other:?}"),
        }
    }

    /// CPU time (user + system) consumed so far by the calling thread.
    fn thread_cpu() -> Duration {
        use nix::sys::resource::{getrusage, UsageWho};
        let usage = getrusage(UsageWho::RUSAGE_THREAD).expect("getrusage");
        let micros = |t: nix::sys::time::TimeVal| {
            u64::try_from(t.tv_sec()).unwrap_or(0) * 1_000_000 + u64::try_from(t.tv_usec()).unwrap_or(0)
        };
        Duration::from_micros(micros(usage.user_time()) + micros(usage.system_time()))
    }

    // -----------------------------------------------------------------------
    // The buffer pool
    // -----------------------------------------------------------------------

    #[test]
    fn pool_discards_the_incoming_frame_when_no_buffer_is_free() {
        let mut pool = BufferPool::new(3);
        pool.arrive_until(5);
        // Frames 1..3 took the buffers; 4 and 5 found none and are gone.
        assert_eq!((pool.queued(), pool.dropped(), pool.arrived()), (3, 2, 5));
        assert_eq!(pool.take(), Some(1), "oldest first");
        assert_eq!(pool.take(), Some(2));
        // Two images are held, one frame is queued: still no free buffer.
        pool.arrive_until(6);
        assert_eq!((pool.queued(), pool.dropped()), (1, 3));
        pool.release();
        pool.arrive_until(7);
        assert_eq!(pool.dropped(), 3, "the released buffer takes frame 7");
        assert_eq!(pool.take(), Some(3));
        assert_eq!(pool.take(), Some(7));
        assert_eq!(pool.take(), None);
        assert_eq!((pool.delivered(), pool.in_use(), pool.high_water()), (4, 3, 3));
    }

    #[test]
    fn pool_counts_drops_after_the_last_take_as_the_tail() {
        let mut pool = BufferPool::new(2);
        pool.arrive_until(4);
        // Frames 3 and 4 are lost before frame 1 is taken: not the tail.
        assert_eq!((pool.dropped(), pool.dropped_tail()), (2, 2));
        assert_eq!(pool.take(), Some(1));
        pool.release();
        assert_eq!((pool.dropped(), pool.dropped_tail()), (2, 0));
        assert_eq!(pool.take(), Some(2));
        pool.release();
        // Nobody asks for a frame any more: 5 and 6 fill the pool, 7..9 are
        // discarded after the last take.
        pool.arrive_until(9);
        assert_eq!((pool.queued(), pool.dropped(), pool.dropped_tail()), (2, 5, 3));
        assert_eq!(pool.dropped() - pool.dropped_tail(), 2, "lost between two delivered frames");
    }

    #[test]
    fn pool_arrivals_are_idempotent_and_a_long_stall_is_constant_time() {
        let mut pool = BufferPool::new(10);
        pool.arrive_until(4);
        pool.arrive_until(4);
        pool.arrive_until(2);
        assert_eq!((pool.arrived(), pool.queued(), pool.dropped()), (4, 4, 0));
        // Years of frames at once: no loop over them.
        pool.arrive_until(u64::MAX);
        assert_eq!(pool.queued(), 10);
        assert_eq!(pool.dropped(), u64::MAX - 10);
        assert_eq!(BufferPool::new(0).capacity(), 1, "a pool has at least one buffer");
    }

    #[derive(Debug, Clone)]
    enum PoolOp {
        Arrive(u64),
        Take,
        Release,
    }

    fn pool_ops() -> impl Strategy<Value = Vec<PoolOp>> {
        prop::collection::vec(
            prop_oneof![
                (1u64..6).prop_map(PoolOp::Arrive),
                Just(PoolOp::Take),
                Just(PoolOp::Take),
                Just(PoolOp::Release),
            ],
            0..200,
        )
    }

    proptest! {
        /// The pool against a frame-at-a-time reference model of OldestFirst.
        #[test]
        fn pool_matches_the_frame_at_a_time_model(capacity in 1usize..8, ops in pool_ops()) {
            let mut pool = BufferPool::new(capacity);
            let (mut queue, mut held, mut next, mut dropped) = (VecDeque::new(), 0usize, 0u64, 0u64);
            let mut delivered = Vec::new();
            for op in ops {
                match op {
                    PoolOp::Arrive(count) => {
                        for _ in 0..count {
                            next += 1;
                            if queue.len() + held < capacity { queue.push_back(next) } else { dropped += 1 }
                        }
                        pool.arrive_until(next);
                    }
                    PoolOp::Take => {
                        let expected = queue.pop_front();
                        if expected.is_some() { held += 1; }
                        let got = pool.take();
                        prop_assert_eq!(got, expected);
                        delivered.extend(got);
                    }
                    PoolOp::Release => {
                        held = held.saturating_sub(1);
                        pool.release();
                    }
                }
                prop_assert_eq!(pool.queued(), queue.len());
                prop_assert_eq!(pool.in_use(), held);
                prop_assert_eq!(pool.dropped(), dropped);
                prop_assert!(pool.queued() + pool.in_use() <= capacity.max(pool.in_use()));
                // Every arrived frame is delivered, discarded or still queued.
                prop_assert_eq!(pool.arrived(), pool.delivered() + pool.dropped() + pool.queued() as u64);
            }
            prop_assert!(delivered.windows(2).all(|w| w[0] < w[1]), "frames come out in sensor order");
        }
    }

    // -----------------------------------------------------------------------
    // The noise model and the bank
    // -----------------------------------------------------------------------

    #[test]
    fn inverse_normal_cdf_and_the_quantile_table() {
        assert!((inverse_normal_cdf(0.975) - 1.959_963_985).abs() < 1e-6);
        assert!((inverse_normal_cdf(0.5)).abs() < 1e-12);
        assert!((inverse_normal_cdf(0.001) + 3.090_232_306).abs() < 1e-6);
        let table = normal_table();
        let n = table.len() as f64;
        let mean = table.iter().map(|&z| f64::from(z)).sum::<f64>() / n;
        let var = table.iter().map(|&z| f64::from(z).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 1e-6, "mean {mean}");
        assert!((0.995..1.0).contains(&var), "variance {var}");
        assert!(table.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn noise_model_is_poisson_gaussian_in_output_units() {
        let noise = NoiseModel::default();
        let k = noise.dn_per_electron();
        assert!((k - 255.0 / 10_700.0 * 10f64.powf(0.9)).abs() < 1e-12);
        // Shot noise grows with the square root of the signal ...
        let var = |s: f64| noise.sigma_dn(s).powi(2);
        assert!(((var(200.0) - var(100.0)) - k * 100.0).abs() < 1e-9);
        // ... on top of the read noise.
        assert!((noise.sigma_dn(0.0) - k * 2.3).abs() < 1e-12);
        assert!((noise.sigma_dn(100.0) - 4.373).abs() < 0.01, "{}", noise.sigma_dn(100.0));
        // 6 dB more gain doubles the conversion gain.
        let more = NoiseModel { gain_db: noise.gain_db + 20.0 * 2f64.log10(), ..noise };
        assert!((more.dn_per_electron() / k - 2.0).abs() < 1e-12);
        assert!(NoiseModel { gain_db: f64::NAN, ..noise }.validate().is_err());
        assert!(NoiseModel { full_well_e: 0.0, ..noise }.validate().is_err());
    }

    #[test]
    fn bank_is_deterministic_and_independent_of_the_thread_count() {
        let spec = BankSpec::small(W, H, 6);
        let a = SynthBank::generate(&BankSpec { threads: 1, ..spec }).unwrap();
        let b = SynthBank::generate(&BankSpec { threads: 5, ..spec }).unwrap();
        assert_eq!(a.sha256(), b.sha256());
        assert_eq!((a.width(), a.height(), a.frames(), a.frame_len()), (W, H, 6, W * H));
        let other_seed = SynthBank::generate(&BankSpec { seed: 1, ..spec }).unwrap();
        assert_ne!(a.sha256(), other_seed.sha256());
        assert!(a.provenance().is_provisional());
        assert!(a.provenance().to_string().contains("provisional"));
    }

    #[test]
    fn bank_geometry_is_checked() {
        for (w, h, frames) in [(63, 64, 1), (64, 62, 1), (65, 64, 1), (64, 66, 0), (0, 0, 1)] {
            assert!(SynthBank::generate(&BankSpec::small(w, h, frames)).is_err(), "{w}x{h}x{frames}");
        }
        assert!(SynthBank::from_frames(64, 64, vec![0; 64 * 64 + 1], "x").is_err());
        assert!(SynthBank::from_frames(64, 64, Vec::new(), "x").is_err());
    }

    #[test]
    fn external_frames_and_raw_files_round_trip() {
        let bank = SynthBank::generate(&BankSpec::small(96, 64, 3)).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bank.raw");
        bank.write_raw(std::fs::File::create(&path).unwrap()).unwrap();
        let loaded = SynthBank::from_raw_file(&path, 96, 64, "round trip").unwrap();
        assert_eq!(loaded.frames(), 3);
        assert_eq!(loaded.sha256(), bank.sha256());
        assert_eq!(loaded.frame(4), bank.frame(1), "indices wrap");
        assert_eq!(loaded.provenance(), &BankProvenance::External("round trip".into()));
        assert!(!loaded.provenance().is_provisional());
        assert!(SynthBank::from_raw_file(dir.path().join("missing.raw"), 96, 64, "x").is_err());
    }

    /// The noise-free mosaic is the colour scene sampled through the RGGB
    /// colour filter array: red on even rows and columns, blue on odd ones.
    #[test]
    fn mosaic_samples_the_colour_scene_through_rggb() {
        assert_eq!([cfa_channel(0, 0), cfa_channel(1, 0), cfa_channel(0, 1), cfa_channel(1, 1)], [0, 1, 1, 2]);
        let spec = BankSpec::small(W, H, 8).noise_free();
        let bank = SynthBank::generate(&spec).unwrap();
        let scene = Scene::new(W, H, spec.frames, spec.seed);
        for frame in [0, 3, 7] {
            let data = bank.frame(frame);
            for y in 0..H {
                for x in 0..W {
                    let expected = quantise(scene.rgb_dn(frame, x, y)[cfa_channel(x, y)]);
                    assert_eq!(data[y * W + x], expected, "frame {frame} at ({x}, {y})");
                }
            }
        }
        // The scene is coloured: on the red poster the red photosites are
        // much brighter than the blue ones.
        let (px, py) = ((0.20 * W as f32) as usize & !1, (0.22 * H as f32) as usize & !1);
        let data = bank.frame(0);
        let red = i32::from(data[py * W + px]);
        let blue = i32::from(data[(py + 1) * W + px + 1]);
        assert!(red > blue + 60, "red {red}, blue {blue}");
    }

    /// Demosaic consistency: the production demosaic (`cv2`-exact bilinear)
    /// of a noise-free bank frame gives the colour scene back, with a
    /// residual far below the sensor noise.
    #[test]
    fn bank_frames_are_demosaic_consistent() {
        let (w, h) = (640, 480);
        let spec = BankSpec::small(w, h, 4).noise_free();
        let bank = SynthBank::generate(&spec).unwrap();
        let scene = Scene::new(w, h, spec.frames, spec.seed);
        let mut bgr = vec![0u8; w * h * 3];
        let (mut sum_abs, mut sum_sq, mut worst, mut count) = (0f64, 0f64, 0f64, 0u64);
        for frame in [0, 1] {
            cv_bilinear(bank.frame(frame), w, w, h, BayerPattern::Rg, &mut bgr).unwrap();
            for y in 2..h - 2 {
                for x in 2..w - 2 {
                    let reference = scene.rgb_dn(frame, x, y);
                    for channel in 0..3 {
                        // cv2 writes blue, green, red.
                        let got = f64::from(bgr[(y * w + x) * 3 + (2 - channel)]);
                        let error = (got - f64::from(reference[channel].clamp(0.0, 255.0))).abs();
                        sum_abs += error;
                        sum_sq += error * error;
                        worst = worst.max(error);
                        count += 1;
                    }
                }
            }
        }
        let mean = sum_abs / count as f64;
        let rms = (sum_sq / count as f64).sqrt();
        println!("demosaic residual: mean {mean:.3} DN, rms {rms:.3} DN, worst {worst:.1} DN");
        let noise_sigma = NoiseModel::default().sigma_dn(100.0);
        assert!(mean < 0.6, "mean residual {mean}");
        assert!(rms < noise_sigma / 3.0, "rms residual {rms} against noise sigma {noise_sigma}");
        assert!(worst < 40.0, "worst residual {worst}");
    }

    /// Temporal noise: per photosite, across the frames of the bank, the
    /// variance follows the model at every signal level, without bias and
    /// without correlation between frames or between neighbours.
    #[test]
    fn bank_noise_follows_the_model() {
        let (w, h, frames) = (256, 192, 48);
        let spec = BankSpec::small(w, h, frames);
        let noisy = SynthBank::generate(&spec).unwrap();
        let clean = SynthBank::generate(&spec.noise_free()).unwrap();
        let noise = spec.noise.unwrap();
        let n = w * h;
        // Photosites the moving subject never touches.
        let fixed: Vec<usize> =
            (0..n).filter(|&i| (1..frames).all(|f| clean.frame(f)[i] == clean.frame(0)[i])).collect();
        assert!(fixed.len() > n / 2, "{} static photosites", fixed.len());

        let mut by_level: BTreeMap<u8, (f64, f64, u64)> = BTreeMap::new(); // sum var, sum bias, count
        let (mut lag_frame, mut lag_pixel, mut power) = (0f64, 0f64, 0f64);
        for &i in &fixed {
            let level = clean.frame(0)[i];
            if !(12..=225).contains(&level) {
                continue; // clipping at 0 or 255 changes the statistics
            }
            let residual = |f: usize, at: usize| f64::from(noisy.frame(f)[at]) - f64::from(level);
            let samples: Vec<f64> = (0..frames).map(|f| residual(f, i)).collect();
            let mean = samples.iter().sum::<f64>() / frames as f64;
            let var = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (frames - 1) as f64;
            let entry = by_level.entry(level).or_default();
            entry.0 += var;
            entry.1 += mean;
            entry.2 += 1;
            for f in 0..frames - 1 {
                lag_frame += (samples[f] - mean) * (samples[f + 1] - mean);
                power += (samples[f] - mean).powi(2);
            }
            if i % w + 1 < w && clean.frame(0)[i + 1] == level {
                lag_pixel += (0..frames).map(|f| (samples[f] - mean) * (residual(f, i + 1) - mean)).sum::<f64>()
                    / frames as f64;
            }
        }
        let mut checked = 0;
        for (&level, &(var_sum, bias_sum, count)) in &by_level {
            if count < 400 {
                continue;
            }
            let var = var_sum / count as f64;
            let bias = bias_sum / count as f64;
            // Model variance plus the quantisation noise of the 8-bit output.
            let model = noise.sigma_dn(f64::from(level) - f64::from(BLACK_LEVEL)).powi(2) + 1.0 / 12.0;
            assert!((var / model - 1.0).abs() < 0.08, "level {level}: variance {var:.2}, model {model:.2}");
            // The clean level is itself rounded, so the mean may sit up to
            // half a DN away for one photosite; over many it averages out.
            assert!(bias.abs() < 0.35, "level {level}: bias {bias:.3}");
            checked += 1;
        }
        assert!(checked >= 20, "only {checked} signal levels had enough photosites");
        let rho_frame = lag_frame / power;
        let rho_pixel = lag_pixel / (power / (frames - 1) as f64);
        assert!(rho_frame.abs() < 0.03, "frame-to-frame correlation {rho_frame}");
        assert!(rho_pixel.abs() < 0.03, "neighbour correlation {rho_pixel}");
        // Brighter photosites are noisier (shot noise), by the model's ratio.
        let at = |level: u8| by_level.range(level..).find(|(_, v)| v.2 >= 400).map(|(_, v)| v.0 / v.2 as f64).unwrap();
        assert!(at(120) > 1.5 * at(40), "variance at 120 DN {} against {} at 40 DN", at(120), at(40));
    }

    /// The scene's motion is periodic over the bank: the wrap from the last
    /// frame to the first is an ordinary frame step, not a scene cut.
    #[test]
    fn bank_loops_without_a_scene_cut() {
        let frames = 16;
        let bank = SynthBank::generate(&BankSpec::small(W, H, frames).noise_free()).unwrap();
        let step = |a: usize, b: usize| {
            bank.frame(a).iter().zip(bank.frame(b)).map(|(&p, &q)| f64::from(p.abs_diff(q))).sum::<f64>()
                / (W * H) as f64
        };
        let steps: Vec<f64> = (0..frames - 1).map(|f| step(f, f + 1)).collect();
        let largest = steps.iter().copied().fold(0.0, f64::max);
        let smallest = steps.iter().copied().fold(f64::MAX, f64::min);
        let wrap = step(frames - 1, 0);
        assert!(smallest > 0.0, "the scene moves in every frame");
        assert!(wrap <= largest * 1.05, "wrap step {wrap} against the largest in-bank step {largest}");
        // A cut to an unrelated frame (a quarter of the loop away) would be
        // clearly larger.
        let cut = step(0, frames / 4);
        println!("frame steps {smallest:.3}..{largest:.3} DN, wrap {wrap:.3} DN, cut {cut:.3} DN");
        assert!(cut > 1.5 * wrap, "cut {cut} against wrap {wrap}");
    }

    #[test]
    fn cameras_show_different_bank_phases_and_the_pixel_code() {
        let bank = small_bank();
        assert_eq!(bank.index_for(0, 1), 0);
        assert_eq!(bank.index_for(0, 9), 0, "8 frames: frame 9 wraps");
        assert_eq!(bank.index_for(1, 1), CAMERA_PHASE_STEP % 8);
        assert_eq!(bank.index_for(3, 2), (3 * CAMERA_PHASE_STEP + 1) % 8);
        let mut frame = Vec::new();
        bank.render_into(2, 7, "24100003", 1234, &mut frame);
        let code = pixel_code::decode(&frame, W, H, W, 1).expect("a valid code");
        assert_eq!((code.serial_code, code.frame_id), (24_100_003, 1234));
        // Outside the block the frame is the bank's.
        let source = bank.frame(bank.index_for(2, 7));
        assert_eq!(&frame[pixel_code::BLOCK * W..], &source[pixel_code::BLOCK * W..]);
        assert_eq!(&frame[pixel_code::BLOCK..W], &source[pixel_code::BLOCK..W]);
    }

    /// Zero-copy delivery gives the bytes the copying path gives, and
    /// stamping one view changes neither the bank nor another view.
    #[test]
    fn views_are_private_copy_on_write_mappings() {
        let bank = small_bank();
        let before = bank.sha256();
        let (mut a, mut b) = (bank.view().unwrap(), bank.view().unwrap());
        let mut copy = Vec::new();
        for n in 1..=20u64 {
            bank.render_into(1, n, "24100002", n as i64 + 100, &mut copy);
            assert_eq!(a.deliver(1, n, "24100002", n as i64 + 100), &copy[..], "frame {n}");
        }
        // View `b` and the bank still hold the unstamped frames.
        for index in 0..bank.frames() {
            assert_eq!(b.frame(index), bank.frame(index));
            assert!(pixel_code::decode(bank.frame(index), W, H, W, 1).is_none());
        }
        assert_eq!(bank.sha256(), before);
        b.stamp(3, "7", 9);
        let code = pixel_code::decode(b.frame(3), W, H, W, 1).unwrap();
        assert_eq!((code.serial_code, code.frame_id), (7, 9));
        assert_ne!(a.frame(3), b.frame(3));
        // A view outlives every other handle on the bank.
        drop(bank);
        drop(a);
        assert_eq!(pixel_code::decode(b.frame(3), W, H, W, 1).unwrap().frame_id, 9);
    }

    // -----------------------------------------------------------------------
    // SynthSpin
    // -----------------------------------------------------------------------

    #[test]
    fn error_texts_are_the_nodemap_fixtures() {
        let path = default_nodemap_dir().join("synthetic_bfs.json");
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        for (name, error) in [
            ("grab_timeout", err_timeout()),
            ("stream_aborted", err_aborted()),
            ("camera_dead", err_dead()),
            ("not_streaming", err_not_started()),
        ] {
            let entry = &fixture["errors"][name];
            let expected = SpinError::spinnaker(
                SpinErrorCode(i32::try_from(entry["code"].as_i64().unwrap()).unwrap()),
                entry["message"].as_str().unwrap(),
            );
            assert_eq!(error, expected, "{name}");
        }
    }

    #[test]
    fn the_engine_surface_runs_on_synth_cameras() {
        let rig = rig_with(3, DEFAULT_FRAME_RATE, 10, &SynthOptions::unpaced());
        let system = rig.system();
        assert!(system.library_version().is_ok());
        let listed = system.cameras(Discover::PYSPIN_SYSTEM).unwrap();
        assert_eq!(listed.iter().map(SynthCamera::serial).collect::<Vec<_>>(), rig.serials());
        drop(listed);
        let interfaces = system.interfaces().unwrap();
        assert_eq!(interfaces[0].cameras(Discover::PYSPIN_INTERFACE).unwrap().len(), 3);
        assert!(system.camera_by_serial(Discover::PYSPIN_SYSTEM, "1").unwrap().is_none());
        assert_eq!(system.camera_by_index(Discover::PYSPIN_SYSTEM, 1).unwrap().unwrap().serial(), serial(1));
        drop(interfaces);

        let period_ns = (1e9 / DEFAULT_FRAME_RATE).round() as u64;
        for index in 0..3 {
            let serial = serial(index);
            let mut cam = open(&system, &serial);
            // The nodemap is the scripted camera's.
            assert_eq!(cam.get("Width"), Ok(NodeValue::Int(W as i64)));
            assert_eq!(cam.get("PixelFormat"), Ok(NodeValue::Str(PIXEL_FORMAT.into())));
            assert_eq!(cam.get("DeviceSerialNumber"), Ok(NodeValue::Str(serial.clone())));
            cam.start().unwrap();
            let mut stream = cam.raw().unwrap().stream().unwrap();
            let mut first: Option<(u64, u64)> = None;
            for n in 1..=20u64 {
                let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
                assert_eq!(image.sensor_frame(), n);
                assert!(!image.is_incomplete().unwrap());
                assert_eq!(image.status().unwrap(), ImageStatus(0));
                assert_eq!(
                    (image.width().unwrap(), image.height().unwrap(), image.stride().unwrap()),
                    (W as u32, H as u32, W as u32)
                );
                let (frame_id, timestamp) = (image.frame_id().unwrap(), image.timestamp().unwrap());
                let (id0, ts0) = *first.get_or_insert((frame_id, timestamp));
                assert_eq!(frame_id, id0 + n - 1);
                assert_eq!(timestamp, ts0 + (n - 1) * period_ns);
                assert_eq!(image.chunk_frame_id().unwrap(), frame_id as i64);
                let data = image.data().unwrap();
                assert_eq!(data.len(), W * H);
                let code = pixel_code::decode(data, W, H, W, 1).expect("pixel code");
                assert_eq!(code.serial_code, pixel_code::serial_code(&serial));
                assert_eq!(u64::from(code.frame_id), frame_id);
                let source = rig.bank().frame(rig.bank().index_for(index, n));
                assert_eq!(&data[pixel_code::BLOCK * W..], &source[pixel_code::BLOCK * W..]);
                image.release().unwrap();
            }
            assert_eq!(first.unwrap().0, 1, "frame ids start where the scripted camera starts");
            drop(stream);
            cam.stop().unwrap();
            cam.close().unwrap();
        }
        let stats = rig.stats();
        for index in 0..3 {
            let s = stats[&serial(index)];
            assert_eq!((s.acquisitions, s.arrived, s.delivered, s.dropped, s.flushed), (1, 20, 20, 0, 0));
            assert_eq!((s.streaming, s.queued, s.in_use, s.buffer_count), (false, 0, 0, 10));
        }
        system.release_instance().unwrap();
        assert!(rig.scripted().handle_balance().is_zero(), "{:?}", rig.scripted().handle_balance());
        assert!(rig.scripted().oplog().is_empty(), "the node-op log is off by default");
    }

    /// A consumer that stops grabbing: the pool keeps the oldest
    /// `StreamBufferCount` frames, discards the rest and counts them; the
    /// loss shows as a frame-id gap.
    #[test]
    fn a_stalled_consumer_overflows_the_pool_oldest_first() {
        let rig = rig_with(1, 200.0, 4, &SynthOptions::default());
        let system = rig.system();
        let serial = serial(0);
        let mut cam = open(&system, &serial);
        cam.start().unwrap();
        let mut stream = cam.raw().unwrap().stream().unwrap();
        let first = stream.next_image(GrabTimeout::ENGINE).unwrap();
        assert_eq!(first.sensor_frame(), 1);
        first.release().unwrap();

        std::thread::sleep(Duration::from_millis(120)); // 24 frame periods
        let stalled = rig.stats()[&serial];
        assert_eq!(stalled.queued, 4, "{stalled:?}");
        assert!(stalled.dropped >= 15, "{stalled:?}");
        assert_eq!(stalled.arrived, 1 + 4 + stalled.dropped);

        let mut frames = Vec::new();
        for _ in 0..8 {
            let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
            frames.push((image.sensor_frame(), image.frame_id().unwrap(), image.timestamp().unwrap()));
            image.release().unwrap();
        }
        // The four oldest frames were kept, then comes the gap.
        assert_eq!(frames[..3].iter().map(|f| f.0).collect::<Vec<_>>(), [2, 3, 4]);
        assert!(frames.windows(2).all(|w| w[0].0 < w[1].0));
        let gaps: u64 = frames.windows(2).map(|w| w[1].0 - w[0].0 - 1).sum();
        assert!(gaps >= 15, "{frames:?}");
        // Frame ids and timestamps keep counting through the discarded frames.
        for pair in frames.windows(2) {
            assert_eq!(pair[1].1 - pair[0].1, pair[1].0 - pair[0].0);
            assert_eq!(pair[1].2 - pair[0].2, (pair[1].0 - pair[0].0) * 5_000_000);
        }
        drop(stream);
        cam.stop().unwrap();
        let end = rig.stats()[&serial];
        assert!(end.dropped >= gaps, "{end:?}");
        assert_eq!(end.arrived, end.delivered + end.dropped + end.flushed, "{end:?}");
        assert_eq!((end.delivered, end.queued, end.in_use, end.high_water), (9, 0, 0, 4));
        assert!(end.dropped - end.dropped_tail >= gaps, "the stall was between two delivered frames: {end:?}");
    }

    /// The trial is over but `EndAcquisition` comes later (hardware H4m: the
    /// SynthSpin lanes were ended about 300 ms after their grab threads, the
    /// pool filled and 2 frames per lane were discarded). Those drops follow
    /// the last delivered frame: they are the tail, not a recording loss.
    #[test]
    fn frames_discarded_after_the_last_grab_are_the_tail() {
        let rig = rig_with(1, 200.0, 4, &SynthOptions::default());
        let system = rig.system();
        let serial = serial(0);
        let mut cam = open(&system, &serial);
        cam.start().unwrap();
        let mut stream = cam.raw().unwrap().stream().unwrap();
        for n in 1..=5u64 {
            let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
            assert_eq!(image.sensor_frame(), n, "no gap while grabbing");
            image.release().unwrap();
        }
        drop(stream);
        std::thread::sleep(Duration::from_millis(100)); // 20 frame periods
        cam.stop().unwrap();
        let end = rig.stats()[&serial];
        assert!(end.dropped >= 10, "{end:?}");
        assert_eq!(end.dropped_tail, end.dropped, "{end:?}");
        assert_eq!((end.delivered, end.flushed), (5, 4), "{end:?}");
        assert_eq!(end.arrived, end.delivered + end.dropped + end.flushed, "{end:?}");
    }

    /// An image in the user's hands occupies a stream buffer.
    #[test]
    fn a_held_image_occupies_a_buffer() {
        let rig = rig_with(1, 200.0, 3, &SynthOptions::default());
        let system = rig.system();
        let serial = serial(0);
        let mut cam = open(&system, &serial);
        cam.start().unwrap();
        let mut stream = cam.raw().unwrap().stream().unwrap();
        let held = stream.next_image(GrabTimeout::ENGINE).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let stats = rig.stats()[&serial];
        assert_eq!((stats.in_use, stats.queued, stats.high_water), (1, 2, 3), "{stats:?}");
        assert!(stats.dropped >= 5, "{stats:?}");
        drop(held); // dropping releases
        assert_eq!(rig.stats()[&serial].in_use, 0);
        let next: Vec<u64> = (0..2)
            .map(|_| {
                let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
                image.sensor_frame()
            })
            .collect();
        assert_eq!(next, [2, 3]);
        assert_eq!(rig.total_dropped(), rig.stats()[&serial].dropped);
    }

    #[test]
    fn stream_buffer_count_comes_from_the_tl_stream_nodes() {
        let bank = small_bank();
        let mut spec = SynthRig::rig_spec(2, &bank, 200.0, 7);
        spec.cameras[1].tl_stream_nodes =
            vec![("StreamBufferCountMode".to_owned(), json!("Auto")), ("StreamBufferCountManual".to_owned(), json!(3))];
        let options = SynthOptions { auto_buffer_count: 5, ..SynthOptions::default() };
        let rig = SynthRig::with_spec(&spec, bank, &options).unwrap();
        let system = rig.system();
        for (index, expected) in [(0, 7), (1, 5)] {
            let serial = serial(index);
            let mut cam = open(&system, &serial);
            cam.start().unwrap();
            let mut stream = cam.raw().unwrap().stream().unwrap();
            stream.next_image(GrabTimeout::ENGINE).unwrap().release().unwrap();
            std::thread::sleep(Duration::from_millis(80));
            let stats = rig.stats()[&serial];
            assert_eq!((stats.buffer_count, stats.queued), (expected, expected), "{serial}: {stats:?}");
        }
    }

    #[test]
    fn a_configuration_the_bank_cannot_serve_is_refused() {
        let bank = small_bank();
        let mut spec = SynthRig::rig_spec(3, &bank, 100.0, 4);
        spec.cameras[0].sensor = Some((128, 96));
        spec.cameras[1].pixel_format = Some("Mono8".to_owned());
        spec.cameras[2].tl_stream_nodes = vec![("StreamBufferHandlingMode".to_owned(), json!("NewestOnly"))];
        let rig = SynthRig::with_spec(&spec, bank, &SynthOptions::unpaced()).unwrap();
        let system = rig.system();
        for (index, needle) in [(0, "128x96 BayerRG8"), (1, "Mono8"), (2, "NewestOnly is not simulated")] {
            let mut cam = open(&system, &serial(index));
            let error = cam.start().expect_err("refused");
            assert_eq!(code_of(&error), SpinErrorCode::INVALID_PARAMETER.0);
            assert!(error.to_string().contains(needle), "{error}");
            assert!(!cam.raw().unwrap().is_streaming().unwrap(), "the camera was not started");
            assert!(!rig.stats()[&serial(index)].streaming);
        }
        assert!(SynthRig::with_spec(&RigSpec::default(), small_bank(), &SynthOptions::default()).is_err());
    }

    #[test]
    fn grab_errors_are_the_cameras() {
        let rig = rig_with(1, 2.0, 4, &SynthOptions::default());
        let system = rig.system();
        let serial = serial(0);
        let mut cam = open(&system, &serial);
        let mut stream = cam.raw().unwrap().stream().unwrap();
        let short = GrabTimeout::After(Duration::from_millis(30));

        // Not started.
        let error = stream.next_image(short).map(|_| ()).expect_err("idle");
        assert_eq!(error, err_not_started());

        // Started at 2 fps: frame 1 comes, frame 2 is half a second away.
        cam.start().unwrap();
        stream.next_image(GrabTimeout::ENGINE).unwrap().release().unwrap();
        let begun = Instant::now();
        let error = stream.next_image(short).map(|_| ()).expect_err("timeout");
        assert_eq!(error.to_string(), "Spinnaker: Failed waiting for EventData on NEW_BUFFER_DATA event. [-1011]");
        assert!(begun.elapsed() >= Duration::from_millis(30));

        // EndAcquisition aborts a blocked GetNextImage.
        let blocked = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let grab = scope.spawn(|| {
                blocked.store(true, Ordering::SeqCst);
                stream.next_image(GrabTimeout::Infinite).map(|_| ())
            });
            while !blocked.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(20));
            cam.stop().unwrap();
            assert_eq!(grab.join().unwrap(), Err(err_aborted()));
        });
        assert_eq!(stream.next_image(short).map(|_| ()), Err(err_not_started()));
    }

    #[test]
    fn a_killed_camera_fails_and_init_revives_it() {
        let rig = rig_with(2, 2.0, 4, &SynthOptions::default());
        let system = rig.system();
        let serial = serial(1);
        let mut cam = open(&system, &serial);
        cam.start().unwrap();
        let mut stream = cam.raw().unwrap().stream().unwrap();
        stream.next_image(GrabTimeout::ENGINE).unwrap().release().unwrap();
        std::thread::scope(|scope| {
            let grab = scope.spawn(|| stream.next_image(GrabTimeout::Infinite).map(|_| ()));
            std::thread::sleep(Duration::from_millis(30));
            rig.kill(&serial).unwrap();
            let error = grab.join().unwrap().expect_err("dead");
            assert_eq!(error.to_string(), "Spinnaker: Camera is no longer valid. [-1002]");
        });
        assert_eq!(stream.next_image(GrabTimeout::ENGINE).map(|_| ()), Err(err_dead()));
        assert!(cam.raw_mut().unwrap().end_acquisition().is_err(), "every access to a dead camera fails");
        assert!(rig.kill("1").is_err());

        // Init revives it; a new acquisition starts from the first frame.
        let raw = cam.raw_mut().unwrap();
        raw.init().unwrap();
        raw.begin_acquisition().unwrap();
        let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
        assert_eq!(image.sensor_frame(), 1);
        image.release().unwrap();
        raw.end_acquisition().unwrap();
        let stats = rig.stats()[&serial];
        assert_eq!((stats.acquisitions, stats.delivered, stats.streaming), (2, 2, false));

        // Unplugged cameras leave the next updating enumeration.
        rig.remove(&serial).unwrap();
        assert_eq!(system.cameras(Discover::PYSPIN_SYSTEM).unwrap().len(), 1);
        rig.restore(&serial).unwrap();
        assert_eq!(system.cameras(Discover::PYSPIN_SYSTEM).unwrap().len(), 2);
    }

    #[test]
    fn restarting_starts_a_new_frame_sequence_and_keeps_the_counters() {
        let rig = rig_with(1, DEFAULT_FRAME_RATE, 10, &SynthOptions::unpaced());
        let system = rig.system();
        let serial = serial(0);
        let mut cam = open(&system, &serial);
        let mut stream = cam.raw().unwrap().stream().unwrap();
        for acquisition in 1..=3u64 {
            cam.start().unwrap();
            assert!(cam.raw_mut().unwrap().begin_acquisition().is_err(), "already streaming");
            for n in 1..=5 {
                let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
                assert_eq!((image.sensor_frame(), image.frame_id().unwrap()), (n, n));
            }
            cam.stop().unwrap();
            let stats = rig.stats()[&serial];
            assert_eq!((stats.acquisitions, stats.delivered), (acquisition, 5 * acquisition));
        }
        // DeInit ends a running acquisition too.
        cam.start().unwrap();
        stream.next_image(GrabTimeout::ENGINE).unwrap().release().unwrap();
        cam.raw_mut().unwrap().deinit().unwrap();
        assert!(!rig.stats()[&serial].streaming);
    }

    /// The production start: cameras armed on `Action0` start their frame
    /// clocks at the action command, not at `BeginAcquisition`.
    #[test]
    fn triggered_cameras_start_on_the_action_command() {
        let rig = rig_with(2, 200.0, 10, &SynthOptions::default());
        let system = rig.system();
        let mut cams = [open(&system, &serial(0)), open(&system, &serial(1))];
        for cam in &mut cams {
            cam.set("TriggerMode", NodeValue::Str("Off".into())).unwrap();
            cam.set("TriggerSelector", NodeValue::Str("AcquisitionStart".into())).unwrap();
            cam.set("TriggerSource", NodeValue::Str("Action0".into())).unwrap();
            cam.set("TriggerMode", NodeValue::Str("On".into())).unwrap();
            cam.set("ActionDeviceKey", NodeValue::Int(0)).unwrap();
            cam.set("ActionGroupKey", NodeValue::Int(1)).unwrap();
            cam.set("ActionGroupMask", NodeValue::Int(1)).unwrap();
            cam.start().unwrap();
        }
        let mut streams: Vec<_> = cams.iter().map(|c| c.raw().unwrap().stream().unwrap()).collect();
        for stream in &mut streams {
            let error = stream.next_image(GrabTimeout::After(Duration::from_millis(30))).map(|_| ());
            assert_eq!(error, Err(err_timeout()), "armed, not started");
        }
        assert_eq!(rig.stats().values().map(|s| s.arrived).sum::<u64>(), 0);
        let interfaces = system.interfaces().unwrap();
        let map = interfaces[0].tl_node_map().unwrap();
        let action_time = 2_000_000_000_000i64;
        for (node, value) in [
            ("GevActionDeviceKey", 0),
            ("GevActionGroupKey", 1),
            ("GevActionGroupMask", 1),
            ("GevActionTime", action_time),
        ] {
            map.node(node).unwrap().expect(node).set_value(&NodeValue::Int(value), true).unwrap();
        }
        map.node("ActionCommand").unwrap().expect("ActionCommand").execute().unwrap();
        let mut first = Vec::new();
        for stream in &mut streams {
            let image = stream.next_image(GrabTimeout::ENGINE).expect("a frame after the action command");
            assert_eq!(image.frame_id().unwrap(), 1);
            first.push(image.timestamp().unwrap());
            image.release().unwrap();
            let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
            assert_eq!(image.timestamp().unwrap(), first[first.len() - 1] + 5_000_000);
        }
        assert_eq!(first[0], first[1], "one trigger, one start time");
        assert!(first[0] >= action_time as u64, "{first:?}");
    }

    #[test]
    fn the_node_op_log_can_be_kept() {
        let bank = small_bank();
        let spec = SynthRig::rig_spec(1, &bank, DEFAULT_FRAME_RATE, 10);
        let options = SynthOptions { node_op_log: true, ..SynthOptions::unpaced() };
        let rig = SynthRig::with_spec(&spec, bank, &options).unwrap();
        let system = rig.system();
        let mut cam = open(&system, &serial(0));
        cam.start().unwrap();
        let mut stream = cam.raw().unwrap().stream().unwrap();
        for _ in 0..10 {
            stream.next_image(GrabTimeout::ENGINE).unwrap().release().unwrap();
        }
        let log = rig.scripted().oplog().snapshot();
        assert!(log.iter().any(|e| e.op == "BeginAcquisition"));
        // One probe of the scripted stream per acquisition, not one entry per frame.
        assert_eq!(log.iter().filter(|e| e.op == "GetNextImage").count(), 1);
    }

    // -----------------------------------------------------------------------
    // Acceptance runs (explicit: `-- --ignored`, in a release build)
    // -----------------------------------------------------------------------

    fn env_number<T: std::str::FromStr>(name: &str, default: T) -> T {
        std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    /// WP27 acceptance: 12 x 2048x1536 BayerRG8 at 29.08 fps through the
    /// simulated buffer pool at under 0.3 core in total, without a discarded
    /// frame while the consumers keep up, and with the expected discards when
    /// one consumer stalls.
    ///
    /// `SYNTH_FULL_RATE_SECONDS` sets the duration (default 10).
    #[test]
    #[ignore = "full-rate acceptance run: about 100 MB of bank and 10 s of real time; run with --release"]
    fn full_rate_twelve_cameras_cost_less_than_0_3_core() {
        const CAMERAS: usize = 12;
        let seconds: f64 = env_number("SYNTH_FULL_RATE_SECONDS", 10.0);
        let began = Instant::now();
        let bank = Arc::new(SynthBank::generate(&BankSpec::default()).unwrap());
        println!("bank: {bank:?}, generated in {:.2} s, sha256 {}", began.elapsed().as_secs_f64(), bank.sha256());
        assert_eq!((bank.width(), bank.height()), (2048, 1536));
        let rig = SynthRig::new(CAMERAS, bank).unwrap();
        let system = rig.system();
        let period = Duration::from_nanos((1e9 / DEFAULT_FRAME_RATE).round() as u64);
        let run = Duration::from_secs_f64(seconds);
        let stall_camera = serial(CAMERAS - 1);
        let stall = Duration::from_secs(1);

        // (serial, frames, cpu, wall) per camera.
        let results: Vec<(String, u64, Duration, Duration)> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..CAMERAS)
                .map(|index| {
                    let (system, stall_camera, bank) = (&system, &stall_camera, rig.bank());
                    scope.spawn(move || {
                        let serial = serial(index);
                        let mut cam = open(system, &serial);
                        cam.start().unwrap();
                        let mut stream = cam.raw().unwrap().stream().unwrap();
                        let cpu0 = thread_cpu();
                        let wall0 = Instant::now();
                        let (mut frames, mut expected) = (0u64, 1u64);
                        while wall0.elapsed() < run {
                            let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
                            let data = image.data().unwrap();
                            assert_eq!(data.len(), 2048 * 1536);
                            let code = pixel_code::decode(data, 2048, 1536, 2048, 1).expect("pixel code");
                            assert_eq!(code.serial_code, pixel_code::serial_code(&serial));
                            assert_eq!(u64::from(code.frame_id), image.frame_id().unwrap());
                            assert_eq!(image.sensor_frame(), expected, "{serial}: a frame was discarded");
                            // Read every delivered byte: outside the code
                            // block the frame is the bank's. This is consumer
                            // work, but it is counted, so the figure below
                            // includes every page fault the view causes.
                            let source = bank.frame(bank.index_for(index, expected));
                            let skip = pixel_code::BLOCK * 2048;
                            assert!(data[skip..] == source[skip..], "{serial}: frame {expected} differs from the bank");
                            expected += 1;
                            frames += 1;
                            image.release().unwrap();
                        }
                        let (cpu, wall) = (thread_cpu() - cpu0, wall0.elapsed());

                        // Second part, one camera only: a consumer that stalls
                        // for a second loses what the pool cannot hold.
                        if &serial == stall_camera {
                            std::thread::sleep(stall);
                            let image = stream.next_image(GrabTimeout::ENGINE).unwrap();
                            assert_eq!(image.sensor_frame(), expected, "the oldest queued frame comes first");
                        }
                        drop(stream);
                        cam.stop().unwrap();
                        (serial, frames, cpu, wall)
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });

        let stats = rig.stats();
        let mut cpu_total = Duration::ZERO;
        for (serial, frames, cpu, wall) in &results {
            let s = stats[serial];
            let fps = (*frames as f64 - 1.0) / wall.as_secs_f64();
            println!(
                "{serial}: {frames} frames, {fps:.3} fps, cpu {:.1} ms ({:.4} core), dropped {}, high water {}",
                cpu.as_secs_f64() * 1e3,
                cpu.as_secs_f64() / wall.as_secs_f64(),
                s.dropped,
                s.high_water
            );
            cpu_total += *cpu;
            // Frame 1 at t1, then one frame per period.
            let due = (run.as_nanos() / period.as_nanos()) as u64 + 1;
            assert!((due - 1..=due + 1).contains(frames), "{serial}: {frames} frames, {due} due");
            assert_eq!(s.buffer_count, DEFAULT_STREAM_BUFFER_COUNT);
            if serial == &stall_camera {
                // 29 frames arrive in the stalled second; the pool holds 10.
                let lost = (stall.as_nanos() / period.as_nanos()) as u64 - DEFAULT_STREAM_BUFFER_COUNT as u64;
                assert!((lost - 1..=lost + 2).contains(&s.dropped), "{serial}: dropped {}, about {lost} expected", s.dropped);
                assert_eq!(s.high_water, DEFAULT_STREAM_BUFFER_COUNT);
            } else {
                assert_eq!(s.dropped, 0, "{serial}: {s:?}");
                assert!(s.high_water <= 3, "{serial}: {s:?}");
            }
        }
        let cores = cpu_total.as_secs_f64() / run.as_secs_f64();
        let megabytes = results.iter().map(|r| r.1).sum::<u64>() as f64 * (2048.0 * 1536.0) / 1e6;
        println!(
            "SynthSpin total: {CAMERAS} cameras, {:.1} MB/s of BayerRG8, {cores:.3} core including a full read \
             and compare of every frame (limit 0.3)",
            megabytes / run.as_secs_f64()
        );
        assert!(cores < 0.3, "SynthSpin used {cores:.3} core");
        system.release_instance().unwrap();
        assert!(rig.scripted().handle_balance().is_zero());
    }

    /// Writes the frames one synthetic camera delivers, headerless, for the
    /// bitrate report (`harness/synth_bank/report_bitrate.py`).
    ///
    /// `SYNTH_BANK_EXPORT` is the output file, `SYNTH_BANK_EXPORT_FRAMES` the
    /// number of frames (default 150), `SYNTH_BANK_GAIN_DB` overrides the
    /// modelled gain and `SYNTH_BANK_NOISE=off` removes the noise.
    #[test]
    #[ignore = "export for harness/synth_bank/report_bitrate.py; writes SYNTH_BANK_EXPORT"]
    fn export_delivered_frames() {
        let path = std::env::var("SYNTH_BANK_EXPORT").expect("set SYNTH_BANK_EXPORT to the output file");
        let frames: u64 = env_number("SYNTH_BANK_EXPORT_FRAMES", 150);
        let mut spec = BankSpec::default();
        if let Some(noise) = &mut spec.noise {
            noise.gain_db = env_number("SYNTH_BANK_GAIN_DB", noise.gain_db);
        }
        if std::env::var("SYNTH_BANK_NOISE").is_ok_and(|v| v == "off") {
            spec.noise = None;
        }
        let bank = SynthBank::generate(&spec).unwrap();
        let serial = FIRST_SERIAL.to_string();
        let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut frame = Vec::new();
        for n in 1..=frames {
            bank.render_into(0, n, &serial, n as i64, &mut frame);
            out.write_all(&frame).unwrap();
        }
        out.flush().unwrap();
        let summary = json!({
            "path": path,
            "width": bank.width(),
            "height": bank.height(),
            "pixel_format": PIXEL_FORMAT,
            "frames": frames,
            "bank_frames": bank.frames(),
            "frame_rate": DEFAULT_FRAME_RATE,
            "bank_sha256": bank.sha256(),
            "provenance": bank.provenance().to_string(),
            "provisional": bank.provenance().is_provisional(),
            "gain_db": spec.noise.map(|n| n.gain_db),
            "sigma_dn_at_100": spec.noise.map(|n| n.sigma_dn(100.0)),
        });
        println!("SYNTH_BANK_EXPORT_JSON {summary}");
    }
}
