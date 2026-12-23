//! Shared engine types. Frozen by WP00.
//!
//! These are the values that cross thread and module boundaries inside the
//! engine (queue architecture §4.3):
//!
//! ```text
//!  grab-{serial} ──LaneItem──► enc-{serial} ──(SegTag, PacketKind)──► mux-{serial}
//!       │  SlabRef (pixels, from the lane's Arena)
//!       └──MetaItem(FrameMeta)──► aligner ──SyncedRow──► json-writer
//! ```
//!
//! * The **metadata path** carries no pixels: a [`FrameMeta`] is a small `Copy`
//!   value without heap data, so a grab thread never allocates to publish one.
//! * The **pixel path** is one copy, Spinnaker buffer → arena slab, shared by
//!   reference ([`SlabRef`]) with the encoder and the preview.
//! * Stop and abort state is explicit: [`TrialEpoch`], the per-camera,
//!   epoch-tagged [`CamAbort`] and the process-level [`HardAbort`].
//!
//! The arena types [`Arena`], [`LanePool`] and [`SlabRef`] are declared here
//! with their public signatures; their representation and algorithms live in
//! `crate::buffers` (WP22), which this file only delegates to.

use std::fmt;
use std::ptr::NonNull;

use arc_swap::ArcSwap;
use chrono::NaiveDateTime;

use crate::buffers::ArenaInner;
use crate::sync_shim::sync::atomic::{AtomicBool, AtomicU64, Ordering};
// `std`'s `Arc` on purpose, also under loom: `arc_swap` and `self: &Arc<Self>`
// need it, and the arena handle itself is not what a loom model explores.
use std::sync::Arc;

pub use encoder::sink::{PacketKind, RawPixelFormat, SegTag};

// ---------------------------------------------------------------------------
// Buffer mode
// ---------------------------------------------------------------------------

/// `buffers.mode`: how the engine's queues are bounded (plan §4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BufferMode {
    /// Python's item-bounded, blocking queues (`Queue(max_frames)`). Used by
    /// every equivalence run against the oracle.
    Parity,
    /// The grab thread never blocks on video: a full lane refuses frames at
    /// admission, which the JSON shows as an ordinary gap (DV22).
    #[default]
    Production,
}

impl BufferMode {
    /// The config spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parity => "parity",
            Self::Production => "production",
        }
    }

    /// Parse the config spelling (exact, lower case).
    pub fn parse(text: &str) -> Option<Self> {
        [Self::Parity, Self::Production].into_iter().find(|m| m.as_str() == text)
    }
}

// ---------------------------------------------------------------------------
// Metadata path
// ---------------------------------------------------------------------------

/// The `ChunkSerialData` string of one frame, stored inline.
///
/// Python keeps the string only when `ChunkSerialDataLength == 5`, and `[]`
/// otherwise (`process_serial_data`). Five characters are at most 20 UTF-8
/// bytes, so the value fits inline and [`FrameMeta`] stays heap-free.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SerialMsg {
    len: u8,
    bytes: [u8; Self::CAPACITY],
}

impl SerialMsg {
    /// Inline capacity in UTF-8 bytes.
    pub const CAPACITY: usize = 23;

    /// Python's `[]`: no serial message for this frame.
    pub const EMPTY: Self = Self { len: 0, bytes: [0; Self::CAPACITY] };

    /// Store a serial string. `None` if it does not fit inline (which a
    /// five-character message always does).
    pub fn new(text: &str) -> Option<Self> {
        let src = text.as_bytes();
        if src.len() > Self::CAPACITY {
            return None;
        }
        let mut bytes = [0; Self::CAPACITY];
        bytes[..src.len()].copy_from_slice(src);
        Some(Self { len: src.len() as u8, bytes })
    }

    /// `true` for Python's `[]`.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The stored string (`""` when empty; the sidecar writes `[]` for it).
    pub fn as_str(&self) -> &str {
        // The bytes were copied from a `&str` and `len` marks its end, so the
        // prefix is valid UTF-8.
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or_default()
    }
}

impl Default for SerialMsg {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl fmt::Debug for SerialMsg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SerialMsg({:?})", self.as_str())
    }
}

/// The metadata of one frame of one camera: Python's `frame_data` dict without
/// the image (`fra:1953-1964`), or its placeholder (`fra:1841-1854`).
///
/// Fixed-size and `Copy`: publishing it allocates nothing. The camera is
/// implied by the per-camera channel the value travels on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameMeta {
    /// `GetTimeStamp()` in nanoseconds; `0` for a placeholder.
    pub timestamp: i64,
    /// `GetFrameID()`; for a placeholder, the missing frame id.
    pub frame_id: i64,
    /// `GetChunkData().GetFrameID()`; for a placeholder, the missing frame id.
    /// Meaningful only when the config enables chunk data.
    pub frame_id_abs: i64,
    /// `frame_count` from `process_serial_data`; `-1` when absent and for a
    /// placeholder. Meaningful only when serial is enabled.
    pub serial_frame_count: i64,
    /// `serial_msg` from `process_serial_data`; empty for a placeholder.
    pub serial_msg: SerialMsg,
    /// The video segment the grab thread assigned to this frame (Python's
    /// `base_filename`, K9).
    pub seg_tag: SegTag,
    /// Python's `"skipped": True`: a placeholder inserted by frame-skip
    /// recovery. Placeholders are not shown in the preview (DV13).
    pub skipped: bool,
}

impl FrameMeta {
    /// The placeholder Python inserts for a missing frame id.
    pub const fn placeholder(missing_frame_id: i64, seg_tag: SegTag) -> Self {
        Self {
            timestamp: 0,
            frame_id: missing_frame_id,
            frame_id_abs: missing_frame_id,
            serial_frame_count: -1,
            serial_msg: SerialMsg::EMPTY,
            seg_tag,
            skipped: true,
        }
    }
}

/// What a grab thread sends to the aligner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaItem {
    /// One frame or placeholder.
    Frame(FrameMeta),
    /// The camera stopped publishing. Sent **only** on stop, `-1002` and
    /// `-1012`, never at natural max-frame completion (QA §4.11).
    End,
}

/// One synchronized row: one frame (or placeholder) from every camera, as the
/// aligner hands it to the JSON writer (Python's `frame_metadata` dict,
/// `fra:1409-1429`, `2046-2141`). Per-camera vectors are in `cam_serials`
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct SyncedRow {
    /// `datetime.utcnow()` when the row was formed; the sidecar formats it as
    /// `%Y-%m-%d %H:%M:%S.%f` cut to milliseconds (`real_times`).
    pub real_time: NaiveDateTime,
    /// `datetime.now()` when the row was formed (records: `recording_timestamp`
    /// and `duration`).
    pub local_time: NaiveDateTime,
    /// `timestamps`: per camera, `0` for a placeholder.
    pub timestamps: Vec<i64>,
    /// `frame_id`: per camera.
    pub frame_ids: Vec<i64>,
    /// `frame_id_abs`: `Some` iff chunk data is enabled.
    pub frame_ids_abs: Option<Vec<i64>>,
    /// `chunk_serial_data`: `Some` iff serial is enabled.
    pub chunk_serial_data: Option<Vec<i64>>,
    /// `serial_msg`: `Some` iff serial is enabled.
    pub serial_msgs: Option<Vec<SerialMsg>>,
    /// Which cameras contributed a placeholder (`skipped`).
    pub skipped: Vec<bool>,
    /// `sync_wait_cycles`: 100 ms aligner sleeps before this row (K30).
    pub sync_wait_cycles: u64,
    /// `sync_bottleneck_cameras`: indices into `cam_serials` of the cameras
    /// whose queues were empty at the last wait cycle before this row.
    pub sync_bottleneck_cameras: Vec<u16>,
    /// `queue_depths`: per camera, the metadata-channel length before the pops.
    pub queue_depths: Vec<u64>,
    /// `frame_id_cross_delta`: per camera, `frame_id - min(frame_ids)`.
    pub frame_id_cross_delta: Vec<i64>,
    /// `base_filename`: the segment of the **last** camera's frame (Python
    /// reads the loop variable after the loop, `fra:2140`). The JSON writer
    /// rolls its file over when this changes.
    pub seg_tag: SegTag,
}

// ---------------------------------------------------------------------------
// Stop and abort state
// ---------------------------------------------------------------------------

/// The trial epoch: incremented once at the start of every
/// `start_acquisition`, before any grab thread of that trial exists
/// (QA §4.3). It scopes [`CamAbort`] to one trial.
#[derive(Debug)]
pub struct TrialEpoch(AtomicU64);

impl TrialEpoch {
    /// Epoch 0: no trial has started.
    pub fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// Start a new trial and return its epoch (1, 2, ...).
    pub fn begin_trial(&self) -> u64 {
        self.0.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The epoch of the current (or last) trial.
    pub fn current(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

impl Default for TrialEpoch {
    fn default() -> Self {
        Self::new()
    }
}

/// A per-camera abort latch tagged with the epoch in which it was set.
///
/// It is **active iff the stored epoch equals the current trial epoch**, so an
/// abort raised in one trial can never leak into the next (Q35); no code has to
/// remember to clear it. It is set by the stop-liveness rule for a silent
/// camera (DV25), by an aligner or JSON-writer panic (for every camera) and by
/// the SIGTERM path, and it is read only by that camera's grab thread. Lane,
/// mux and JSON-writer waits ignore it, so aborting a camera never discards a
/// healthy lane's backlog (QA §4.10).
#[derive(Debug)]
pub struct CamAbort(AtomicU64);

impl CamAbort {
    /// Stored when the latch has never been set; no trial has this epoch.
    const NEVER: u64 = u64::MAX;

    /// A latch that is not set.
    pub fn new() -> Self {
        Self(AtomicU64::new(Self::NEVER))
    }

    /// Set the latch for the trial with the given epoch.
    pub fn set(&self, epoch: u64) {
        self.0.store(epoch, Ordering::Release);
    }

    /// `true` iff the latch was set during the current trial of `epoch`.
    pub fn is_active(&self, epoch: &TrialEpoch) -> bool {
        self.0.load(Ordering::Acquire) == epoch.current()
    }
}

impl Default for CamAbort {
    fn default() -> Self {
        Self::new()
    }
}

/// The process-level hard abort. Set only when the overall SIGTERM bound
/// expires (plan §4.6); **never cleared**. Encode, mux and JSON-writer waits
/// read it and then finalize what they have (`MCT_TRUNCATED`); no new trial
/// can start afterwards.
#[derive(Debug)]
pub struct HardAbort(AtomicBool);

impl HardAbort {
    /// Not set.
    pub fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    /// Set the latch. There is no way to clear it.
    pub fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// `true` once [`HardAbort::set`] was called.
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

impl Default for HardAbort {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Pixel arenas
// ---------------------------------------------------------------------------

/// The geometry of one camera's frames, known after `init_camera`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CameraGeometry {
    /// Frame width in pixels (after binning).
    pub width: u32,
    /// Frame height in pixels (after binning).
    pub height: u32,
    pub pixel_format: RawPixelFormat,
}

impl CameraGeometry {
    /// Bytes of one raw frame (`width * height`; every supported format is
    /// 8-bit and single-plane): the slab length of this camera's arena.
    pub fn frame_len(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// Why an arena could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    /// `capacity` was 0.
    ZeroCapacity,
    /// `slab_len` was 0.
    ZeroSlabLen,
    /// `slab_len * capacity` overflows or exceeds the address space.
    TooLarge { slab_len: usize, capacity: u32 },
    /// The allocation of `bytes` bytes failed.
    OutOfMemory { bytes: usize },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCapacity => f.write_str("pixel arena capacity must be at least 1 slab"),
            Self::ZeroSlabLen => f.write_str("pixel arena slab length must be at least 1 byte"),
            Self::TooLarge { slab_len, capacity } => {
                write!(f, "pixel arena of {capacity} slabs of {slab_len} bytes is too large")
            }
            Self::OutOfMemory { bytes } => {
                write!(f, "could not allocate {bytes} bytes for a pixel arena")
            }
        }
    }
}

impl std::error::Error for ArenaError {}

/// One generation of one lane's pixel buffers: `capacity` slabs of `slab_len`
/// bytes with a free list and per-slab reference counts (QA §4.3, §4.12).
///
/// A generation is never resized or reset. If a trial ends with a slab still
/// leased, the lane's [`LanePool`] swaps in a fresh arena and this one lives on
/// until its last [`SlabRef`] drops, so a stale lease can never alias a slab of
/// a newer generation.
pub struct Arena {
    pub(crate) inner: ArenaInner,
}

impl Arena {
    /// Build an arena of `capacity` slabs of `slab_len` bytes each. The memory
    /// is zeroed. Called at configure, never on a grab thread.
    pub fn new(slab_len: usize, capacity: u32) -> Result<Arc<Self>, ArenaError> {
        Ok(Arc::new(Self { inner: ArenaInner::new(slab_len, capacity)? }))
    }

    /// Bytes per slab.
    pub fn slab_len(&self) -> usize {
        self.inner.slab_len()
    }

    /// Number of slabs.
    pub fn capacity(&self) -> u32 {
        self.inner.capacity()
    }

    /// Slabs currently leased (by the lane, the encoder or the preview).
    pub fn in_use(&self) -> u32 {
        self.inner.in_use()
    }

    /// Lease a free slab, or `None` when all are in use (the admission test of
    /// B-33a). Lock-free and allocation-free: it pops the free list and clones
    /// the `Arc`. The slab's previous contents are left in place; the caller
    /// overwrites the whole slab.
    pub fn try_acquire(self: &Arc<Self>) -> Option<SlabRef> {
        let (idx, ptr) = self.inner.acquire()?;
        Some(SlabRef { arena: Arc::clone(self), idx, ptr })
    }
}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("slab_len", &self.slab_len())
            .field("capacity", &self.capacity())
            .field("in_use", &self.in_use())
            .finish()
    }
}

/// A lease on one slab. Cloning shares the slab (the encoder and the preview
/// read the same bytes); the slab returns to **its own arena's** free list
/// when the last clone drops, on whichever thread that happens.
pub struct SlabRef {
    arena: Arc<Arena>,
    idx: u32,
    ptr: NonNull<u8>,
}

// SAFETY: a `SlabRef` is a reference-counted handle to a byte range owned by
// its `Arena`, which outlives it through the `Arc`. Shared access is read-only
// (`as_slice`); mutation needs `&mut self` and a slab reference count of one
// (`as_mut_slice`), exactly like `Arc::get_mut`. The count itself is atomic.
unsafe impl Send for SlabRef {}
// SAFETY: see `Send`; `&SlabRef` only allows reads of the bytes and atomic
// operations on the count.
unsafe impl Sync for SlabRef {}

impl SlabRef {
    /// The arena this slab belongs to.
    pub fn arena(&self) -> &Arc<Arena> {
        &self.arena
    }

    /// The slab's index in its arena.
    pub fn index(&self) -> u32 {
        self.idx
    }

    /// Bytes in the slab.
    pub fn len(&self) -> usize {
        self.arena.slab_len()
    }

    /// Always `false`: an arena has no zero-length slabs.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The slab's bytes.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points at `slab_len` initialized bytes inside the
        // arena, which the `Arc` keeps alive; no `&mut` to them can exist while
        // `&self` does (see `as_mut_slice`).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len()) }
    }

    /// The slab's bytes for writing, if this is the only lease on the slab
    /// (as right after [`Arena::try_acquire`]); `None` once it was cloned.
    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        if self.arena.inner.ref_count(self.idx) != 1 {
            return None;
        }
        // SAFETY: the count is 1 and we hold `&mut self`, so this is the only
        // handle to the slab; a clone can only be made through `&self`, which
        // the returned borrow excludes.
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len()) })
    }
}

impl Clone for SlabRef {
    fn clone(&self) -> Self {
        self.arena.inner.retain(self.idx);
        Self { arena: Arc::clone(&self.arena), idx: self.idx, ptr: self.ptr }
    }
}

impl Drop for SlabRef {
    fn drop(&mut self) {
        self.arena.inner.release(self.idx);
    }
}

impl fmt::Debug for SlabRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlabRef").field("idx", &self.idx).field("len", &self.len()).finish()
    }
}

/// The pixel pool of one lane: the current [`Arena`] generation.
///
/// A grab thread loads the current arena once at trial start
/// ([`LanePool::current`]) and acquires from it for the whole trial.
/// [`LanePool::swap`] is the fault path at trial end (QA §4.12).
pub struct LanePool {
    current: ArcSwap<Arena>,
}

impl LanePool {
    /// A pool whose first generation is `arena`.
    pub fn new(arena: Arc<Arena>) -> Self {
        Self { current: ArcSwap::new(arena) }
    }

    /// The current generation.
    pub fn current(&self) -> Arc<Arena> {
        self.current.load_full()
    }

    /// Lease a slab from the current generation.
    pub fn try_acquire(&self) -> Option<SlabRef> {
        self.current.load().try_acquire()
    }

    /// Install a fresh generation and return the retired one. The retired
    /// arena is freed when its last [`SlabRef`] drops.
    pub fn swap(&self, fresh: Arc<Arena>) -> Arc<Arena> {
        self.current.swap(fresh)
    }
}

impl fmt::Debug for LanePool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanePool").field("current", &*self.current.load()).finish()
    }
}

// ---------------------------------------------------------------------------
// Pixel path
// ---------------------------------------------------------------------------

/// What a grab thread sends down its lane to the encode thread (QA §4.3).
#[derive(Debug)]
pub enum LaneItem {
    /// One real frame.
    Frame {
        /// The pixels. The encode thread drops the lease as soon as the
        /// demosaic or upload has consumed them.
        slab: SlabRef,
        /// `GetTimeStamp()` in nanoseconds (Python's image-queue `timestamps`).
        ts: i64,
        /// The video segment (Python's `base_filename`).
        seg_tag: SegTag,
    },
    /// A run of `count` placeholder (black) frames within one segment. Parity
    /// mode sends one `Zero { count: 1 }` per placeholder, so lane occupancy
    /// counts items exactly as Python's image queue does.
    Zero {
        count: u32,
        /// The first missing frame id of the run.
        first_fid: i64,
        seg_tag: SegTag,
    },
}

impl LaneItem {
    /// The segment the item belongs to.
    pub fn seg_tag(&self) -> SegTag {
        match self {
            Self::Frame { seg_tag, .. } | Self::Zero { seg_tag, .. } => *seg_tag,
        }
    }

    /// How many video frames the item stands for.
    pub fn frame_count(&self) -> u64 {
        match self {
            Self::Frame { .. } => 1,
            Self::Zero { count, .. } => u64::from(*count),
        }
    }
}

// ---------------------------------------------------------------------------
// Deferred interfaces
// ---------------------------------------------------------------------------

/// The camera quarantine registry (DV27, QA §4.8): cameras whose handle a
/// detached thread may still touch, and which must therefore never see
/// `EndAcquisition`, `DeInit` or `Release` again.
///
/// **First-pass placeholder (plan §14.3):** deliberately empty. In the first
/// pass a join that exceeds its bound sets the engine's `needs_restart` flag
/// and configure refuses until the process restarts; nothing is quarantined.
/// The later pass adds the registry methods here.
pub trait Quarantine: Send + Sync {}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn buffer_mode_spellings() {
        assert_eq!(BufferMode::parse("parity"), Some(BufferMode::Parity));
        assert_eq!(BufferMode::parse("production"), Some(BufferMode::Production));
        assert_eq!(BufferMode::parse("Parity"), None);
        assert_eq!(BufferMode::default(), BufferMode::Production);
    }

    #[test]
    fn frame_meta_is_small_copy_and_heap_free() {
        fn assert_copy<T: Copy + Send + Sync + 'static>() {}
        assert_copy::<FrameMeta>();
        assert_copy::<MetaItem>();
        // "Fixed-size (≈ 96 B)" in QA §4.3; keep it within that budget.
        assert!(std::mem::size_of::<MetaItem>() <= 96, "{}", std::mem::size_of::<MetaItem>());
    }

    #[test]
    fn placeholder_matches_python() {
        let p = FrameMeta::placeholder(1234, SegTag(2));
        assert_eq!(p.timestamp, 0);
        assert_eq!((p.frame_id, p.frame_id_abs), (1234, 1234));
        assert_eq!(p.serial_frame_count, -1);
        assert!(p.serial_msg.is_empty());
        assert!(p.skipped);
        assert_eq!(p.seg_tag, SegTag(2));
    }

    #[test]
    fn serial_msg_stores_five_characters_of_any_width() {
        assert!(SerialMsg::EMPTY.is_empty());
        assert_eq!(SerialMsg::default().as_str(), "");
        let ascii = SerialMsg::new("\u{1}\u{2}\u{3}\u{4}\u{5}").unwrap();
        assert_eq!(ascii.as_str().chars().count(), 5);
        let wide = "\u{10FFFF}".repeat(5);
        assert_eq!(SerialMsg::new(&wide).unwrap().as_str(), wide);
        assert!(SerialMsg::new(&"x".repeat(SerialMsg::CAPACITY + 1)).is_none());
    }

    #[test]
    fn cam_abort_is_scoped_to_its_trial() {
        let epoch = TrialEpoch::new();
        let abort = CamAbort::new();
        // Before any trial, and in a fresh trial, the latch is inactive.
        assert!(!abort.is_active(&epoch));
        let e1 = epoch.begin_trial();
        assert_eq!(e1, 1);
        assert!(!abort.is_active(&epoch));
        abort.set(e1);
        assert!(abort.is_active(&epoch));
        // The next trial starts clean without anyone clearing the latch.
        let e2 = epoch.begin_trial();
        assert_eq!((e2, epoch.current()), (2, 2));
        assert!(!abort.is_active(&epoch));
    }

    #[test]
    fn hard_abort_latches() {
        let hard = HardAbort::new();
        assert!(!hard.is_set());
        hard.set();
        hard.set();
        assert!(hard.is_set());
    }

    #[test]
    fn lane_item_accounting() {
        let arena = Arena::new(8, 1).unwrap();
        let frame = LaneItem::Frame { slab: arena.try_acquire().unwrap(), ts: 5, seg_tag: SegTag(1) };
        assert_eq!((frame.frame_count(), frame.seg_tag()), (1, SegTag(1)));
        let zero = LaneItem::Zero { count: 59, first_fid: 10, seg_tag: SegTag(3) };
        assert_eq!((zero.frame_count(), zero.seg_tag()), (59, SegTag(3)));
        drop(frame);
        assert_eq!(arena.in_use(), 0);
    }

    #[test]
    fn arena_rejects_degenerate_sizes() {
        assert_eq!(Arena::new(16, 0).unwrap_err(), ArenaError::ZeroCapacity);
        assert_eq!(Arena::new(0, 4).unwrap_err(), ArenaError::ZeroSlabLen);
        assert!(matches!(
            Arena::new(usize::MAX / 2, 4).unwrap_err(),
            ArenaError::TooLarge { capacity: 4, .. }
        ));
    }

    #[test]
    fn arena_admission_and_release() {
        let geometry =
            CameraGeometry { width: 16, height: 4, pixel_format: RawPixelFormat::BayerRG8 };
        let arena = Arena::new(geometry.frame_len(), 2).unwrap();
        assert_eq!((arena.slab_len(), arena.capacity(), arena.in_use()), (64, 2, 0));

        let mut a = arena.try_acquire().unwrap();
        let b = arena.try_acquire().unwrap();
        assert_ne!(a.index(), b.index());
        assert_eq!(arena.in_use(), 2);
        // Full: admission refuses (B-33a).
        assert!(arena.try_acquire().is_none());

        a.as_mut_slice().unwrap().fill(0xAB);
        assert!(a.as_slice().iter().all(|&x| x == 0xAB));
        // The other slab is untouched (zeroed at construction).
        assert!(b.as_slice().iter().all(|&x| x == 0));

        // A shared slab is read-only and is released by its last lease.
        let a2 = a.clone();
        assert!(a.as_mut_slice().is_none());
        drop(a);
        assert_eq!(arena.in_use(), 2);
        assert!(a2.as_slice().iter().all(|&x| x == 0xAB));
        drop(a2);
        assert_eq!(arena.in_use(), 1);
        let c = arena.try_acquire().unwrap();
        assert_eq!(arena.in_use(), 2);
        drop((b, c));
        assert_eq!(arena.in_use(), 0);
    }

    #[test]
    fn stale_lease_never_aliases_a_newer_generation() {
        let pool = LanePool::new(Arena::new(32, 1).unwrap());
        let mut stale = pool.try_acquire().unwrap();
        stale.as_mut_slice().unwrap().fill(1);

        // Trial end with a leaked lease: swap in a fresh generation.
        let retired = pool.swap(Arena::new(32, 1).unwrap());
        assert_eq!(retired.in_use(), 1);
        let mut fresh = pool.try_acquire().unwrap();
        assert_eq!(fresh.index(), stale.index());
        fresh.as_mut_slice().unwrap().fill(2);

        // Same index, different arenas, different bytes.
        assert!(!Arc::ptr_eq(stale.arena(), fresh.arena()));
        assert!(stale.as_slice().iter().all(|&x| x == 1));
        assert!(fresh.as_slice().iter().all(|&x| x == 2));

        // The stale lease returns to the retired arena, not to the new one.
        drop(stale);
        assert_eq!(retired.in_use(), 0);
        assert_eq!(pool.current().in_use(), 1);
        assert!(pool.try_acquire().is_none());
    }

    #[test]
    fn slabs_are_shared_across_threads() {
        let arena = Arena::new(1024, 8).unwrap();
        let handles: Vec<_> = (0..4u8)
            .map(|t| {
                let arena = Arc::clone(&arena);
                std::thread::spawn(move || {
                    for i in 0..2_000u32 {
                        if let Some(mut slab) = arena.try_acquire() {
                            let tag = t.wrapping_mul(31).wrapping_add(i as u8);
                            slab.as_mut_slice().unwrap().fill(tag);
                            let reader = slab.clone();
                            let h = std::thread::spawn(move || {
                                assert!(reader.as_slice().iter().all(|&x| x == tag));
                            });
                            assert!(slab.as_slice().iter().all(|&x| x == tag));
                            drop(slab);
                            h.join().unwrap();
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(arena.in_use(), 0);
        // Every slab is back on the free list exactly once.
        let all: Vec<_> = (0..8).map(|_| arena.try_acquire().unwrap()).collect();
        let mut idx: Vec<_> = all.iter().map(SlabRef::index).collect();
        idx.sort_unstable();
        assert_eq!(idx, (0..8).collect::<Vec<_>>());
        assert!(arena.try_acquire().is_none());
    }
}
