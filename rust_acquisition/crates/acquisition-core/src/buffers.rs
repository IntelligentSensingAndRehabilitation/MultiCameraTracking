//! Pixel arenas: their memory, their sizing and the memory budget (WP22).
//!
//! `crate::types` freezes the public signatures of [`Arena`], [`LanePool`] and
//! [`SlabRef`] and delegates to `ArenaInner` here. This module owns the
//! representation and everything around it (plan §4.4 "Pixel arenas", DV12;
//! queue architecture §3.6, §4.3, §4.12):
//!
//! * **The arena.** One generation of one lane's pixel buffers: chunks of
//!   [`CHUNK_SLABS`] slabs, each chunk one anonymous `mmap`; a fixed table of
//!   chunk pointers; a lock-free free list of slab indices; one header per slab
//!   with its reference counts. Acquire and release never take a lock and never
//!   allocate. A [`SlabRef`] owns an `Arc` of its arena and releases into that
//!   arena, so a lease that outlives a trial can never alias a slab of the
//!   arena that replaced it; the old arena is unmapped when its last lease
//!   drops.
//! * **Who holds a slab.** The lane (grab thread, lane channel, encoder) holds
//!   [`SlabRef`]s; the preview holds [`PreviewLease`]s. The two kinds are
//!   counted separately in the slab header, so [`Arena::lane_in_use`], which
//!   the overflow policy reads, does not count a slab that only the preview
//!   still shows (Q32).
//! * **Pre-fault.** [`Arena::prefault`] commits every mapped page with
//!   `MADV_POPULATE_WRITE`, synchronously, and reports how long it took.
//! * **The budget rule** (R6/R9): [`Budget`] from `MemAvailable` and the
//!   cgroup limit through an injectable [`MemoryProbe`].
//! * **Sizing.** [`RigBuffers::production`] builds one fixed, pre-faulted
//!   arena per camera (the reservation R); [`RigBuffers::parity`] builds
//!   arenas that grow on demand to `max_frames + 4` slabs and therefore never
//!   bind, and refuses a trial that would not fit the budget.
//!
//! # First-pass scope (plan §14.2 X2, X9, R9)
//!
//! Production arenas are **fixed**: the reservation is the capacity, there is
//! no background growth and no pool-allocation thread; a full arena leads to
//! `drop_as_gap` refusals in the grab loop (`crate::skip`). Pre-fault is
//! synchronous and uses ordinary pages. The extension points for the later
//! pass are marked `Extension point` below: huge pages in `map_chunk`, growth
//! of a production arena through the same chunk table that parity growth
//! already uses (`ArenaInner::grow`), and an asynchronous pre-fault on top of
//! [`Arena::prefault`].
//!
//! # Contract `ArenaInner` keeps for `crate::types`
//!
//! * `acquire` returns an index whose lane reference count is exactly 1 and a
//!   pointer to `slab_len` initialized bytes that stay valid and unmoved for
//!   the life of the `ArenaInner`;
//! * `retain` adds one reference, `release` removes one and returns the slab to
//!   the free list when no reference of either kind is left;
//! * none of the three blocks or allocates on a fixed arena. On a growing
//!   (parity) arena `acquire` maps a new chunk when the free list is empty,
//!   which parity mode allows (it is not real-time, QA §4.3).

use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_queue::ArrayQueue;
use memmap2::MmapMut;
use parking_lot::Mutex;

use crate::sync_shim::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use crate::types::{Arena, ArenaError, BufferMode, CameraGeometry, LanePool, SlabRef};

// ---------------------------------------------------------------------------
// Layout constants
// ---------------------------------------------------------------------------

/// Slabs per chunk. At 3 MP (1.5 MiB slabs) a chunk is 96 MiB, a whole number
/// of 2 MiB huge pages (QA §3.6).
pub const CHUNK_SLABS: u32 = 64;

/// Slabs start on cache-line boundaries.
const SLAB_ALIGN: usize = 64;

/// The page size pre-faulting assumes when it has to touch pages itself.
const PAGE: usize = 4096;

/// One lane reference in a slab header.
const LANE_ONE: u32 = 1;
/// One preview reference in a slab header.
const PREVIEW_ONE: u32 = 1 << 16;
const LANE_MASK: u32 = PREVIEW_ONE - 1;

/// Bytes currently mapped by all arenas of the process (metrics, run log).
static MAPPED_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bytes of pixel-arena memory currently mapped by this process.
pub fn mapped_bytes() -> usize {
    MAPPED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Growth gate
// ---------------------------------------------------------------------------

/// Decides whether a growing arena may map another chunk (QA §3.6: growth
/// that would leave less than the headroom is refused, and a refused growth
/// never turns into an OOM kill).
pub trait GrowthGate: Send + Sync {
    /// `true` if `bytes` more may be mapped now.
    fn allow(&self, bytes: usize) -> bool;
}

/// A [`GrowthGate`] that re-reads the memory probe before every chunk and
/// refuses growth that would leave less than the headroom available.
pub struct HeadroomGate {
    probe: Arc<dyn MemoryProbe>,
    headroom_bytes: u64,
}

impl HeadroomGate {
    /// A gate over `probe` that keeps `headroom_bytes` free.
    pub fn new(probe: Arc<dyn MemoryProbe>, headroom_bytes: u64) -> Self {
        Self { probe, headroom_bytes }
    }
}

impl GrowthGate for HeadroomGate {
    fn allow(&self, bytes: usize) -> bool {
        match self.probe.read() {
            Ok(memory) => memory.usable() >= self.headroom_bytes.saturating_add(bytes as u64),
            // An unreadable probe must not turn into an allocation failure
            // mid-trial: the start check already admitted the trial.
            Err(_) => true,
        }
    }
}

// ---------------------------------------------------------------------------
// The arena representation
// ---------------------------------------------------------------------------

/// How an arena is laid out and how it grows.
#[derive(Clone)]
pub struct ArenaSpec {
    /// Bytes per slab.
    pub slab_len: usize,
    /// The most slabs the arena can ever hold.
    pub capacity: u32,
    /// Slabs mapped at construction (rounded up to whole chunks, at most
    /// `capacity`). Equal to `capacity` for a fixed arena.
    pub initial: u32,
    /// Map further chunks on demand when the free list is empty (parity).
    pub grow_on_demand: bool,
    /// Asked before every on-demand chunk; `None` always allows.
    pub gate: Option<Arc<dyn GrowthGate>>,
}

impl ArenaSpec {
    /// A fixed arena: every slab mapped at construction, no growth.
    pub fn fixed(slab_len: usize, capacity: u32) -> Self {
        Self { slab_len, capacity, initial: capacity, grow_on_demand: false, gate: None }
    }

    /// An arena that maps its first chunk now and the rest on demand, up to
    /// `capacity` slabs (parity mode: it never binds).
    pub fn growing(slab_len: usize, capacity: u32) -> Self {
        Self {
            slab_len,
            capacity,
            initial: capacity.min(CHUNK_SLABS),
            grow_on_demand: true,
            gate: None,
        }
    }

    /// The same arena with a growth gate.
    pub fn with_gate(mut self, gate: Arc<dyn GrowthGate>) -> Self {
        self.gate = Some(gate);
        self
    }
}

impl fmt::Debug for ArenaSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArenaSpec")
            .field("slab_len", &self.slab_len)
            .field("capacity", &self.capacity)
            .field("initial", &self.initial)
            .field("grow_on_demand", &self.grow_on_demand)
            .field("gated", &self.gate.is_some())
            .finish()
    }
}

/// What growing needs; touched only at construction, on growth, by
/// [`Arena::prefault`] and at drop, never on the acquire or release path of a
/// fixed arena.
struct Growth {
    /// The mappings, in chunk order. Dropping one unmaps it.
    maps: Vec<MmapMut>,
    /// Slabs published so far.
    mapped: u32,
}

/// The representation behind `crate::types::Arena`.
pub(crate) struct ArenaInner {
    slab_len: usize,
    /// Distance between slab starts: `slab_len` rounded up to [`SLAB_ALIGN`].
    stride: usize,
    capacity: u32,
    /// Base address of each chunk; null until the chunk is published. A chunk
    /// pointer is stored (Release) before any of its indices is pushed to the
    /// free list, so an index popped from the list always finds its chunk.
    chunks: Box<[AtomicPtr<u8>]>,
    free: ArrayQueue<u32>,
    /// Per slab: lane references in the low 16 bits, preview references in
    /// the high 16 bits.
    refs: Box<[AtomicU32]>,
    in_use: AtomicU32,
    lane_in_use: AtomicU32,
    /// Slabs published, mirrored from `Growth::mapped` for lock-free reads.
    mapped: AtomicU32,
    /// On-demand chunks that the gate or the kernel refused.
    growth_refused: AtomicU64,
    grow_on_demand: bool,
    gate: Option<Arc<dyn GrowthGate>>,
    growth: Mutex<Growth>,
}

// SAFETY: the chunk pointers refer to mappings owned by `growth.maps`, which
// live until `Drop`. All shared state is atomic, lock-free or behind the
// growth mutex; slab bytes are only reached through `SlabRef` and
// `PreviewLease`, whose aliasing rules are documented on those types.
unsafe impl Send for ArenaInner {}
// SAFETY: see `Send`.
unsafe impl Sync for ArenaInner {}

fn chunk_len_slabs(chunk: usize, capacity: u32) -> u32 {
    let first = chunk as u32 * CHUNK_SLABS;
    (capacity - first).min(CHUNK_SLABS)
}

impl ArenaInner {
    /// A fixed arena with every slab mapped (the frozen constructor behind
    /// `Arena::new`). The memory is zeroed and not pre-faulted.
    pub(crate) fn new(slab_len: usize, capacity: u32) -> Result<Self, ArenaError> {
        Self::with_spec(&ArenaSpec::fixed(slab_len, capacity))
    }

    pub(crate) fn with_spec(spec: &ArenaSpec) -> Result<Self, ArenaError> {
        let (slab_len, capacity) = (spec.slab_len, spec.capacity);
        if capacity == 0 {
            return Err(ArenaError::ZeroCapacity);
        }
        if slab_len == 0 {
            return Err(ArenaError::ZeroSlabLen);
        }
        let too_large = ArenaError::TooLarge { slab_len, capacity };
        let stride = slab_len.checked_next_multiple_of(SLAB_ALIGN).ok_or(too_large)?;
        let bytes = stride.checked_mul(capacity as usize).ok_or(too_large)?;
        if bytes > isize::MAX as usize {
            return Err(too_large);
        }
        // Slab headers pack two 16-bit counts; the index type is u32.
        let n_chunks = capacity.div_ceil(CHUNK_SLABS) as usize;
        let chunks = (0..n_chunks).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect();
        let refs = (0..capacity).map(|_| AtomicU32::new(0)).collect();
        let arena = Self {
            slab_len,
            stride,
            capacity,
            chunks,
            free: ArrayQueue::new(capacity as usize),
            refs,
            in_use: AtomicU32::new(0),
            lane_in_use: AtomicU32::new(0),
            mapped: AtomicU32::new(0),
            growth_refused: AtomicU64::new(0),
            grow_on_demand: spec.grow_on_demand,
            gate: spec.gate.clone(),
            growth: Mutex::new(Growth { maps: Vec::with_capacity(n_chunks), mapped: 0 }),
        };
        {
            let mut growth = arena.growth.lock();
            let initial = spec.initial.clamp(1, capacity);
            while growth.mapped < initial {
                arena.map_chunk(&mut growth)?;
            }
        }
        Ok(arena)
    }

    /// Map and publish the next chunk. The caller holds the growth lock.
    fn map_chunk(&self, growth: &mut Growth) -> Result<(), ArenaError> {
        let chunk = growth.maps.len();
        let slabs = chunk_len_slabs(chunk, self.capacity);
        let bytes = self.stride * slabs as usize;
        let mut map = MmapMut::map_anon(bytes).map_err(|_| ArenaError::OutOfMemory { bytes })?;
        // Extension point (X9): `map.advise(Advice::HugePage)` goes here; the
        // chunk size is already a whole number of huge pages at 3 MP.
        let base = map.as_mut_ptr();
        growth.maps.push(map);
        MAPPED_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        // Publish the pointer before the indices (QA §4.12), and the mapped
        // count with it: a leased index is always below `mapped_slabs()`.
        self.chunks[chunk].store(base, Ordering::Release);
        growth.mapped += slabs;
        self.mapped.store(growth.mapped, Ordering::Release);
        let first = chunk as u32 * CHUNK_SLABS;
        for idx in first..first + slabs {
            // The queue has exactly `capacity` places and every index is
            // pushed once.
            let _ = self.free.push(idx);
        }
        Ok(())
    }

    /// The on-demand growth path of a parity arena: map one more chunk if the
    /// arena is below its capacity and the gate agrees, then pop an index.
    #[cold]
    fn grow(&self) -> Option<u32> {
        let mut growth = self.growth.lock();
        // Another thread may have grown, or released, while we waited.
        if let Some(idx) = self.free.pop() {
            return Some(idx);
        }
        if growth.mapped >= self.capacity {
            return None;
        }
        let chunk = growth.maps.len();
        let bytes = self.stride * chunk_len_slabs(chunk, self.capacity) as usize;
        let allowed = self.gate.as_ref().is_none_or(|gate| gate.allow(bytes));
        if !allowed || self.map_chunk(&mut growth).is_err() {
            self.growth_refused.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.free.pop()
    }

    pub(crate) fn slab_len(&self) -> usize {
        self.slab_len
    }

    pub(crate) fn capacity(&self) -> u32 {
        self.capacity
    }

    pub(crate) fn in_use(&self) -> u32 {
        self.in_use.load(Ordering::Acquire)
    }

    fn slab_ptr(&self, idx: u32) -> NonNull<u8> {
        let base = self.chunks[(idx / CHUNK_SLABS) as usize].load(Ordering::Acquire);
        debug_assert!(!base.is_null(), "slab {idx} was on the free list before its chunk");
        // SAFETY: `idx` came from the free list, so its chunk is published and
        // `idx % CHUNK_SLABS` is below the chunk's slab count; the offset stays
        // inside the mapping.
        let ptr = unsafe { base.add((idx % CHUNK_SLABS) as usize * self.stride) };
        // SAFETY: derived from a non-null mapping base by an in-bounds offset.
        unsafe { NonNull::new_unchecked(ptr) }
    }

    /// Lease a free slab: its index and the address of its bytes.
    pub(crate) fn acquire(&self) -> Option<(u32, NonNull<u8>)> {
        let idx = match self.free.pop() {
            Some(idx) => idx,
            None if self.grow_on_demand => self.grow()?,
            None => return None,
        };
        let previous = self.refs[idx as usize].swap(LANE_ONE, Ordering::AcqRel);
        debug_assert_eq!(previous, 0, "slab {idx} was on the free list while leased");
        self.in_use.fetch_add(1, Ordering::AcqRel);
        self.lane_in_use.fetch_add(1, Ordering::AcqRel);
        Some((idx, self.slab_ptr(idx)))
    }

    fn free_slab(&self, idx: u32) {
        self.in_use.fetch_sub(1, Ordering::AcqRel);
        let pushed = self.free.push(idx);
        debug_assert!(pushed.is_ok(), "free list overflow: slab {idx} released twice");
    }

    /// Add a lane reference to a leased slab.
    pub(crate) fn retain(&self, idx: u32) {
        let previous = self.refs[idx as usize].fetch_add(LANE_ONE, Ordering::AcqRel);
        debug_assert!(previous & LANE_MASK >= 1, "lane retain of slab {idx} without a lane lease");
    }

    /// Remove a lane reference; the last reference of either kind returns the
    /// slab to the free list.
    pub(crate) fn release(&self, idx: u32) {
        let previous = self.refs[idx as usize].fetch_sub(LANE_ONE, Ordering::AcqRel);
        debug_assert!(previous & LANE_MASK >= 1, "lane release of slab {idx} without a lane lease");
        if previous & LANE_MASK == LANE_ONE {
            self.lane_in_use.fetch_sub(1, Ordering::AcqRel);
        }
        if previous == LANE_ONE {
            self.free_slab(idx);
        }
    }

    /// Add a preview reference to a slab the caller holds a lease on.
    fn retain_preview(&self, idx: u32) {
        let previous = self.refs[idx as usize].fetch_add(PREVIEW_ONE, Ordering::AcqRel);
        debug_assert!(previous != 0, "preview retain of free slab {idx}");
    }

    /// Remove a preview reference.
    fn release_preview(&self, idx: u32) {
        let previous = self.refs[idx as usize].fetch_sub(PREVIEW_ONE, Ordering::AcqRel);
        debug_assert!(previous >= PREVIEW_ONE, "preview release of slab {idx} without a preview lease");
        if previous == PREVIEW_ONE {
            self.free_slab(idx);
        }
    }

    /// The current reference count of a slab, lane and preview together.
    pub(crate) fn ref_count(&self, idx: u32) -> u32 {
        let packed = self.refs[idx as usize].load(Ordering::Acquire);
        (packed & LANE_MASK) + (packed >> 16)
    }
}

impl Drop for ArenaInner {
    fn drop(&mut self) {
        // No lease can exist: each holds an `Arc<Arena>`. Dropping the
        // mappings unmaps them.
        let growth = self.growth.get_mut();
        let bytes: usize = growth.maps.iter().map(|map| map.len()).sum();
        MAPPED_BYTES.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Arena: the parts that are not frozen in `crate::types`
// ---------------------------------------------------------------------------

/// How an arena's pages were committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefaultMethod {
    /// `madvise(MADV_POPULATE_WRITE)` (Linux 5.14 and later).
    PopulateWrite,
    /// One write per page, used when the kernel refuses `MADV_POPULATE_WRITE`.
    Touch,
    /// Nothing was done: slabs were leased and the kernel refused
    /// `MADV_POPULATE_WRITE`, and touching leased pages could corrupt frames.
    Skipped,
}

/// The result of [`Arena::prefault`]: what the measured-duration requirement
/// of the WP22 row reports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefaultReport {
    /// Bytes committed.
    pub bytes: usize,
    /// Wall time of the pre-fault.
    pub duration: Duration,
    pub method: PrefaultMethod,
}

impl PrefaultReport {
    /// Throughput in GiB per second (0 for an empty or instantaneous run).
    pub fn gib_per_s(&self) -> f64 {
        let seconds = self.duration.as_secs_f64();
        if seconds > 0.0 {
            self.bytes as f64 / (1u64 << 30) as f64 / seconds
        } else {
            0.0
        }
    }

    fn merge(&mut self, other: &Self) {
        self.bytes += other.bytes;
        self.duration += other.duration;
        if other.method != PrefaultMethod::PopulateWrite {
            self.method = other.method;
        }
    }
}

impl Arena {
    /// Build an arena from a full [`ArenaSpec`] (growth, gate).
    ///
    /// # Errors
    ///
    /// As [`Arena::new`].
    pub fn with_spec(spec: &ArenaSpec) -> Result<Arc<Self>, ArenaError> {
        Ok(Arc::new(Self { inner: ArenaInner::with_spec(spec)? }))
    }

    /// Slabs held by the lane (grab thread, lane channel, encoder): the
    /// quantity the overflow policy compares with its exit threshold. A slab
    /// that only the preview still holds is not counted (Q32).
    pub fn lane_in_use(&self) -> u32 {
        self.inner.lane_in_use.load(Ordering::Acquire)
    }

    /// Slabs whose memory is mapped. Equal to [`Arena::capacity`] for a fixed
    /// arena; grows towards it for a parity arena.
    pub fn mapped_slabs(&self) -> u32 {
        self.inner.mapped.load(Ordering::Acquire)
    }

    /// Mapped slabs that are not leased.
    pub fn free_slabs(&self) -> u32 {
        self.mapped_slabs().saturating_sub(self.in_use())
    }

    /// `true` when no slab is leased: the start assertion of QA §4.12.
    pub fn is_idle(&self) -> bool {
        self.in_use() == 0
    }

    /// Bytes of mapped pixel memory.
    pub fn mapped_bytes(&self) -> usize {
        self.inner.stride * self.mapped_slabs() as usize
    }

    /// Bytes the arena occupies when fully mapped.
    pub fn capacity_bytes(&self) -> usize {
        self.inner.stride * self.capacity() as usize
    }

    /// How many on-demand chunks were refused (by the gate or the kernel).
    pub fn growth_refused(&self) -> u64 {
        self.inner.growth_refused.load(Ordering::Relaxed)
    }

    /// Commit every mapped page now, so that no grab thread takes a page
    /// fault during a trial (R9). Synchronous; call it at configure, never on
    /// a grab thread. Slab contents are preserved.
    pub fn prefault(&self) -> PrefaultReport {
        let started = Instant::now();
        let idle = self.is_idle();
        let mut growth = self.inner.growth.lock();
        let mut method = PrefaultMethod::PopulateWrite;
        let mut bytes = 0;
        for map in &mut growth.maps {
            bytes += map.len();
            if method == PrefaultMethod::PopulateWrite
                && map.advise(memmap2::Advice::PopulateWrite).is_ok()
            {
                continue;
            }
            // The kernel does not know MADV_POPULATE_WRITE (before 5.14).
            if !idle {
                method = PrefaultMethod::Skipped;
                continue;
            }
            method = PrefaultMethod::Touch;
            for page in map.chunks_mut(PAGE) {
                // No slab is leased, so nobody else reads or writes the page.
                // SAFETY: `page` is a valid, exclusively borrowed byte range.
                unsafe { std::ptr::write_volatile(page.as_mut_ptr(), 0) };
            }
        }
        PrefaultReport { bytes, duration: started.elapsed(), method }
    }
}

// ---------------------------------------------------------------------------
// Preview leases
// ---------------------------------------------------------------------------

/// The preview's lease on a slab (the `PreviewFrame` slot of QA §4.3).
///
/// It keeps the slab's bytes alive and readable like a [`SlabRef`] clone, but
/// it is counted as a **preview** reference: once the lane has dropped its own
/// references the slab no longer counts towards [`Arena::lane_in_use`], so a
/// preview that holds a frame on screen cannot keep a lane in a refusal run
/// (Q32). The slab returns to its own arena when the last reference of either
/// kind drops.
pub struct PreviewLease {
    arena: Arc<Arena>,
    idx: u32,
    ptr: NonNull<u8>,
}

// SAFETY: as `SlabRef`: a counted handle to bytes owned by the arena, which
// the `Arc` keeps alive. A preview lease only reads; a writer needs a total
// reference count of one (`SlabRef::as_mut_slice`), which a live preview
// lease excludes.
unsafe impl Send for PreviewLease {}
// SAFETY: see `Send`.
unsafe impl Sync for PreviewLease {}

impl PreviewLease {
    /// Take a preview lease on the slab behind `slab`. Lock-free and
    /// allocation-free: one atomic add and one `Arc` clone.
    pub fn new(slab: &SlabRef) -> Self {
        let arena = Arc::clone(slab.arena());
        let idx = slab.index();
        arena.inner.retain_preview(idx);
        // `as_slice` is the slab's whole byte range, at its base address.
        let ptr = NonNull::from(slab.as_slice()).cast::<u8>();
        Self { arena, idx, ptr }
    }

    /// The arena the slab belongs to.
    pub fn arena(&self) -> &Arc<Arena> {
        &self.arena
    }

    /// The slab's index in its arena.
    pub fn index(&self) -> u32 {
        self.idx
    }

    /// The slab's bytes.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points at `slab_len` initialized bytes inside the
        // arena, which the `Arc` keeps mapped; while this lease exists the
        // total reference count is above zero and no `&mut` can be handed out
        // unless it is exactly one, i.e. unless no `SlabRef` exists.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.arena.slab_len()) }
    }
}

impl Clone for PreviewLease {
    fn clone(&self) -> Self {
        self.arena.inner.retain_preview(self.idx);
        Self { arena: Arc::clone(&self.arena), idx: self.idx, ptr: self.ptr }
    }
}

impl Drop for PreviewLease {
    fn drop(&mut self) {
        self.arena.inner.release_preview(self.idx);
    }
}

impl fmt::Debug for PreviewLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreviewLease").field("idx", &self.idx).finish()
    }
}

// ---------------------------------------------------------------------------
// Memory budget (R6, QA §3.6)
// ---------------------------------------------------------------------------

/// What the host can give right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// `MemAvailable` of `/proc/meminfo`, in bytes.
    pub mem_available: u64,
    /// cgroup v2 `memory.max` in bytes; `None` for `max` or no cgroup file.
    pub cgroup_max: Option<u64>,
    /// cgroup v2 `memory.current` in bytes.
    pub cgroup_current: Option<u64>,
}

impl MemorySnapshot {
    /// `min(MemAvailable, memory.max - memory.current)`.
    pub fn usable(&self) -> u64 {
        match (self.cgroup_max, self.cgroup_current) {
            (Some(max), Some(current)) => self.mem_available.min(max.saturating_sub(current)),
            (Some(max), None) => self.mem_available.min(max),
            _ => self.mem_available,
        }
    }
}

/// Where the budget rule reads memory figures from. Injectable, so tests can
/// shrink `MemAvailable` (T14).
pub trait MemoryProbe: Send + Sync {
    /// The current figures.
    ///
    /// # Errors
    ///
    /// The I/O or parse error of the underlying source.
    fn read(&self) -> std::io::Result<MemorySnapshot>;
}

/// The real probe: `/proc/meminfo` and the cgroup v2 files, with injectable
/// roots.
#[derive(Debug, Clone)]
pub struct ProcMemory {
    meminfo: PathBuf,
    cgroup_dir: PathBuf,
}

impl ProcMemory {
    /// `/proc/meminfo` and `/sys/fs/cgroup`.
    pub fn new() -> Self {
        Self::with_roots("/proc/meminfo", "/sys/fs/cgroup")
    }

    /// A probe reading `meminfo` and `cgroup_dir/memory.{max,current}`.
    pub fn with_roots(meminfo: impl Into<PathBuf>, cgroup_dir: impl Into<PathBuf>) -> Self {
        Self { meminfo: meminfo.into(), cgroup_dir: cgroup_dir.into() }
    }

    fn cgroup_value(&self, name: &str) -> Option<u64> {
        let text = std::fs::read_to_string(self.cgroup_dir.join(name)).ok()?;
        text.trim().parse().ok() // "max" does not parse: no limit
    }
}

impl Default for ProcMemory {
    fn default() -> Self {
        Self::new()
    }
}

/// `MemAvailable` in bytes from the text of `/proc/meminfo`.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|line| line.starts_with("MemAvailable:"))?;
    let mut fields = line.split_whitespace().skip(1);
    let value: u64 = fields.next()?.parse().ok()?;
    match fields.next() {
        Some("kB") => value.checked_mul(1024),
        None => Some(value),
        Some(_) => None,
    }
}

impl MemoryProbe for ProcMemory {
    fn read(&self) -> std::io::Result<MemorySnapshot> {
        let text = std::fs::read_to_string(&self.meminfo)?;
        let mem_available = parse_mem_available(&text).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("no MemAvailable line in {}", display(&self.meminfo)),
            )
        })?;
        Ok(MemorySnapshot {
            mem_available,
            cgroup_max: self.cgroup_value("memory.max"),
            cgroup_current: self.cgroup_value("memory.current"),
        })
    }
}

fn display(path: &Path) -> std::path::Display<'_> {
    path.display()
}

/// A probe with settable figures, for tests and for hosts where the budget is
/// configured rather than measured.
#[derive(Debug)]
pub struct FixedMemory(Mutex<MemorySnapshot>);

impl FixedMemory {
    /// A probe that reports `mem_available` bytes and no cgroup limit.
    pub fn new(mem_available: u64) -> Self {
        Self(Mutex::new(MemorySnapshot { mem_available, cgroup_max: None, cgroup_current: None }))
    }

    /// Replace the figures.
    pub fn set(&self, snapshot: MemorySnapshot) {
        *self.0.lock() = snapshot;
    }

    /// Replace `MemAvailable` only.
    pub fn set_available(&self, mem_available: u64) {
        self.0.lock().mem_available = mem_available;
    }
}

impl MemoryProbe for FixedMemory {
    fn read(&self) -> std::io::Result<MemorySnapshot> {
        Ok(*self.0.lock())
    }
}

/// The buffer parameters of QA §4.14 that sizing uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BufferParams {
    /// `buffers.slack_seconds`: the reservation R in seconds of frames.
    pub slack_seconds: f64,
    /// Slabs on top of the reservation: encoder in flight 1, spare 1,
    /// preview 2.
    pub spare_slabs: u32,
    /// The smallest reservation, in seconds of frames, that configure accepts
    /// when the budget is short; below it the rig is refused.
    pub min_slack_seconds: f64,
    /// Memory left to the rest of the host (`headroom`).
    pub headroom_bytes: u64,
    /// Share of the budget B that pixels may use (`P = fraction * B`).
    pub pixel_fraction: f64,
    /// `overflow.hysteresis_s`: the wall-time bound of a refusal run.
    pub hysteresis_s: f64,
    /// `overflow.lag_max_s`: caps the per-camera arena at
    /// `ceil(0.9 * lag_max_s * fps)` slabs.
    pub lag_max_s: f64,
}

impl Default for BufferParams {
    fn default() -> Self {
        Self {
            slack_seconds: 10.0,
            spare_slabs: 4,
            min_slack_seconds: 1.0,
            headroom_bytes: 8 << 30,
            pixel_fraction: 0.75,
            hysteresis_s: 2.0,
            lag_max_s: 60.0,
        }
    }
}

/// The budget rule: `B = min(MemAvailable, memory.max - memory.current) -
/// headroom`, `P = pixel_fraction * B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    /// B: bytes the recorder may use in total.
    pub total: u64,
    /// P: bytes pixel arenas may use.
    pub pixel: u64,
}

impl Budget {
    /// Apply the rule to a snapshot.
    pub fn from_snapshot(memory: &MemorySnapshot, params: &BufferParams) -> Self {
        let total = memory.usable().saturating_sub(params.headroom_bytes);
        let pixel = (total as f64 * params.pixel_fraction.clamp(0.0, 1.0)) as u64;
        Self { total, pixel }
    }

    /// Read the probe and apply the rule.
    ///
    /// # Errors
    ///
    /// [`BufferError::Probe`] when the figures cannot be read.
    pub fn measure(probe: &dyn MemoryProbe, params: &BufferParams) -> Result<Self, BufferError> {
        let memory = probe.read().map_err(|e| BufferError::Probe(e.to_string()))?;
        Ok(Self::from_snapshot(&memory, params))
    }
}

/// Why buffers could not be provided. Rust-only errors (R6): at configure the
/// status rolls back (capture-system#148); at start the trial fails through the
/// normal `/new_trial` error path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferError {
    /// The memory figures could not be read.
    Probe(String),
    /// Configure: even the smallest accepted reservation does not fit the
    /// pixel budget.
    ReservationDoesNotFit {
        cameras: usize,
        /// Bytes the smallest accepted reservation needs for the whole rig.
        needed_bytes: u64,
        /// P.
        pixel_budget_bytes: u64,
    },
    /// Start: a parity trial of this size exceeds the budget (Q47).
    ParityTrialTooLarge {
        max_frames: u64,
        needed_bytes: u64,
        /// B.
        budget_bytes: u64,
    },
    /// A lane's arena still has leased slabs and no replacement could be
    /// built.
    NotIdle { lane: usize, in_use: u32, cause: String },
    /// Mapping an arena failed.
    Arena(ArenaError),
    /// A frame rate that sizing cannot use.
    BadFrameRate(String),
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Probe(e) => write!(f, "cannot read the memory budget: {e}"),
            Self::ReservationDoesNotFit { cameras, needed_bytes, pixel_budget_bytes } => write!(
                f,
                "Not enough memory for the frame buffers of {cameras} camera(s): the smallest \
                 reservation needs {needed_bytes} bytes, the pixel budget is {pixel_budget_bytes} bytes"
            ),
            Self::ParityTrialTooLarge { max_frames, needed_bytes, budget_bytes } => write!(
                f,
                "A parity-mode trial of {max_frames} frames needs {needed_bytes} bytes of frame \
                 buffers, above the memory budget of {budget_bytes} bytes"
            ),
            Self::NotIdle { lane, in_use, cause } => write!(
                f,
                "Buffer pre-allocation not finished: lane {lane} still has {in_use} frame(s) in \
                 use and no replacement arena could be built ({cause})"
            ),
            Self::Arena(e) => write!(f, "{e}"),
            Self::BadFrameRate(rate) => write!(f, "cannot size frame buffers for frame rate {rate}"),
        }
    }
}

impl std::error::Error for BufferError {}

impl From<ArenaError> for BufferError {
    fn from(error: ArenaError) -> Self {
        Self::Arena(error)
    }
}

fn frames_in(seconds: f64, fps: f64) -> Option<u32> {
    let frames = (seconds * fps).ceil();
    (frames.is_finite() && frames >= 0.0 && frames < f64::from(u32::MAX)).then_some(frames as u32)
}

/// The slab count of one camera's production arena (plan §14.2 X2: the fixed
/// reservation, QA §3.6 and §4.14):
///
/// `min(ceil(slack_seconds * fps) + spare, per_camera_budget_slabs,
/// ceil(0.9 * lag_max_s * fps))`
///
/// where `per_camera_budget_slabs` is the camera's share of the pixel budget in
/// slabs. `None` when that is below the smallest accepted reservation,
/// `ceil(min_slack_seconds * fps) + spare`.
pub fn production_slabs(params: &BufferParams, fps: f64, per_camera_budget_slabs: u64) -> Option<u32> {
    let reservation = frames_in(params.slack_seconds, fps)?.checked_add(params.spare_slabs)?;
    let floor = frames_in(params.min_slack_seconds, fps)?.checked_add(params.spare_slabs)?;
    let lag_cap = frames_in(0.9 * params.lag_max_s, fps)?.max(floor);
    let by_budget = u32::try_from(per_camera_budget_slabs).unwrap_or(u32::MAX);
    let slabs = reservation.min(by_budget).min(lag_cap);
    (slabs >= floor.max(1)).then_some(slabs)
}

/// Whether a production arena of `slabs` slabs, sized for another frame rate
/// (the YAML `frame_rate` at configure), may serve a trial at `fps` (the
/// camera's `AcquisitionFrameRate`, which is only read at trial start): it
/// holds at least the reservation [`production_slabs`] wants for `fps` when
/// the budget does not bind, and stays within the `lag_max_s` cap for `fps`.
pub fn production_reusable(params: &BufferParams, slabs: u32, fps: f64) -> bool {
    if !(fps.is_finite() && fps > 0.0) {
        return false;
    }
    let Some(want) = production_slabs(params, fps, u64::MAX) else { return false };
    let floor = frames_in(params.min_slack_seconds, fps).and_then(|f| f.checked_add(params.spare_slabs));
    let cap = frames_in(0.9 * params.lag_max_s, fps).zip(floor).map(|(cap, floor)| cap.max(floor));
    cap.is_some_and(|cap| want <= slabs && slabs <= cap)
}

/// The slab count of one camera's parity arena: `max_frames + 4`, which the
/// lane's item bound of `max_frames` can never exhaust (one slab per queued
/// frame, one in the encoder, the preview's two, one spare).
pub fn parity_slabs(max_frames: u64) -> u32 {
    u32::try_from(max_frames.saturating_add(4)).unwrap_or(u32::MAX)
}

fn stride_of(slab_len: usize) -> u64 {
    slab_len.next_multiple_of(SLAB_ALIGN) as u64
}

/// What happened to one lane at a trial boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapReport {
    /// The lane (camera index).
    pub lane: usize,
    /// Slabs still leased in the retired arena.
    pub leaked: u32,
}

/// The pixel arenas of a configured rig: one [`LanePool`] per camera, in
/// camera order.
pub struct RigBuffers {
    mode: BufferMode,
    pools: Vec<Arc<LanePool>>,
    specs: Vec<ArenaSpec>,
    prefault: PrefaultReport,
}

impl fmt::Debug for RigBuffers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RigBuffers")
            .field("mode", &self.mode)
            .field("pools", &self.pools)
            .field("prefault", &self.prefault)
            .finish()
    }
}

impl RigBuffers {
    /// Production buffers, built at configure: one fixed arena per camera,
    /// sized by [`production_slabs`] from the camera's equal share of the
    /// pixel budget, mapped and **pre-faulted synchronously** (R9).
    ///
    /// # Errors
    ///
    /// [`BufferError::ReservationDoesNotFit`] when the budget cannot hold the
    /// smallest accepted reservation for every camera; nothing stays mapped.
    pub fn production(
        geometries: &[CameraGeometry],
        fps: f64,
        params: &BufferParams,
        probe: &dyn MemoryProbe,
    ) -> Result<Self, BufferError> {
        if !(fps.is_finite() && fps > 0.0) {
            return Err(BufferError::BadFrameRate(fps.to_string()));
        }
        let budget = Budget::measure(probe, params)?;
        let cameras = geometries.len().max(1) as u64;
        let share = budget.pixel / cameras;
        let mut specs = Vec::with_capacity(geometries.len());
        for geometry in geometries {
            let slab_len = geometry.frame_len();
            let by_budget = share / stride_of(slab_len).max(1);
            let Some(slabs) = production_slabs(params, fps, by_budget) else {
                let floor = frames_in(params.min_slack_seconds, fps)
                    .map_or(u64::MAX, |f| u64::from(f) + u64::from(params.spare_slabs));
                let needed_bytes = geometries
                    .iter()
                    .map(|g| stride_of(g.frame_len()).saturating_mul(floor))
                    .fold(0u64, u64::saturating_add);
                return Err(BufferError::ReservationDoesNotFit {
                    cameras: geometries.len(),
                    needed_bytes,
                    pixel_budget_bytes: budget.pixel,
                });
            };
            specs.push(ArenaSpec::fixed(slab_len, slabs));
        }
        Self::build(BufferMode::Production, specs, true)
    }

    /// Parity buffers for one trial: per camera an arena of
    /// [`parity_slabs`]`(max_frames)` slabs that maps chunks on demand, so it
    /// never binds and costs only what the trial actually queues.
    ///
    /// # Errors
    ///
    /// [`BufferError::ParityTrialTooLarge`] when `Σ (max_frames + 4) × frame
    /// size` exceeds the budget B (Q47): the trial is refused at start.
    pub fn parity(
        geometries: &[CameraGeometry],
        max_frames: u64,
        params: &BufferParams,
        probe: Arc<dyn MemoryProbe>,
    ) -> Result<Self, BufferError> {
        let budget = Budget::measure(probe.as_ref(), params)?;
        let slabs = parity_slabs(max_frames);
        let needed_bytes = geometries
            .iter()
            .map(|g| stride_of(g.frame_len()).saturating_mul(u64::from(slabs)))
            .fold(0u64, u64::saturating_add);
        if needed_bytes > budget.total {
            return Err(BufferError::ParityTrialTooLarge {
                max_frames,
                needed_bytes,
                budget_bytes: budget.total,
            });
        }
        let gate: Arc<dyn GrowthGate> = Arc::new(HeadroomGate::new(probe, params.headroom_bytes));
        let specs = geometries
            .iter()
            .map(|g| ArenaSpec::growing(g.frame_len(), slabs).with_gate(Arc::clone(&gate)))
            .collect();
        Self::build(BufferMode::Parity, specs, false)
    }

    /// Buffers from explicit specs (tests, SynthSpin): no budget check.
    ///
    /// # Errors
    ///
    /// [`BufferError::Arena`] when a mapping fails.
    pub fn from_specs(mode: BufferMode, specs: Vec<ArenaSpec>, prefault: bool) -> Result<Self, BufferError> {
        Self::build(mode, specs, prefault)
    }

    fn build(mode: BufferMode, specs: Vec<ArenaSpec>, prefault: bool) -> Result<Self, BufferError> {
        let mut report =
            PrefaultReport { bytes: 0, duration: Duration::ZERO, method: PrefaultMethod::PopulateWrite };
        let mut pools = Vec::with_capacity(specs.len());
        for spec in &specs {
            // An error drops the arenas built so far, which unmaps them.
            let arena = Arena::with_spec(spec)?;
            if prefault {
                report.merge(&arena.prefault());
            }
            pools.push(Arc::new(LanePool::new(arena)));
        }
        Ok(Self { mode, pools, specs, prefault: report })
    }

    /// The buffer mode these arenas were sized for.
    pub fn mode(&self) -> BufferMode {
        self.mode
    }

    /// Number of lanes.
    pub fn len(&self) -> usize {
        self.pools.len()
    }

    /// `true` for a rig without cameras.
    pub fn is_empty(&self) -> bool {
        self.pools.is_empty()
    }

    /// The pool of lane `lane` (camera index).
    pub fn pool(&self, lane: usize) -> &Arc<LanePool> {
        &self.pools[lane]
    }

    /// All pools, in camera order.
    pub fn pools(&self) -> &[Arc<LanePool>] {
        &self.pools
    }

    /// The pre-fault done at construction, summed over the lanes: bytes and
    /// measured duration.
    pub fn prefault_report(&self) -> PrefaultReport {
        self.prefault
    }

    /// The slab count each lane's arena was built with, in camera order.
    pub fn slab_counts(&self) -> Vec<u32> {
        self.specs.iter().map(|spec| spec.capacity).collect()
    }

    /// Bytes currently mapped over all lanes' current arenas.
    pub fn mapped_bytes(&self) -> usize {
        self.pools.iter().map(|pool| pool.current().mapped_bytes()).sum()
    }

    fn replace(&self, lane: usize) -> Result<SwapReport, BufferError> {
        let fresh = Arena::with_spec(&self.specs[lane])?;
        if self.mode == BufferMode::Production {
            fresh.prefault();
        }
        let retired = self.pools[lane].swap(fresh);
        // The retired arena is unmapped when its last lease drops.
        Ok(SwapReport { lane, leaked: retired.in_use() })
    }

    /// The start assertion (QA §4.12): every lane's current arena has a full
    /// free list before the `ActionCommand`. A lane that still has leased
    /// slabs (a leak, a preview lease that outlived its trial) gets a fresh
    /// arena; the old one lives on until its last lease drops.
    ///
    /// # Errors
    ///
    /// [`BufferError::NotIdle`] when a replacement arena cannot be built; the
    /// trial must not start.
    pub fn ensure_idle(&self) -> Result<Vec<SwapReport>, BufferError> {
        let mut swapped = Vec::new();
        for (lane, pool) in self.pools.iter().enumerate() {
            let in_use = pool.current().in_use();
            if in_use == 0 {
                continue;
            }
            let report = self
                .replace(lane)
                .map_err(|e| BufferError::NotIdle { lane, in_use, cause: e.to_string() })?;
            swapped.push(report);
        }
        Ok(swapped)
    }

    /// Trial end (QA §4.10 step 10, §4.12): wait up to `wait` for every lane
    /// to become idle (the encoder releases its in-flight slab, the preview
    /// slots were cleared at aligner exit), never resetting a free list. A
    /// lane that is still not idle gets a fresh arena. Returns the lanes that
    /// were swapped; normally none.
    ///
    /// # Errors
    ///
    /// As [`RigBuffers::ensure_idle`].
    pub fn end_trial(&self, wait: Duration) -> Result<Vec<SwapReport>, BufferError> {
        let deadline = Instant::now() + wait;
        while Instant::now() < deadline && self.pools.iter().any(|pool| !pool.current().is_idle()) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.ensure_idle()
    }
}

// ---------------------------------------------------------------------------
// The configure-time hook
// ---------------------------------------------------------------------------

/// What [`prefault`] does for each camera once a policy is installed.
#[derive(Debug, Clone)]
pub struct PrefaultPolicy {
    /// The frame rate the reservation is sized for.
    pub fps: f64,
    pub params: BufferParams,
    /// At most this many staged arenas are kept; the oldest is dropped first.
    pub max_staged: usize,
}

struct Staging {
    policy: Option<(PrefaultPolicy, Arc<dyn MemoryProbe>)>,
    staged: Vec<Arc<Arena>>,
    last_error: Option<BufferError>,
}

static STAGING: Mutex<Staging> =
    Mutex::new(Staging { policy: None, staged: Vec::new(), last_error: None });

/// Install (or, with `None`, remove) the process-wide policy for the
/// configure-time [`prefault`] hook. Without a policy the hook does nothing
/// and the engine builds its arenas itself ([`RigBuffers`]).
pub fn set_prefault_policy(policy: Option<(PrefaultPolicy, Arc<dyn MemoryProbe>)>) {
    let mut staging = STAGING.lock();
    staging.policy = policy;
    staging.staged.clear();
    staging.last_error = None;
}

/// Pre-fault the pixel memory a camera of this geometry will use, so that no
/// grab thread takes a page fault during a trial (plan §14.2 R9). `configure`
/// calls it once per camera after `init_camera`.
///
/// With a policy installed ([`set_prefault_policy`]) it builds one production
/// arena for the geometry, sized by [`production_slabs`] against the memory
/// that is available now, pre-faults it synchronously and stages it for
/// [`take_prefaulted`]. A failure is kept for [`take_prefault_error`]; the hook
/// itself cannot fail configure. Without a policy it does nothing.
pub fn prefault(geometry: &CameraGeometry) {
    let mut staging = STAGING.lock();
    let Some((policy, probe)) = staging.policy.clone() else {
        return;
    };
    let built = (|| {
        let budget = Budget::measure(probe.as_ref(), &policy.params)?;
        let slab_len = geometry.frame_len();
        let by_budget = budget.pixel / stride_of(slab_len).max(1);
        let slabs = production_slabs(&policy.params, policy.fps, by_budget).ok_or(
            BufferError::ReservationDoesNotFit {
                cameras: 1,
                needed_bytes: stride_of(slab_len),
                pixel_budget_bytes: budget.pixel,
            },
        )?;
        let arena = Arena::with_spec(&ArenaSpec::fixed(slab_len, slabs))?;
        let report = arena.prefault();
        tracing::debug!(
            bytes = report.bytes,
            seconds = report.duration.as_secs_f64(),
            "pixel arena pre-faulted"
        );
        Ok::<_, BufferError>(arena)
    })();
    match built {
        Ok(arena) => {
            if staging.staged.len() >= policy.max_staged.max(1) {
                staging.staged.remove(0);
            }
            staging.staged.push(arena);
        }
        Err(error) => {
            tracing::error!(%error, "pixel arena pre-fault failed");
            staging.last_error = Some(error);
        }
    }
}

/// Take a staged, idle arena whose slabs hold exactly one frame of `geometry`.
pub fn take_prefaulted(geometry: &CameraGeometry) -> Option<Arc<Arena>> {
    let mut staging = STAGING.lock();
    let at = staging
        .staged
        .iter()
        .position(|arena| arena.slab_len() == geometry.frame_len() && arena.is_idle())?;
    Some(staging.staged.remove(at))
}

/// The error of the last failed [`prefault`] call, if any, clearing it.
pub fn take_prefault_error() -> Option<BufferError> {
    STAGING.lock().last_error.take()
}

/// Drop every staged arena (reset, close, reconfigure).
pub fn discard_prefaulted() {
    STAGING.lock().staged.clear();
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use encoder::sink::RawPixelFormat;

    fn geometry(width: u32, height: u32) -> CameraGeometry {
        CameraGeometry { width, height, pixel_format: RawPixelFormat::BayerRG8 }
    }

    /// Arenas built at configure for the YAML rate serve the camera's own
    /// rate (30 requested, 29.08 delivered) but not a rate that needs a
    /// larger reservation, nor one whose lag cap they exceed.
    #[test]
    fn configure_sized_arenas_serve_nearby_rates_only() {
        let params = BufferParams::default();
        let at_30 = production_slabs(&params, 30.0, u64::MAX).unwrap();
        assert_eq!(at_30, 304);
        assert!(production_reusable(&params, at_30, 30.0));
        assert!(production_reusable(&params, at_30, 29.0793771616155));
        assert!(production_reusable(&params, at_30, 15.0));
        // 60 fps wants 604 slabs.
        assert!(!production_reusable(&params, at_30, 60.0));
        // At 5 fps the lag cap is ceil(0.9 * 60 * 5) = 270 slabs.
        assert!(!production_reusable(&params, at_30, 5.0));
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(!production_reusable(&params, at_30, bad), "{bad}");
        }
    }

    #[test]
    fn slabs_are_aligned_and_do_not_overlap() {
        // 100 is not a multiple of the slab alignment; 3 slabs fit one chunk.
        let arena = ArenaInner::new(100, 3).unwrap();
        let slabs: Vec<_> = (0..3).map(|_| arena.acquire().unwrap()).collect();
        assert!(arena.acquire().is_none());
        let mut addrs: Vec<usize> = slabs.iter().map(|(_, p)| p.as_ptr() as usize).collect();
        addrs.sort_unstable();
        assert!(addrs.iter().all(|a| a % SLAB_ALIGN == 0));
        assert!(addrs.windows(2).all(|w| w[1] - w[0] >= 100));
        for (idx, _) in slabs {
            assert_eq!(arena.ref_count(idx), 1);
            arena.release(idx);
            assert_eq!(arena.ref_count(idx), 0);
        }
        assert_eq!(arena.in_use(), 0);
    }

    #[test]
    fn a_fixed_arena_spans_several_chunks() {
        let capacity = CHUNK_SLABS * 2 + 5;
        let arena = Arena::new(64, capacity).unwrap();
        assert_eq!(arena.mapped_slabs(), capacity);
        assert_eq!(arena.capacity_bytes(), 64 * capacity as usize);
        let mut leases: Vec<SlabRef> = (0..capacity).map(|_| arena.try_acquire().unwrap()).collect();
        assert!(arena.try_acquire().is_none());
        assert_eq!((arena.in_use(), arena.lane_in_use(), arena.free_slabs()), (capacity, capacity, 0));
        // Every slab is its own memory, in whichever chunk it lives.
        for (n, lease) in leases.iter_mut().enumerate() {
            lease.as_mut_slice().unwrap().fill(n as u8);
        }
        for (n, lease) in leases.iter().enumerate() {
            assert!(lease.as_slice().iter().all(|&b| b == n as u8));
        }
        let mut indices: Vec<u32> = leases.iter().map(SlabRef::index).collect();
        indices.sort_unstable();
        assert!(indices.into_iter().eq(0..capacity));
        drop(leases);
        assert!(arena.is_idle());
        assert_eq!(arena.lane_in_use(), 0);
    }

    #[test]
    fn a_growing_arena_maps_chunks_on_demand_and_stops_at_capacity() {
        let capacity = CHUNK_SLABS + 10;
        let arena = Arena::with_spec(&ArenaSpec::growing(32, capacity)).unwrap();
        assert_eq!(arena.mapped_slabs(), CHUNK_SLABS);
        let first: Vec<SlabRef> = (0..CHUNK_SLABS).map(|_| arena.try_acquire().unwrap()).collect();
        assert_eq!(arena.mapped_slabs(), CHUNK_SLABS);
        // The free list is empty: the next acquire maps the second chunk.
        let more: Vec<SlabRef> = (0..10).map(|_| arena.try_acquire().unwrap()).collect();
        assert_eq!(arena.mapped_slabs(), capacity);
        assert!(arena.try_acquire().is_none());
        assert_eq!(arena.growth_refused(), 0);
        drop((first, more));
        assert!(arena.is_idle());
    }

    #[test]
    fn a_gate_refuses_growth_until_memory_returns() {
        let probe = Arc::new(FixedMemory::new(1 << 30));
        let gate: Arc<dyn GrowthGate> = Arc::new(HeadroomGate::new(probe.clone(), 1 << 20));
        let arena =
            Arena::with_spec(&ArenaSpec::growing(32, CHUNK_SLABS * 2).with_gate(gate)).unwrap();
        let held: Vec<SlabRef> = (0..CHUNK_SLABS).map(|_| arena.try_acquire().unwrap()).collect();
        // MemAvailable shrinks below the headroom mid-trial: growth is refused.
        probe.set_available(1 << 19);
        assert!(arena.try_acquire().is_none());
        assert_eq!((arena.growth_refused(), arena.mapped_slabs()), (1, CHUNK_SLABS));
        // A released slab is still handed out.
        drop(held);
        let again = arena.try_acquire().unwrap();
        assert_eq!(arena.mapped_slabs(), CHUNK_SLABS);
        drop(again);
        // Memory returns: the arena grows again.
        probe.set_available(1 << 30);
        let all: Vec<SlabRef> = (0..CHUNK_SLABS + 1).map(|_| arena.try_acquire().unwrap()).collect();
        assert_eq!(arena.mapped_slabs(), CHUNK_SLABS * 2);
        drop(all);
    }

    #[test]
    fn preview_leases_are_not_lane_owned() {
        let arena = Arena::new(16, 2).unwrap();
        let mut slab = arena.try_acquire().unwrap();
        slab.as_mut_slice().unwrap().fill(7);
        let preview = PreviewLease::new(&slab);
        assert_eq!((arena.in_use(), arena.lane_in_use()), (1, 1));
        // A previewed slab is read-only for the lane.
        assert!(slab.as_mut_slice().is_none());
        let index = slab.index();
        drop(slab);
        // Only the preview holds it: in use, but not lane-owned.
        assert_eq!((arena.in_use(), arena.lane_in_use()), (1, 0));
        assert_eq!(preview.index(), index);
        assert!(preview.as_slice().iter().all(|&b| b == 7));
        let second = preview.clone();
        drop(preview);
        assert_eq!(arena.in_use(), 1);
        drop(second);
        assert_eq!((arena.in_use(), arena.free_slabs()), (0, 2));
    }

    #[test]
    fn prefault_reports_bytes_and_keeps_contents() {
        let arena = Arena::new(4096, 8).unwrap();
        let mut slab = arena.try_acquire().unwrap();
        slab.as_mut_slice().unwrap().fill(0x5A);
        let report = arena.prefault();
        assert_eq!(report.bytes, 4096 * 8);
        assert_ne!(report.method, PrefaultMethod::Touch, "a leased arena is never touched");
        assert!(slab.as_slice().iter().all(|&b| b == 0x5A));
        drop(slab);
        let idle = arena.prefault();
        assert_ne!(idle.method, PrefaultMethod::Skipped);
    }

    #[test]
    fn mem_available_parsing() {
        let text = "MemTotal:       65544836 kB\nMemFree:  1 kB\nMemAvailable:   56581144 kB\n";
        assert_eq!(parse_mem_available(text), Some(56_581_144 * 1024));
        assert_eq!(parse_mem_available("MemAvailable: 12\n"), Some(12));
        assert_eq!(parse_mem_available("MemAvailable: x kB\n"), None);
        assert_eq!(parse_mem_available("MemFree: 1 kB\n"), None);
    }

    #[test]
    fn proc_probe_reads_injected_roots() {
        let dir = tempfile::tempdir().unwrap();
        let meminfo = dir.path().join("meminfo");
        std::fs::write(&meminfo, "MemAvailable:   1000 kB\n").unwrap();
        let probe = ProcMemory::with_roots(&meminfo, dir.path());
        // No cgroup files: no limit.
        assert_eq!(probe.read().unwrap().usable(), 1_024_000);
        std::fs::write(dir.path().join("memory.max"), "max\n").unwrap();
        std::fs::write(dir.path().join("memory.current"), "1000\n").unwrap();
        assert_eq!(probe.read().unwrap().usable(), 1_024_000);
        std::fs::write(dir.path().join("memory.max"), "501000\n").unwrap();
        let memory = probe.read().unwrap();
        assert_eq!((memory.cgroup_max, memory.cgroup_current), (Some(501_000), Some(1000)));
        assert_eq!(memory.usable(), 500_000);
        assert!(ProcMemory::with_roots(dir.path().join("missing"), dir.path()).read().is_err());
    }

    #[test]
    fn the_real_probe_works_on_this_host() {
        let memory = ProcMemory::new().read().expect("/proc/meminfo");
        assert!(memory.mem_available > 0);
    }

    #[test]
    fn budget_rule() {
        let params = BufferParams::default();
        let memory = MemorySnapshot {
            mem_available: 57_900_000_000,
            cgroup_max: None,
            cgroup_current: None,
        };
        let budget = Budget::from_snapshot(&memory, &params);
        assert_eq!(budget.total, 57_900_000_000 - (8 << 30));
        assert_eq!(budget.pixel, (budget.total as f64 * 0.75) as u64);
        // Below the headroom nothing is left.
        let poor = MemorySnapshot { mem_available: 1 << 30, cgroup_max: None, cgroup_current: None };
        assert_eq!(Budget::from_snapshot(&poor, &params), Budget { total: 0, pixel: 0 });
    }

    #[test]
    fn production_sizing_follows_the_reservation_and_its_caps() {
        let params = BufferParams::default();
        // QA §3.6: ceil(10 * 29.08) + 4 = 295 slabs.
        assert_eq!(production_slabs(&params, 29.08, 10_000), Some(295));
        // A short budget shrinks the reservation to the camera's share...
        assert_eq!(production_slabs(&params, 29.08, 120), Some(120));
        // ...down to ceil(1 * 29.08) + 4 = 34 slabs, below which the rig is refused.
        assert_eq!(production_slabs(&params, 29.08, 34), Some(34));
        assert_eq!(production_slabs(&params, 29.08, 33), None);
        // The lag cap ceil(0.9 * lag_max_s * fps) binds only for a long slack.
        let long = BufferParams { slack_seconds: 120.0, ..params };
        assert_eq!(production_slabs(&long, 29.08, 1_000_000), Some(1571));
        assert_eq!(production_slabs(&params, f64::NAN, 10_000), None);
        assert_eq!(parity_slabs(1000), 1004);
        assert_eq!(parity_slabs(u64::MAX), u32::MAX);
    }

    #[test]
    fn production_buffers_are_fixed_prefaulted_and_budgeted() {
        let params = BufferParams { headroom_bytes: 0, ..BufferParams::default() };
        let geometries = [geometry(64, 48), geometry(32, 32)];
        let probe = FixedMemory::new(1 << 30);
        let rig = RigBuffers::production(&geometries, 30.0, &params, &probe).unwrap();
        assert_eq!((rig.len(), rig.mode()), (2, BufferMode::Production));
        for (lane, geometry) in geometries.iter().enumerate() {
            let arena = rig.pool(lane).current();
            assert_eq!(arena.slab_len(), geometry.frame_len());
            assert_eq!((arena.capacity(), arena.mapped_slabs()), (304, 304));
        }
        let report = rig.prefault_report();
        assert_eq!(report.bytes, 304 * (64 * 48) + 304 * (32 * 32));
        assert_eq!(report.bytes, rig.mapped_bytes());
        assert!(rig.ensure_idle().unwrap().is_empty());

        // A budget that holds 200 slabs shrinks one camera's reservation of 304.
        let tight = FixedMemory::new((2 * 100 * 64 * 48) as u64 * 4 / 3 + 16);
        let rig = RigBuffers::production(&geometries[..1], 30.0, &params, &tight).unwrap();
        assert_eq!(rig.pool(0).current().capacity(), 200);
        let rig = RigBuffers::production(&[geometry(64, 48); 2], 30.0, &params, &tight).unwrap();
        assert_eq!(rig.pool(1).current().capacity(), 100);
    }

    #[test]
    fn configure_fails_cleanly_when_the_reservation_does_not_fit() {
        let params = BufferParams::default();
        // 12 cameras at 3 MP with 9 GiB available: 1 GiB of budget after the
        // headroom, 0.75 GiB of pixels, 21 slabs per camera; the floor is 34.
        let probe = FixedMemory::new(9 << 30);
        let geometries = [geometry(2048, 1536); 12];
        let before = mapped_bytes();
        let error = RigBuffers::production(&geometries, 29.08, &params, &probe).unwrap_err();
        match &error {
            BufferError::ReservationDoesNotFit { cameras, needed_bytes, pixel_budget_bytes } => {
                assert_eq!(*cameras, 12);
                assert_eq!(*needed_bytes, 12 * 34 * 2048 * 1536);
                assert_eq!(*pixel_budget_bytes, (1u64 << 30) * 3 / 4);
            }
            other => panic!("unexpected error {other:?}"),
        }
        assert!(error.to_string().starts_with("Not enough memory for the frame buffers of 12 camera(s)"));
        // Other tests of this binary map and unmap concurrently; this call
        // itself left nothing behind if the figure did not grow by a rig.
        assert!(mapped_bytes() < before + 34 * 2048 * 1536);
        assert_eq!(
            RigBuffers::production(&geometries, 0.0, &params, &probe).unwrap_err(),
            BufferError::BadFrameRate("0".into())
        );
    }

    #[test]
    fn a_parity_trial_above_the_budget_is_refused_at_start() {
        let params = BufferParams { headroom_bytes: 1 << 20, ..BufferParams::default() };
        let geometries = [geometry(128, 96); 2];
        // (1000 + 4) slabs of 12288 bytes for two cameras = 24.7 MB.
        let needed = 2 * 1004 * 128 * 96;
        let probe = Arc::new(FixedMemory::new(needed + (1 << 20) - 1));
        let error = RigBuffers::parity(&geometries, 1000, &params, probe.clone()).unwrap_err();
        assert_eq!(
            error,
            BufferError::ParityTrialTooLarge { max_frames: 1000, needed_bytes: needed, budget_bytes: needed - 1 }
        );
        probe.set_available(needed + (1 << 20));
        let rig = RigBuffers::parity(&geometries, 1000, &params, probe).unwrap();
        // Lazy: only the first chunk of each lane is mapped.
        let arena = rig.pool(0).current();
        assert_eq!((arena.capacity(), arena.mapped_slabs()), (1004, CHUNK_SLABS));
        assert_eq!(rig.prefault_report().bytes, 0);
    }

    #[test]
    fn a_lane_that_is_not_idle_gets_a_fresh_arena() {
        let rig = RigBuffers::from_specs(
            BufferMode::Production,
            vec![ArenaSpec::fixed(64, 4), ArenaSpec::fixed(64, 4)],
            true,
        )
        .unwrap();
        let stale = rig.pool(1).try_acquire().unwrap();
        let retired = Arc::downgrade(stale.arena());
        let swapped = rig.end_trial(Duration::from_millis(5)).unwrap();
        assert_eq!(swapped, [SwapReport { lane: 1, leaked: 1 }]);
        // The new arena is complete and idle; the old one lives on its lease.
        let current = rig.pool(1).current();
        assert!(!Arc::ptr_eq(&current, stale.arena()));
        assert_eq!((current.in_use(), current.free_slabs()), (0, 4));
        assert!(retired.upgrade().is_some());
        drop(stale);
        assert!(retired.upgrade().is_none(), "unmapped with its last lease");
        assert!(rig.ensure_idle().unwrap().is_empty());
    }
}
