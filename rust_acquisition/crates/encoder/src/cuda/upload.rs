//! Paced, chunked host-to-GPU uploads of an NVENC lane's frames.
//!
//! # Why
//!
//! On the acquisition host the camera NIC (10GbE, PCIe 3.0 x2 behind the
//! chipset) has an on-chip receive buffer of ~200 µs of camera traffic. A GPU
//! that DMA-reads a whole 4.7 MB NV12 frame from host memory in one burst
//! holds the memory path long enough for that buffer to overflow, and the NIC
//! drops packets (`rx_dropped`). libavcodec's NVENC path for software frames
//! does exactly that: it copies the frame into an NVENC input buffer in
//! system memory and the encoder reads it in one go. Measured with 8 streams
//! of 2048×1536 NV12 at 30 fps next to an 8-camera recording: whole-frame
//! copies 5,000-12,000 drops; 64 KiB chunks back to back 825; 64 KiB chunks
//! spread evenly over the frame period 71.
//!
//! So NVENC lanes encode from CUDA device frames, and the frame is put there
//! by this module: copied in chunks of [`UploadSettings::chunk_bytes`],
//! spaced evenly over [`UploadSettings::pace_fraction`] of the frame period.
//!
//! # Design: one uploader thread per lane
//!
//! Each NVENC lane owns one [`PacedUploader`] with its own thread and its own
//! CUDA stream. The pinned staging memory has two slots. The lane's encode
//! thread converts frame N into the free slot,
//! [`start`](PacedUploader::start)s its upload and returns to its feeder at
//! once; the worker thread issues the chunks at their scheduled times. When
//! frame N+1 arrives the lane converts it into the other slot (overlapping
//! the tail of upload N), then [`finish`](PacedUploader::finish)es upload N
//! and sends frame N to the encoder. Upload N was paced over 80 % of a frame
//! period starting after CSC(N), and `finish` comes after CSC(N+1), so in real
//! time it is done by then. So pacing adds exactly one frame of latency and
//! never limits throughput: if `finish` comes while upload N is still pacing
//! (a backlog in the lane ring), it tells the worker to *rush*, i.e. to issue
//! the remaining chunks back to back, and the lane continues at full speed.
//! At most one upload per lane is ever in flight, so nothing queues up.
//!
//! The alternative, one uploader per GPU that interleaves the chunks of all
//! its lanes, would bound the GPU's burst to one chunk at any instant, but it
//! couples the lanes: a lane that rushes, fails or is reconfigured changes
//! the schedule of the others, and lane lifetimes (open at configure, close
//! at reset, spill to the CPU) would have to be reference-counted per GPU.
//! Per-lane pacing keeps each lane self-contained (the existing lane
//! contract: a lane never blocks its feeder and never depends on another
//! lane), and it is what was measured: the 71-drop result above came from
//! eight independent streams, each pacing its own 64 KiB chunks. Four lanes
//! per GPU each issuing one 64 KiB chunk every ~370 µs keep the GPU's host
//! reads to short, sparse bursts either way.
//!
//! The copy itself is abstracted as a [`CopyEngine`] (real: a CUDA stream
//! with pinned staging memory, see `crate::ffi::hw`), so the scheduling is
//! tested here without a GPU.

use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// Default chunk size of the paced upload.
pub const DEFAULT_CHUNK_BYTES: usize = 64 * 1024;
/// Default fraction of the frame period over which a frame is uploaded.
pub const DEFAULT_PACE_FRACTION: f64 = 0.8;
/// Smallest accepted non-zero chunk size; below it the per-call overhead of
/// the driver dominates.
pub const MIN_CHUNK_BYTES: usize = 4096;

/// How a frame is uploaded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UploadSettings {
    /// Bytes per copy. `0` copies each region in one piece (used for A/B
    /// runs; at the sink level `0` selects libavcodec's own upload instead).
    pub chunk_bytes: usize,
    /// The chunks of a frame are spread evenly over this fraction of the
    /// frame period. `0` issues them back to back (unpaced).
    pub pace_fraction: f64,
}

impl Default for UploadSettings {
    fn default() -> Self {
        Self { chunk_bytes: DEFAULT_CHUNK_BYTES, pace_fraction: DEFAULT_PACE_FRACTION }
    }
}

/// One contiguous piece of a frame: `len` bytes at `offset` in the staging
/// slot go to device address `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    /// Device address.
    pub dst: u64,
    /// Offset in the staging buffer.
    pub offset: usize,
    /// Length in bytes.
    pub len: usize,
}

/// What performs the copies: a staging buffer and asynchronous copies out of
/// it. Implementations must be usable from the uploader thread while the lane
/// thread holds them too (only the uploader copies).
pub trait CopyEngine: Send + Sync {
    /// The staging buffer the lane writes frames into: pointer and length.
    /// The uploader uses it as two slots of half the length each.
    fn staging(&self) -> (*mut u8, usize);

    /// Enqueue a copy of `len` bytes from `src` (inside the staging buffer)
    /// to device address `dst`.
    ///
    /// # Safety
    ///
    /// `src..src+len` lies inside [`CopyEngine::staging`] and
    /// `dst..dst+len` is device memory that stays valid until
    /// [`CopyEngine::finish`] returned.
    unsafe fn copy(&self, dst: u64, src: *const u8, len: usize) -> Result<(), String>;

    /// Wait until every copy enqueued so far has completed.
    fn finish(&self) -> Result<(), String>;
}

/// Counters over the life of an uploader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UploadStats {
    /// Frames uploaded.
    pub uploads: u64,
    /// Copies issued.
    pub chunks: u64,
    /// Bytes copied.
    pub bytes: u64,
    /// Uploads that were still pacing when the next frame needed the
    /// uploader and were finished at full speed.
    pub rushed: u64,
    /// Longest time from `start` to the end of an upload.
    pub max_upload: Duration,
}

struct Job {
    regions: Vec<Region>,
    budget: Duration,
}

struct Outcome {
    chunks: u64,
    bytes: u64,
    rushed: bool,
    elapsed: Duration,
}

#[derive(Default)]
struct State {
    job: Option<Job>,
    /// Finish the current job without further pacing.
    rush: bool,
    done: Option<Result<Outcome, String>>,
    stop: bool,
}

struct Shared {
    state: Mutex<State>,
    to_worker: Condvar,
    to_lane: Condvar,
}

/// The per-lane uploader; see the module documentation.
pub struct PacedUploader {
    settings: UploadSettings,
    shared: Arc<Shared>,
    engine: Arc<dyn CopyEngine>,
    worker: Option<JoinHandle<()>>,
    busy: bool,
    /// The staging slot (0 or 1) the lane may write: never the one in flight.
    free_slot: usize,
    stats: UploadStats,
}

impl PacedUploader {
    /// Start the uploader thread `name` over `engine`. The engine's staging
    /// buffer is used as two equal slots (see the module documentation).
    pub fn new(name: String, engine: Arc<dyn CopyEngine>, settings: UploadSettings) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            to_worker: Condvar::new(),
            to_lane: Condvar::new(),
        });
        let worker = {
            let (shared, engine) = (Arc::clone(&shared), Arc::clone(&engine));
            std::thread::Builder::new().name(name).spawn(move || worker_main(&shared, engine.as_ref(), settings))?
        };
        Ok(Self {
            settings,
            shared,
            engine,
            worker: Some(worker),
            busy: false,
            free_slot: 0,
            stats: UploadStats::default(),
        })
    }

    /// The settings the uploader was created with.
    pub fn settings(&self) -> UploadSettings {
        self.settings
    }

    fn slot_len(&self) -> usize {
        self.engine.staging().1 / 2
    }

    /// The free staging slot, for the next frame. It may be written while an
    /// upload is in flight (that upload reads the other slot); the next
    /// [`start`](PacedUploader::start) uploads it.
    pub fn staging_mut(&mut self) -> &mut [u8] {
        let (ptr, _) = self.engine.staging();
        let len = self.slot_len();
        // SAFETY: the free slot lies inside the staging buffer, the worker
        // only reads the slot in flight, and `&mut self` keeps the lane from
        // starting an upload of this slot while the slice lives.
        unsafe { std::slice::from_raw_parts_mut(ptr.add(self.free_slot * len), len) }
    }

    /// `true` while an upload is in flight.
    pub fn busy(&self) -> bool {
        self.busy
    }

    /// Start uploading `regions` of the free staging slot (offsets relative
    /// to the slot), paced over `pace_fraction × period`. At most one upload
    /// is in flight: the previous one must have been
    /// [`finish`](PacedUploader::finish)ed.
    ///
    /// # Safety
    ///
    /// Every region lies inside a slot, and its device memory stays valid
    /// until `finish` returned.
    pub unsafe fn start(&mut self, mut regions: Vec<Region>, period: Duration) {
        assert!(!self.busy, "an upload is already in flight");
        let slot_len = self.slot_len();
        debug_assert!(regions.iter().all(|r| r.offset + r.len <= slot_len), "region outside the slot");
        for region in &mut regions {
            region.offset += self.free_slot * slot_len;
        }
        let budget = period.mul_f64(self.settings.pace_fraction.clamp(0.0, 1.0));
        let mut state = self.shared.state.lock();
        state.job = Some(Job { regions, budget });
        state.rush = false;
        state.done = None;
        drop(state);
        self.shared.to_worker.notify_one();
        self.busy = true;
        self.free_slot ^= 1;
    }

    /// Wait for the upload in flight, rushing it if it is still pacing.
    /// Returns at once if there is none.
    ///
    /// # Errors
    ///
    /// The copy error of the upload.
    pub fn finish(&mut self) -> Result<(), String> {
        if !self.busy {
            return Ok(());
        }
        let mut state = self.shared.state.lock();
        if state.done.is_none() {
            state.rush = true;
            self.shared.to_worker.notify_one();
            while state.done.is_none() {
                self.shared.to_lane.wait(&mut state);
            }
        }
        let done = state.done.take().expect("checked above");
        drop(state);
        self.busy = false;
        let outcome = done?;
        self.stats.uploads += 1;
        self.stats.chunks += outcome.chunks;
        self.stats.bytes += outcome.bytes;
        self.stats.rushed += u64::from(outcome.rushed);
        self.stats.max_upload = self.stats.max_upload.max(outcome.elapsed);
        Ok(())
    }

    /// Counters so far.
    pub fn stats(&self) -> UploadStats {
        self.stats
    }
}

impl Drop for PacedUploader {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            state.stop = true;
            state.rush = true;
        }
        self.shared.to_worker.notify_one();
        if let Some(worker) = self.worker.take() {
            // The worker completes (rushes) a job in flight before it exits,
            // so no copy into freed memory can still be pending.
            let _ = worker.join();
        }
    }
}

fn worker_main(shared: &Shared, engine: &dyn CopyEngine, settings: UploadSettings) {
    // Wake-ups between chunks are ~370 µs apart at 30 fps; the default 50 µs
    // timer slack would skew them. Best effort.
    // SAFETY: changes this thread's timer slack only.
    unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1000 as libc::c_ulong, 0, 0, 0) };
    loop {
        let job = {
            let mut state = shared.state.lock();
            loop {
                if let Some(job) = state.job.take() {
                    break job;
                }
                if state.stop {
                    return;
                }
                shared.to_worker.wait(&mut state);
            }
        };
        let outcome = run(shared, engine, settings, &job);
        shared.state.lock().done = Some(outcome);
        shared.to_lane.notify_one();
    }
}

fn run(shared: &Shared, engine: &dyn CopyEngine, settings: UploadSettings, job: &Job) -> Result<Outcome, String> {
    let started = Instant::now();
    let chunk = if settings.chunk_bytes == 0 { usize::MAX } else { settings.chunk_bytes };
    let total: usize = job.regions.iter().map(|r| r.len.div_ceil(chunk)).sum();
    let paced = !job.budget.is_zero() && total > 1;
    let (staging, _) = engine.staging();
    let (mut index, mut bytes, mut rushed) = (0usize, 0u64, false);
    for region in &job.regions {
        let mut done = 0;
        while done < region.len {
            if paced && !rushed {
                // Chunk i goes out at start + budget * i / n: the last one at
                // (n-1)/n of the budget, so the frame is complete in time.
                let target = started + job.budget.mul_f64(index as f64 / total as f64);
                let mut state = shared.state.lock();
                while !state.rush && Instant::now() < target {
                    shared.to_worker.wait_until(&mut state, target);
                }
                rushed = state.rush;
            }
            let len = (region.len - done).min(chunk);
            // SAFETY: `start`'s contract: the region lies in the staging
            // buffer and its device memory is valid until `finish`.
            unsafe { engine.copy(region.dst + done as u64, staging.add(region.offset + done), len)? };
            done += len;
            bytes += len as u64;
            index += 1;
        }
    }
    engine.finish()?;
    Ok(Outcome { chunks: index as u64, bytes, rushed, elapsed: started.elapsed() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records each copy and performs it into a host "device" buffer.
    struct FakeEngine {
        staging: Mutex<Vec<u8>>,
        device: Mutex<Vec<u8>>,
        copies: Mutex<Vec<(Instant, u64, usize)>>,
        fail_at: Option<usize>,
    }

    impl FakeEngine {
        /// A staging buffer of two `len`-byte slots and a `len`-byte "device".
        fn new(len: usize, fail_at: Option<usize>) -> Arc<Self> {
            Arc::new(Self {
                staging: Mutex::new(vec![0; 2 * len]),
                device: Mutex::new(vec![0; len]),
                copies: Mutex::new(Vec::new()),
                fail_at,
            })
        }
    }

    impl CopyEngine for FakeEngine {
        fn staging(&self) -> (*mut u8, usize) {
            let mut staging = self.staging.lock();
            (staging.as_mut_ptr(), staging.len())
        }

        unsafe fn copy(&self, dst: u64, src: *const u8, len: usize) -> Result<(), String> {
            let mut copies = self.copies.lock();
            if Some(copies.len()) == self.fail_at {
                return Err("injected copy failure".to_owned());
            }
            copies.push((Instant::now(), dst, len));
            // SAFETY: the test's regions lie inside both buffers.
            let source = unsafe { std::slice::from_raw_parts(src, len) };
            self.device.lock()[dst as usize..dst as usize + len].copy_from_slice(source);
            Ok(())
        }

        fn finish(&self) -> Result<(), String> {
            Ok(())
        }
    }

    fn uploader(engine: &Arc<FakeEngine>, chunk_bytes: usize, pace_fraction: f64) -> PacedUploader {
        let settings = UploadSettings { chunk_bytes, pace_fraction };
        PacedUploader::new("upl-test".into(), Arc::clone(engine) as Arc<dyn CopyEngine>, settings).unwrap()
    }

    fn fill(up: &mut PacedUploader, seed: u8) {
        for (i, b) in up.staging_mut().iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(seed);
        }
    }

    /// Two regions (as Y and UV planes), the second at a different device
    /// offset than its staging offset.
    fn regions() -> Vec<Region> {
        vec![Region { dst: 0, offset: 0, len: 10_000 }, Region { dst: 12_000, offset: 10_000, len: 5_000 }]
    }

    #[test]
    fn chunks_cover_the_regions_exactly_and_are_spread_over_the_budget() {
        let engine = FakeEngine::new(17_000, None);
        let mut up = uploader(&engine, 1024, 0.5);
        fill(&mut up, 7);
        let started = Instant::now();
        // SAFETY: the regions lie inside both fake buffers.
        unsafe { up.start(regions(), Duration::from_millis(100)) };
        assert!(up.busy());
        // The next frame goes into the other slot while this one uploads.
        fill(&mut up, 99);
        // Let the paced upload run its course (budget 50 ms).
        std::thread::sleep(Duration::from_millis(80));
        up.finish().unwrap();
        let copies = engine.copies.lock().clone();
        // ceil(10000/1024) + ceil(5000/1024) chunks.
        assert_eq!(copies.len(), 10 + 5);
        assert!(copies.iter().all(|&(_, _, len)| len <= 1024));
        let staging = engine.staging.lock().clone();
        let device = engine.device.lock().clone();
        // Slot 0 was uploaded, untouched by the write into slot 1.
        assert_eq!(device[..10_000], staging[..10_000]);
        assert_eq!(device[12_000..17_000], staging[10_000..15_000]);
        assert_ne!(staging[..17_000], staging[17_000..]);
        // The last chunk is scheduled at 14/15 of 50 ms.
        let last = copies.last().unwrap().0 - started;
        assert!(last >= Duration::from_millis(44), "last chunk at {last:?}");
        let first = copies[0].0 - started;
        assert!(first < Duration::from_millis(10), "first chunk at {first:?}");
        let stats = up.stats();
        assert_eq!((stats.uploads, stats.chunks, stats.bytes, stats.rushed), (1, 15, 15_000, 0));
    }

    #[test]
    fn finish_rushes_an_upload_that_is_still_pacing() {
        let engine = FakeEngine::new(17_000, None);
        let mut up = uploader(&engine, 1024, 1.0);
        fill(&mut up, 1);
        let started = Instant::now();
        // SAFETY: as above.
        unsafe { up.start(regions(), Duration::from_secs(10)) };
        std::thread::sleep(Duration::from_millis(5));
        up.finish().unwrap();
        assert!(started.elapsed() < Duration::from_secs(1), "a rushed upload does not wait for its pace");
        assert_eq!(engine.copies.lock().len(), 15);
        assert_eq!(up.stats().rushed, 1);
        // The next frame uploads normally.
        fill(&mut up, 2);
        // SAFETY: as above.
        unsafe { up.start(regions(), Duration::from_millis(1)) };
        std::thread::sleep(Duration::from_millis(20));
        up.finish().unwrap();
        // From the second slot.
        assert_eq!(engine.device.lock()[..10_000], engine.staging.lock()[17_000..27_000]);
        assert_eq!((up.stats().uploads, up.stats().rushed), (2, 1));
    }

    #[test]
    fn unpaced_and_unchunked_uploads() {
        // pace 0: back to back.
        let engine = FakeEngine::new(17_000, None);
        let mut up = uploader(&engine, 4096, 0.0);
        let started = Instant::now();
        // SAFETY: as above.
        unsafe { up.start(regions(), Duration::from_secs(10)) };
        up.finish().unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!((engine.copies.lock().len(), up.stats().rushed), (3 + 2, 0));
        // chunk 0: one copy per region.
        let engine = FakeEngine::new(17_000, None);
        let mut up = uploader(&engine, 0, 0.8);
        // SAFETY: as above.
        unsafe { up.start(regions(), Duration::from_millis(30)) };
        up.finish().unwrap();
        let lens: Vec<usize> = engine.copies.lock().iter().map(|c| c.2).collect();
        assert_eq!(lens, [10_000, 5_000]);
    }

    #[test]
    fn a_copy_error_is_reported_by_finish_and_the_uploader_recovers() {
        let engine = FakeEngine::new(17_000, Some(3));
        let mut up = uploader(&engine, 1024, 0.0);
        // SAFETY: as above.
        unsafe { up.start(regions(), Duration::from_millis(30)) };
        assert!(up.finish().unwrap_err().contains("injected"));
        assert!(!up.busy());
        assert_eq!(up.finish(), Ok(()), "nothing in flight");
    }

    #[test]
    fn dropping_a_busy_uploader_completes_the_copy_and_joins() {
        let engine = FakeEngine::new(17_000, None);
        let mut up = uploader(&engine, 1024, 1.0);
        let started = Instant::now();
        // SAFETY: as above.
        unsafe { up.start(regions(), Duration::from_secs(60)) };
        drop(up);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(engine.copies.lock().len(), 15, "the job in flight was completed");
    }
}
