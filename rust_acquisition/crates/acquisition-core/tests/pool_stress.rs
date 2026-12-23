//! T2, the stress part (WP22; queue architecture §6 row T2, without loom):
//! slabs acquired and released from grab, encoder and preview threads; growth
//! published while other threads acquire; an arena swap with a live preview
//! lease and a stale-lease read while the new arena's grab thread writes the
//! same slab index; a lease that outlives its trial and a reconfigure with a
//! new geometry.
//!
//! What each test would see if the arena were wrong:
//!
//! * a double release puts an index on the free list twice, so two leases of
//!   the same slab exist: the final "lease everything" finds a repeated index
//!   or more slabs than the capacity, and the writers' patterns mix;
//! * aliasing (a slab handed out while still referenced) changes bytes under
//!   a reader, which checks its slab before and after holding it;
//! * a stale lease resolving into the new arena reads the new writer's bytes.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use acquisition_core::buffers::{ArenaSpec, PreviewLease, RigBuffers, CHUNK_SLABS};
use acquisition_core::types::{Arena, BufferMode, LanePool, SlabRef};

/// Fill a slab with a pattern derived from `seq`; `check` recomputes it.
fn fill(bytes: &mut [u8], seq: u64) {
    let head = seq.to_le_bytes();
    for (n, byte) in bytes.iter_mut().enumerate() {
        *byte = head[n % 8] ^ (n / 8) as u8;
    }
}

fn seq_of(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn check(bytes: &[u8], seq: u64) -> bool {
    let head = seq.to_le_bytes();
    bytes.iter().enumerate().all(|(n, byte)| *byte == head[n % 8] ^ (n / 8) as u8)
}

/// Lease every slab of `arena` and check that they are `capacity` distinct
/// slabs with disjoint memory.
fn assert_free_list_intact(arena: &Arc<Arena>) {
    assert_eq!(arena.in_use(), 0, "every lease was returned");
    let mut all: Vec<SlabRef> = std::iter::from_fn(|| arena.try_acquire()).collect();
    assert_eq!(all.len(), arena.capacity() as usize, "the free list holds each slab exactly once");
    let indices: HashSet<u32> = all.iter().map(SlabRef::index).collect();
    assert_eq!(indices.len(), all.len(), "no index is on the free list twice");
    for slab in &mut all {
        let index = u64::from(slab.index());
        fill(slab.as_mut_slice().expect("sole owner"), index);
    }
    for slab in &all {
        assert!(check(slab.as_slice(), u64::from(slab.index())), "slabs do not overlap");
    }
    assert_eq!((arena.in_use(), arena.lane_in_use()), (arena.capacity(), arena.capacity()));
    drop(all);
    assert_eq!((arena.in_use(), arena.lane_in_use()), (0, 0));
}

#[test]
fn grab_encoder_and_preview_threads_share_slabs_without_aliasing() {
    const SLAB_LEN: usize = 1024;
    const SLABS: u32 = 24;
    const LANES: usize = 3;
    let run_for = Duration::from_millis(1500);

    let pools: Vec<Arc<LanePool>> =
        (0..LANES).map(|_| Arc::new(LanePool::new(Arena::new(SLAB_LEN, SLABS).unwrap()))).collect();
    let stop = Arc::new(AtomicBool::new(false));
    let produced = Arc::new(AtomicU64::new(0));
    let encoded = Arc::new(AtomicU64::new(0));
    let previewed = Arc::new(AtomicU64::new(0));
    let refused = Arc::new(AtomicU64::new(0));
    // One preview thread for all lanes, as in the engine.
    let (preview_tx, preview_rx) = crossbeam_channel::bounded::<(PreviewLease, u64)>(8);
    let mut threads = Vec::new();

    for (lane, pool) in pools.iter().enumerate() {
        let (lane_tx, lane_rx) = crossbeam_channel::bounded::<(SlabRef, u64)>(SLABS as usize);
        // The grab thread: acquire, fill, lease to the preview, push.
        threads.push(std::thread::spawn({
            let (pool, stop, produced, refused, preview_tx) =
                (Arc::clone(pool), Arc::clone(&stop), Arc::clone(&produced), Arc::clone(&refused), preview_tx.clone());
            move || {
                let mut seq = (lane as u64) << 48;
                while !stop.load(Ordering::Relaxed) {
                    let Some(mut slab) = pool.try_acquire() else {
                        refused.fetch_add(1, Ordering::Relaxed);
                        std::thread::yield_now();
                        continue;
                    };
                    seq += 1;
                    fill(slab.as_mut_slice().expect("a fresh lease has one owner"), seq);
                    if seq.is_multiple_of(3) {
                        let lease = PreviewLease::new(&slab);
                        assert!(slab.as_mut_slice().is_none(), "a leased slab is not writable");
                        // A full preview slot drops the lease, as a replaced slot does.
                        let _ = preview_tx.try_send((lease, seq));
                    }
                    lane_tx.send((slab, seq)).expect("the encoder outlives the grab thread");
                    produced.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
        // The encoder: check, sometimes hold a clone for a while, release.
        threads.push(std::thread::spawn({
            let encoded = Arc::clone(&encoded);
            move || {
                let mut last = 0;
                let mut in_flight: Option<(SlabRef, u64)> = None;
                for (slab, seq) in lane_rx {
                    assert!(seq > last, "frames arrive in order");
                    last = seq;
                    assert!(check(slab.as_slice(), seq), "lane {lane}: frame {seq} was overwritten in the lane");
                    if let Some((held, held_seq)) = in_flight.take() {
                        assert!(check(held.as_slice(), held_seq), "lane {lane}: in-flight frame {held_seq} changed");
                    }
                    if seq % 5 == 0 {
                        in_flight = Some((slab.clone(), seq));
                    }
                    drop(slab);
                    encoded.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }
    drop(preview_tx);
    // The preview: hold two frames, as its two slots do, and re-check the
    // older one when it is replaced.
    threads.push(std::thread::spawn({
        let previewed = Arc::clone(&previewed);
        move || {
            let mut slots: [Option<(PreviewLease, u64)>; 2] = [None, None];
            for (n, (lease, seq)) in preview_rx.into_iter().enumerate() {
                assert!(check(lease.as_slice(), seq), "preview frame {seq} is not what the grab thread wrote");
                if let Some((old, old_seq)) = slots[n % 2].replace((lease.clone(), seq)) {
                    assert!(check(old.as_slice(), old_seq), "preview frame {old_seq} changed while on screen");
                }
                drop(lease);
                previewed.fetch_add(1, Ordering::Relaxed);
                if n % 64 == 0 {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
    }));

    std::thread::sleep(run_for);
    stop.store(true, Ordering::Relaxed);
    for thread in threads {
        thread.join().expect("no thread saw a corrupted slab");
    }
    let (produced, encoded, previewed) =
        (produced.load(Ordering::Relaxed), encoded.load(Ordering::Relaxed), previewed.load(Ordering::Relaxed));
    println!(
        "pool_stress: {produced} frames through {LANES} lanes, {previewed} preview leases, {} acquisitions refused",
        refused.load(Ordering::Relaxed)
    );
    assert_eq!(produced, encoded);
    assert!(produced > 10_000 && previewed > 100, "the stress did run: {produced} frames, {previewed} leases");
    for pool in &pools {
        assert_free_list_intact(&pool.current());
    }
}

/// Growth publication: threads acquire while other threads make the arena
/// map new chunks. Every lease is a distinct, mapped, writable slab.
#[test]
fn growth_is_published_safely_to_concurrent_acquirers() {
    const SLAB_LEN: usize = 256;
    const THREADS: usize = 8;
    let capacity = CHUNK_SLABS * 6;
    for _ in 0..20 {
        let arena = Arena::with_spec(&ArenaSpec::growing(SLAB_LEN, capacity)).unwrap();
        assert_eq!(arena.mapped_slabs(), CHUNK_SLABS);
        let barrier = Arc::new(Barrier::new(THREADS));
        let workers: Vec<_> = (0..THREADS)
            .map(|worker| {
                let (arena, barrier) = (Arc::clone(&arena), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    barrier.wait();
                    let mut mine = Vec::new();
                    let mut mapped_before = 0;
                    while let Some(mut slab) = arena.try_acquire() {
                        let mapped = arena.mapped_slabs();
                        assert!(mapped >= mapped_before && mapped <= arena.capacity(), "mapped only grows");
                        assert!(slab.index() < mapped, "an index is published after its memory");
                        mapped_before = mapped;
                        let seq = ((worker as u64) << 32) | u64::from(slab.index());
                        fill(slab.as_mut_slice().expect("sole owner"), seq);
                        mine.push((slab, seq));
                    }
                    mine
                })
            })
            .collect();
        let all: Vec<(SlabRef, u64)> = workers.into_iter().flat_map(|w| w.join().unwrap()).collect();
        assert_eq!(all.len(), capacity as usize, "the arena grew to exactly its capacity");
        assert_eq!(arena.mapped_slabs(), capacity);
        assert_eq!(all.iter().map(|(slab, _)| slab.index()).collect::<HashSet<_>>().len(), all.len());
        for (slab, seq) in &all {
            assert!(check(slab.as_slice(), *seq), "slab {} was written by two threads", slab.index());
        }
        assert!(arena.try_acquire().is_none());
        assert_eq!(arena.growth_refused(), 0);
        drop(all);
        assert_free_list_intact(&arena);
    }
}

/// The swap of QA §4.12: a preview lease survives its trial, the lane gets a
/// fresh arena, and the new trial's grab thread writes the slab with the same
/// index while the stale lease is read.
#[test]
fn a_stale_preview_lease_never_resolves_into_the_new_arena() {
    const SLAB_LEN: usize = 4096;
    const SLABS: u32 = 4;
    let buffers =
        RigBuffers::from_specs(BufferMode::Production, vec![ArenaSpec::fixed(SLAB_LEN, SLABS)], false).unwrap();
    let pool = Arc::clone(buffers.pool(0));

    // Trial N: one frame is on screen when the trial ends.
    let old = pool.current();
    let mut slab = pool.try_acquire().unwrap();
    let index = slab.index();
    fill(slab.as_mut_slice().unwrap(), 0xAAAA_0001);
    let lease = PreviewLease::new(&slab);
    drop(slab);
    assert_eq!((old.in_use(), old.lane_in_use()), (1, 0));
    let old_weak = Arc::downgrade(&old);
    drop(old);

    // Trial N + 1 starts: the lane is not idle, so it gets a fresh arena.
    let swapped = buffers.ensure_idle().unwrap();
    assert_eq!(swapped.len(), 1);
    assert_eq!((swapped[0].lane, swapped[0].leaked), (0, 1));
    let fresh = pool.current();
    assert!(!Arc::ptr_eq(&fresh, lease.arena()), "the lease keeps its own arena");
    assert_eq!((fresh.in_use(), fresh.capacity()), (0, SLABS));
    assert!(buffers.ensure_idle().unwrap().is_empty(), "the fresh arena is idle");

    // The new grab thread cycles through every slab of the fresh arena,
    // the one with the stale lease's index included.
    let stop = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicU64::new(0));
    let writer = std::thread::spawn({
        let (pool, stop, hits) = (Arc::clone(&pool), Arc::clone(&stop), Arc::clone(&hits));
        move || {
            let mut seq = 0xBBBB_0000_0000u64;
            while !stop.load(Ordering::Relaxed) {
                let mut held: Vec<SlabRef> = std::iter::from_fn(|| pool.try_acquire()).collect();
                assert_eq!(held.len(), SLABS as usize);
                for slab in &mut held {
                    seq += 1;
                    fill(slab.as_mut_slice().unwrap(), seq);
                    if slab.index() == index {
                        hits.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let started = Instant::now();
    let mut reads = 0u64;
    while started.elapsed() < Duration::from_millis(300) || hits.load(Ordering::Relaxed) < 100 {
        assert!(check(lease.as_slice(), 0xAAAA_0001), "the stale lease read bytes of the new arena");
        assert_eq!(seq_of(lease.as_slice()), 0xAAAA_0001);
        reads += 1;
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
    assert!(reads > 100 && hits.load(Ordering::Relaxed) >= 100);

    // The old arena lives exactly as long as its last reference.
    let second = lease.clone();
    drop(lease);
    assert!(old_weak.upgrade().is_some(), "a clone of the lease still holds the old arena");
    assert_eq!(old_weak.upgrade().unwrap().in_use(), 1);
    assert_eq!(second.index(), index);
    drop(second);
    assert!(old_weak.upgrade().is_none(), "the old arena is freed when its last lease drops");
    assert_free_list_intact(&fresh);
}

/// A slab released after a swap returns to its own arena, on whichever
/// thread drops it, and never to the lane's current one.
#[test]
fn a_slab_returns_to_its_own_arena_after_a_swap() {
    let pool = Arc::new(LanePool::new(Arena::new(512, 8).unwrap()));
    let old = pool.current();
    let leaked: Vec<SlabRef> = (0..5).map(|_| pool.try_acquire().unwrap()).collect();
    let retired = pool.swap(Arena::new(512, 8).unwrap());
    assert!(Arc::ptr_eq(&retired, &old));
    drop(retired);
    let fresh = pool.current();
    let in_fresh: Vec<SlabRef> = (0..3).map(|_| pool.try_acquire().unwrap()).collect();
    assert_eq!((old.in_use(), fresh.in_use()), (5, 3));

    std::thread::spawn(move || drop(leaked)).join().unwrap();
    assert_eq!((old.in_use(), fresh.in_use()), (0, 3), "the old slabs went back to the old arena");
    drop(in_fresh);
    assert_free_list_intact(&fresh);
    assert_free_list_intact(&old);
    let weak = Arc::downgrade(&old);
    drop(old);
    assert!(weak.upgrade().is_none());
}

/// A preview lease outlives its trial and its whole rig: the rig is
/// reconfigured with another geometry while the frame is still on screen.
#[test]
fn a_lease_outlives_a_reconfigure_with_a_new_geometry() {
    let small = RigBuffers::from_specs(
        BufferMode::Production,
        vec![ArenaSpec::fixed(1000, 6), ArenaSpec::fixed(1000, 6)],
        true,
    )
    .unwrap();
    assert_eq!(small.prefault_report().bytes, small.mapped_bytes());
    let mut slab = small.pool(1).try_acquire().unwrap();
    fill(slab.as_mut_slice().unwrap(), 77);
    let lease = PreviewLease::new(&slab);
    drop(slab);
    let old_weak = Arc::downgrade(&small.pool(1).current());
    let idle_weak = Arc::downgrade(&small.pool(0).current());

    // Reconfigure: the old rig goes away, a rig with larger frames comes.
    drop(small);
    assert!(idle_weak.upgrade().is_none(), "an idle arena is freed with its rig");
    assert!(old_weak.upgrade().is_some(), "the leased arena is kept by its lease");
    let large = RigBuffers::from_specs(
        BufferMode::Production,
        vec![ArenaSpec::fixed(5000, 6), ArenaSpec::fixed(5000, 6)],
        true,
    )
    .unwrap();
    let mut held: Vec<SlabRef> = Vec::new();
    for lane in 0..2 {
        while let Some(mut slab) = large.pool(lane).try_acquire() {
            assert_eq!(slab.len(), 5000);
            fill(slab.as_mut_slice().unwrap(), 1_000_000 + held.len() as u64);
            held.push(slab);
        }
    }
    assert_eq!(held.len(), 12);
    // The stale lease still is the old frame, at the old size.
    assert_eq!(lease.as_slice().len(), 1000);
    assert!(check(lease.as_slice(), 77));
    assert_eq!(lease.arena().slab_len(), 1000);
    for (n, slab) in held.iter().enumerate() {
        assert!(check(slab.as_slice(), 1_000_000 + n as u64));
    }
    drop(lease);
    assert!(old_weak.upgrade().is_none(), "freed exactly when the last lease dropped");
    drop(held);
    assert!(large.ensure_idle().unwrap().is_empty());
}

/// The end-of-trial wait: a lane whose encoder releases its in-flight slab
/// in time keeps its arena; a lane that stays leased is swapped.
#[test]
fn end_trial_waits_for_the_encoder_and_swaps_only_what_stays_leased() {
    let buffers = RigBuffers::from_specs(
        BufferMode::Production,
        vec![ArenaSpec::fixed(256, 4), ArenaSpec::fixed(256, 4)],
        false,
    )
    .unwrap();
    let (first, second) = (buffers.pool(0).current(), buffers.pool(1).current());
    let in_flight = buffers.pool(0).try_acquire().unwrap();
    let encoder = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        drop(in_flight);
    });
    let started = Instant::now();
    assert!(buffers.end_trial(Duration::from_secs(5)).unwrap().is_empty());
    assert!(started.elapsed() >= Duration::from_millis(25) && started.elapsed() < Duration::from_secs(4));
    encoder.join().unwrap();
    assert!(Arc::ptr_eq(&buffers.pool(0).current(), &first), "no swap, no free-list reset");

    let stuck = buffers.pool(1).try_acquire().unwrap();
    let swapped = buffers.end_trial(Duration::from_millis(20)).unwrap();
    assert_eq!(swapped.iter().map(|s| (s.lane, s.leaked)).collect::<Vec<_>>(), [(1, 1)]);
    assert!(Arc::ptr_eq(&buffers.pool(0).current(), &first));
    assert!(!Arc::ptr_eq(&buffers.pool(1).current(), &second));
    assert_eq!(buffers.pool(1).current().in_use(), 0);
    drop(stuck);
    assert_eq!(second.in_use(), 0);
}
