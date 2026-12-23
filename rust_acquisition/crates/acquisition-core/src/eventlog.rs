//! Append-only event logs shared between the threads of a trial (WP22).
//!
//! Python keeps `frame_skip_events` and `ptp_jump_events` as plain lists inside
//! the shared `config_metadata` dict: grab threads and the aligner append to
//! them while the JSON writer serializes them, live, into every sidecar file
//! (K8). [`EventLog`] is that list.
//!
//! # First pass: a mutex and a vector (plan §14.2 X7)
//!
//! The log is a `parking_lot::Mutex<Vec<_>>`. Three rules keep the lock out of
//! the grab thread's way:
//!
//! * An append holds the lock for one slot write. Capacity is reserved up
//!   front ([`EventLog::with_capacity`]), so an append does not allocate until
//!   the reservation is used up.
//! * A reader never serializes under the lock. It copies the entries it has
//!   not seen ([`EventLog::copy_since`]) and works on its own copy.
//! * A copy is cut into batches of [`COPY_BATCH`] entries, and the lock is
//!   handed to a waiting appender between batches, so the time an appender can
//!   wait does not grow with the length of the log (test T9b).
//!
//! # Slots
//!
//! Several grab threads append to one `frame_skip_events` list, so the position
//! of an entry is an interleaving-dependent observation: the grab loop asks
//! [`crate::sched::Sched::skip_event`] for the slot and stores its entry there
//! ([`EventLog::store`]). Live, slots are handed out in order, but two threads
//! can store them out of order; under trace replay the slots come from the
//! recorded run. The log therefore accepts stores in any order and
//! **publishes** the longest filled prefix: [`EventLog::len`] and
//! [`EventLog::copy_since`] never show a hole. Entries below the published
//! length never change.
//!
//! # Extension point (deferred, QA §4.3)
//!
//! The later pass replaces the representation by pre-allocated chunks with an
//! atomically published length, so readers take no lock at all. The API here
//! (`store`, `append`, `len`, `copy_since`) is the one that version keeps.

use parking_lot::{Mutex, MutexGuard};

/// How many entries one lock hold of [`EventLog::copy_since`] copies.
pub const COPY_BATCH: usize = 256;

/// The reservation of a log made with [`EventLog::new`].
pub const DEFAULT_CAPACITY: usize = 1024;

/// Why [`EventLog::store`] refused an entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreError {
    /// The slot already holds an entry. Slots are handed out once, so this is
    /// a broken caller or a broken trace; the stored entry is kept.
    Occupied { slot: u64 },
    /// The slot is beyond what the log can address on this platform.
    OutOfRange { slot: u64 },
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Occupied { slot } => write!(f, "event log slot {slot} is already filled"),
            Self::OutOfRange { slot } => write!(f, "event log slot {slot} is out of range"),
        }
    }
}

impl std::error::Error for StoreError {}

#[derive(Debug)]
struct Inner<T> {
    slots: Vec<Option<T>>,
    /// Length of the filled prefix: every slot below it is `Some`.
    published: usize,
}

impl<T> Inner<T> {
    fn advance(&mut self) {
        while self.slots.get(self.published).is_some_and(Option::is_some) {
            self.published += 1;
        }
    }
}

/// An append-only list of events with slot-addressed stores. See the module
/// documentation.
#[derive(Debug)]
pub struct EventLog<T> {
    inner: Mutex<Inner<T>>,
}

impl<T> EventLog<T> {
    /// An empty log with room for [`DEFAULT_CAPACITY`] entries.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }

    /// An empty log that can take `capacity` entries without allocating.
    pub fn with_capacity(capacity: usize) -> Self {
        Self { inner: Mutex::new(Inner { slots: Vec::with_capacity(capacity), published: 0 }) }
    }

    /// Store `event` at `slot` (the value [`crate::sched::Sched::skip_event`]
    /// returned). Slots may arrive in any order; the entry becomes visible to
    /// readers once every lower slot is filled.
    ///
    /// # Errors
    ///
    /// [`StoreError::Occupied`] if the slot was already filled; the log is
    /// unchanged.
    pub fn store(&self, slot: u64, event: T) -> Result<(), StoreError> {
        let index = usize::try_from(slot).map_err(|_| StoreError::OutOfRange { slot })?;
        if index == usize::MAX {
            return Err(StoreError::OutOfRange { slot });
        }
        let mut inner = self.inner.lock();
        if index >= inner.slots.len() {
            inner.slots.resize_with(index + 1, || None);
        }
        if inner.slots[index].is_some() {
            return Err(StoreError::Occupied { slot });
        }
        inner.slots[index] = Some(event);
        inner.advance();
        Ok(())
    }

    /// Append `event` after the last stored slot and return its slot: Python's
    /// `list.append` for a log with one appender (the aligner's
    /// `ptp_jump_events`).
    pub fn append(&self, event: T) -> u64 {
        let mut inner = self.inner.lock();
        let slot = inner.slots.len();
        inner.slots.push(Some(event));
        inner.advance();
        slot as u64
    }

    /// The published length: Python's `len(list)` as a reader sees it.
    pub fn len(&self) -> usize {
        self.inner.lock().published
    }

    /// `true` while nothing is published.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Entries stored above a hole, not yet visible to readers.
    pub fn unpublished(&self) -> usize {
        let inner = self.inner.lock();
        inner.slots[inner.published..].iter().filter(|slot| slot.is_some()).count()
    }

    /// Make room for `additional` more entries, so that the next appends do
    /// not allocate. Called off the grab threads (trial start).
    pub fn reserve(&self, additional: usize) {
        self.inner.lock().slots.reserve(additional);
    }

    /// Forget every entry and keep the allocation. Called at trial start,
    /// before any appender exists.
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.slots.clear();
        inner.published = 0;
    }
}

impl<T: Clone> EventLog<T> {
    /// Append to `out` the published entries from index `start` on, and return
    /// how many were copied. The end is fixed when the call starts; entries
    /// published while it runs are left for the next call.
    ///
    /// The copy is made in batches of [`COPY_BATCH`] with the lock handed over
    /// between batches, so a concurrent appender waits for one batch at most.
    pub fn copy_since(&self, start: usize, out: &mut Vec<T>) -> usize {
        let mut guard = self.inner.lock();
        let end = guard.published;
        if start >= end {
            return 0;
        }
        // Allocate outside the lock.
        if out.capacity() - out.len() < end - start {
            MutexGuard::unlocked(&mut guard, || out.reserve(end - start));
        }
        let mut at = start;
        loop {
            let stop = end.min(at + COPY_BATCH);
            // Published slots are always `Some`.
            out.extend(guard.slots[at..stop].iter().flatten().cloned());
            at = stop;
            if at >= end {
                break;
            }
            // Give a waiting appender the lock before the next batch.
            MutexGuard::bump(&mut guard);
        }
        end - start
    }

    /// A copy of every published entry.
    pub fn snapshot(&self) -> Vec<T> {
        let mut out = Vec::new();
        self.copy_since(0, &mut out);
        out
    }
}

impl<T> Default for EventLog<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn append_and_copy_since() {
        let log = EventLog::with_capacity(4);
        assert!(log.is_empty());
        assert_eq!(log.append(10), 0);
        assert_eq!(log.append(11), 1);
        assert_eq!(log.len(), 2);
        let mut seen = Vec::new();
        assert_eq!(log.copy_since(0, &mut seen), 2);
        assert_eq!(log.append(12), 2);
        // Only what the reader has not seen.
        assert_eq!(log.copy_since(seen.len(), &mut seen), 1);
        assert_eq!(seen, [10, 11, 12]);
        assert_eq!(log.copy_since(seen.len(), &mut seen), 0);
        assert_eq!(log.copy_since(99, &mut seen), 0);
        assert_eq!(log.snapshot(), [10, 11, 12]);
    }

    #[test]
    fn out_of_order_stores_publish_only_the_filled_prefix() {
        let log = EventLog::new();
        log.store(2, 'c').unwrap();
        log.store(1, 'b').unwrap();
        // Slot 0 is still missing: nothing is visible.
        assert_eq!((log.len(), log.unpublished()), (0, 2));
        assert!(log.snapshot().is_empty());
        log.store(0, 'a').unwrap();
        assert_eq!((log.len(), log.unpublished()), (3, 0));
        assert_eq!(log.snapshot(), ['a', 'b', 'c']);
        // A slot is filled once.
        assert_eq!(log.store(1, 'x'), Err(StoreError::Occupied { slot: 1 }));
        assert_eq!(log.snapshot(), ['a', 'b', 'c']);
        // `append` continues after the highest stored slot.
        log.store(5, 'f').unwrap();
        assert_eq!(log.append('g'), 6);
        assert_eq!(log.len(), 3);
    }

    #[test]
    fn clear_keeps_the_reservation() {
        let log = EventLog::with_capacity(8);
        for i in 0..8 {
            log.append(i);
        }
        let capacity = log.inner.lock().slots.capacity();
        log.clear();
        assert!(log.is_empty());
        assert_eq!(log.inner.lock().slots.capacity(), capacity);
        assert_eq!(log.append(7), 0);
        log.reserve(100);
        assert!(log.inner.lock().slots.capacity() >= 101);
    }

    #[test]
    fn a_copy_spanning_several_batches_is_complete_and_ordered() {
        let n = COPY_BATCH * 3 + 17;
        let log = EventLog::with_capacity(n);
        for i in 0..n {
            log.append(i);
        }
        let mut out = vec![usize::MAX];
        assert_eq!(log.copy_since(5, &mut out), n - 5);
        assert_eq!(out[0], usize::MAX);
        assert!(out[1..].iter().copied().eq(5..n));
    }

    #[test]
    fn concurrent_slot_stores_from_many_threads() {
        // Slots are handed out by a shared counter, as `Sched::skip_event`
        // does, and stored by whichever thread gets there first.
        use std::sync::atomic::{AtomicU64, Ordering};
        const THREADS: u64 = 8;
        const PER_THREAD: u64 = 5_000;
        let log = Arc::new(EventLog::with_capacity((THREADS * PER_THREAD) as usize));
        let next = Arc::new(AtomicU64::new(0));
        let workers: Vec<_> = (0..THREADS)
            .map(|t| {
                let (log, next) = (Arc::clone(&log), Arc::clone(&next));
                std::thread::spawn(move || {
                    for i in 0..PER_THREAD {
                        let slot = next.fetch_add(1, Ordering::SeqCst);
                        log.store(slot, (slot, t, i)).unwrap();
                    }
                })
            })
            .collect();
        // A reader that follows the log while it grows sees a gap-free prefix.
        let mut seen: Vec<(u64, u64, u64)> = Vec::new();
        while seen.len() < (THREADS * PER_THREAD) as usize {
            log.copy_since(seen.len(), &mut seen);
            std::thread::yield_now();
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(log.unpublished(), 0);
        assert!(seen.iter().enumerate().all(|(i, (slot, _, _))| *slot == i as u64));
        // Each thread's own entries are in its program order.
        for t in 0..THREADS {
            let mine: Vec<u64> = seen.iter().filter(|e| e.1 == t).map(|e| e.2).collect();
            assert!(mine.iter().copied().eq(0..PER_THREAD));
        }
    }
}
