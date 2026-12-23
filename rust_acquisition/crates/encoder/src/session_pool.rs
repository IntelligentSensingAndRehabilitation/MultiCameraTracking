//! NVENC session accounting (plan §6.4 "Session lifetime").
//!
//! The number of NVENC sessions a process may hold is the per-host value
//! `encoder.nvenc_session_budget`. It leaves room for other NVENC users on the
//! node, so the process **never takes more than the budget, even if more
//! sessions would open**. The [`SessionPool`] enforces that: every NVENC
//! encoder context holds a [`SessionPermit`] for as long as it exists, from
//! configure until reset, close or the next configure. A context that is freed
//! and reopened between trials (an encoder without `AV_CODEC_CAP_ENCODER_FLUSH`)
//! keeps its permit across the reopen, so the budget cannot be lost to another
//! lane in between.
//!
//! The pool is pure bookkeeping: it has no FFmpeg or GPU dependency and exists
//! in the default build, which is how the budget rule is unit-tested without
//! NVENC (pending EXT-4).
//!
//! # Leaked sessions
//!
//! [`SessionPermit::leak`] gives up a permit without returning its session to
//! the pool, for a session whose encoder context could not be closed. The
//! usable budget is then `budget - leaked` until the process restarts, and
//! [`SessionPool::leaked`] feeds
//! [`NvencCapacity::leaked_sessions`](crate::capacity::NvencCapacity) at the
//! next configure. The first pass never leaks by itself: wedge detection and
//! GPU quarantine are deferred (plan §14.3, X4), and this is their extension
//! point.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use parking_lot::Mutex;

/// Why a session permit was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolError {
    /// The budget is used up.
    BudgetExhausted {
        /// `encoder.nvenc_session_budget`.
        budget: u32,
        /// Sessions currently held by this process.
        held: u32,
        /// Sessions lost to an earlier failure.
        leaked: u32,
    },
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExhausted { budget, held, leaked } => write!(
                f,
                "NVENC session budget exhausted: budget {budget}, {held} held, {leaked} leaked"
            ),
        }
    }
}

impl std::error::Error for PoolError {}

#[derive(Debug, Default)]
struct PoolState {
    /// Sessions held per GPU index.
    held: BTreeMap<u32, u32>,
    leaked: u32,
}

impl PoolState {
    fn held_total(&self) -> u32 {
        self.held.values().sum()
    }
}

#[derive(Debug)]
struct PoolInner {
    budget: u32,
    state: Mutex<PoolState>,
}

/// The process-wide NVENC session budget. Cheap to clone; clones share the
/// same accounting.
#[derive(Debug, Clone)]
pub struct SessionPool {
    inner: Arc<PoolInner>,
}

impl SessionPool {
    /// A pool that hands out at most `budget` permits at a time. A budget of 0
    /// (a host without NVENC) refuses every request.
    pub fn new(budget: u32) -> Self {
        Self { inner: Arc::new(PoolInner { budget, state: Mutex::new(PoolState::default()) }) }
    }

    /// `encoder.nvenc_session_budget`.
    pub fn budget(&self) -> u32 {
        self.inner.budget
    }

    /// Sessions currently held.
    pub fn held(&self) -> u32 {
        self.inner.state.lock().held_total()
    }

    /// Sessions currently held on one GPU.
    pub fn held_on(&self, gpu: u32) -> u32 {
        self.inner.state.lock().held.get(&gpu).copied().unwrap_or(0)
    }

    /// Sessions lost to an earlier failure and not reclaimed.
    pub fn leaked(&self) -> u32 {
        self.inner.state.lock().leaked
    }

    /// Sessions that can still be acquired: `budget - leaked - held`.
    pub fn available(&self) -> u32 {
        let state = self.inner.state.lock();
        self.inner.budget.saturating_sub(state.leaked).saturating_sub(state.held_total())
    }

    /// Take one session on `gpu`. The permit returns it when dropped.
    pub fn acquire(&self, gpu: u32) -> Result<SessionPermit, PoolError> {
        let mut state = self.inner.state.lock();
        let held = state.held_total();
        if held + state.leaked >= self.inner.budget {
            return Err(PoolError::BudgetExhausted {
                budget: self.inner.budget,
                held,
                leaked: state.leaked,
            });
        }
        *state.held.entry(gpu).or_insert(0) += 1;
        Ok(SessionPermit { pool: self.clone(), gpu, released: false })
    }

    fn release(&self, gpu: u32, leaked: bool) {
        let mut state = self.inner.state.lock();
        if let Some(count) = state.held.get_mut(&gpu) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.held.remove(&gpu);
            }
        }
        if leaked {
            state.leaked += 1;
        }
    }
}

/// The right to hold one NVENC session on one GPU. Dropping it returns the
/// session to the pool, so drop it **after** the encoder context is closed.
#[derive(Debug)]
pub struct SessionPermit {
    pool: SessionPool,
    gpu: u32,
    released: bool,
}

impl SessionPermit {
    /// The GPU index this session is on.
    pub fn gpu(&self) -> u32 {
        self.gpu
    }

    /// Give the permit up without returning its session: the encoder context
    /// could not be closed, so the driver may still count the session.
    pub fn leak(mut self) {
        self.released = true;
        self.pool.release(self.gpu, true);
    }
}

impl Drop for SessionPermit {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.pool.release(self.gpu, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_more_than_the_budget() {
        let pool = SessionPool::new(3);
        assert_eq!((pool.budget(), pool.held(), pool.available()), (3, 0, 3));
        let a = pool.acquire(0).unwrap();
        let b = pool.acquire(1).unwrap();
        let c = pool.acquire(0).unwrap();
        assert_eq!((a.gpu(), b.gpu(), c.gpu()), (0, 1, 0));
        assert_eq!((pool.held(), pool.held_on(0), pool.held_on(1), pool.available()), (3, 2, 1, 0));
        let err = pool.acquire(1).unwrap_err();
        assert_eq!(err, PoolError::BudgetExhausted { budget: 3, held: 3, leaked: 0 });
        assert_eq!(
            err.to_string(),
            "NVENC session budget exhausted: budget 3, 3 held, 0 leaked"
        );
        // Dropping a permit returns its session.
        drop(b);
        assert_eq!((pool.held(), pool.held_on(1), pool.available()), (2, 0, 1));
        let d = pool.acquire(1).unwrap();
        assert_eq!(pool.available(), 0);
        drop((a, c, d));
        assert_eq!((pool.held(), pool.available()), (0, 3));
    }

    #[test]
    fn budget_zero_refuses_everything() {
        let pool = SessionPool::new(0);
        assert!(pool.acquire(0).is_err());
        assert_eq!(pool.available(), 0);
    }

    #[test]
    fn a_leaked_session_stays_charged() {
        let pool = SessionPool::new(2);
        let a = pool.acquire(0).unwrap();
        a.leak();
        assert_eq!((pool.held(), pool.leaked(), pool.available()), (0, 1, 1));
        let _b = pool.acquire(0).unwrap();
        assert_eq!(
            pool.acquire(1).unwrap_err(),
            PoolError::BudgetExhausted { budget: 2, held: 1, leaked: 1 }
        );
    }

    #[test]
    fn clones_share_the_accounting_across_threads() {
        let pool = SessionPool::new(8);
        let permits: Vec<SessionPermit> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..16u32)
                .map(|i| {
                    let pool = pool.clone();
                    scope.spawn(move || pool.acquire(i % 2).ok())
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(permits.len(), 8, "16 lanes compete for a budget of 8");
        assert_eq!((pool.held(), pool.available()), (8, 0));
        drop(permits);
        assert_eq!(pool.held(), 0);
    }
}
