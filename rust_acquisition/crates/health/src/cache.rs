//! The TTL cache behind the `/health*` routes (`_get_health_report`,
//! `fa:616-651`).
//!
//! The camera check can take seconds, so the GUI's polling is served from a
//! report that is at most `cache_ttl_s` old. The cache lock is held for the
//! whole computation: concurrent callers wait for the one check in flight
//! and then share its result instead of starting their own.
//!
//! The entry's age is measured from the moment its computation **started**
//! (Python stores the `time.monotonic()` taken before the check), on a
//! monotonic clock that tests can replace.

use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;

use crate::config::HealthConfig;
use crate::models::HealthCheckReport;
use crate::run::{request_for, run_health_check, HealthContext, HealthError, HealthSources};

/// A monotonic clock in seconds (`time.monotonic()`).
pub type MonotonicClock = dyn Fn() -> f64 + Send + Sync;

struct Entry {
    report: Arc<HealthCheckReport>,
    /// Clock reading taken before the report was computed.
    started_at: f64,
}

/// The health report cache.
pub struct HealthCache {
    entry: Mutex<Option<Entry>>,
    clock: Box<MonotonicClock>,
}

impl Default for HealthCache {
    fn default() -> Self {
        Self::new()
    }
}

impl HealthCache {
    /// An empty cache on the process's monotonic clock.
    pub fn new() -> Self {
        let origin = Instant::now();
        Self::with_clock(Box::new(move || origin.elapsed().as_secs_f64()))
    }

    /// An empty cache on the given clock.
    pub fn with_clock(clock: Box<MonotonicClock>) -> Self {
        Self { entry: Mutex::new(None), clock }
    }

    /// Return the cached report if it is younger than `ttl_s` and
    /// `force_refresh` is false; otherwise run `compute`, store its report
    /// and return it.
    ///
    /// The lock is held while `compute` runs, so callers arriving meanwhile
    /// block and are then served the fresh entry (unless they force a
    /// refresh themselves). When `compute` fails the previous entry is kept
    /// and the error is returned to this caller only.
    pub fn get_or_compute<E>(
        &self,
        ttl_s: f64,
        force_refresh: bool,
        compute: impl FnOnce() -> Result<HealthCheckReport, E>,
    ) -> Result<Arc<HealthCheckReport>, E> {
        let mut entry = self.entry.lock();
        let now = (self.clock)();
        if !force_refresh {
            if let Some(cached) = entry.as_ref() {
                if now - cached.started_at < ttl_s {
                    return Ok(cached.report.clone());
                }
            }
        }
        let report = Arc::new(compute()?);
        *entry = Some(Entry { report: report.clone(), started_at: now });
        Ok(report)
    }

    /// The stored report, whatever its age. Waits for a computation in
    /// flight.
    pub fn peek(&self) -> Option<Arc<HealthCheckReport>> {
        self.entry.lock().as_ref().map(|e| e.report.clone())
    }

    /// Drop the stored report.
    pub fn clear(&self) {
        *self.entry.lock() = None;
    }
}

/// `_get_health_report(force_refresh)`: the cached report, or a fresh
/// [`run_health_check`] for the server's current state.
///
/// The state is read after the lock is taken, so a caller that waited for
/// another check does not act on a stale status. Blocking: call it from a
/// blocking-capable thread, never from an async task.
pub fn get_health_report(
    cache: &HealthCache,
    config: &HealthConfig,
    context: &dyn HealthContext,
    sources: &HealthSources,
    force_refresh: bool,
) -> Result<Arc<HealthCheckReport>, HealthError> {
    cache.get_or_compute(config.cache_ttl_s, force_refresh, || {
        run_health_check(config, &request_for(context), sources)
    })
}
