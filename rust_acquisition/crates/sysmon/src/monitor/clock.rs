//! The two things the monitor loop asks of time: `time.monotonic()` for the
//! snapshot's `wall_clock`, and `Event.wait(interval)` for the cadence. Both
//! are injected so that the 10 s cadence and the goldens run without sleeping.

use std::time::Duration;

use parking_lot::{Condvar, Mutex};

/// `threading.Event`: the monitor's stop flag.
#[derive(Debug, Default)]
pub struct StopEvent {
    set: Mutex<bool>,
    changed: Condvar,
}

impl StopEvent {
    /// A cleared event.
    pub fn new() -> Self {
        Self::default()
    }

    /// `Event.set()`: wakes every waiter.
    pub fn set(&self) {
        *self.set.lock() = true;
        self.changed.notify_all();
    }

    /// `Event.clear()`.
    pub fn clear(&self) {
        *self.set.lock() = false;
    }

    /// `Event.is_set()`.
    pub fn is_set(&self) -> bool {
        *self.set.lock()
    }

    /// `Event.wait(timeout)` on real time: returns `true` as soon as the event
    /// is set, `false` when `timeout` elapses first. `None` waits for ever.
    pub fn wait(&self, timeout: Option<Duration>) -> bool {
        let mut set = self.set.lock();
        match timeout {
            None => {
                while !*set {
                    self.changed.wait(&mut set);
                }
            }
            Some(timeout) => {
                // `wait_while_for` re-checks the flag after spurious wakeups
                // and keeps one deadline across them.
                let _ = self.changed.wait_while_for(&mut set, |set| !*set, timeout);
            }
        }
        *set
    }
}

/// The time source of a monitor.
pub trait MonitorClock: Send + Sync {
    /// `time.monotonic()`: **absolute** `CLOCK_MONOTONIC` seconds. It becomes
    /// the snapshot's `wall_clock` unchanged, so it must not be rebased to the
    /// start of the process or of the trial (plan §7.9).
    fn monotonic(&self) -> f64;

    /// `stop.wait(timeout_s)`: blocks until the event is set (returns `true`)
    /// or `timeout_s` seconds of this clock have passed (returns `false`).
    fn wait(&self, stop: &StopEvent, timeout_s: f64) -> bool;
}

/// `_PyTime_AsSecondsDouble`: how CPython turns the nanosecond reading of
/// `CLOCK_MONOTONIC` into the float `time.monotonic()` returns. Whole seconds
/// are converted exactly; anything else is `float(ns) / 1e9`.
pub fn monotonic_seconds(reading: Duration) -> f64 {
    if reading.subsec_nanos() == 0 {
        reading.as_secs() as f64
    } else {
        reading.as_nanos() as f64 / 1e9
    }
}

/// A [`MonitorClock`] on real time whose monotonic reading comes from a
/// closure.
///
/// The crate reads no clock itself: the engine owns the process's time source
/// (`acquisition_core::Clock`, which depends on this crate and so cannot be
/// named here) and passes it in:
///
/// ```ignore
/// let clock = HostClock::new(move || engine_clock.monotonic());
/// ```
pub struct HostClock<F> {
    read_monotonic: F,
}

impl<F> HostClock<F>
where
    F: Fn() -> Duration + Send + Sync,
{
    /// `read_monotonic` must return `CLOCK_MONOTONIC` since the kernel's epoch.
    pub fn new(read_monotonic: F) -> Self {
        Self { read_monotonic }
    }
}

impl<F> MonitorClock for HostClock<F>
where
    F: Fn() -> Duration + Send + Sync,
{
    fn monotonic(&self) -> f64 {
        monotonic_seconds((self.read_monotonic)())
    }

    fn wait(&self, stop: &StopEvent, timeout_s: f64) -> bool {
        // Python: a negative timeout returns at once; one too large for the
        // platform would raise, which a fixed 10 s interval never does - wait
        // without a deadline instead.
        if timeout_s.is_nan() || timeout_s <= 0.0 {
            return stop.is_set();
        }
        stop.wait(Duration::try_from_secs_f64(timeout_s).ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_conversion_matches_cpython() {
        // time.monotonic() for these CLOCK_MONOTONIC readings (CPython 3.10:
        // `float(ns) / 1e9`, or the exact integer for whole seconds).
        assert_eq!(
            monotonic_seconds(Duration::new(5123, 456_789_000)),
            5123.456789
        );
        assert_eq!(monotonic_seconds(Duration::new(0, 1)), 1e-9);
        // 2**53 + 1 seconds: exact integer division first, then one rounding.
        assert_eq!(
            monotonic_seconds(Duration::new(9_007_199_254_740_993, 0)),
            9_007_199_254_740_992.0
        );
        // 104 days of uptime exceeds 2**53 ns: float(ns) rounds before the division.
        let ns: u128 = 9_007_199_254_740_993;
        let reading = Duration::new((ns / 1_000_000_000) as u64, (ns % 1_000_000_000) as u32);
        assert_eq!(monotonic_seconds(reading), 9_007_199_254_740_992.0 / 1e9);
    }

    #[test]
    fn stop_event_wait() {
        let stop = StopEvent::new();
        assert!(!stop.wait(Some(Duration::from_millis(1))));
        stop.set();
        assert!(stop.wait(None));
        assert!(stop.wait(Some(Duration::from_secs(3600))));
        stop.clear();
        assert!(!stop.is_set());
    }

    #[test]
    fn host_clock_wait_returns_on_stop() {
        let clock = HostClock::new(|| Duration::new(7, 500_000_000));
        assert_eq!(clock.monotonic(), 7.5);
        let stop = StopEvent::new();
        assert!(!clock.wait(&stop, 0.001));
        assert!(!clock.wait(&stop, -1.0));
        stop.set();
        assert!(clock.wait(&stop, 1e30));
    }
}
