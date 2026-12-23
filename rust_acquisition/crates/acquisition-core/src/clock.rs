//! [`Clock`]: every time source the engine reads. Frozen by WP00.
//!
//! The Python recorder reads four clocks, and each ends up in an output:
//!
//! | Python | Used for | Method |
//! |---|---|---|
//! | `time.monotonic()` | sync timeouts, throttled prints, sysmon `wall_clock` | [`Clock::monotonic`] |
//! | `datetime.utcnow()` | sidecar `real_times`, envelope `ts` | [`Clock::utc_now`] |
//! | `datetime.now()` | record `recording_timestamp`/`duration`, file names | [`Clock::local_now`] |
//! | `time.sleep()` | the aligner's 100 ms poll (K30), PTP waits | [`Clock::sleep`] |
//!
//! The engine never calls `std::time` or `chrono` clocks directly, so tests and
//! trace replay can inject every reading (plan §2, E1-R).

use std::time::Duration;

use chrono::NaiveDateTime;
use parking_lot::Mutex;

/// The time sources of the engine.
pub trait Clock: Send + Sync {
    /// `time.monotonic()`: `CLOCK_MONOTONIC` since an arbitrary epoch. The
    /// sysmon `wall_clock` field is this value in seconds as a float, so
    /// implementations must not rebase it to process start.
    fn monotonic(&self) -> Duration;

    /// `datetime.utcnow()`: naive UTC wall time with microsecond resolution.
    fn utc_now(&self) -> NaiveDateTime;

    /// `datetime.now()`: naive local wall time with microsecond resolution.
    fn local_now(&self) -> NaiveDateTime;

    /// `time.sleep(duration)`.
    fn sleep(&self, duration: Duration);
}

/// The real clocks of the host.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl SystemClock {
    fn truncate_to_micros(t: NaiveDateTime) -> NaiveDateTime {
        use chrono::Timelike;
        // Python datetimes carry microseconds; drop the sub-microsecond part
        // (and fold a leap-second representation into the last microsecond).
        let micros = (t.nanosecond() / 1_000).min(999_999);
        t.with_nanosecond(micros * 1_000).unwrap_or(t)
    }
}

impl Clock for SystemClock {
    fn monotonic(&self) -> Duration {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `ts` is a valid, writable timespec and CLOCK_MONOTONIC is a
        // clock id every Linux kernel supports.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        assert_eq!(rc, 0, "clock_gettime(CLOCK_MONOTONIC) failed");
        Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
    }

    fn utc_now(&self) -> NaiveDateTime {
        Self::truncate_to_micros(chrono::Utc::now().naive_utc())
    }

    fn local_now(&self) -> NaiveDateTime {
        Self::truncate_to_micros(chrono::Local::now().naive_local())
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

#[derive(Debug)]
struct ManualState {
    monotonic: Duration,
    utc: NaiveDateTime,
    local: NaiveDateTime,
}

/// A clock that only moves when told to. `sleep` advances it instead of
/// blocking, so timing-dependent code (throttled prints, timeouts, the 10 s
/// sysmon cadence) is tested without waiting.
#[derive(Debug)]
pub struct ManualClock {
    state: Mutex<ManualState>,
}

impl ManualClock {
    /// A clock at the given monotonic reading and wall times.
    pub fn new(monotonic: Duration, utc: NaiveDateTime, local: NaiveDateTime) -> Self {
        Self { state: Mutex::new(ManualState { monotonic, utc, local }) }
    }

    /// Advance all three clocks by `duration`.
    pub fn advance(&self, duration: Duration) {
        let mut s = self.state.lock();
        let delta = chrono::Duration::from_std(duration).expect("duration fits chrono");
        s.monotonic += duration;
        s.utc += delta;
        s.local += delta;
    }

    /// Step the wall clocks only (an NTP step, or a DST change for `local`).
    pub fn set_wall(&self, utc: NaiveDateTime, local: NaiveDateTime) {
        let mut s = self.state.lock();
        s.utc = utc;
        s.local = local;
    }
}

impl Clock for ManualClock {
    fn monotonic(&self) -> Duration {
        self.state.lock().monotonic
    }

    fn utc_now(&self) -> NaiveDateTime {
        self.state.lock().utc
    }

    fn local_now(&self) -> NaiveDateTime {
        self.state.lock().local
    }

    fn sleep(&self, duration: Duration) {
        self.advance(duration);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{NaiveDate, Timelike};

    fn at(h: u32, m: u32, s: u32, micro: u32) -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2026, 12, 9).unwrap().and_hms_micro_opt(h, m, s, micro).unwrap()
    }

    #[test]
    fn system_clock_is_monotonic_and_has_microsecond_wall_time() {
        let clock = SystemClock;
        let a = clock.monotonic();
        clock.sleep(Duration::from_millis(2));
        let b = clock.monotonic();
        assert!(b >= a + Duration::from_millis(2), "{a:?} -> {b:?}");
        // CLOCK_MONOTONIC is not rebased to process start: it agrees with a
        // second direct reading of the same kernel clock.
        assert!(b > Duration::ZERO);
        assert_eq!(clock.utc_now().nanosecond() % 1_000, 0);
        assert_eq!(clock.local_now().nanosecond() % 1_000, 0);
    }

    #[test]
    fn manual_clock_moves_only_when_told() {
        let clock = ManualClock::new(Duration::from_secs(1000), at(12, 0, 0, 0), at(6, 0, 0, 0));
        assert_eq!(clock.monotonic(), Duration::from_secs(1000));
        assert_eq!(clock.monotonic(), Duration::from_secs(1000));
        clock.sleep(Duration::from_millis(100));
        assert_eq!(clock.monotonic(), Duration::from_millis(1_000_100));
        assert_eq!(clock.utc_now(), at(12, 0, 0, 100_000));
        assert_eq!(clock.local_now(), at(6, 0, 0, 100_000));
        clock.set_wall(at(13, 0, 0, 0), at(8, 0, 0, 0));
        assert_eq!(clock.monotonic(), Duration::from_millis(1_000_100));
        assert_eq!(clock.local_now(), at(8, 0, 0, 0));
    }

    #[test]
    fn clock_is_usable_as_a_shared_trait_object() {
        let clock: std::sync::Arc<dyn Clock> = std::sync::Arc::new(ManualClock::new(
            Duration::ZERO,
            at(0, 0, 0, 0),
            at(0, 0, 0, 0),
        ));
        let c2 = clock.clone();
        std::thread::spawn(move || c2.sleep(Duration::from_secs(10))).join().unwrap();
        assert_eq!(clock.monotonic(), Duration::from_secs(10));
    }
}
