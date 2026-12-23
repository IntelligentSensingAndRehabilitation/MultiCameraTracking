//! Thread placement (WP26; queue architecture §4.2).
//!
//! # First pass (plan §14.2 X8): thread names and nice levels only
//!
//! | Thread | Name | Nice |
//! |---|---|---|
//! | grab | `grab-{serial}` | −5 ([`crate::grab::GRAB_NICE`]; needs `CAP_SYS_NICE`, else unchanged) |
//! | encode | `enc-{serial}` | +5 ([`crate::lane::ENC_NICE`]) |
//! | mux | `mux-{serial}` | 0 (`encoder::mux_stage`) |
//!
//! Names are set where each thread is spawned; [`set_current_thread_nice`] is
//! the one place that changes a priority. Everything degrades gracefully: a
//! refused change leaves the thread as it was and is only reported to the
//! caller.
//!
//! # Deferred (extension point)
//!
//! cpusets (rx / enc / ctl), re-pinning the SDK's stream threads found by
//! diffing `/proc/self/task`, the NET_RX placement log and the IRQ
//! prerequisites (D23) are not built. They belong in this module, behind a
//! `Placement` value computed at configure and applied by the same spawn
//! sites that call [`set_current_thread_nice`] today; no caller needs to
//! change shape for it.

/// Set the nice value of the calling thread. Best effort: returns `false`
/// when the kernel refuses (lowering a nice value needs `CAP_SYS_NICE`), in
/// which case the thread keeps its priority.
pub fn set_current_thread_nice(nice: i32) -> bool {
    // SAFETY: `setpriority` with `PRIO_PROCESS` and id 0 changes the nice
    // value of the calling thread on Linux and has no memory effects.
    unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) == 0 }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn raising_the_nice_value_needs_no_privilege() {
        std::thread::spawn(|| {
            assert!(set_current_thread_nice(7));
            // SAFETY: reads the calling thread's nice value; no memory effects.
            let nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t) };
            assert_eq!(nice, 7);
        })
        .join()
        .unwrap();
    }
}
