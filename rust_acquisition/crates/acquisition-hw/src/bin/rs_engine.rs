//! `rs_engine`: command-line driver of the Rust engine on real cameras, used
//! by the hardware harness (plan §8 L-D, WP60). `rs_engine --help` lists the
//! commands.
//!
//! Everything after `main` is `acquisition_hw::runner`, which is generic over
//! the backend and tested on `ScriptedSpin`. This file only supplies what a
//! test cannot: the linked SDK (feature `link-spinnaker`) and the SIGINT /
//! SIGTERM flag.
//!
//! Without the `link-spinnaker` build feature only `plan`, `--dry-run`,
//! `encode-tap` and `--help` work: the binary then contains no path to the
//! SDK.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use acquisition_hw::runner::{self, Host, Opener};
use acquisition_hw::spin_real::System;

/// Set by SIGINT / SIGTERM / SIGHUP; read by the runner's stop watch.
static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_signal: libc::c_int) {
    // Async-signal-safe: one atomic store.
    STOP.store(true, Ordering::Release);
}

/// SIGINT, SIGTERM and SIGHUP (a closed terminal) all mean "stop": the flag
/// stays set, so the runner's level-triggered stop watch forwards it to
/// whatever trial is active or starts later. `SA_RESTART` keeps the engine's
/// blocking calls from failing with `EINTR`.
fn install_signal_handlers() {
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: the action is zero-initialised and then given a handler
        // that only stores to an atomic (async-signal-safe) and an empty
        // mask; `sigaction` copies it before returning.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            if libc::sigaction(signal, &action, std::ptr::null_mut()) != 0 {
                eprintln!("rs_engine: cannot install the handler of signal {signal}");
            }
        }
    }
}

#[cfg(feature = "link-spinnaker")]
fn opener() -> Option<Opener<System>> {
    Some(Arc::new(acquisition_hw::spin_real::open))
}

#[cfg(not(feature = "link-spinnaker"))]
fn opener() -> Option<Opener<System>> {
    None
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // From the first instruction on, a signal is a stop request: the runner
    // restores and releases the cameras itself (the harness never sends
    // SIGKILL).
    install_signal_handlers();
    let host = Host::hardware(opener(), Arc::new(|| STOP.load(Ordering::Acquire)));
    std::process::exit(runner::main(&args, host));
}
