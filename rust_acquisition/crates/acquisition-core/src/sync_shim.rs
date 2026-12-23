//! The `cfg(loom)` re-export shim. Frozen and complete in WP00.
//!
//! Lock-free code in this crate (the arena free list and refcounts, the abort
//! latches, the lane ring of the later pass) imports its primitives from here
//! instead of from `std`:
//!
//! ```
//! use acquisition_core::sync_shim::sync::atomic::{AtomicU64, Ordering};
//! use acquisition_core::sync_shim::sync::Arc;
//! let counter = Arc::new(AtomicU64::new(0));
//! counter.fetch_add(1, Ordering::Relaxed);
//! ```
//!
//! In a normal build these are the `std` types. Built with
//! `RUSTFLAGS="--cfg loom"` they are loom's model-checked doubles, so the loom
//! models of the later pass exercise the real code rather than a copy
//! (QA §4.3, §6.2 T2/T3). The first pass ships no loom model (plan §14.2 X6),
//! but the gate stays so that code written now is loom-ready.
//!
//! Rules for code using the shim:
//!
//! * Do not use `const fn new` for atomics in statics: loom's atomics have no
//!   `const` constructor. Build them at run time.
//! * Use [`cell::UnsafeCell`] with its closure API (`with`, `with_mut`), which
//!   exists in both builds, instead of `std::cell::UnsafeCell::get`.
//! * `parking_lot` and `crossbeam` types are not modelled by loom; keep them
//!   out of the code a loom model is meant to cover.

#[cfg(loom)]
pub use loom::{hint, thread};
#[cfg(not(loom))]
pub use std::{hint, thread};

/// `std::sync` or `loom::sync`.
pub mod sync {
    #[cfg(loom)]
    pub use loom::sync::{Arc, Condvar, Mutex, MutexGuard};
    #[cfg(not(loom))]
    pub use std::sync::{Arc, Condvar, Mutex, MutexGuard};

    /// `std::sync::atomic` or `loom::sync::atomic`.
    pub mod atomic {
        #[cfg(loom)]
        pub use loom::sync::atomic::{
            fence, AtomicBool, AtomicI64, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize,
            Ordering,
        };
        #[cfg(not(loom))]
        pub use std::sync::atomic::{
            fence, AtomicBool, AtomicI64, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize,
            Ordering,
        };
    }
}

/// An `UnsafeCell` with loom's closure API in both builds.
pub mod cell {
    #[cfg(loom)]
    pub use loom::cell::UnsafeCell;

    /// `std::cell::UnsafeCell` behind loom's `with`/`with_mut` API.
    #[cfg(not(loom))]
    #[derive(Debug, Default)]
    #[repr(transparent)]
    pub struct UnsafeCell<T>(std::cell::UnsafeCell<T>);

    #[cfg(not(loom))]
    impl<T> UnsafeCell<T> {
        /// Wrap a value.
        pub const fn new(value: T) -> Self {
            Self(std::cell::UnsafeCell::new(value))
        }

        /// Run `f` with a shared raw pointer to the value. Dereferencing it is
        /// the caller's `unsafe` obligation, as with `UnsafeCell::get`.
        #[inline(always)]
        pub fn with<R>(&self, f: impl FnOnce(*const T) -> R) -> R {
            f(self.0.get())
        }

        /// Run `f` with an exclusive raw pointer to the value.
        #[inline(always)]
        pub fn with_mut<R>(&self, f: impl FnOnce(*mut T) -> R) -> R {
            f(self.0.get())
        }

        /// Unwrap the value.
        pub fn into_inner(self) -> T {
            self.0.into_inner()
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::cell::UnsafeCell;
    use super::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use super::sync::Arc;
    use super::thread;

    #[test]
    fn std_build_reexports_std_primitives() {
        // In the non-loom build the shim types are the std types.
        let a: Arc<AtomicU64> = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let b = a.clone();
        let t = thread::spawn(move || b.fetch_add(41, Ordering::Release));
        t.join().unwrap();
        assert_eq!(a.fetch_add(1, Ordering::AcqRel), 41);
        assert!(!AtomicBool::new(false).swap(true, Ordering::AcqRel));
    }

    #[test]
    fn unsafe_cell_closure_api() {
        let cell = UnsafeCell::new(5u32);
        // SAFETY: single-threaded test; no other reference to the value exists.
        cell.with_mut(|p| unsafe { *p += 1 });
        // SAFETY: as above.
        assert_eq!(cell.with(|p| unsafe { *p }), 6);
        assert_eq!(cell.into_inner(), 6);
    }
}
