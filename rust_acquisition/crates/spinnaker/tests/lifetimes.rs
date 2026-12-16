//! Compile-time ownership rules of the wrapper (plan §7.2), checked with
//! `trybuild`: the programs in `tests/ui/fail_*.rs` must be rejected by the
//! compiler with the recorded diagnostics, and `tests/ui/pass_*.rs` must
//! compile. Nothing is linked or run, so no SDK is involved.
//!
//! * an `Image` cannot outlive its `Streaming` or its `GrabStream`, and its
//!   pixels cannot outlive the image;
//! * one image per stream at a time;
//! * a `Node` and a nodemap cannot outlive their camera, in the typestate
//!   view (`Camera<Init>`) and at the `CameraPtr` level (`RawCam`);
//! * the camera nodemap and `begin()` exist only on `Camera<Init>`; `init()`
//!   and `begin()` consume the previous state;
//! * camera handles and streams are `Send` but not `Sync`; images and nodes
//!   are neither.
//!
//! The expected diagnostics are tied to the compiler version. After a
//! toolchain update, review and regenerate them with
//! `TRYBUILD=overwrite cargo test -p spinnaker --test lifetimes`.

#[test]
fn ownership_rules_are_enforced_by_the_compiler() {
    let cases = trybuild::TestCases::new();
    cases.pass("tests/ui/pass_*.rs");
    cases.compile_fail("tests/ui/fail_*.rs");
}
