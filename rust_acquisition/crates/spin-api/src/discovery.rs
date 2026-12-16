//! Helpers around the [`Discover`] call descriptors (plan §7.2 "Discovery
//! calls", Appendix E rule 6).
//!
//! PySpin's camera-list calls take update flags whose defaults are `True`
//! (`System.GetCameras(updateInterfaces=True, updateCameras=True)`,
//! `InterfacePtr.GetCameras(updateCameras=True)`), so every Python call site is
//! a full GigE discovery. The Rust side therefore always passes the flags
//! explicitly to the `...GetCamerasEx` C functions, and every call is one
//! node-op log event `discover(kind, update_ifaces, update_cams)`.
//!
//! This module gives backends one place for:
//!
//! * the C-level flag values ([`ex_flags`]);
//! * the event in `fake_pyspin`'s node-op log format ([`DiscoverEvent`]), so
//!   that the Rust and Python per-camera sub-logs compare directly;
//! * descriptor validation ([`validate`]), which the safety policy applies in
//!   [`crate::policy::SafetyPolicy::check_discover`].

use crate::traits::{Discover, DiscoverScope};

/// The `op` name of a discovery event in the node-op log.
pub const OP: &str = "discover";

impl Discover {
    /// A system-scope discovery with explicit flags
    /// (`spinSystemGetCamerasEx(h, update_interfaces, update_cameras, list)`).
    pub const fn system(update_interfaces: bool, update_cameras: bool) -> Self {
        Self { scope: DiscoverScope::System, update_interfaces, update_cameras }
    }

    /// An interface-scope discovery with an explicit flag
    /// (`spinInterfaceGetCamerasEx(h, update_cameras, list)`).
    pub const fn interface(update_cameras: bool) -> Self {
        Self { scope: DiscoverScope::Interface, update_interfaces: false, update_cameras }
    }
}

/// Check that a descriptor is well formed: an interface-scope call has no
/// `updateInterfaces` parameter, so the flag must be `false`.
pub fn validate(discover: Discover) -> Result<(), String> {
    match (discover.scope, discover.update_interfaces) {
        (DiscoverScope::Interface, true) => Err(
            "an interface-scope discovery cannot update the interface list \
             (InterfacePtr.GetCameras has no updateInterfaces flag)"
                .to_owned(),
        ),
        _ => Ok(()),
    }
}

/// Check that a descriptor is well formed **and** has the scope the called
/// method requires ([`crate::SpinApi::cameras`] takes system scope,
/// [`crate::InterfaceOps::cameras`] interface scope).
pub fn validate_for(discover: Discover, expected: DiscoverScope) -> Result<(), String> {
    if discover.scope != expected {
        return Err(format!(
            "a {}-scope discovery descriptor was passed to a {}-scope call",
            discover.scope.as_str(),
            expected.as_str()
        ));
    }
    validate(discover)
}

/// The `bool8_t` arguments of the `...GetCamerasEx` call:
/// `(bUpdateInterfaces, bUpdateCameras)`. For an interface-scope call only the
/// second is passed.
pub const fn ex_flags(discover: Discover) -> (u8, u8) {
    (discover.update_interfaces as u8, discover.update_cameras as u8)
}

/// The event as text, `discover(system, 1, 1)` / `discover(iface, 0, 1)`: the
/// notation of the plan's partial order (Appendix D.9) and of policy logs.
pub fn event_text(discover: Discover) -> String {
    let (ifaces, cams) = ex_flags(discover);
    format!("{OP}({}, {ifaces}, {cams})", discover.scope.as_str())
}

/// A discovery event in `fake_pyspin`'s node-op log format:
/// `{"op": "discover", "args": {"kind": "system"|"iface", "update_ifaces": 0|1,
/// "update_cams": 0|1}}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DiscoverEvent {
    /// `args.kind`.
    pub kind: &'static str,
    /// `args.update_ifaces`: 0 or 1.
    pub update_ifaces: u8,
    /// `args.update_cams`: 0 or 1.
    pub update_cams: u8,
}

impl DiscoverEvent {
    /// The `args` object as `(key, value)` pairs, in the order `fake_pyspin`
    /// writes them.
    pub const fn int_args(&self) -> [(&'static str, u8); 2] {
        [("update_ifaces", self.update_ifaces), ("update_cams", self.update_cams)]
    }
}

impl From<Discover> for DiscoverEvent {
    fn from(discover: Discover) -> Self {
        let (update_ifaces, update_cams) = ex_flags(discover);
        Self { kind: discover.scope.as_str(), update_ifaces, update_cams }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_match_the_pyspin_defaults() {
        assert_eq!(Discover::system(true, true), Discover::PYSPIN_SYSTEM);
        assert_eq!(Discover::interface(true), Discover::PYSPIN_INTERFACE);
        assert!(!Discover::interface(true).update_interfaces);
    }

    #[test]
    fn events_use_the_fake_pyspin_format() {
        let event = DiscoverEvent::from(Discover::PYSPIN_SYSTEM);
        assert_eq!(event, DiscoverEvent { kind: "system", update_ifaces: 1, update_cams: 1 });
        assert_eq!(event.int_args(), [("update_ifaces", 1), ("update_cams", 1)]);
        let event = DiscoverEvent::from(Discover::interface(false));
        assert_eq!(event, DiscoverEvent { kind: "iface", update_ifaces: 0, update_cams: 0 });
        assert_eq!(event_text(Discover::PYSPIN_SYSTEM), "discover(system, 1, 1)");
        assert_eq!(event_text(Discover::PYSPIN_INTERFACE), "discover(iface, 0, 1)");
        assert_eq!(event_text(Discover::system(false, true)), "discover(system, 0, 1)");
    }

    #[test]
    fn ex_flags_are_explicit() {
        assert_eq!(ex_flags(Discover::PYSPIN_SYSTEM), (1, 1));
        assert_eq!(ex_flags(Discover::PYSPIN_INTERFACE), (0, 1));
        assert_eq!(ex_flags(Discover::system(true, false)), (1, 0));
    }

    #[test]
    fn validation() {
        assert_eq!(validate(Discover::PYSPIN_SYSTEM), Ok(()));
        assert_eq!(validate(Discover::PYSPIN_INTERFACE), Ok(()));
        let malformed = Discover {
            scope: DiscoverScope::Interface,
            update_interfaces: true,
            update_cameras: true,
        };
        assert!(validate(malformed).is_err());
        assert_eq!(validate_for(Discover::PYSPIN_SYSTEM, DiscoverScope::System), Ok(()));
        let err = validate_for(Discover::PYSPIN_SYSTEM, DiscoverScope::Interface).unwrap_err();
        assert!(err.contains("system-scope") && err.contains("iface-scope"), "{err}");
        assert!(validate_for(malformed, DiscoverScope::Interface).is_err());
    }
}
