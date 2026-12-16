//! `SafetyPolicy`: the compiled-in, default-deny guard on everything that can
//! change a camera or the shared camera network (plan §9.3).
//!
//! The policy is a table keyed on **(nodemap kind, node name)**, loaded from
//! `policy/policy.toml` (compiled into the crate; the same file generates
//! `rust_acquisition/harness/policy_table.json` for the Python `pyspin_guard`).
//! Every node write (`SetValue`, `FromString`, `SetIntValue`), command
//! `Execute`, `Init`, discovery call and side-effecting C call is looked up
//! before the SDK is touched; **anything the table does not list is denied**.
//! Reads are not policy-checked.
//!
//! # Modes
//!
//! | Mode | Constructor | Where | Behaviour |
//! |---|---|---|---|
//! | [`PolicyMode::Parity`] | [`SafetyPolicy::parity`] | `ScriptedSpin` only | production column, no camera scoping, no key remap: logs equal the Python fake's (keys 0/1/1) |
//! | [`PolicyMode::Test`] | [`SafetyPolicy::test`] | hardware tests (default) | allowlist, per-camera grants, PTP gate, action keys rewritten to the test values |
//! | [`PolicyMode::Production`] | [`SafetyPolicy::production`] | `MCT_PRODUCTION=1` | parity with the Python recorder, scoped to the configured rig |
//!
//! [`SafetyPolicy::from_env`] picks test mode unless `MCT_PRODUCTION=1`; it
//! never returns the parity mode, and backends that talk to real cameras must
//! refuse a policy for which [`SafetyPolicy::usable_on_hardware`] is false.
//!
//! # Enforcing it
//!
//! An implementation of [`crate::Node`] calls, before the SDK call:
//!
//! ```
//! use spin_api::policy::{PolicyTarget, SafetyPolicy};
//! use spin_api::{NodeMapKind, NodeValue};
//!
//! let policy = SafetyPolicy::parity();
//! let target = PolicyTarget::camera(NodeMapKind::Camera, "23336091");
//! // A write returns the value to write (replaced for action keys in test mode).
//! let value = policy.check_write(target, "ExposureTime", &NodeValue::Float(15000.0)).unwrap();
//! assert_eq!(value, NodeValue::Float(15000.0));
//! // Not listed, or listed as denied: a `SpinError::PolicyDenied`.
//! assert!(policy.check_execute(target, "FactoryReset").is_err());
//! ```
//!
//! and the engine tells the policy what it is doing:
//!
//! * [`SafetyPolicy::set_rig`] with the serials it holds, at configure
//!   (production scopes camera writes to them; test mode requires all of them
//!   to be allowlisted before an `ActionCommand`), and
//!   [`SafetyPolicy::clear_rig`] at close;
//! * [`SafetyPolicy::enter`] around `force_camera_ip`, `reset_cameras` and
//!   `restore_camera_defaults`, which are the only places their destructive
//!   nodes are allowed;
//! * in test mode the harness opens the PTP gate with
//!   [`SafetyPolicy::set_ptp_window`] once its idle-window and master checks
//!   pass (plan §9.3 "PTP gate").
//!
//! The allocation file, the pre-`Init` gate, the watchdog and the
//! leave-as-found restore are the harness's job (WP53), not this module's.

mod table;

use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use crate::error::{PolicyOp, SpinError, SpinResult};
use crate::node::{NodeMapKind, NodeValue};
use crate::traits::{Discover, DiscoverScope};

pub use table::{
    Activity, Condition, Facts, ModeRule, OpRule, PolicyMode, PolicyTable, PolicyTableError,
    RemapKey, Rule, RuleOp, TestRemap, Verdict, JSON_SCHEMA, TOML_SCHEMA, VERSION,
};

/// The compiled-in `policy/policy.toml`.
pub const POLICY_TOML: &str = include_str!("../policy/policy.toml");

/// Environment variable that selects production mode when set to `1`.
pub const ENV_PRODUCTION: &str = "MCT_PRODUCTION";
/// Environment variable with the comma-separated test allowlist of serials.
pub const ENV_ALLOWLIST: &str = "MCT_HW_ALLOWLIST";

/// The compiled-in policy table, parsed once.
///
/// # Panics
///
/// Panics if the compiled-in `policy.toml` is invalid. `cargo test -p spin-api`
/// parses it, so an invalid file cannot pass CI.
pub fn builtin_table() -> &'static Arc<PolicyTable> {
    static TABLE: OnceLock<Arc<PolicyTable>> = OnceLock::new();
    TABLE.get_or_init(|| match PolicyTable::parse(POLICY_TOML) {
        Ok(table) => Arc::new(table),
        Err(e) => panic!("the compiled-in safety policy is invalid: {e}"),
    })
}

/// What a test-mode policy may touch: the allowlist and the per-camera grants
/// of `ALLOCATION.yaml` (plan §9.2). Everything defaults to "nothing".
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TestGrants {
    /// `MCT_HW_ALLOWLIST`: the only cameras a test may `Init` or write.
    pub allowlist: BTreeSet<String>,
    /// Cameras marked `expendable` (destructive operations, with
    /// `allow_destructive`).
    pub expendable: BTreeSet<String>,
    /// Cameras marked `sacrificial_force_ip`.
    pub sacrificial_force_ip: BTreeSet<String>,
    /// Cameras whose Line2 may be driven: `allow_gpio` and listed in
    /// `line2_free`.
    pub gpio: BTreeSet<String>,
    /// The run was started with `--allow-destructive`.
    pub allow_destructive: bool,
}

impl TestGrants {
    /// Grants for an allowlist with no further permissions.
    pub fn allowlist<I, S>(serials: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self { allowlist: serials.into_iter().map(Into::into).collect(), ..Self::default() }
    }

    fn validate(&self) -> Result<(), PolicyConfigError> {
        for (name, set) in [
            ("expendable", &self.expendable),
            ("sacrificial_force_ip", &self.sacrificial_force_ip),
            ("gpio", &self.gpio),
        ] {
            if let Some(serial) = set.iter().find(|s| !self.allowlist.contains(*s)) {
                return Err(PolicyConfigError(format!(
                    "{name} grant for camera {serial}, which is not in the allowlist"
                )));
            }
        }
        if let Some(bad) = self.allowlist.iter().find(|s| s.trim().is_empty() || s.trim() != *s) {
            return Err(PolicyConfigError(format!("invalid serial {bad:?} in the allowlist")));
        }
        Ok(())
    }
}

/// A policy that could not be constructed from its configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyConfigError(pub String);

impl fmt::Display for PolicyConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid safety policy configuration: {}", self.0)
    }
}

impl std::error::Error for PolicyConfigError {}

/// What an operation acts on: a nodemap kind and, for the three camera-owned
/// kinds, the owning camera's serial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyTarget<'a> {
    pub kind: NodeMapKind,
    /// The owning camera's serial; `None` for interface and system nodemaps,
    /// and for a camera whose serial is unknown (never in scope).
    pub serial: Option<&'a str>,
}

impl<'a> PolicyTarget<'a> {
    /// A camera-owned nodemap (`Camera`, `TlDevice` or `TlStream`).
    pub const fn camera(kind: NodeMapKind, serial: &'a str) -> Self {
        Self { kind, serial: Some(serial) }
    }

    /// The interface transport-layer nodemap.
    pub const fn interface() -> Self {
        Self { kind: NodeMapKind::IfaceTl, serial: None }
    }

    /// The system transport-layer nodemap.
    pub const fn system() -> Self {
        Self { kind: NodeMapKind::SystemTl, serial: None }
    }
}

/// The safety policy: a mode, the table, the test grants and the runtime
/// state the conditions read. Shared by reference (`Arc<SafetyPolicy>`); every
/// method takes `&self`.
#[derive(Debug)]
pub struct SafetyPolicy {
    mode: PolicyMode,
    table: Arc<PolicyTable>,
    grants: TestGrants,
    /// The cameras the engine currently holds (the configured rig).
    rig: Mutex<BTreeSet<String>>,
    ptp_window: AtomicBool,
    /// Nesting depth per [`Activity`], in the order of [`Activity::ALL`].
    activities: [AtomicUsize; 3],
    /// Nesting depth of [`SafetyPolicy::restore_scope`].
    restoring: AtomicUsize,
}

/// Leave-as-found writes are in progress; see [`SafetyPolicy::restore_scope`].
#[derive(Debug)]
pub struct RestoreScope<'a> {
    policy: &'a SafetyPolicy,
}

impl Drop for RestoreScope<'_> {
    fn drop(&mut self) {
        self.policy.restoring.fetch_sub(1, Ordering::SeqCst);
    }
}

impl SafetyPolicy {
    fn new(mode: PolicyMode, table: Arc<PolicyTable>, grants: TestGrants) -> Self {
        Self {
            mode,
            table,
            grants,
            rig: Mutex::new(BTreeSet::new()),
            ptp_window: AtomicBool::new(false),
            activities: [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)],
            restoring: AtomicUsize::new(0),
        }
    }

    /// The simulation policy (`SafetyPolicy::Parity` in the plan): for
    /// `ScriptedSpin` only. It applies the production column without camera
    /// scoping and never rewrites action keys.
    pub fn parity() -> Self {
        Self::new(PolicyMode::Parity, Arc::clone(builtin_table()), TestGrants::default())
    }

    /// The hardware-test policy for the given grants.
    pub fn test(grants: TestGrants) -> Result<Self, PolicyConfigError> {
        grants.validate()?;
        Ok(Self::new(PolicyMode::Test, Arc::clone(builtin_table()), grants))
    }

    /// The production policy.
    pub fn production() -> Self {
        Self::new(PolicyMode::Production, Arc::clone(builtin_table()), TestGrants::default())
    }

    /// A policy over another table (tests of the table format itself).
    pub fn with_table(
        mode: PolicyMode,
        table: Arc<PolicyTable>,
        grants: TestGrants,
    ) -> Result<Self, PolicyConfigError> {
        grants.validate()?;
        Ok(Self::new(mode, table, grants))
    }

    /// The policy the process environment asks for: production if
    /// `MCT_PRODUCTION=1`, otherwise test mode with the allowlist of
    /// `MCT_HW_ALLOWLIST` and no further grants (an empty or missing allowlist
    /// allows no camera at all). Never the parity mode.
    pub fn from_env() -> Result<Self, PolicyConfigError> {
        Self::from_env_with(|name| std::env::var(name).ok())
    }

    /// [`SafetyPolicy::from_env`] over an explicit variable lookup.
    pub fn from_env_with(
        var: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, PolicyConfigError> {
        let allowlist: BTreeSet<String> = var(ENV_ALLOWLIST)
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        match var(ENV_PRODUCTION).as_deref().map(str::trim) {
            Some("1") => {
                if !allowlist.is_empty() {
                    return Err(PolicyConfigError(format!(
                        "{ENV_PRODUCTION}=1 together with a test allowlist ({ENV_ALLOWLIST}); \
                         unset one of them"
                    )));
                }
                Ok(Self::production())
            }
            None | Some("" | "0") => Self::test(TestGrants { allowlist, ..TestGrants::default() }),
            Some(other) => Err(PolicyConfigError(format!(
                "{ENV_PRODUCTION}={other:?}; expected 1, 0 or unset"
            ))),
        }
    }

    /// The mode.
    pub fn mode(&self) -> PolicyMode {
        self.mode
    }

    /// The table this policy decides from.
    pub fn table(&self) -> &PolicyTable {
        &self.table
    }

    /// The test grants (empty outside test mode).
    pub fn grants(&self) -> &TestGrants {
        &self.grants
    }

    /// `false` for the parity mode: a backend that talks to real cameras must
    /// refuse such a policy.
    pub fn usable_on_hardware(&self) -> bool {
        self.mode != PolicyMode::Parity
    }

    /// Replace the set of cameras the engine holds (the configured rig).
    pub fn set_rig<I, S>(&self, serials: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        *self.rig.lock() = serials.into_iter().map(Into::into).collect();
    }

    /// The engine holds no camera any more (`close`, `reset`).
    pub fn clear_rig(&self) {
        self.rig.lock().clear();
    }

    /// The cameras the engine currently holds.
    pub fn rig(&self) -> BTreeSet<String> {
        self.rig.lock().clone()
    }

    /// Open or close the PTP gate (test mode): `true` only while a
    /// `production_idle_window` contains now and no allowlisted camera reads
    /// `GevIEEE1588Status == Master`. Closed by default.
    pub fn set_ptp_window(&self, open: bool) {
        self.ptp_window.store(open, Ordering::SeqCst);
    }

    /// Leave-as-found writes (plan §9.3; `pyspin_guard.Guard.restore_scope`):
    /// until the guard is dropped, a **camera** action key is written as
    /// given instead of being remapped, so a camera gets its found keys back.
    /// Interface keys stay remapped and every other rule applies unchanged.
    ///
    /// Without it the restore of a camera found with the production keys
    /// (`ActionGroupKey` 1, `ActionGroupMask` 1) wrote the test keys again
    /// and left them on the camera (hardware 2026-12-09).
    #[must_use = "the restore scope ends when the guard is dropped"]
    pub fn restore_scope(&self) -> RestoreScope<'_> {
        self.restoring.fetch_add(1, Ordering::SeqCst);
        RestoreScope { policy: self }
    }

    /// Mark the calling routine as `activity` until the guard is dropped.
    /// Guards nest and may be held across worker threads.
    #[must_use = "the activity ends when the guard is dropped"]
    pub fn enter(&self, activity: Activity) -> ActivityGuard<'_> {
        self.activities[activity.index()].fetch_add(1, Ordering::SeqCst);
        ActivityGuard { policy: self, activity }
    }

    /// The condition facts for an operation on the camera `serial` (or on an
    /// interface or system nodemap when `None`).
    pub fn facts(&self, serial: Option<&str>) -> Facts {
        let mut activities = [false; 3];
        for (flag, depth) in activities.iter_mut().zip(&self.activities) {
            *flag = depth.load(Ordering::SeqCst) > 0;
        }
        let in_set = |set: &BTreeSet<String>| serial.is_some_and(|s| set.contains(s));
        match self.mode {
            PolicyMode::Parity => Facts {
                in_scope: true,
                holds_cameras: true,
                activities,
                ..Facts::default()
            },
            PolicyMode::Test => {
                let rig = self.rig.lock();
                Facts {
                    in_scope: in_set(&self.grants.allowlist),
                    holds_cameras: !rig.is_empty() && rig.is_subset(&self.grants.allowlist),
                    allow_destructive: self.grants.allow_destructive,
                    expendable: in_set(&self.grants.expendable),
                    sacrificial_force_ip: in_set(&self.grants.sacrificial_force_ip),
                    ptp_window: self.ptp_window.load(Ordering::SeqCst),
                    gpio: in_set(&self.grants.gpio),
                    activities,
                }
            }
            PolicyMode::Production => {
                let rig = self.rig.lock();
                Facts {
                    in_scope: in_set(&rig),
                    holds_cameras: !rig.is_empty(),
                    activities,
                    ..Facts::default()
                }
            }
        }
    }

    /// Check a node write. Returns the value to write: `value` itself, or its
    /// test-mode replacement (action keys). `SetIntValue` on an enumeration is
    /// checked with [`NodeValue::Int`], `FromString` with [`NodeValue::Str`].
    pub fn check_write(
        &self,
        target: PolicyTarget<'_>,
        node: &str,
        value: &NodeValue,
    ) -> SpinResult<NodeValue> {
        let facts = self.facts(target.serial);
        let verdict =
            self.table.decide(self.mode, target.kind, node, PolicyOp::Write, Some(value), &facts);
        let as_found =
            target.kind == NodeMapKind::Camera && self.restoring.load(Ordering::SeqCst) > 0;
        match self.conclude(target.kind, target.serial, node, PolicyOp::Write, verdict)? {
            Some(replacement) if !as_found => Ok(replacement),
            _ => Ok(value.clone()),
        }
    }

    /// Check a command `Execute`.
    pub fn check_execute(&self, target: PolicyTarget<'_>, node: &str) -> SpinResult<()> {
        let facts = self.facts(target.serial);
        let verdict =
            self.table.decide(self.mode, target.kind, node, PolicyOp::Execute, None, &facts);
        self.conclude(target.kind, target.serial, node, PolicyOp::Execute, verdict).map(|_| ())
    }

    /// Check `Init` on the camera `serial` (it takes the control channel).
    pub fn check_init(&self, serial: &str) -> SpinResult<()> {
        let verdict = self.table.decide_init(self.mode, &self.facts(Some(serial)));
        self.conclude(NodeMapKind::Camera, Some(serial), serial, PolicyOp::Init, verdict)
            .map(|_| ())
    }

    /// Check a discovery call. The descriptor must be well formed: an
    /// interface-scope discovery cannot update the interface list.
    pub fn check_discover(&self, discover: Discover) -> SpinResult<()> {
        let kind = match discover.scope {
            DiscoverScope::System => NodeMapKind::SystemTl,
            DiscoverScope::Interface => NodeMapKind::IfaceTl,
        };
        let target = crate::discovery::event_text(discover);
        if let Err(reason) = crate::discovery::validate(discover) {
            let verdict = Verdict::Deny { rule: Some("discover".to_owned()), reason };
            return self.conclude(kind, None, &target, PolicyOp::Discover, verdict).map(|_| ());
        }
        let verdict = self.table.decide_discover(self.mode, &self.facts(None));
        self.conclude(kind, None, &target, PolicyOp::Discover, verdict).map(|_| ())
    }

    /// Check a side-effecting C call that is not a node access, by function
    /// name (for example `spinCameraDiscoverMaxPacketSize`). Unlisted
    /// functions are denied.
    pub fn check_call(&self, function: &str, serial: Option<&str>) -> SpinResult<()> {
        let verdict = self.table.decide_call(self.mode, function, &self.facts(serial));
        self.conclude(NodeMapKind::Camera, serial, function, PolicyOp::Call, verdict).map(|_| ())
    }

    /// Log the verdict (the audit trail) and turn a denial into an error.
    fn conclude(
        &self,
        kind: NodeMapKind,
        serial: Option<&str>,
        target: &str,
        op: PolicyOp,
        verdict: Verdict,
    ) -> SpinResult<Option<NodeValue>> {
        let serial_text = serial.unwrap_or("-");
        match verdict {
            Verdict::Allow { rule, remapped } => {
                tracing::debug!(
                    target: "spin_api::policy",
                    mode = self.mode.as_str(),
                    kind = kind.as_str(),
                    serial = serial_text,
                    op = op.as_str(),
                    node = target,
                    rule = rule.as_str(),
                    remapped = remapped.is_some(),
                    "policy allow"
                );
                Ok(remapped)
            }
            Verdict::Deny { rule, reason } => {
                tracing::warn!(
                    target: "spin_api::policy",
                    mode = self.mode.as_str(),
                    kind = kind.as_str(),
                    serial = serial_text,
                    op = op.as_str(),
                    node = target,
                    rule = rule.as_deref().unwrap_or("-"),
                    reason = reason.as_str(),
                    "policy deny"
                );
                Err(SpinError::PolicyDenied { kind, target: target.to_owned(), op, reason })
            }
        }
    }
}

/// Marks a maintenance routine as running; see [`SafetyPolicy::enter`].
#[derive(Debug)]
pub struct ActivityGuard<'a> {
    policy: &'a SafetyPolicy,
    activity: Activity,
}

impl ActivityGuard<'_> {
    /// The activity this guard marks.
    pub fn activity(&self) -> Activity {
        self.activity
    }
}

impl Drop for ActivityGuard<'_> {
    fn drop(&mut self) {
        self.policy.activities[self.activity.index()].fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAM: &str = "23336091";
    const OTHER: &str = "99999999";

    fn cam(kind: NodeMapKind) -> PolicyTarget<'static> {
        PolicyTarget::camera(kind, CAM)
    }

    fn full_grants() -> TestGrants {
        let one = || BTreeSet::from([CAM.to_owned()]);
        TestGrants {
            allowlist: one(),
            expendable: one(),
            sacrificial_force_ip: one(),
            gpio: one(),
            allow_destructive: true,
        }
    }

    /// A test policy with every grant, the PTP gate open and the rig held.
    fn permissive_test() -> SafetyPolicy {
        let policy = SafetyPolicy::test(full_grants()).unwrap();
        policy.set_ptp_window(true);
        policy.set_rig([CAM]);
        policy
    }

    fn production() -> SafetyPolicy {
        let policy = SafetyPolicy::production();
        policy.set_rig([CAM]);
        policy
    }

    fn all_modes() -> Vec<SafetyPolicy> {
        vec![SafetyPolicy::parity(), permissive_test(), production()]
    }

    fn denied(result: SpinResult<impl fmt::Debug>) -> String {
        match result {
            Err(SpinError::PolicyDenied { reason, .. }) => reason,
            other => panic!("expected a policy denial, got {other:?}"),
        }
    }

    #[test]
    fn builtin_table_loads() {
        let table = builtin_table();
        assert_eq!(table.version(), VERSION);
        assert!(table.rules().len() > 20);
        let remap = table.test_remap();
        assert_eq!(
            (remap.device_key, remap.group_key, remap.group_mask),
            (0x4D43_5452, 0x5254, 0x8000_0000)
        );
    }

    #[test]
    fn auto_force_ip_is_denied_in_every_mode_on_every_kind() {
        for policy in all_modes() {
            // Even inside the force-IP routine.
            let _guard = policy.enter(Activity::ForceIp);
            for kind in NodeMapKind::ALL {
                let target = PolicyTarget { kind, serial: Some(CAM) };
                denied(policy.check_execute(target, "GevDeviceAutoForceIP"));
                denied(policy.check_write(target, "GevDeviceAutoForceIP", &NodeValue::Int(1)));
            }
        }
    }

    #[test]
    fn interface_force_ip_and_discovery_switches_are_denied_in_every_mode() {
        let commands = [
            "GevDeviceForceIP",
            "GevDeviceAutoForceIP",
            "DeviceUpdateList",
            "GevDeviceEnableDiscovery",
            "GevDeviceDisableDiscovery",
        ];
        let writes = [
            "GevDeviceForceIPAddress",
            "GevDeviceForceSubnetMask",
            "GevDeviceForceGateway",
            "DeviceUnlock",
            "GevActionAckRequired",
        ];
        for policy in all_modes() {
            let _guard = policy.enter(Activity::ForceIp);
            for node in commands {
                let reason = denied(policy.check_execute(PolicyTarget::interface(), node));
                assert!(reason.contains("in every mode"), "{node}: {reason}");
            }
            for node in writes {
                let reason =
                    denied(policy.check_write(PolicyTarget::interface(), node, &NodeValue::Int(0)));
                assert!(reason.contains("in every mode"), "{node}: {reason}");
            }
        }
    }

    #[test]
    fn interface_allowlist_holds_in_every_mode() {
        for policy in all_modes() {
            for node in ["IncompatibleDeviceSelector", "DeviceSelector", "GevActionTime"] {
                let v = policy.check_write(PolicyTarget::interface(), node, &NodeValue::Int(3));
                assert_eq!(v, Ok(NodeValue::Int(3)), "{node} in {}", policy.mode());
            }
            assert_eq!(policy.check_execute(PolicyTarget::interface(), "ActionCommand"), Ok(()));
            // An interface info node is read-only: its write is denied.
            denied(policy.check_write(PolicyTarget::interface(), "DeviceCount", &NodeValue::Int(1)));
        }
    }

    #[test]
    fn action_command_needs_held_cameras() {
        // Production: a configured rig.
        let policy = SafetyPolicy::production();
        let reason = denied(policy.check_execute(PolicyTarget::interface(), "ActionCommand"));
        assert!(reason.contains("holds_cameras"), "{reason}");
        policy.set_rig([CAM]);
        assert_eq!(policy.check_execute(PolicyTarget::interface(), "ActionCommand"), Ok(()));
        policy.clear_rig();
        denied(policy.check_execute(PolicyTarget::interface(), "ActionCommand"));

        // Test: every held camera must be allowlisted.
        let policy = SafetyPolicy::test(TestGrants::allowlist([CAM])).unwrap();
        denied(policy.check_execute(PolicyTarget::interface(), "ActionCommand"));
        policy.set_rig([CAM, OTHER]);
        denied(policy.check_execute(PolicyTarget::interface(), "ActionCommand"));
        policy.set_rig([CAM]);
        assert_eq!(policy.check_execute(PolicyTarget::interface(), "ActionCommand"), Ok(()));

        // Parity: no scoping.
        let policy = SafetyPolicy::parity();
        assert_eq!(policy.check_execute(PolicyTarget::interface(), "ActionCommand"), Ok(()));
    }

    /// `pyspin_guard`: "found key restored, not remapped" and "outside the
    /// restore scope the remap applies again".
    #[test]
    fn a_restore_scope_writes_camera_action_keys_as_found() {
        let test = permissive_test();
        let found = NodeValue::Int(1);
        {
            let _scope = test.restore_scope();
            for node in ["ActionGroupKey", "ActionGroupMask", "ActionDeviceKey"] {
                assert_eq!(test.check_write(cam(NodeMapKind::Camera), node, &found), Ok(found.clone()));
            }
            // Interface keys stay remapped.
            assert_eq!(
                test.check_write(PolicyTarget::interface(), "GevActionGroupKey", &found),
                Ok(NodeValue::Int(0x5254))
            );
        }
        assert_eq!(
            test.check_write(cam(NodeMapKind::Camera), "ActionGroupKey", &found),
            Ok(NodeValue::Int(0x5254))
        );
    }

    #[test]
    fn action_keys_are_remapped_in_test_mode_only() {
        let cases = [
            ("ActionDeviceKey", "GevActionDeviceKey", 0, 0x4D43_5452_i64),
            ("ActionGroupKey", "GevActionGroupKey", 1, 0x5254),
            ("ActionGroupMask", "GevActionGroupMask", 1, 0x8000_0000),
        ];
        let test = permissive_test();
        for (camera_node, iface_node, python_value, test_value) in cases {
            let written = NodeValue::Int(python_value);
            assert_eq!(
                test.check_write(cam(NodeMapKind::Camera), camera_node, &written),
                Ok(NodeValue::Int(test_value))
            );
            assert_eq!(
                test.check_write(PolicyTarget::interface(), iface_node, &written),
                Ok(NodeValue::Int(test_value))
            );
            for policy in [SafetyPolicy::parity(), production()] {
                assert_eq!(
                    policy.check_write(cam(NodeMapKind::Camera), camera_node, &written),
                    Ok(written.clone()),
                    "{camera_node} in {}",
                    policy.mode()
                );
                assert_eq!(
                    policy.check_write(PolicyTarget::interface(), iface_node, &written),
                    Ok(written.clone())
                );
            }
        }
        // GevActionTime is not a key: never rewritten.
        assert_eq!(
            test.check_write(PolicyTarget::interface(), "GevActionTime", &NodeValue::Int(7)),
            Ok(NodeValue::Int(7))
        );
    }

    #[test]
    fn camera_script_is_scoped_to_the_allowlist_or_the_rig() {
        let script: [(&str, NodeValue); 12] = [
            ("BinningHorizontal", NodeValue::Int(1)),
            ("Width", NodeValue::Int(2048)),
            ("ReverseX", NodeValue::Bool(false)),
            ("ExposureAuto", NodeValue::Str("Off".into())),
            ("ExposureTime", NodeValue::Float(15000.0)),
            ("GainAuto", NodeValue::Str("Continuous".into())),
            ("GevSCPSPacketSize", NodeValue::Int(9000)),
            ("GevSCPD", NodeValue::Int(25000)),
            ("ChunkModeActive", NodeValue::Bool(true)),
            ("TriggerSource", NodeValue::Str("Action0".into())),
            ("SerialPortBaudRate", NodeValue::Str("Baud115200".into())),
            ("SerialPortDataBits", NodeValue::Int(8)),
        ];
        // Test mode with the bare allowlist: the non-GPIO, non-PTP script runs.
        let test = SafetyPolicy::test(TestGrants::allowlist([CAM])).unwrap();
        let prod = production();
        for (node, value) in &script {
            assert_eq!(test.check_write(cam(NodeMapKind::Camera), node, value), Ok(value.clone()));
            assert_eq!(prod.check_write(cam(NodeMapKind::Camera), node, value), Ok(value.clone()));
            let outsider = PolicyTarget::camera(NodeMapKind::Camera, OTHER);
            for policy in [&test, &prod] {
                let reason = denied(policy.check_write(outsider, node, value));
                assert!(reason.contains("in_scope"), "{node}: {reason}");
                // A camera with an unknown serial is never in scope.
                let unknown = PolicyTarget { kind: NodeMapKind::Camera, serial: None };
                denied(policy.check_write(unknown, node, value));
            }
            // Parity has no scoping.
            let parity = SafetyPolicy::parity();
            let outsider = PolicyTarget::camera(NodeMapKind::Camera, OTHER);
            assert_eq!(parity.check_write(outsider, node, value), Ok(value.clone()));
        }
        for node in ["TimestampLatch", "GevIEEE1588DataSetLatch", "SerialReceiveQueueClear"] {
            assert_eq!(test.check_execute(cam(NodeMapKind::Camera), node), Ok(()));
            assert_eq!(prod.check_execute(cam(NodeMapKind::Camera), node), Ok(()));
            denied(test.check_execute(PolicyTarget::camera(NodeMapKind::Camera, OTHER), node));
            // A command node cannot be written.
            denied(test.check_write(cam(NodeMapKind::Camera), node, &NodeValue::Int(1)));
        }
    }

    #[test]
    fn packet_size_value_rules() {
        let test = permissive_test();
        let target = cam(NodeMapKind::Camera);
        assert!(test.check_write(target, "GevSCPSPacketSize", &NodeValue::Int(9000)).is_ok());
        for bad in [1500, 1400, 576, 8999] {
            let reason = denied(test.check_write(target, "GevSCPSPacketSize", &NodeValue::Int(bad)));
            assert!(reason.contains("9000"), "{reason}");
        }
        for policy in [production(), SafetyPolicy::parity()] {
            assert!(policy.check_write(target, "GevSCPSPacketSize", &NodeValue::Int(9000)).is_ok());
            assert!(policy.check_write(target, "GevSCPSPacketSize", &NodeValue::Int(1500)).is_ok());
            denied(policy.check_write(target, "GevSCPSPacketSize", &NodeValue::Int(1400)));
        }
    }

    #[test]
    fn ptp_gate() {
        let target = cam(NodeMapKind::Camera);
        let enable = NodeValue::Bool(true);
        let test = SafetyPolicy::test(full_grants()).unwrap();
        // Closed by default, whatever the grants.
        let reason = denied(test.check_write(target, "GevIEEE1588", &enable));
        assert!(reason.contains("ptp_window"), "{reason}");
        test.set_ptp_window(true);
        assert_eq!(test.check_write(target, "GevIEEE1588", &enable), Ok(enable.clone()));
        test.set_ptp_window(false);
        denied(test.check_write(target, "GevIEEE1588", &enable));
        // Production enables PTP (B-14) but never disables it.
        let prod = production();
        assert_eq!(prod.check_write(target, "GevIEEE1588", &enable), Ok(enable.clone()));
        denied(prod.check_write(target, "GevIEEE1588", &NodeValue::Bool(false)));
    }

    #[test]
    fn gpio_needs_a_grant_in_test_mode() {
        let target = cam(NodeMapKind::Camera);
        let on = NodeValue::Bool(true);
        let bare = SafetyPolicy::test(TestGrants::allowlist([CAM])).unwrap();
        for (node, value) in [
            ("V3_3Enable", on.clone()),
            ("LineMode", NodeValue::Str("Output".into())),
            ("LineSelector", NodeValue::Str("Line2".into())),
        ] {
            let reason = denied(bare.check_write(target, node, &value));
            assert!(reason.contains("gpio"), "{reason}");
            assert_eq!(permissive_test().check_write(target, node, &value), Ok(value.clone()));
            assert_eq!(production().check_write(target, node, &value), Ok(value.clone()));
        }
    }

    #[test]
    fn destructive_camera_operations() {
        let target = cam(NodeMapKind::Camera);

        // DeviceReset in production: only inside reset_cameras, any visible camera (K25).
        let prod = production();
        let reason = denied(prod.check_execute(target, "DeviceReset"));
        assert!(reason.contains("activity:reset_cameras"), "{reason}");
        {
            let _guard = prod.enter(Activity::ResetCameras);
            assert_eq!(prod.check_execute(target, "DeviceReset"), Ok(()));
            let outsider = PolicyTarget::camera(NodeMapKind::Camera, OTHER);
            assert_eq!(prod.check_execute(outsider, "DeviceReset"), Ok(()));
            // The wrong activity for UserSetLoad.
            denied(prod.check_execute(target, "UserSetLoad"));
        }
        denied(prod.check_execute(target, "DeviceReset"));

        // UserSet restore in production: inside restore_defaults, configured camera only.
        {
            let _guard = prod.enter(Activity::RestoreDefaults);
            assert_eq!(prod.check_execute(target, "UserSetLoad"), Ok(()));
            assert!(prod.check_write(target, "UserSetSelector", &NodeValue::Int(0)).is_ok());
            assert!(prod.check_write(target, "UserSetDefault", &NodeValue::Int(0)).is_ok());
            let outsider = PolicyTarget::camera(NodeMapKind::Camera, OTHER);
            denied(prod.check_execute(outsider, "UserSetLoad"));
            // Never in production.
            denied(prod.check_execute(target, "UserSetSave"));
            denied(prod.check_write(target, "DeviceUserID", &NodeValue::Str("x".into())));
            denied(prod.check_write(target, "GevPersistentIPAddress", &NodeValue::Int(1)));
        }

        // Test mode: each of allow_destructive, expendable and (for PTP-affecting
        // operations) the PTP gate is required.
        let all = permissive_test();
        assert_eq!(all.check_execute(target, "DeviceReset"), Ok(()));
        assert_eq!(all.check_execute(target, "UserSetLoad"), Ok(()));
        assert_eq!(all.check_execute(target, "UserSetSave"), Ok(()));
        assert!(all.check_write(target, "UserSetSelector", &NodeValue::Int(0)).is_ok());
        assert!(all.check_write(target, "GevGVCPHeartbeatDisable", &NodeValue::Bool(true)).is_ok());
        all.set_ptp_window(false);
        denied(all.check_execute(target, "DeviceReset"));
        denied(all.check_execute(target, "UserSetLoad"));

        let mut grants = full_grants();
        grants.allow_destructive = false;
        let no_flag = SafetyPolicy::test(grants).unwrap();
        no_flag.set_ptp_window(true);
        let mut grants = full_grants();
        grants.expendable.clear();
        let not_expendable = SafetyPolicy::test(grants).unwrap();
        not_expendable.set_ptp_window(true);
        for policy in [&no_flag, &not_expendable] {
            denied(policy.check_execute(target, "DeviceReset"));
            denied(policy.check_execute(target, "UserSetLoad"));
            denied(policy.check_execute(target, "UserSetSave"));
            denied(policy.check_write(target, "UserSetSelector", &NodeValue::Int(0)));
            denied(policy.check_write(target, "UserSetDefault", &NodeValue::Int(0)));
            denied(policy.check_write(target, "DeviceUserID", &NodeValue::Str("x".into())));
            denied(policy.check_write(target, "GevPersistentIPAddress", &NodeValue::Int(1)));
            denied(policy.check_write(target, "GevCurrentIPConfigurationDHCP", &NodeValue::Bool(true)));
            denied(policy.check_write(target, "FileAccessOffset", &NodeValue::Int(0)));
            denied(policy.check_execute(target, "FileOperationExecute"));
            denied(policy.check_write(target, "GevGVCPHeartbeatDisable", &NodeValue::Bool(true)));
        }
    }

    #[test]
    fn never_written_nodes_and_dangerous_commands() {
        for policy in all_modes() {
            let target = cam(NodeMapKind::Camera);
            for node in ["AcquisitionFrameRate", "DeviceLinkThroughputLimit", "PixelFormat"] {
                denied(policy.check_write(target, node, &NodeValue::Int(1)));
            }
            for node in ["FactoryReset", "TimestampReset", "AcquisitionStart", "TriggerSoftware"] {
                denied(policy.check_execute(target, node));
            }
            // Not in any header and not listed: default deny.
            let reason = denied(policy.check_write(target, "NoSuchNode", &NodeValue::Int(1)));
            assert!(reason.contains("default deny"), "{reason}");
        }
    }

    #[test]
    fn tl_device_rules() {
        let target = cam(NodeMapKind::TlDevice);
        let ip = NodeValue::Int(0x0A00_0005);
        let params =
            ["GevDeviceForceIPAddress", "GevDeviceForceSubnetMask", "GevDeviceForceGateway"];

        // Denied in every mode.
        for policy in all_modes() {
            let _guard = policy.enter(Activity::ForceIp);
            for node in ["DeviceReset", "GevDeviceDiscoverMaximumPacketSize", "GevDeviceAutoForceIP"] {
                denied(policy.check_execute(target, node));
            }
            denied(policy.check_write(target, "DeviceUserID", &NodeValue::Str("x".into())));
            // Information nodes are read-only.
            denied(policy.check_write(target, "GevDeviceIPAddress", &ip));
        }

        // Production: only inside force_camera_ip, and not scoped to the rig
        // (the target is an off-subnet, unconfigured camera).
        let prod = production();
        for node in params {
            let reason = denied(prod.check_write(target, node, &ip));
            assert!(reason.contains("activity:force_ip"), "{reason}");
        }
        denied(prod.check_execute(target, "GevDeviceForceIP"));
        {
            let _guard = prod.enter(Activity::ForceIp);
            let outsider = PolicyTarget::camera(NodeMapKind::TlDevice, OTHER);
            for node in params {
                assert_eq!(prod.check_write(outsider, node, &ip), Ok(ip.clone()));
            }
            assert_eq!(prod.check_execute(outsider, "GevDeviceForceIP"), Ok(()));
        }

        // Test: allowlisted + --allow-destructive + sacrificial_force_ip + the routine.
        let all = permissive_test();
        denied(all.check_execute(target, "GevDeviceForceIP"));
        {
            let _guard = all.enter(Activity::ForceIp);
            assert_eq!(all.check_execute(target, "GevDeviceForceIP"), Ok(()));
            for node in params {
                assert_eq!(all.check_write(target, node, &ip), Ok(ip.clone()));
            }
            // A non-allowlisted camera: every TL-device write and command is denied.
            let outsider = PolicyTarget::camera(NodeMapKind::TlDevice, OTHER);
            denied(all.check_execute(outsider, "GevDeviceForceIP"));
            for node in params {
                denied(all.check_write(outsider, node, &ip));
            }
        }
        let mut grants = full_grants();
        grants.sacrificial_force_ip.clear();
        let not_sacrificial = SafetyPolicy::test(grants).unwrap();
        let _guard = not_sacrificial.enter(Activity::ForceIp);
        let reason = denied(not_sacrificial.check_execute(target, "GevDeviceForceIP"));
        assert!(reason.contains("sacrificial_force_ip"), "{reason}");
    }

    #[test]
    fn tl_stream_and_system_tl_are_read_only_in_every_mode() {
        for policy in all_modes() {
            let stream = cam(NodeMapKind::TlStream);
            for node in ["StreamBufferCountManual", "StreamBufferHandlingMode", "StreamBufferCountMode"] {
                denied(policy.check_write(stream, node, &NodeValue::Int(10)));
            }
            for node in ["InterfaceSelector", "GEVAutoAssignIPEnable", "EnumerateGEVInterfaces"] {
                denied(policy.check_write(PolicyTarget::system(), node, &NodeValue::Int(0)));
            }
            denied(policy.check_execute(PolicyTarget::system(), "InterfaceUpdateList"));
        }
    }

    #[test]
    fn init_discover_and_calls() {
        let test = SafetyPolicy::test(TestGrants::allowlist([CAM])).unwrap();
        assert_eq!(test.check_init(CAM), Ok(()));
        match test.check_init(OTHER) {
            Err(SpinError::PolicyDenied { op: PolicyOp::Init, target, .. }) => {
                assert_eq!(target, OTHER);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(SafetyPolicy::production().check_init(OTHER), Ok(()));
        assert_eq!(SafetyPolicy::parity().check_init(OTHER), Ok(()));

        for policy in all_modes() {
            assert_eq!(policy.check_discover(Discover::PYSPIN_SYSTEM), Ok(()));
            assert_eq!(policy.check_discover(Discover::PYSPIN_INTERFACE), Ok(()));
            let malformed = Discover {
                scope: DiscoverScope::Interface,
                update_interfaces: true,
                update_cameras: true,
            };
            match policy.check_discover(malformed) {
                Err(SpinError::PolicyDenied { op: PolicyOp::Discover, kind, .. }) => {
                    assert_eq!(kind, NodeMapKind::IfaceTl);
                }
                other => panic!("{other:?}"),
            }
            for function in [
                "spinCameraDiscoverMaxPacketSize",
                "spinCameraForceIP",
                "spinInterfaceRegisterDeviceArrivalEventHandler",
                "spinSomethingNew",
            ] {
                match policy.check_call(function, Some(CAM)) {
                    Err(SpinError::PolicyDenied { op: PolicyOp::Call, target, .. }) => {
                        assert_eq!(target, function);
                    }
                    other => panic!("{function}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn activity_guards_nest_and_end_on_drop() {
        let policy = SafetyPolicy::parity();
        assert_eq!(policy.facts(None).activities, [false; 3]);
        let outer = policy.enter(Activity::ResetCameras);
        {
            let inner = policy.enter(Activity::ResetCameras);
            assert_eq!(inner.activity(), Activity::ResetCameras);
            assert!(policy.facts(None).holds(Condition::Activity(Activity::ResetCameras)));
        }
        assert!(policy.facts(None).holds(Condition::Activity(Activity::ResetCameras)));
        assert!(!policy.facts(None).holds(Condition::Activity(Activity::ForceIp)));
        drop(outer);
        assert_eq!(policy.facts(None).activities, [false; 3]);
        // Parity enforces activities too, so a missing guard shows up in simulation.
        denied(policy.check_execute(cam(NodeMapKind::Camera), "DeviceReset"));
    }

    #[test]
    fn grants_must_name_allowlisted_cameras() {
        let mut grants = TestGrants::allowlist([CAM]);
        grants.expendable.insert(OTHER.to_owned());
        let err = SafetyPolicy::test(grants).unwrap_err();
        assert!(err.0.contains("expendable") && err.0.contains(OTHER), "{err}");
        let err = SafetyPolicy::test(TestGrants::allowlist([" 1"])).unwrap_err();
        assert!(err.0.contains("invalid serial"), "{err}");
    }

    #[test]
    fn from_env_defaults_to_test_mode() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned())
            }
        };
        // Nothing set: test mode, nothing allowlisted, so no camera can be touched.
        let policy = SafetyPolicy::from_env_with(env(&[])).unwrap();
        assert_eq!(policy.mode(), PolicyMode::Test);
        assert!(policy.usable_on_hardware());
        denied(policy.check_init(CAM));
        denied(policy.check_write(cam(NodeMapKind::Camera), "ExposureTime", &NodeValue::Float(1.0)));

        let policy =
            SafetyPolicy::from_env_with(env(&[(ENV_ALLOWLIST, " 23336091, 23336092 ,")])).unwrap();
        assert_eq!(policy.mode(), PolicyMode::Test);
        assert_eq!(
            policy.grants().allowlist,
            BTreeSet::from(["23336091".to_owned(), "23336092".to_owned()])
        );
        assert!(!policy.grants().allow_destructive);
        assert_eq!(policy.check_init(CAM), Ok(()));

        let policy = SafetyPolicy::from_env_with(env(&[(ENV_PRODUCTION, "1")])).unwrap();
        assert_eq!(policy.mode(), PolicyMode::Production);
        assert_eq!(
            SafetyPolicy::from_env_with(env(&[(ENV_PRODUCTION, "0")])).unwrap().mode(),
            PolicyMode::Test
        );
        assert!(SafetyPolicy::from_env_with(env(&[(ENV_PRODUCTION, "yes")])).is_err());
        assert!(SafetyPolicy::from_env_with(env(&[
            (ENV_PRODUCTION, "1"),
            (ENV_ALLOWLIST, "23336091")
        ]))
        .is_err());
        // The parity mode is never chosen from the environment.
        assert!(!SafetyPolicy::parity().usable_on_hardware());
    }

    #[test]
    fn policy_is_shareable_across_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SafetyPolicy>();
        assert_send_sync::<ActivityGuard<'_>>();

        let policy = SafetyPolicy::production();
        let guard = policy.enter(Activity::ResetCameras);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let target = PolicyTarget::camera(NodeMapKind::Camera, OTHER);
                    assert_eq!(policy.check_execute(target, "DeviceReset"), Ok(()));
                });
            }
        });
        drop(guard);
    }
}
