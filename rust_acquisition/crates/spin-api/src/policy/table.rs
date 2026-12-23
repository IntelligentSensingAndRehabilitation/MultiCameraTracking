//! The policy table: `policy/policy.toml` parsed, validated and indexed, the
//! pure decision function over it, and its JSON rendering for the Python
//! `pyspin_guard` (`rust_acquisition/harness/policy_table.json`).
//!
//! Everything here is a pure function of the TOML text and of the [`Facts`]
//! passed in; the runtime state that produces the facts lives in
//! [`super::SafetyPolicy`].

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};

use serde::Deserialize;

use crate::error::PolicyOp;
use crate::node::{NodeMapKind, NodeValue};

/// The `schema` value of `policy.toml`.
pub const TOML_SCHEMA: &str = "mct-safety-policy";
/// The `schema` value of the generated `policy_table.json`.
pub const JSON_SCHEMA: &str = "mct-safety-policy-table";
/// The table version this build understands.
pub const VERSION: i64 = 1;

/// The mode a policy runs in (plan §9.3, §8 "SafetyPolicy parity mode").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolicyMode {
    /// Simulation only (`ScriptedSpin`): the production column with camera
    /// scoping switched off and no action-key remap, so node-op logs equal the
    /// Python fake's. Never valid on hardware.
    Parity,
    /// Hardware tests on allowlisted cameras; the default on hardware.
    Test,
    /// Production (`MCT_PRODUCTION=1`): parity with the Python recorder.
    Production,
}

impl PolicyMode {
    /// All modes.
    pub const ALL: [Self; 3] = [Self::Parity, Self::Test, Self::Production];

    /// Lower-case name used in logs and denial texts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parity => "parity",
            Self::Test => "test",
            Self::Production => "production",
        }
    }
}

impl fmt::Display for PolicyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A maintenance routine during which otherwise-denied operations are allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Activity {
    /// `force_camera_ip` (B-61).
    ForceIp,
    /// `reset_cameras` (B-62).
    ResetCameras,
    /// `restore_camera_defaults` (B-60).
    RestoreDefaults,
}

impl Activity {
    /// All activities, in the order of [`Facts::activities`].
    pub const ALL: [Self; 3] = [Self::ForceIp, Self::ResetCameras, Self::RestoreDefaults];

    /// The name used after `activity:` in `policy.toml`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ForceIp => "force_ip",
            Self::ResetCameras => "reset_cameras",
            Self::RestoreDefaults => "restore_defaults",
        }
    }

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::ForceIp => 0,
            Self::ResetCameras => 1,
            Self::RestoreDefaults => 2,
        }
    }
}

/// One condition of a conditional rule (the vocabulary of `policy.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Condition {
    InScope,
    HoldsCameras,
    AllowDestructive,
    Expendable,
    SacrificialForceIp,
    PtpWindow,
    Gpio,
    Activity(Activity),
}

impl Condition {
    /// Every condition, in documentation order.
    pub const ALL: [Self; 10] = [
        Self::InScope,
        Self::HoldsCameras,
        Self::AllowDestructive,
        Self::Expendable,
        Self::SacrificialForceIp,
        Self::PtpWindow,
        Self::Gpio,
        Self::Activity(Activity::ForceIp),
        Self::Activity(Activity::ResetCameras),
        Self::Activity(Activity::RestoreDefaults),
    ];

    /// The spelling in `policy.toml` and `policy_table.json`.
    pub fn name(self) -> String {
        match self {
            Self::InScope => "in_scope".to_owned(),
            Self::HoldsCameras => "holds_cameras".to_owned(),
            Self::AllowDestructive => "allow_destructive".to_owned(),
            Self::Expendable => "expendable".to_owned(),
            Self::SacrificialForceIp => "sacrificial_force_ip".to_owned(),
            Self::PtpWindow => "ptp_window".to_owned(),
            Self::Gpio => "gpio".to_owned(),
            Self::Activity(a) => format!("activity:{}", a.as_str()),
        }
    }

    /// Inverse of [`Condition::name`].
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    /// What the condition means; written into `policy_table.json`.
    pub const fn description(self) -> &'static str {
        match self {
            Self::InScope => {
                "test: the camera's serial is in MCT_HW_ALLOWLIST; production: the camera is in \
                 the configured rig; parity: always true"
            }
            Self::HoldsCameras => {
                "the engine currently holds cameras (test: all of them allowlisted; production: \
                 a configured rig); parity: always true"
            }
            Self::AllowDestructive => "test only: the run was started with --allow-destructive",
            Self::Expendable => "test only: ALLOCATION.yaml marks the camera expendable",
            Self::SacrificialForceIp => {
                "test only: ALLOCATION.yaml marks the camera sacrificial_force_ip"
            }
            Self::PtpWindow => {
                "test only: a production_idle_window contains now and no allowlisted camera is \
                 PTP master"
            }
            Self::Gpio => "test only: allow_gpio is set and the serial is in line2_free",
            Self::Activity(Activity::ForceIp) => "the operation runs inside force_camera_ip",
            Self::Activity(Activity::ResetCameras) => "the operation runs inside reset_cameras",
            Self::Activity(Activity::RestoreDefaults) => {
                "the operation runs inside restore_camera_defaults"
            }
        }
    }

    /// `true` for the conditions the `production` column may use.
    pub const fn valid_in_production(self) -> bool {
        matches!(self, Self::InScope | Self::HoldsCameras | Self::Activity(_))
    }
}

/// The truth of every [`Condition`] for one operation.
///
/// [`super::SafetyPolicy`] computes it from its grants and runtime state; the
/// Python guard computes the same facts from `ALLOCATION.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Facts {
    pub in_scope: bool,
    pub holds_cameras: bool,
    pub allow_destructive: bool,
    pub expendable: bool,
    pub sacrificial_force_ip: bool,
    pub ptp_window: bool,
    pub gpio: bool,
    /// Indexed in the order of [`Activity::ALL`].
    pub activities: [bool; 3],
}

impl Facts {
    /// Whether `condition` holds.
    pub const fn holds(&self, condition: Condition) -> bool {
        match condition {
            Condition::InScope => self.in_scope,
            Condition::HoldsCameras => self.holds_cameras,
            Condition::AllowDestructive => self.allow_destructive,
            Condition::Expendable => self.expendable,
            Condition::SacrificialForceIp => self.sacrificial_force_ip,
            Condition::PtpWindow => self.ptp_window,
            Condition::Gpio => self.gpio,
            Condition::Activity(a) => self.activities[a.index()],
        }
    }

    /// The same facts with one condition set to `value` (test helper and
    /// builder for callers that assemble facts by hand).
    #[must_use]
    pub const fn with(mut self, condition: Condition, value: bool) -> Self {
        match condition {
            Condition::InScope => self.in_scope = value,
            Condition::HoldsCameras => self.holds_cameras = value,
            Condition::AllowDestructive => self.allow_destructive = value,
            Condition::Expendable => self.expendable = value,
            Condition::SacrificialForceIp => self.sacrificial_force_ip = value,
            Condition::PtpWindow => self.ptp_window = value,
            Condition::Gpio => self.gpio = value,
            Condition::Activity(a) => self.activities[a.index()] = value,
        }
        self
    }
}

/// A rule's decision for one mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModeRule {
    /// Never.
    Deny,
    /// Always.
    Allow,
    /// Only if every condition holds (never empty).
    AllowIf(Vec<Condition>),
}

impl ModeRule {
    /// `true` unless the rule is an unconditional deny.
    pub fn can_allow(&self) -> bool {
        !matches!(self, Self::Deny)
    }

    /// The first condition that does not hold, if the rule is conditional.
    fn first_unmet(&self, facts: &Facts) -> Option<Condition> {
        match self {
            Self::AllowIf(conditions) => conditions.iter().copied().find(|c| !facts.holds(*c)),
            _ => None,
        }
    }
}

/// Which operation a rule covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuleOp {
    /// `SetValue`, `FromString`, `SetIntValue`.
    Write,
    /// Command `Execute`.
    Execute,
    /// Both; only valid for rules that deny in every mode.
    Any,
}

impl RuleOp {
    /// The spelling in `policy.toml`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Write => "write",
            Self::Execute => "execute",
            Self::Any => "any",
        }
    }

    fn covers(self, op: PolicyOp) -> bool {
        matches!(
            (self, op),
            (Self::Any, PolicyOp::Write | PolicyOp::Execute)
                | (Self::Write, PolicyOp::Write)
                | (Self::Execute, PolicyOp::Execute)
        )
    }
}

/// A key of the `[test_remap]` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RemapKey {
    DeviceKey,
    GroupKey,
    GroupMask,
}

impl RemapKey {
    /// The spelling in `policy.toml`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceKey => "device_key",
            Self::GroupKey => "group_key",
            Self::GroupMask => "group_mask",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        [Self::DeviceKey, Self::GroupKey, Self::GroupMask].into_iter().find(|k| k.as_str() == name)
    }
}

/// The test-mode action keys (plan §9.3 "Action-key remap in test mode").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TestRemap {
    pub device_key: i64,
    pub group_key: i64,
    pub group_mask: i64,
}

impl TestRemap {
    /// The test value for `key`.
    pub const fn value(&self, key: RemapKey) -> i64 {
        match key {
            RemapKey::DeviceKey => self.device_key,
            RemapKey::GroupKey => self.group_key,
            RemapKey::GroupMask => self.group_mask,
        }
    }
}

/// One `[[rule]]` of `policy.toml`.
#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    /// Unique identifier, quoted in denial texts.
    pub id: String,
    pub kind: NodeMapKind,
    pub op: RuleOp,
    pub test: ModeRule,
    pub production: ModeRule,
    /// The only values a test-mode write may carry; `None` = any.
    pub values_test: Option<Vec<NodeValue>>,
    /// The only values a production (and parity) write may carry.
    pub values_production: Option<Vec<NodeValue>>,
    /// Node name -> test remap key.
    pub remap: BTreeMap<String, RemapKey>,
    pub reason: String,
    /// Python source lines, if the rule mirrors Python behaviour.
    pub source: Option<String>,
    /// The node names this rule decides, in file order.
    pub nodes: Vec<String>,
}

impl Rule {
    /// The decision column for `mode` (parity uses the production column).
    pub fn mode_rule(&self, mode: PolicyMode) -> &ModeRule {
        match mode {
            PolicyMode::Test => &self.test,
            PolicyMode::Parity | PolicyMode::Production => &self.production,
        }
    }

    /// The value restriction for `mode`.
    pub fn values(&self, mode: PolicyMode) -> Option<&[NodeValue]> {
        match mode {
            PolicyMode::Test => self.values_test.as_deref(),
            PolicyMode::Parity | PolicyMode::Production => self.values_production.as_deref(),
        }
    }

    /// `true` if no mode can ever allow this rule's nodes.
    pub fn denies_everywhere(&self) -> bool {
        !self.test.can_allow() && !self.production.can_allow()
    }
}

/// The per-mode decision of a non-node operation (`[init]`, `[discover]`,
/// `[[call]]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpRule {
    /// The C function name for calls; `init` / `discover` otherwise.
    pub name: String,
    pub test: ModeRule,
    pub production: ModeRule,
    pub reason: String,
}

impl OpRule {
    fn mode_rule(&self, mode: PolicyMode) -> &ModeRule {
        match mode {
            PolicyMode::Test => &self.test,
            PolicyMode::Parity | PolicyMode::Production => &self.production,
        }
    }
}

/// The outcome of a policy lookup.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// The operation may proceed. For a write, `value` is the value to write:
    /// the requested one, or its test-mode replacement.
    Allow {
        /// The rule that allowed it (`init`, `discover` for those operations).
        rule: String,
        /// `Some` only for writes whose value the policy replaced.
        remapped: Option<NodeValue>,
    },
    /// The operation is refused.
    Deny {
        /// The rule that refused it; `None` for the default deny.
        rule: Option<String>,
        reason: String,
    },
}

impl Verdict {
    /// `true` for [`Verdict::Allow`].
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow { .. })
    }
}

/// A `policy.toml` that could not be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyTableError(pub String);

impl fmt::Display for PolicyTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid policy.toml: {}", self.0)
    }
}

impl std::error::Error for PolicyTableError {}

fn invalid<T>(message: impl Into<String>) -> Result<T, PolicyTableError> {
    Err(PolicyTableError(message.into()))
}

// ---------------------------------------------------------------------------
// TOML shape
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTable {
    schema: String,
    version: i64,
    test_remap: RawRemap,
    init: RawOp,
    discover: RawOp,
    #[serde(default)]
    call: Vec<RawCall>,
    rule: Vec<RawRule>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRemap {
    device_key: i64,
    group_key: i64,
    group_mask: i64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMode {
    Word(String),
    Conditions(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOp {
    test: RawMode,
    production: RawMode,
    reason: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCall {
    name: String,
    test: RawMode,
    production: RawMode,
    reason: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawValues {
    test: Option<Vec<toml::Value>>,
    production: Option<Vec<toml::Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRule {
    id: String,
    kind: String,
    op: String,
    test: RawMode,
    production: RawMode,
    values: Option<RawValues>,
    #[serde(default)]
    remap: BTreeMap<String, String>,
    reason: String,
    source: Option<String>,
    nodes: Vec<String>,
}

fn parse_mode(raw: RawMode, what: &str, production: bool) -> Result<ModeRule, PolicyTableError> {
    match raw {
        RawMode::Word(word) => match word.as_str() {
            "allow" => Ok(ModeRule::Allow),
            "deny" => Ok(ModeRule::Deny),
            other => invalid(format!("{what}: expected \"allow\", \"deny\" or a condition list, got {other:?}")),
        },
        RawMode::Conditions(names) => {
            if names.is_empty() {
                return invalid(format!("{what}: an empty condition list; write \"allow\""));
            }
            let mut conditions = Vec::with_capacity(names.len());
            for name in names {
                let Some(condition) = Condition::parse(&name) else {
                    return invalid(format!("{what}: unknown condition {name:?}"));
                };
                if production && !condition.valid_in_production() {
                    return invalid(format!(
                        "{what}: condition {name:?} is test-only and cannot gate production"
                    ));
                }
                if conditions.contains(&condition) {
                    return invalid(format!("{what}: condition {name:?} listed twice"));
                }
                conditions.push(condition);
            }
            Ok(ModeRule::AllowIf(conditions))
        }
    }
}

fn parse_values(
    raw: Option<Vec<toml::Value>>,
    what: &str,
) -> Result<Option<Vec<NodeValue>>, PolicyTableError> {
    let Some(raw) = raw else { return Ok(None) };
    if raw.is_empty() {
        return invalid(format!("{what}: an empty value list; use \"deny\" instead"));
    }
    raw.into_iter()
        .map(|value| match value {
            toml::Value::Integer(v) => Ok(NodeValue::Int(v)),
            toml::Value::Float(v) => Ok(NodeValue::Float(v)),
            toml::Value::Boolean(v) => Ok(NodeValue::Bool(v)),
            toml::Value::String(v) => Ok(NodeValue::Str(v)),
            other => invalid(format!("{what}: unsupported value {other}")),
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn parse_op_rule(name: &str, raw_test: RawMode, raw_production: RawMode, reason: String) -> Result<OpRule, PolicyTableError> {
    if reason.trim().is_empty() {
        return invalid(format!("{name}: empty reason"));
    }
    Ok(OpRule {
        name: name.to_owned(),
        test: parse_mode(raw_test, &format!("{name}.test"), false)?,
        production: parse_mode(raw_production, &format!("{name}.production"), true)?,
        reason,
    })
}

// ---------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------

/// The parsed, validated and indexed `policy.toml`.
#[derive(Debug, Clone)]
pub struct PolicyTable {
    version: i64,
    remap: TestRemap,
    init: OpRule,
    discover: OpRule,
    calls: Vec<OpRule>,
    rules: Vec<Rule>,
    /// `(kind, node name)` -> index into `rules`.
    index: HashMap<(NodeMapKind, String), usize>,
}

impl PolicyTable {
    /// Parse and validate a `policy.toml` text.
    ///
    /// Rejected: unknown fields, kinds, operations or conditions; test-only
    /// conditions in the production column; a rule that can allow something
    /// with `op = "any"`; a node listed twice for one kind; empty rules;
    /// value lists or remaps on rules that cannot use them.
    pub fn parse(text: &str) -> Result<Self, PolicyTableError> {
        let raw: RawTable = toml::from_str(text).map_err(|e| PolicyTableError(e.to_string()))?;
        if raw.schema != TOML_SCHEMA {
            return invalid(format!("schema {:?}, expected {TOML_SCHEMA:?}", raw.schema));
        }
        if raw.version != VERSION {
            return invalid(format!("version {}, this build understands {VERSION}", raw.version));
        }
        let remap = TestRemap {
            device_key: raw.test_remap.device_key,
            group_key: raw.test_remap.group_key,
            group_mask: raw.test_remap.group_mask,
        };
        let init = parse_op_rule("init", raw.init.test, raw.init.production, raw.init.reason)?;
        let discover = parse_op_rule(
            "discover",
            raw.discover.test,
            raw.discover.production,
            raw.discover.reason,
        )?;

        let mut calls: Vec<OpRule> = Vec::with_capacity(raw.call.len());
        for call in raw.call {
            if calls.iter().any(|c| c.name == call.name) {
                return invalid(format!("call {:?} listed twice", call.name));
            }
            let name = call.name.clone();
            calls.push(parse_op_rule(&name, call.test, call.production, call.reason)?);
        }

        let mut rules: Vec<Rule> = Vec::with_capacity(raw.rule.len());
        let mut index = HashMap::new();
        for raw_rule in raw.rule {
            let id = raw_rule.id;
            if id.trim().is_empty() {
                return invalid("a rule with an empty id");
            }
            if rules.iter().any(|r| r.id == id) {
                return invalid(format!("rule id {id:?} used twice"));
            }
            let Some(kind) = NodeMapKind::parse(&raw_rule.kind) else {
                return invalid(format!("rule {id}: unknown nodemap kind {:?}", raw_rule.kind));
            };
            let op = match raw_rule.op.as_str() {
                "write" => RuleOp::Write,
                "execute" => RuleOp::Execute,
                "any" => RuleOp::Any,
                other => return invalid(format!("rule {id}: unknown op {other:?}")),
            };
            let test = parse_mode(raw_rule.test, &format!("rule {id}.test"), false)?;
            let production =
                parse_mode(raw_rule.production, &format!("rule {id}.production"), true)?;
            let can_allow = test.can_allow() || production.can_allow();
            if op == RuleOp::Any && can_allow {
                return invalid(format!(
                    "rule {id}: op \"any\" is only valid for rules that deny in every mode"
                ));
            }
            if raw_rule.reason.trim().is_empty() {
                return invalid(format!("rule {id}: empty reason"));
            }
            if raw_rule.nodes.is_empty() {
                return invalid(format!("rule {id}: no nodes"));
            }
            let (values_test, values_production) = match raw_rule.values {
                None => (None, None),
                Some(values) => (
                    parse_values(values.test, &format!("rule {id}.values.test"))?,
                    parse_values(values.production, &format!("rule {id}.values.production"))?,
                ),
            };
            if (values_test.is_some() || values_production.is_some()) && op != RuleOp::Write {
                return invalid(format!("rule {id}: values are only valid on write rules"));
            }
            if values_test.is_some() && !test.can_allow() {
                return invalid(format!("rule {id}: values.test on a rule that denies in test mode"));
            }
            if values_production.is_some() && !production.can_allow() {
                return invalid(format!(
                    "rule {id}: values.production on a rule that denies in production"
                ));
            }
            let mut remap_keys = BTreeMap::new();
            for (node, key) in raw_rule.remap {
                let Some(parsed) = RemapKey::parse(&key) else {
                    return invalid(format!("rule {id}: unknown remap key {key:?}"));
                };
                if !raw_rule.nodes.contains(&node) {
                    return invalid(format!("rule {id}: remap of {node:?}, which the rule does not list"));
                }
                remap_keys.insert(node, parsed);
            }
            if !remap_keys.is_empty() && (op != RuleOp::Write || !test.can_allow()) {
                return invalid(format!(
                    "rule {id}: remap is only valid on write rules that test mode can allow"
                ));
            }
            for node in &raw_rule.nodes {
                if node.is_empty() || !node.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return invalid(format!("rule {id}: {node:?} is not a node name"));
                }
                if let Some(previous) = index.insert((kind, node.clone()), rules.len()) {
                    return invalid(format!(
                        "node {kind}:{node} is listed by rule {} and by rule {id}",
                        rules[previous].id
                    ));
                }
            }
            rules.push(Rule {
                id,
                kind,
                op,
                test,
                production,
                values_test,
                values_production,
                remap: remap_keys,
                reason: raw_rule.reason,
                source: raw_rule.source,
                nodes: raw_rule.nodes,
            });
        }
        if rules.is_empty() {
            return invalid("no rules");
        }
        Ok(Self { version: raw.version, remap, init, discover, calls, rules, index })
    }

    /// The table version.
    pub fn version(&self) -> i64 {
        self.version
    }

    /// The test-mode action keys.
    pub fn test_remap(&self) -> TestRemap {
        self.remap
    }

    /// All rules, in file order.
    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }

    /// The `[[call]]` entries, in file order.
    pub fn calls(&self) -> &[OpRule] {
        &self.calls
    }

    /// The `[init]` entry.
    pub fn init_rule(&self) -> &OpRule {
        &self.init
    }

    /// The `[discover]` entry.
    pub fn discover_rule(&self) -> &OpRule {
        &self.discover
    }

    /// The rule that lists `node` on the `kind` nodemap, if any. `None` means
    /// the default deny applies.
    pub fn rule_for(&self, kind: NodeMapKind, node: &str) -> Option<&Rule> {
        self.index.get(&(kind, node.to_owned())).map(|&i| &self.rules[i])
    }

    /// Decide a node write or command execute.
    ///
    /// `op` must be [`PolicyOp::Write`] or [`PolicyOp::Execute`]; any other
    /// operation is denied here (use the dedicated functions). `value` is the
    /// value of a write (`None` for an execute). The lookup is default-deny:
    ///
    /// 1. no rule lists `(kind, node)` -> deny;
    /// 2. the rule does not cover `op` -> deny;
    /// 3. the mode's column is `deny`, or one of its conditions does not hold
    ///    -> deny;
    /// 4. the mode has a value list and `value` is not in it -> deny;
    /// 5. otherwise allow; in test mode a remapped node gets its test value.
    pub fn decide(
        &self,
        mode: PolicyMode,
        kind: NodeMapKind,
        node: &str,
        op: PolicyOp,
        value: Option<&NodeValue>,
        facts: &Facts,
    ) -> Verdict {
        if !matches!(op, PolicyOp::Write | PolicyOp::Execute) {
            return Verdict::Deny {
                rule: None,
                reason: format!("'{}' is not a node operation", op.as_str()),
            };
        }
        let Some(rule) = self.rule_for(kind, node) else {
            return Verdict::Deny {
                rule: None,
                reason: "not listed in policy.toml (default deny)".to_owned(),
            };
        };
        let deny = |reason: String| Verdict::Deny { rule: Some(rule.id.clone()), reason };
        if !rule.op.covers(op) {
            return deny(format!(
                "rule '{}' covers {} only, not {}",
                rule.id,
                rule.op.as_str(),
                op.as_str()
            ));
        }
        let mode_rule = rule.mode_rule(mode);
        if !mode_rule.can_allow() {
            return deny(if rule.denies_everywhere() {
                format!("rule '{}' denies it in every mode: {}", rule.id, rule.reason)
            } else {
                format!("rule '{}' denies it in {mode} mode: {}", rule.id, rule.reason)
            });
        }
        if let Some(unmet) = mode_rule.first_unmet(facts) {
            return deny(format!(
                "rule '{}' requires '{}' in {mode} mode: {}",
                rule.id,
                unmet.name(),
                rule.reason
            ));
        }
        if op == PolicyOp::Write {
            if let Some(allowed) = rule.values(mode) {
                let ok = value.is_some_and(|v| allowed.iter().any(|a| values_equal(a, v)));
                if !ok {
                    let wanted: Vec<String> = allowed.iter().map(display_value).collect();
                    return deny(format!(
                        "rule '{}' allows only the value(s) {} in {mode} mode, not {}",
                        rule.id,
                        wanted.join(", "),
                        value.map_or_else(|| "<none>".to_owned(), display_value)
                    ));
                }
            }
        }
        let remapped = match (mode, op, rule.remap.get(node)) {
            (PolicyMode::Test, PolicyOp::Write, Some(&key)) => {
                Some(NodeValue::Int(self.remap.value(key)))
            }
            _ => None,
        };
        Verdict::Allow { rule: rule.id.clone(), remapped }
    }

    /// Decide an `Init`.
    pub fn decide_init(&self, mode: PolicyMode, facts: &Facts) -> Verdict {
        decide_op(&self.init, mode, facts)
    }

    /// Decide a discovery call.
    pub fn decide_discover(&self, mode: PolicyMode, facts: &Facts) -> Verdict {
        decide_op(&self.discover, mode, facts)
    }

    /// Decide a side-effecting C call that is not a node access. A function
    /// that `policy.toml` does not list is denied.
    pub fn decide_call(&self, mode: PolicyMode, function: &str, facts: &Facts) -> Verdict {
        match self.calls.iter().find(|c| c.name == function) {
            Some(call) => decide_op(call, mode, facts),
            None => Verdict::Deny {
                rule: None,
                reason: "not listed in policy.toml (default deny)".to_owned(),
            },
        }
    }

    /// Render the table as the JSON document `harness/policy_table.json`.
    ///
    /// The output is a deterministic function of the table (2-space indent,
    /// keys in a fixed order, trailing newline), so regenerating an up-to-date
    /// file is a byte-for-byte no-op.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(64 * 1024);
        out.push_str("{\n");
        json_field(&mut out, 1, "schema", &json_str(JSON_SCHEMA), true);
        json_field(&mut out, 1, "version", &self.version.to_string(), true);
        json_field(
            &mut out,
            1,
            "generated_from",
            &json_str("rust_acquisition/crates/spin-api/policy/policy.toml"),
            true,
        );
        json_field(
            &mut out,
            1,
            "regenerate",
            &json_str("cargo run -p spin-api --bin policy-table -- --write"),
            true,
        );
        json_field(&mut out, 1, "default", &json_str("deny"), true);
        json_field(
            &mut out,
            1,
            "parity_mode",
            &json_str(
                "the production column with in_scope and holds_cameras always true and no \
                 remap; simulation only, never valid on hardware",
            ),
            true,
        );
        // Nodemap kind names, and the names fake_pyspin's node-op log uses.
        out.push_str("  \"kinds\": {\n");
        for (i, kind) in NodeMapKind::ALL.into_iter().enumerate() {
            let oplog = match kind {
                NodeMapKind::IfaceTl => "tl_interface",
                NodeMapKind::SystemTl => "tl_system",
                other => other.as_str(),
            };
            json_field(&mut out, 2, kind.as_str(), &json_str(oplog), i + 1 < NodeMapKind::ALL.len());
        }
        out.push_str("  },\n");
        out.push_str("  \"conditions\": {\n");
        for (i, condition) in Condition::ALL.into_iter().enumerate() {
            json_field(
                &mut out,
                2,
                &condition.name(),
                &json_str(condition.description()),
                i + 1 < Condition::ALL.len(),
            );
        }
        out.push_str("  },\n");
        out.push_str("  \"test_remap\": {\n");
        json_field(&mut out, 2, "device_key", &self.remap.device_key.to_string(), true);
        json_field(&mut out, 2, "group_key", &self.remap.group_key.to_string(), true);
        json_field(&mut out, 2, "group_mask", &self.remap.group_mask.to_string(), false);
        out.push_str("  },\n");
        for op in [&self.init, &self.discover] {
            let _ = writeln!(out, "  {}: {{", json_str(&op.name));
            json_field(&mut out, 2, "test", &json_mode(&op.test), true);
            json_field(&mut out, 2, "production", &json_mode(&op.production), true);
            json_field(&mut out, 2, "reason", &json_str(&op.reason), false);
            out.push_str("  },\n");
        }
        out.push_str("  \"calls\": [\n");
        for (i, call) in self.calls.iter().enumerate() {
            out.push_str("    {\n");
            json_field(&mut out, 3, "name", &json_str(&call.name), true);
            json_field(&mut out, 3, "test", &json_mode(&call.test), true);
            json_field(&mut out, 3, "production", &json_mode(&call.production), true);
            json_field(&mut out, 3, "reason", &json_str(&call.reason), false);
            out.push_str(if i + 1 < self.calls.len() { "    },\n" } else { "    }\n" });
        }
        out.push_str("  ],\n");
        out.push_str("  \"rules\": [\n");
        for (i, rule) in self.rules.iter().enumerate() {
            out.push_str("    {\n");
            json_field(&mut out, 3, "id", &json_str(&rule.id), true);
            json_field(&mut out, 3, "kind", &json_str(rule.kind.as_str()), true);
            json_field(&mut out, 3, "op", &json_str(rule.op.as_str()), true);
            json_field(&mut out, 3, "test", &json_mode(&rule.test), true);
            json_field(&mut out, 3, "production", &json_mode(&rule.production), true);
            if rule.values_test.is_some() || rule.values_production.is_some() {
                let mut parts = Vec::new();
                if let Some(values) = &rule.values_test {
                    parts.push(format!("\"test\": {}", json_values(values)));
                }
                if let Some(values) = &rule.values_production {
                    parts.push(format!("\"production\": {}", json_values(values)));
                }
                json_field(&mut out, 3, "values", &format!("{{{}}}", parts.join(", ")), true);
            }
            if !rule.remap.is_empty() {
                let parts: Vec<String> = rule
                    .remap
                    .iter()
                    .map(|(node, key)| format!("{}: {}", json_str(node), json_str(key.as_str())))
                    .collect();
                json_field(&mut out, 3, "remap", &format!("{{{}}}", parts.join(", ")), true);
            }
            json_field(&mut out, 3, "reason", &json_str(&rule.reason), true);
            if let Some(source) = &rule.source {
                json_field(&mut out, 3, "source", &json_str(source), true);
            }
            let nodes: Vec<String> = rule.nodes.iter().map(|n| json_str(n)).collect();
            json_field(&mut out, 3, "nodes", &format!("[{}]", nodes.join(", ")), false);
            out.push_str(if i + 1 < self.rules.len() { "    },\n" } else { "    }\n" });
        }
        out.push_str("  ]\n}\n");
        out
    }
}

fn decide_op(rule: &OpRule, mode: PolicyMode, facts: &Facts) -> Verdict {
    let mode_rule = rule.mode_rule(mode);
    if !mode_rule.can_allow() {
        return Verdict::Deny {
            rule: Some(rule.name.clone()),
            reason: format!("denied in {mode} mode: {}", rule.reason),
        };
    }
    if let Some(unmet) = mode_rule.first_unmet(facts) {
        return Verdict::Deny {
            rule: Some(rule.name.clone()),
            reason: format!("requires '{}' in {mode} mode: {}", unmet.name(), rule.reason),
        };
    }
    Verdict::Allow { rule: rule.name.clone(), remapped: None }
}

/// Value equality for value lists: exact type and value, except that an
/// integer matches a float of the same value (TOML `9000` vs a float write).
fn values_equal(allowed: &NodeValue, written: &NodeValue) -> bool {
    match (allowed, written) {
        (NodeValue::Int(a), NodeValue::Float(w)) | (NodeValue::Float(w), NodeValue::Int(a)) => {
            // Exact comparison is intended: only integral floats can match.
            #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
            let same = (*a as f64) == *w;
            same
        }
        (a, w) => a == w,
    }
}

fn display_value(value: &NodeValue) -> String {
    match value {
        NodeValue::Int(v) => v.to_string(),
        NodeValue::Float(v) => format!("{v:?}"),
        NodeValue::Bool(v) => v.to_string(),
        NodeValue::Str(v) => format!("{v:?}"),
    }
}

// ---------------------------------------------------------------------------
// Minimal JSON writer (the crate's non-dev dependencies have no serde_json)
// ---------------------------------------------------------------------------

fn json_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_field(out: &mut String, indent: usize, key: &str, rendered: &str, comma: bool) {
    for _ in 0..indent {
        out.push_str("  ");
    }
    out.push_str(&json_str(key));
    out.push_str(": ");
    out.push_str(rendered);
    out.push_str(if comma { ",\n" } else { "\n" });
}

fn json_mode(rule: &ModeRule) -> String {
    match rule {
        ModeRule::Deny => json_str("deny"),
        ModeRule::Allow => json_str("allow"),
        ModeRule::AllowIf(conditions) => {
            let parts: Vec<String> = conditions.iter().map(|c| json_str(&c.name())).collect();
            format!("[{}]", parts.join(", "))
        }
    }
}

fn json_values(values: &[NodeValue]) -> String {
    let parts: Vec<String> = values
        .iter()
        .map(|value| match value {
            NodeValue::Int(v) => v.to_string(),
            // `{:?}` keeps a fractional part (`1.0`), so the JSON type stays float.
            NodeValue::Float(v) => format!("{v:?}"),
            NodeValue::Bool(v) => v.to_string(),
            NodeValue::Str(v) => json_str(v),
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
schema = "mct-safety-policy"
version = 1
[test_remap]
device_key = 10
group_key = 20
group_mask = 30
[init]
test = ["in_scope"]
production = "allow"
reason = "r"
[discover]
test = "allow"
production = "allow"
reason = "r"
[[call]]
name = "spinBad"
test = "deny"
production = "deny"
reason = "bad"
[[rule]]
id = "a"
kind = "camera"
op = "write"
test = ["in_scope", "gpio"]
production = ["in_scope"]
values = { test = [9000], production = [9000, 1500] }
remap = { Key = "group_key" }
reason = "because"
nodes = ["Size", "Key"]
[[rule]]
id = "b"
kind = "camera"
op = "any"
test = "deny"
production = "deny"
reason = "never"
nodes = ["Reset"]
[[rule]]
id = "c"
kind = "iface_tl"
op = "execute"
test = "deny"
production = ["activity:force_ip"]
reason = "prod only"
nodes = ["Go"]
"#;

    fn table() -> PolicyTable {
        PolicyTable::parse(MINIMAL).expect("minimal table parses")
    }

    fn all_true() -> Facts {
        Condition::ALL.into_iter().fold(Facts::default(), |f, c| f.with(c, true))
    }

    #[test]
    fn condition_names_round_trip() {
        for condition in Condition::ALL {
            assert_eq!(Condition::parse(&condition.name()), Some(condition));
            assert!(!condition.description().is_empty());
        }
        assert_eq!(Condition::parse("activity:unknown"), None);
        assert_eq!(Condition::parse(""), None);
    }

    #[test]
    fn facts_with_and_holds_agree() {
        for condition in Condition::ALL {
            let facts = Facts::default().with(condition, true);
            for other in Condition::ALL {
                assert_eq!(facts.holds(other), other == condition, "{condition:?} {other:?}");
            }
        }
    }

    #[test]
    fn unlisted_node_is_denied_in_every_mode() {
        let t = table();
        for mode in PolicyMode::ALL {
            for kind in NodeMapKind::ALL {
                for op in [PolicyOp::Write, PolicyOp::Execute] {
                    let v = t.decide(mode, kind, "Nope", op, None, &all_true());
                    assert_eq!(
                        v,
                        Verdict::Deny {
                            rule: None,
                            reason: "not listed in policy.toml (default deny)".into()
                        }
                    );
                }
            }
        }
        // Listed on another kind only.
        assert!(!t
            .decide(PolicyMode::Production, NodeMapKind::TlDevice, "Size", PolicyOp::Write, None, &all_true())
            .is_allowed());
    }

    #[test]
    fn conditions_values_and_op_are_all_required() {
        let t = table();
        let nine = NodeValue::Int(9000);
        let decide = |mode, value: &NodeValue, facts: &Facts| {
            t.decide(mode, NodeMapKind::Camera, "Size", PolicyOp::Write, Some(value), facts)
        };
        assert!(decide(PolicyMode::Test, &nine, &all_true()).is_allowed());
        // One unmet condition is enough.
        let no_gpio = all_true().with(Condition::Gpio, false);
        match decide(PolicyMode::Test, &nine, &no_gpio) {
            Verdict::Deny { rule, reason } => {
                assert_eq!(rule.as_deref(), Some("a"));
                assert!(reason.contains("requires 'gpio' in test mode"), "{reason}");
            }
            other => panic!("{other:?}"),
        }
        // Production does not need gpio, and accepts 1500 too.
        let prod = Facts::default().with(Condition::InScope, true);
        assert!(decide(PolicyMode::Production, &NodeValue::Int(1500), &prod).is_allowed());
        assert!(!decide(PolicyMode::Test, &NodeValue::Int(1500), &all_true()).is_allowed());
        assert!(!decide(PolicyMode::Production, &NodeValue::Int(1400), &prod).is_allowed());
        // A float of the same value matches; a string does not.
        assert!(decide(PolicyMode::Test, &NodeValue::Float(9000.0), &all_true()).is_allowed());
        assert!(!decide(PolicyMode::Test, &NodeValue::Str("9000".into()), &all_true()).is_allowed());
        // The wrong operation on a write rule.
        let exec = t.decide(PolicyMode::Test, NodeMapKind::Camera, "Size", PolicyOp::Execute, None, &all_true());
        assert!(matches!(exec, Verdict::Deny { ref reason, .. } if reason.contains("covers write only")));
        // A write without a value never satisfies a value list.
        assert!(!t
            .decide(PolicyMode::Test, NodeMapKind::Camera, "Size", PolicyOp::Write, None, &all_true())
            .is_allowed());
    }

    #[test]
    fn remap_applies_in_test_mode_only() {
        let t = table();
        // "Key" is under the value list too, so write an allowed value.
        let value = NodeValue::Int(9000);
        let test = t.decide(PolicyMode::Test, NodeMapKind::Camera, "Key", PolicyOp::Write, Some(&value), &all_true());
        assert_eq!(test, Verdict::Allow { rule: "a".into(), remapped: Some(NodeValue::Int(20)) });
        for mode in [PolicyMode::Parity, PolicyMode::Production] {
            let v = t.decide(mode, NodeMapKind::Camera, "Key", PolicyOp::Write, Some(&value), &all_true());
            assert_eq!(v, Verdict::Allow { rule: "a".into(), remapped: None }, "{mode}");
        }
    }

    #[test]
    fn deny_everywhere_and_mode_specific_denials_say_so() {
        let t = table();
        for mode in PolicyMode::ALL {
            let v = t.decide(mode, NodeMapKind::Camera, "Reset", PolicyOp::Execute, None, &all_true());
            assert!(
                matches!(v, Verdict::Deny { ref reason, .. } if reason.contains("in every mode: never")),
                "{v:?}"
            );
        }
        let v = t.decide(PolicyMode::Test, NodeMapKind::IfaceTl, "Go", PolicyOp::Execute, None, &all_true());
        assert!(matches!(v, Verdict::Deny { ref reason, .. } if reason.contains("in test mode: prod only")));
        assert!(t
            .decide(PolicyMode::Production, NodeMapKind::IfaceTl, "Go", PolicyOp::Execute, None, &all_true())
            .is_allowed());
        assert!(!t
            .decide(PolicyMode::Production, NodeMapKind::IfaceTl, "Go", PolicyOp::Execute, None, &Facts::default())
            .is_allowed());
    }

    #[test]
    fn non_node_operations() {
        let t = table();
        assert!(!t.decide_init(PolicyMode::Test, &Facts::default()).is_allowed());
        assert!(t.decide_init(PolicyMode::Test, &Facts::default().with(Condition::InScope, true)).is_allowed());
        assert!(t.decide_init(PolicyMode::Production, &Facts::default()).is_allowed());
        assert!(t.decide_discover(PolicyMode::Test, &Facts::default()).is_allowed());
        for mode in PolicyMode::ALL {
            assert!(!t.decide_call(mode, "spinBad", &all_true()).is_allowed());
            assert!(!t.decide_call(mode, "spinUnlisted", &all_true()).is_allowed());
        }
        // `decide` refuses to be used for them.
        assert!(!t
            .decide(PolicyMode::Production, NodeMapKind::Camera, "Size", PolicyOp::Init, None, &all_true())
            .is_allowed());
    }

    fn rejects(edit: impl Fn(&str) -> String, needle: &str) {
        let text = edit(MINIMAL);
        assert_ne!(text, MINIMAL, "the edit must change the text ({needle})");
        match PolicyTable::parse(&text) {
            Ok(_) => panic!("accepted a table that should fail with {needle:?}"),
            Err(e) => assert!(e.0.contains(needle), "{e} does not mention {needle:?}"),
        }
    }

    #[test]
    fn invalid_tables_are_rejected() {
        rejects(|t| t.replace("schema = \"mct-safety-policy\"", "schema = \"x\""), "schema");
        rejects(|t| t.replace("version = 1", "version = 2"), "version");
        rejects(|t| t.replace("kind = \"iface_tl\"", "kind = \"iface\""), "unknown nodemap kind");
        rejects(|t| t.replace("op = \"execute\"", "op = \"run\""), "unknown op");
        rejects(|t| t.replace("\"gpio\"]", "\"gpoi\"]"), "unknown condition");
        rejects(
            |t| t.replace("production = [\"in_scope\"]", "production = [\"gpio\"]"),
            "test-only",
        );
        rejects(|t| t.replace("op = \"any\"\ntest = \"deny\"", "op = \"any\"\ntest = \"allow\""), "op \"any\"");
        rejects(|t| t.replace("nodes = [\"Reset\"]", "nodes = [\"Size\"]"), "listed by rule a and by rule b");
        rejects(|t| t.replace("nodes = [\"Reset\"]", "nodes = []"), "no nodes");
        rejects(|t| t.replace("id = \"b\"", "id = \"a\""), "used twice");
        rejects(|t| t.replace("remap = { Key = \"group_key\" }", "remap = { Other = \"group_key\" }"), "does not list");
        rejects(|t| t.replace("remap = { Key = \"group_key\" }", "remap = { Key = \"k\" }"), "unknown remap key");
        rejects(|t| t.replace("reason = \"never\"", "reason = \" \""), "empty reason");
        rejects(|t| t.replace("reason = \"never\"", "reason = \"never\"\nextra = 1"), "unknown field");
        rejects(|t| t.replace("test = [\"in_scope\", \"gpio\"]", "test = []"), "empty condition list");
        rejects(|t| t.replace("values = { test = [9000],", "values = { test = [],"), "empty value list");
        rejects(|t| t.replace("nodes = [\"Reset\"]", "nodes = [\"Re set\"]"), "not a node name");
        rejects(
            |t| t.replace("[[rule]]\nid = \"b\"", "[[call]]\nname = \"spinBad\"\ntest = \"deny\"\nproduction = \"deny\"\nreason = \"x\"\n[[rule]]\nid = \"b\""),
            "listed twice",
        );
    }

    #[test]
    fn json_is_deterministic_and_escaped() {
        let t = table();
        let json = t.to_json();
        assert_eq!(json, t.to_json());
        assert!(json.ends_with("]\n}\n"));
        assert!(json.contains("\"values\": {\"test\": [9000], \"production\": [9000, 1500]}"));
        assert!(json.contains("\"remap\": {\"Key\": \"group_key\"}"));
        assert!(json.contains("\"test\": [\"in_scope\", \"gpio\"]"));
        assert_eq!(json_str("a\"b\\c\n\u{1}"), "\"a\\\"b\\\\c\\n\\u0001\"");
        assert_eq!(json_values(&[NodeValue::Float(1.0), NodeValue::Bool(true), NodeValue::Str("x".into())]), "[1.0, true, \"x\"]");
    }
}
