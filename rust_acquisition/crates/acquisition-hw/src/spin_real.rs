//! The real `SpinApi` backend of the engine (plan §4.1, WP60).
//!
//! The FFI implementation of the `spin-api` traits is
//! `spinnaker::system::System`; every node write, command, `Init` and
//! discovery call it makes is checked by the `SafetyPolicy` inside that
//! crate. This module adds what a run on shared hardware needs on top
//! (plan §9.2, §9.3), as a wrapper that is itself a [`SpinApi`], so the engine
//! runs on it unchanged:
//!
//! * [`open_with`] / [`open`]: the system with the [`WriteLog`] as its event
//!   sink (H1's Rust write log);
//! * [`GatedSpin`]: every camera handle is a [`GatedCamera`], whose
//!   - `init` runs the **pre-Init gate** (allowlist, TL `DeviceAccessStatus`
//!     one of [`ACCESS_OK`], host evidence) before the SDK call and the **post-Init
//!     found-state check** (`GevSCPSPacketSize`, `GevIEEE1588`) before any
//!     write, with `DeInit` and an error if it fails;
//!   - camera nodemap records each node's **found value before the first
//!     write reaches it** (the port of `harness/restore.py: CameraSnapshot`);
//!   - `deinit` first **restores** those nodes in the plan's order (the port
//!     of `restore.restore_camera`), through the same policy-checked nodes;
//!   - `begin_acquisition` / `end_acquisition` add stream markers to the
//!     write log and, on request, take the settings dumps of
//!     `harness/settings_diff.py`.
//! * [`h2_safe_errors`]: the error-text samples of hardware test H2, with the
//!   per-code fallback table of `spin_api::surface` next to each.
//!
//! Everything here is generic over [`SpinApi`], so it is tested on
//! `ScriptedSpin` and on the counting C-level fake without an SDK. Only
//! [`open`] needs the `link-spinnaker` feature.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use spin_api::policy::SafetyPolicy;
use spin_api::surface::fallback_message;
use spin_api::{
    AccessMode, Discover, GrabTimeout, InterfaceOps, InterfaceType, LibraryVersion, Node, NodeMap,
    NodeMapKind, NodeValue, PolicyOp, RawCamera, SpinApi, SpinError, SpinErrorCode, SpinResult,
    StreamOps,
};
use spinnaker::system::sdk::Sdk;
pub use spinnaker::system::System;

use crate::watch::PtpReading;
use crate::write_log::{value_json, WriteLog};

/// `DeviceAccessStatus` of a camera nobody holds.
pub const ACCESS_READ_WRITE: &str = "ReadWrite";
/// The `DeviceAccessStatus` values the pre-Init gate accepts
/// (`harness/safety.py: ACCESS_OK`). Owner decision D33 (2026-12-09):
/// Spinnaker 4.2 reports `OpenReadOnly` before `Init` on this network even
/// when no host holds the control channel (H0 GVCP capture: CCP = 0 on all
/// 25 cameras); `Init` itself still fails if another host has control.
pub const ACCESS_OK: [&str; 2] = [ACCESS_READ_WRITE, "OpenReadOnly"];
/// The jumbo packet size every camera must be found at (or be allowed to
/// change to), plan §9.2.
pub const PACKET_SIZE: i64 = 9000;
/// `GevIEEE1588Status` of a camera that is (or may be) the grandmaster.
pub const PTP_STATUS_MASTER: &str = "Master";
/// The command that latches the PTP data set.
pub const PTP_LATCH: &str = "GevIEEE1588DataSetLatch";
/// `GevIEEE1588Status` of a synchronised camera.
pub const PTP_STATUS_SLAVE: &str = "Slave";

/// Never restored: guaranteed, or recorded and accepted, by the post-Init
/// found-state check (`restore.EXCLUDED`). The packet size is restored after
/// all when a run writes another one than [`PACKET_SIZE`].
pub const EXCLUDED: [&str; 2] = ["GevSCPSPacketSize", "GevIEEE1588"];

/// The selector each selector-qualified node is read and written under
/// (`restore.SELECTOR_OF`).
pub const SELECTOR_OF: [(&str, &str); 12] = [
    ("LineMode", "LineSelector"),
    ("V3_3Enable", "LineSelector"),
    ("ChunkEnable", "ChunkSelector"),
    ("SerialPortSource", "SerialPortSelector"),
    ("SerialPortBaudRate", "SerialPortSelector"),
    ("SerialPortDataBits", "SerialPortSelector"),
    ("SerialPortStopBits", "SerialPortSelector"),
    ("SerialPortParity", "SerialPortSelector"),
    ("TriggerMode", "TriggerSelector"),
    ("TriggerSource", "TriggerSelector"),
    ("TriggerActivation", "TriggerSelector"),
    ("TriggerOverlap", "TriggerSelector"),
];

fn selector_of(node: &str) -> Option<&'static str> {
    SELECTOR_OF.iter().find(|(n, _)| *n == node).map(|(_, s)| *s)
}

/// The nodes of a settings dump (`settings_diff.DUMP_PLAN`).
pub const DUMP_PLAN: [(NodeMapKind, &str, &[&str]); 3] = [
    (
        NodeMapKind::Camera,
        "camera",
        &[
            "BinningHorizontal", "BinningVertical", "Width", "Height", "WidthMax", "HeightMax",
            "OffsetX", "OffsetY", "ReverseX", "ReverseY", "ExposureAuto", "ExposureTime",
            "GainAuto", "GevSCPSPacketSize", "GevSCPD", "LineSelector", "LineMode", "V3_3Enable",
            "ChunkModeActive", "ChunkSelector", "ChunkEnable", "ActionDeviceKey",
            "ActionGroupKey", "ActionGroupMask", "TriggerSelector", "TriggerMode",
            "TriggerSource", "TriggerActivation", "TriggerOverlap", "SerialPortSelector",
            "SerialPortSource", "SerialPortBaudRate", "SerialPortDataBits", "SerialPortStopBits",
            "SerialPortParity", "GevIEEE1588", "GevIEEE1588Mode", "GevIEEE1588Status",
            "PixelFormat", "AcquisitionMode", "AcquisitionFrameRate",
            "AcquisitionFrameRateEnable", "AcquisitionResultingFrameRate",
            "DeviceLinkThroughputLimit", "DeviceLinkSpeed", "GevLinkSpeed",
            "GevIEEE1588DomainNumber", "PtpDomainNumber", "GevIEEE1588ClockAccuracy", "Gain",
            "DeviceTemperature", "TransferQueueOverflowCount", "TimestampLatchValue",
            "GevIEEE1588OffsetFromMasterLatched",
        ],
    ),
    (
        NodeMapKind::TlStream,
        "tl_stream",
        &[
            "StreamBufferCountMode", "StreamBufferCountManual", "StreamBufferCountResult",
            "StreamBufferHandlingMode", "StreamPacketsPerFrameCount", "StreamMissedPacketCount",
            "StreamLostFrameCount", "StreamDroppedFrameCount", "StreamPacketResendRequestCount",
            "StreamPacketResendRequestedPacketCount", "StreamPacketResendReceivedPacketCount",
            "StreamIncompleteFrameCount",
        ],
    ),
    (
        NodeMapKind::TlDevice,
        "tl_device",
        &["DeviceAccessStatus", "GevDeviceIPAddress", "GevDeviceSubnetMask", "GevDeviceLinkSpeed"],
    ),
];

// ---------------------------------------------------------------------------
// Opening the system
// ---------------------------------------------------------------------------

/// Open the system through an explicit function table (the linked SDK, or a
/// C-level fake in tests) with `log` as its event sink.
///
/// # Errors
///
/// What `System::open_with` refuses or the SDK reports: the parity policy,
/// `MCT_NO_HW=1` on the real table, a version mismatch.
pub fn open_with(
    sdk: &'static Sdk,
    policy: Arc<SafetyPolicy>,
    log: &Arc<WriteLog>,
) -> SpinResult<System> {
    System::open_with(sdk, policy, Some(log.sink()))
}

/// Open the system of the linked `libSpinnaker_C`.
///
/// # Errors
///
/// As [`open_with`]. Refused when `MCT_NO_HW=1`.
#[cfg(feature = "link-spinnaker")]
pub fn open(policy: Arc<SafetyPolicy>, log: &Arc<WriteLog>) -> SpinResult<System> {
    spinnaker::system::no_hw_guard(std::env::var(spinnaker::system::ENV_NO_HW).ok().as_deref())?;
    open_with(Sdk::real(), policy, log)
}

// ---------------------------------------------------------------------------
// The gate
// ---------------------------------------------------------------------------

/// The host half of the pre-Init gate (plan §9.2): the camera NIC is idle,
/// no production listener, the production endpoints are not busy, the
/// allocation window contains now. `rs_engine` implements it with
/// `gate::PythonGate` in `init` mode, i.e. the harness's own checks.
pub trait HostEvidence: Send + Sync {
    /// `Err(reason)` if an `Init` must not happen now.
    fn check(&self) -> Result<(), String>;
}

/// No host evidence is required (simulations).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoHostEvidence;

impl HostEvidence for NoHostEvidence {
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
}

/// How the pre-Init gate treats the TL-device `DeviceAccessStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessRule {
    /// The node must exist and read one of [`ACCESS_OK`] (hardware).
    Required,
    /// Checked when the node exists (nodemap fixtures without it).
    IfPresent,
}

/// Which cameras may be found at a packet size other than 9000
/// (`ALLOCATION.yaml: allow_packet_size_change`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PacketSizeChange {
    /// None: such a camera is released again without a write.
    #[default]
    Never,
    /// These serials.
    Serials(BTreeSet<String>),
}

impl PacketSizeChange {
    fn allows(&self, serial: &str) -> bool {
        match self {
            Self::Never => false,
            Self::Serials(set) => set.contains(serial),
        }
    }
}

/// What an [`InitGate`] enforces.
#[derive(Debug, Clone)]
pub struct GateConfig {
    /// The only cameras that may be initialised (`MCT_HW_ALLOWLIST`).
    pub allowlist: BTreeSet<String>,
    /// The `DeviceAccessStatus` rule.
    pub access: AccessRule,
    /// Cameras that may be found at another packet size.
    pub packet_size_change: PacketSizeChange,
    /// The PTP gate was open when the run started (`allow_ptp_enable` and a
    /// `production_idle_window` that contains now): a camera found with
    /// `GevIEEE1588 == False` may be initialised (configure will enable it),
    /// as long as no allowlisted camera has read `Master`
    /// ([`InitGate::ptp_gate_open`]).
    pub ptp_gate_open: bool,
    /// Snapshot found values and restore them before `DeInit`.
    pub restore: bool,
    /// Take the `after_configure` / `after_run` settings dumps.
    pub settings_dump: bool,
    /// How long one positive host-evidence result stays valid.
    pub evidence_ttl: Duration,
}

impl GateConfig {
    /// The hardware rules for an allowlist: access status required, no packet
    /// size change, PTP gate closed, restore on, no dump, evidence valid 5 s.
    pub fn hardware<I, S>(allowlist: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            allowlist: allowlist.into_iter().map(Into::into).collect(),
            access: AccessRule::Required,
            packet_size_change: PacketSizeChange::Never,
            ptp_gate_open: false,
            restore: true,
            settings_dump: false,
            evidence_ttl: Duration::from_secs(5),
        }
    }
}

/// One node's found value (`restore.Entry`).
#[derive(Debug, Clone, PartialEq)]
struct SnapEntry {
    node: String,
    found: NodeValue,
    selector: Option<&'static str>,
    selector_value: Option<NodeValue>,
}

/// What one camera looked like before this run wrote to it
/// (`restore.CameraSnapshot`).
#[derive(Debug, Default)]
struct Snapshot {
    entries: Vec<SnapEntry>,
    /// selector → found value, in order of first touch.
    selector_found: Vec<(&'static str, NodeValue)>,
    selector_now: BTreeMap<&'static str, Option<NodeValue>>,
    /// Nodes written that are write-only (`restore.CameraSnapshot.write_only`;
    /// on BFS-PGE-31S4C: `ActionDeviceKey`): no found value, not restored,
    /// listed in the report. With the selector value at the first write.
    write_only: Vec<(String, Option<NodeValue>)>,
}

/// What reading a node gave just before its first write.
#[derive(Debug, Clone, PartialEq)]
enum FoundRead {
    /// The found value.
    Value(NodeValue),
    /// The node's access mode is `WO`: it has no readable value (PySpin
    /// raises `Node is not readable. [-2006]`).
    WriteOnly,
    /// The read failed, or the node is neither readable nor write-only.
    Unreadable,
}

impl FoundRead {
    fn value(self) -> Option<NodeValue> {
        match self {
            Self::Value(value) => Some(value),
            Self::WriteOnly | Self::Unreadable => None,
        }
    }
}

#[derive(Default)]
struct GateState {
    evidence_at: Option<Instant>,
    inits: Vec<String>,
    found: BTreeMap<String, Value>,
    snapshots: BTreeMap<String, Arc<Mutex<Snapshot>>>,
    restores: BTreeMap<String, Value>,
    /// Per camera: the write-only nodes its snapshot recorded (not restored).
    write_only: BTreeMap<String, Vec<String>>,
    dumps: [BTreeMap<String, Value>; 2],
    released: BTreeSet<String>,
    /// An allowlisted camera read `GevIEEE1588Status == Master` (latched).
    master_seen: bool,
    /// Cameras accepted with `GevIEEE1588 == False`: configure enables PTP
    /// on them, which arms the watchdog's convergence gate.
    ptp_enabled: BTreeSet<String>,
    /// Closed (`set_ptp_window(false)`) when a `Master` is seen.
    policy: Option<Arc<SafetyPolicy>>,
    /// `rs_engine reset --allow-ptp-master`: a `Master` on one of these is
    /// still latched (`master_seen`), but does not close the policy's PTP
    /// window, so that its `DeviceReset` (PTP-affecting) stays allowed.
    keep_window_for: BTreeSet<String>,
    /// A between-run PTP sample is being taken ([`InitGate::begin_ptp_sample`]).
    ptp_sampling: bool,
    /// The readings of the sample in progress.
    ptp_readings: BTreeMap<String, PtpReading>,
}

/// The pre-Init gate, the found-state check, the snapshot and the restore of
/// one run. Shared by every handle of a [`GatedSpin`].
pub struct InitGate {
    cfg: GateConfig,
    host: Arc<dyn HostEvidence>,
    log: Option<Arc<WriteLog>>,
    state: Mutex<GateState>,
}

impl std::fmt::Debug for InitGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InitGate").field("cfg", &self.cfg).finish_non_exhaustive()
    }
}

fn denied(serial: &str, op: PolicyOp, reason: String) -> SpinError {
    SpinError::PolicyDenied { kind: NodeMapKind::Camera, target: serial.to_owned(), op, reason }
}

/// Read a node the way simple_pyspin does: `ToString()` for an enumeration,
/// `GetValue()` otherwise.
fn read_node<N: Node>(node: &N) -> SpinResult<NodeValue> {
    match node.interface_type() {
        InterfaceType::Enumeration => node.to_string_value().map(NodeValue::Str),
        _ => node.get_value(),
    }
}

fn write_node<N: Node>(node: &N, value: &NodeValue) -> SpinResult<()> {
    match (node.interface_type(), value) {
        (InterfaceType::Enumeration, NodeValue::Str(symbol)) => node.from_string(symbol),
        _ => node.set_value(value, true),
    }
}

/// The value of `name` in `map` (an enumeration as its symbol), or `None` if
/// the node is absent or unreadable.
pub fn read_named<M: NodeMap>(map: &M, name: &str) -> Option<NodeValue> {
    let node = map.node(name).ok().flatten()?;
    if !node.access_mode().is_ok_and(AccessMode::is_readable) {
        return None;
    }
    read_node(&node).ok()
}

fn write_named<M: NodeMap>(map: &M, name: &str, value: &NodeValue) -> SpinResult<()> {
    match map.node(name)? {
        Some(node) => write_node(&node, value),
        None => Err(SpinError::unknown_property(name)),
    }
}

/// `restore.same_value`: numbers compare as numbers, the rest exactly.
fn same_value(a: &NodeValue, b: &NodeValue) -> bool {
    let number = |v: &NodeValue| match v {
        NodeValue::Int(i) => Some(*i as f64),
        NodeValue::Float(f) => Some(*f),
        _ => None,
    };
    match (number(a), number(b)) {
        (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(1.0),
        _ => a == b,
    }
}

impl InitGate {
    /// A gate with these rules. `log` receives the phase changes of the
    /// restore and the stream markers.
    pub fn new(
        cfg: GateConfig,
        host: Arc<dyn HostEvidence>,
        log: Option<Arc<WriteLog>>,
    ) -> Arc<Self> {
        Arc::new(Self { cfg, host, log, state: Mutex::new(GateState::default()) })
    }

    /// The rules.
    pub fn config(&self) -> &GateConfig {
        &self.cfg
    }

    /// The policy whose PTP window this gate closes when a camera reads
    /// `Master`.
    pub fn close_ptp_window_of(&self, policy: Arc<SafetyPolicy>) {
        self.state.lock().policy = Some(policy);
    }

    /// Latch "an allowlisted camera read `GevIEEE1588Status == Master`" (plan
    /// §9.3 PTP gate, condition (b)): the PTP gate stays closed for the rest
    /// of the run, here and in the `SafetyPolicy`.
    pub fn note_master(&self, serial: &str) {
        let policy = {
            let mut state = self.state.lock();
            state.master_seen = true;
            if state.keep_window_for.contains(serial) {
                tracing::warn!(%serial, "camera reads Master; allowed for reset: the policy's PTP window stays open");
                return;
            }
            state.policy.clone()
        };
        if let Some(policy) = policy {
            policy.set_ptp_window(false);
        }
        tracing::warn!(%serial, "camera reads GevIEEE1588Status == Master: the PTP gate is closed");
    }

    /// `rs_engine reset --allow-ptp-master`: a `Master` read on one of
    /// `serials` does not close the policy's PTP window (see
    /// [`InitGate::note_master`]). Used by the reset command only.
    pub fn keep_ptp_window_for<I: IntoIterator<Item = String>>(&self, serials: I) {
        self.state.lock().keep_window_for.extend(serials);
    }

    /// Whether a `Master` was seen.
    pub fn master_seen(&self) -> bool {
        self.state.lock().master_seen
    }

    /// The PTP gate now: open at the start of the run and no `Master` seen
    /// (`harness/safety.py: ptp_window_open`).
    pub fn ptp_gate_open(&self) -> bool {
        self.cfg.ptp_gate_open && !self.master_seen()
    }

    /// Start a between-run PTP sample (plan §9.3 Watchdog (a)). Until
    /// [`InitGate::end_ptp_sample`], every `GevIEEE1588DataSetLatch` a held
    /// camera executes (the engine's own `get_camera_status()` executes one
    /// per camera) is followed by a read of `GevIEEE1588Status` and of the
    /// latched offset on the same handle. Outside a sample nothing is added,
    /// so a recorded trial makes no extra GVCP read.
    pub fn begin_ptp_sample(&self) {
        let mut state = self.state.lock();
        state.ptp_readings.clear();
        state.ptp_sampling = true;
    }

    /// End the sample and return one reading per camera that latched.
    pub fn end_ptp_sample(&self) -> BTreeMap<String, PtpReading> {
        let mut state = self.state.lock();
        state.ptp_sampling = false;
        std::mem::take(&mut state.ptp_readings)
    }

    /// Called after a successful `GevIEEE1588DataSetLatch` on `serial`.
    fn after_latch(&self, serial: &str, read: &dyn Fn(&str) -> Option<NodeValue>) {
        if !self.state.lock().ptp_sampling {
            return;
        }
        let status = match read("GevIEEE1588Status") {
            Some(NodeValue::Str(status)) => Some(status),
            _ => None,
        };
        let offset_ns = read("GevIEEE1588OffsetFromMasterLatched").and_then(|value| value.as_int());
        if status.as_deref() == Some(PTP_STATUS_MASTER) {
            self.note_master(serial);
        }
        self.state.lock().ptp_readings.insert(serial.to_owned(), PtpReading { status, offset_ns });
    }

    /// The cameras accepted with `GevIEEE1588 == False` (PTP is enabled on
    /// them by configure).
    pub fn ptp_enabled(&self) -> BTreeSet<String> {
        self.state.lock().ptp_enabled.clone()
    }

    fn host_evidence(&self) -> Result<(), String> {
        let fresh = self
            .state
            .lock()
            .evidence_at
            .is_some_and(|at| at.elapsed() < self.cfg.evidence_ttl);
        if fresh {
            return Ok(());
        }
        // Not under the state lock: the check measures the NIC for seconds.
        self.host.check()?;
        self.state.lock().evidence_at = Some(Instant::now());
        Ok(())
    }

    /// The pre-Init gate for the camera `serial`.
    fn pre_init<C: RawCamera>(&self, serial: Option<&str>, camera: &C) -> SpinResult<()> {
        let Some(serial) = serial else {
            return Err(denied("?", PolicyOp::Init, "the camera's serial cannot be read".to_owned()));
        };
        let refuse = |reason: String| Err(denied(serial, PolicyOp::Init, reason));
        if !self.cfg.allowlist.contains(serial) {
            return refuse("pre-Init gate: the camera is not in the allowlist".to_owned());
        }
        let status = camera
            .node_map(NodeMapKind::TlDevice)
            .ok()
            .and_then(|map| read_named(&map, "DeviceAccessStatus"));
        match (&status, self.cfg.access) {
            (Some(NodeValue::Str(text)), _) if ACCESS_OK.contains(&text.as_str()) => {}
            (None, AccessRule::IfPresent) => {}
            (found, _) => {
                return refuse(format!(
                    "pre-Init gate: DeviceAccessStatus is {found:?}, not one of {ACCESS_OK:?}: \
                     another host may own the camera"
                ));
            }
        }
        if let Err(reason) = self.host_evidence() {
            return refuse(format!("pre-Init gate: {reason}"));
        }
        Ok(())
    }

    /// The post-Init found-state check, before any write (plan §9.2).
    fn post_init<C: RawCamera>(&self, serial: &str, camera: &C) -> SpinResult<()> {
        let map = camera.node_map(NodeMapKind::Camera)?;
        let packet_size = read_named(&map, "GevSCPSPacketSize");
        let ptp = read_named(&map, "GevIEEE1588");
        let ptp_status = read_named(&map, "GevIEEE1588Status");
        if matches!(&ptp_status, Some(NodeValue::Str(status)) if status == PTP_STATUS_MASTER) {
            self.note_master(serial);
        }
        let mut problems = Vec::new();
        let mut enabled = false;
        match packet_size.as_ref().and_then(NodeValue::as_int) {
            Some(PACKET_SIZE) => {}
            Some(_) if self.cfg.packet_size_change.allows(serial) => {}
            other => problems.push(format!(
                "GevSCPSPacketSize is {other:?}, not {PACKET_SIZE}, and the allocation does not \
                 list the camera under allow_packet_size_change"
            )),
        }
        match ptp.as_ref().and_then(NodeValue::as_bool) {
            Some(true) => {}
            Some(false) if self.ptp_gate_open() => enabled = true,
            other => problems.push(format!(
                "GevIEEE1588 is {other:?} and the PTP gate is closed (enabling PTP needs \
                 allow_ptp_enable, a production_idle_window that contains now, and no \
                 allowlisted camera reading GevIEEE1588Status == Master)"
            )),
        }
        let mut state = self.state.lock();
        if enabled && problems.is_empty() {
            state.ptp_enabled.insert(serial.to_owned());
        }
        state.inits.push(serial.to_owned());
        state.found.insert(
            serial.to_owned(),
            json!({
                "GevSCPSPacketSize": packet_size.as_ref().map(value_json),
                "GevIEEE1588": ptp.as_ref().map(value_json),
                "GevIEEE1588Status": ptp_status.as_ref().map(value_json),
                "accepted": problems.is_empty(),
                "problems": problems,
            }),
        );
        drop(state);
        if problems.is_empty() {
            Ok(())
        } else {
            Err(denied(serial, PolicyOp::Init, format!("found-state check: {}", problems.join("; "))))
        }
    }

    fn snapshot_of(&self, serial: &str) -> Arc<Mutex<Snapshot>> {
        Arc::clone(self.state.lock().snapshots.entry(serial.to_owned()).or_default())
    }

    /// `CameraSnapshot.before_write`: record the found value of `node` if
    /// this is its first write. `written` is the value about to be written if
    /// it names a selector entry (`None` for `SetIntValue`).
    fn before_write(
        &self,
        serial: &str,
        node: &str,
        written: Option<NodeValue>,
        read_this: &dyn Fn() -> FoundRead,
        read_other: &dyn Fn(&str) -> Option<NodeValue>,
    ) -> SpinResult<()> {
        let standard_packets = node == "GevSCPSPacketSize"
            && written.as_ref().and_then(NodeValue::as_int) != Some(PACKET_SIZE);
        if EXCLUDED.contains(&node) && !standard_packets {
            return Ok(());
        }
        let need = |value: Option<NodeValue>, name: &str| {
            value.ok_or_else(|| SpinError::PolicyDenied {
                kind: NodeMapKind::Camera,
                target: name.to_owned(),
                op: PolicyOp::Write,
                reason: format!(
                    "the found value of {name} cannot be read, so it could not be restored \
                     (camera {serial})"
                ),
            })
        };
        let snapshot = self.snapshot_of(serial);
        let mut snapshot = snapshot.lock();
        if let Some(selector) = SELECTOR_OF.iter().map(|(_, s)| *s).find(|s| *s == node) {
            if !snapshot.selector_found.iter().any(|(s, _)| *s == selector) {
                let found = need(read_this().value(), node)?;
                snapshot.selector_found.push((selector, found));
            }
            snapshot.selector_now.insert(selector, written);
            return Ok(());
        }
        let selector = selector_of(node);
        let mut selector_value = None;
        if let Some(selector) = selector {
            selector_value = snapshot.selector_now.get(selector).cloned().flatten();
            if selector_value.is_none() {
                let now = need(read_other(selector), selector)?;
                snapshot.selector_now.insert(selector, Some(now.clone()));
                if !snapshot.selector_found.iter().any(|(s, _)| *s == selector) {
                    snapshot.selector_found.push((selector, now.clone()));
                }
                selector_value = Some(now);
            }
        }
        if snapshot.entries.iter().any(|e| e.node == node && e.selector_value == selector_value) {
            return Ok(());
        }
        if snapshot.write_only.iter().any(|(n, s)| n == node && *s == selector_value) {
            return Ok(());
        }
        let found = match read_this() {
            // As `restore.py` since the first hardware run (2026-12-09): a
            // write-only node has nothing to restore; record it and allow the
            // write. Anything else that cannot be read still refuses it.
            FoundRead::WriteOnly => {
                snapshot.write_only.push((node.to_owned(), selector_value));
                return Ok(());
            }
            other => need(other.value(), node)?,
        };
        snapshot.entries.push(SnapEntry { node: node.to_owned(), found, selector, selector_value });
        Ok(())
    }

    fn dump<C: RawCamera>(&self, label: usize, serial: &str, camera: &C) {
        if !self.cfg.settings_dump || self.state.lock().dumps[label].contains_key(serial) {
            return;
        }
        let mut document = Map::new();
        for (kind, name, nodes) in DUMP_PLAN {
            let map = camera.node_map(kind).ok();
            let values: Map<String, Value> = nodes
                .iter()
                .map(|node| {
                    let value = map.as_ref().and_then(|m| read_named(m, node));
                    ((*node).to_owned(), value.as_ref().map_or(Value::Null, value_json))
                })
                .collect();
            document.insert(name.to_owned(), Value::Object(values));
        }
        self.state.lock().dumps[label].insert(serial.to_owned(), Value::Object(document));
    }

    /// `restore.restore_camera` up to the release: the plan's §9.3 order.
    /// Never fails: a restore write that fails is recorded and the remaining
    /// restores continue.
    fn restore<C: RawCamera>(&self, serial: &str, camera: &mut C) -> (Vec<Value>, Vec<Value>) {
        let snapshot = self.state.lock().snapshots.remove(serial);
        let snapshot = snapshot.map(|s| std::mem::take(&mut *s.lock())).unwrap_or_default();
        if !snapshot.write_only.is_empty() {
            let names = snapshot.write_only.iter().map(|(node, _)| node.clone()).collect();
            self.state.lock().write_only.insert(serial.to_owned(), names);
        }
        let mut steps: Vec<Value> = Vec::new();
        let mut failures: Vec<Value> = Vec::new();

        // 1. stop streaming (if in doubt, try to stop)
        if camera.is_streaming().unwrap_or(true) {
            let result = camera.end_acquisition();
            let mut step = json!({"action": "end_acquisition", "node": null, "value": null,
                                  "ok": result.is_ok()});
            if let Err(error) = result {
                step["error"] = json!(error.to_string());
                failures.push(json!({"node": "EndAcquisition", "selector_value": null,
                                     "error": error.to_string()}));
            }
            steps.push(step);
        }
        let map = match camera.node_map(NodeMapKind::Camera) {
            Ok(map) => map,
            Err(error) => {
                if !snapshot.entries.is_empty() || !snapshot.selector_found.is_empty() {
                    failures.push(json!({"node": null, "selector_value": null,
                                         "error": format!("camera nodemap: {error}")}));
                }
                return (steps, failures);
            }
        };
        let mut selector_now: BTreeMap<&'static str, Option<NodeValue>> = BTreeMap::new();
        let attempt = |steps: &mut Vec<Value>,
                           action: &str,
                           node: &str,
                           value: &NodeValue,
                           verify: bool|
         -> bool {
            let mut step = json!({"action": action, "node": node, "value": value_json(value),
                                  "ok": true});
            match write_named(&map, node, value) {
                Ok(()) if verify => match read_named(&map, node) {
                    Some(back) => {
                        step["read_back"] = value_json(&back);
                        if !same_value(value, &back) {
                            step["ok"] = json!(false);
                            step["error"] = json!(format!("read back {back:?}, expected {value:?}"));
                        }
                    }
                    None => {
                        step["ok"] = json!(false);
                        step["error"] = json!("the restored value cannot be read back");
                    }
                },
                Ok(()) => {}
                Err(error) => {
                    step["ok"] = json!(false);
                    step["error"] = json!(format!("{}: {error}", error.python_type_name()));
                }
            }
            let ok = step["ok"] == json!(true);
            steps.push(step);
            ok
        };
        let mut put_back = |steps: &mut Vec<Value>, entry: &SnapEntry, action: &str| -> bool {
            if let (Some(selector), Some(value)) = (entry.selector, &entry.selector_value) {
                if selector_now.get(selector).cloned().flatten().as_ref() != Some(value) {
                    let ok = attempt(steps, "select", selector, value, false);
                    selector_now.insert(selector, ok.then(|| value.clone()));
                    if !ok {
                        return false;
                    }
                }
            }
            attempt(steps, action, &entry.node, &entry.found, true)
        };
        let fail = |failures: &mut Vec<Value>, steps: &[Value], node: &str, sel: Option<&NodeValue>| {
            failures.push(json!({
                "node": node,
                "selector_value": sel.map(value_json),
                "error": steps.last().and_then(|s| s.get("error")).cloned().unwrap_or(Value::Null),
            }));
        };

        let (trigger_modes, others): (Vec<&SnapEntry>, Vec<&SnapEntry>) =
            snapshot.entries.iter().partition(|e| e.node == "TriggerMode");
        // 2. triggers off first
        if !trigger_modes.is_empty() {
            let off = NodeValue::from("Off");
            let mut step = json!({"action": "trigger_off", "node": "TriggerMode", "value": "Off",
                                  "ok": true});
            if let Err(error) = write_named(&map, "TriggerMode", &off) {
                step["ok"] = json!(false);
                step["error"] = json!(format!("{}: {error}", error.python_type_name()));
            }
            let ok = step["ok"] == json!(true);
            steps.push(step);
            if !ok {
                fail(&mut failures, &steps, "TriggerMode", None);
            }
        }
        // 3. everything else in reverse write order, one retry
        let mut pending = Vec::new();
        for entry in others.iter().rev() {
            if !put_back(&mut steps, entry, "restore") {
                pending.push(*entry);
            }
        }
        for entry in pending {
            if !put_back(&mut steps, entry, "restore_retry") {
                fail(&mut failures, &steps, &entry.node, entry.selector_value.as_ref());
            }
        }
        // 4. the found TriggerMode last
        for entry in trigger_modes.iter().rev() {
            if !put_back(&mut steps, entry, "restore") {
                fail(&mut failures, &steps, &entry.node, entry.selector_value.as_ref());
            }
        }
        // 5. the selectors' own found values
        for (selector, found) in snapshot.selector_found.iter().rev() {
            if !attempt(&mut steps, "restore_selector", selector, found, true) {
                fail(&mut failures, &steps, selector, None);
            }
        }
        (steps, failures)
    }

    /// Everything before `DeInit`: the `after_run` dump and the restore.
    fn pre_deinit<C: RawCamera>(&self, serial: &str, camera: &mut C) -> Option<(Vec<Value>, Vec<Value>)> {
        self.dump(1, serial, camera);
        if !self.cfg.restore {
            return None;
        }
        let thread_phase = self.log.as_ref().map(|log| log.thread_phase("restore"));
        // As `restore.py` (`guard.restore_scope()`): the found camera action
        // keys are written back as found, not remapped to the test keys.
        let policy = self.state.lock().policy.clone();
        let scope = policy.as_ref().map(|policy| policy.restore_scope());
        let outcome = self.restore(serial, camera);
        drop(scope);
        drop(thread_phase);
        Some(outcome)
    }

    fn post_deinit<C: RawCamera>(
        &self,
        serial: &str,
        camera: &C,
        restore: Option<(Vec<Value>, Vec<Value>)>,
        result: &SpinResult<()>,
    ) {
        let mut state = self.state.lock();
        if result.is_ok() {
            state.released.insert(serial.to_owned());
        }
        let Some((mut steps, mut failures)) = restore else { return };
        let mut step = json!({"action": "release", "node": null, "value": null, "ok": result.is_ok()});
        if let Err(error) = result {
            step["error"] = json!(error.to_string());
            failures.push(json!({"node": "DeInit", "selector_value": null, "error": error.to_string()}));
        }
        steps.push(step);
        if failures.is_empty() {
            tracing::info!(%serial, "camera released as found");
        } else {
            tracing::error!(%serial, ?failures, "the camera was not fully restored");
        }
        let access = camera
            .node_map(NodeMapKind::TlDevice)
            .ok()
            .and_then(|map| read_named(&map, "DeviceAccessStatus"));
        if let Some(NodeValue::Str(status)) = &access {
            if !ACCESS_OK.contains(&status.as_str()) {
                failures.push(json!({"node": "DeviceAccessStatus", "selector_value": null,
                                     "error": format!("reads {status:?} after release")}));
            }
        }
        let write_only = state.write_only.remove(serial).unwrap_or_default();
        state.restores.insert(
            serial.to_owned(),
            json!({
                "serial": serial,
                "ok": failures.is_empty(),
                "steps": steps,
                "failures": failures,
                "write_only": write_only,
                "access_status": access.as_ref().map(value_json),
            }),
        );
    }

    /// The cameras this gate let through `Init`, in order (with repeats).
    pub fn inits(&self) -> Vec<String> {
        self.state.lock().inits.clone()
    }

    /// The cameras whose `DeInit` succeeded.
    pub fn released(&self) -> BTreeSet<String> {
        self.state.lock().released.clone()
    }

    /// Serials with found values that were never restored (handles dropped
    /// without `DeInit`).
    pub fn unrestored(&self) -> Vec<String> {
        self.state.lock().snapshots.keys().cloned().collect()
    }

    /// The gate's part of `REPORT.json` (`harness/settings_diff.py`):
    /// `found_state`, `restore` per serial, `settings_dump`, `released`.
    pub fn report(&self) -> Value {
        let state = self.state.lock();
        let initialised: BTreeSet<&String> = state.inits.iter().collect();
        let released = !initialised.is_empty() && initialised.iter().all(|s| state.released.contains(*s));
        let mut report = json!({
            "found_state": state.found,
            "restore": state.restores,
            "unrestored": state.snapshots.keys().collect::<Vec<_>>(),
            "initialised": initialised,
            "released": released,
            "ptp_master_seen": state.master_seen,
            "ptp_enabled": state.ptp_enabled,
        });
        if self.cfg.settings_dump {
            report["settings_dump"] = json!({
                "schema": "mct-settings-dump",
                "version": 1,
                "stack": "rust",
                "dumps": {"after_configure": state.dumps[0], "after_run": state.dumps[1]},
            });
        }
        report
    }
}

// ---------------------------------------------------------------------------
// The gated backend
// ---------------------------------------------------------------------------

/// A [`SpinApi`] whose cameras pass the [`InitGate`]. See the module docs.
pub struct GatedSpin<S: SpinApi> {
    inner: S,
    gate: Arc<InitGate>,
}

/// The backend `rs_engine` runs the engine on.
pub type RealSpin = GatedSpin<System>;

impl<S: SpinApi> GatedSpin<S> {
    /// Gate every camera of `inner`.
    pub fn new(inner: S, gate: Arc<InitGate>) -> Self {
        Self { inner, gate }
    }

    /// The gate.
    pub fn gate(&self) -> &Arc<InitGate> {
        &self.gate
    }

    /// The backend underneath.
    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn wrap(&self, camera: S::Camera) -> GatedCamera<S::Camera> {
        GatedCamera::new(camera, Arc::clone(&self.gate))
    }
}

impl<S: SpinApi> SpinApi for GatedSpin<S> {
    type Camera = GatedCamera<S::Camera>;
    type Interface = GatedInterface<S::Interface>;
    type NodeMap<'a>
        = S::NodeMap<'a>
    where
        Self: 'a;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        self.inner.library_version()
    }

    fn interfaces(&self) -> SpinResult<Vec<Self::Interface>> {
        Ok(self
            .inner
            .interfaces()?
            .into_iter()
            .map(|inner| GatedInterface { inner, gate: Arc::clone(&self.gate) })
            .collect())
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>> {
        Ok(self.inner.cameras(discover)?.into_iter().map(|c| self.wrap(c)).collect())
    }

    fn camera_by_serial(&self, discover: Discover, serial: &str) -> SpinResult<Option<Self::Camera>> {
        Ok(self.inner.camera_by_serial(discover, serial)?.map(|c| self.wrap(c)))
    }

    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<Self::Camera>> {
        Ok(self.inner.camera_by_index(discover, index)?.map(|c| self.wrap(c)))
    }

    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>> {
        self.inner.tl_node_map()
    }

    fn release_instance(&self) -> SpinResult<()> {
        self.inner.release_instance()
    }
}

/// An interface whose cameras are gated.
pub struct GatedInterface<I: InterfaceOps> {
    inner: I,
    gate: Arc<InitGate>,
}

impl<I: InterfaceOps> InterfaceOps for GatedInterface<I> {
    type Camera = GatedCamera<I::Camera>;
    type NodeMap<'a>
        = I::NodeMap<'a>
    where
        Self: 'a;

    fn update_cameras(&mut self) -> SpinResult<bool> {
        self.inner.update_cameras()
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>> {
        Ok(self
            .inner
            .cameras(discover)?
            .into_iter()
            .map(|camera| GatedCamera::new(camera, Arc::clone(&self.gate)))
            .collect())
    }

    fn is_in_use(&self) -> SpinResult<bool> {
        self.inner.is_in_use()
    }

    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>> {
        self.inner.tl_node_map()
    }
}

/// A camera handle behind the [`InitGate`].
pub struct GatedCamera<C: RawCamera> {
    inner: C,
    gate: Arc<InitGate>,
    /// `TLDevice.DeviceSerialNumber`, read at the first `init`.
    serial: OnceLock<Option<String>>,
}

impl<C: RawCamera> GatedCamera<C> {
    fn new(inner: C, gate: Arc<InitGate>) -> Self {
        Self { inner, gate, serial: OnceLock::new() }
    }

    fn read_serial(&self) -> Option<&str> {
        self.serial
            .get_or_init(|| {
                let map = self.inner.node_map(NodeMapKind::TlDevice).ok()?;
                match read_named(&map, "DeviceSerialNumber") {
                    Some(NodeValue::Str(serial)) if !serial.is_empty() => Some(serial),
                    _ => None,
                }
            })
            .as_deref()
    }

    fn known_serial(&self) -> Option<&str> {
        self.serial.get().and_then(|s| s.as_deref())
    }
}

impl<C: RawCamera> RawCamera for GatedCamera<C> {
    type NodeMap<'a>
        = GatedNodeMap<'a, C::NodeMap<'a>>
    where
        Self: 'a;
    type Stream = C::Stream;

    fn is_valid(&self) -> bool {
        self.inner.is_valid()
    }

    fn is_initialized(&self) -> SpinResult<bool> {
        self.inner.is_initialized()
    }

    fn is_streaming(&self) -> SpinResult<bool> {
        self.inner.is_streaming()
    }

    fn init(&mut self) -> SpinResult<()> {
        self.gate.pre_init(self.read_serial(), &self.inner)?;
        self.inner.init()?;
        let serial = self.known_serial().unwrap_or_default().to_owned();
        if let Err(refused) = self.gate.post_init(&serial, &self.inner) {
            // No write has happened: give the control channel back.
            if let Err(error) = self.inner.deinit() {
                tracing::warn!(%serial, %error, "DeInit after a refused found state failed");
            }
            return Err(refused);
        }
        Ok(())
    }

    fn deinit(&mut self) -> SpinResult<()> {
        let serial = self.known_serial().map(str::to_owned);
        let restore = match &serial {
            Some(serial) => self.gate.pre_deinit(serial, &mut self.inner),
            None => None,
        };
        let result = self.inner.deinit();
        if let Some(serial) = &serial {
            self.gate.post_deinit(serial, &self.inner, restore, &result);
        }
        result
    }

    fn begin_acquisition(&mut self) -> SpinResult<()> {
        if let Some(serial) = self.known_serial() {
            self.gate.dump(0, serial, &self.inner);
        }
        self.inner.begin_acquisition()?;
        if let (Some(log), Some(serial)) = (&self.gate.log, self.known_serial()) {
            log.marker("begin_acquisition", serial);
        }
        Ok(())
    }

    fn end_acquisition(&mut self) -> SpinResult<()> {
        self.inner.end_acquisition()?;
        if let (Some(log), Some(serial)) = (&self.gate.log, self.known_serial()) {
            log.marker("end_acquisition", serial);
        }
        Ok(())
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<Self::NodeMap<'_>> {
        let hook = match (kind, self.gate.cfg.restore, self.known_serial()) {
            (NodeMapKind::Camera, true, Some(serial)) => Some((&*self.gate, serial)),
            _ => None,
        };
        Ok(GatedNodeMap { inner: self.inner.node_map(kind)?, hook })
    }

    fn stream(&self) -> SpinResult<Self::Stream> {
        self.inner.stream()
    }
}

/// A camera nodemap that snapshots found values before first writes.
pub struct GatedNodeMap<'a, M: NodeMap> {
    inner: M,
    hook: Option<(&'a InitGate, &'a str)>,
}

impl<M: NodeMap> NodeMap for GatedNodeMap<'_, M> {
    type Node<'b>
        = GatedNode<'b, M>
    where
        Self: 'b;

    fn kind(&self) -> NodeMapKind {
        self.inner.kind()
    }

    fn node(&self, name: &str) -> SpinResult<Option<Self::Node<'_>>> {
        Ok(self.inner.node(name)?.map(|inner| GatedNode { inner, map: &self.inner, hook: self.hook }))
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        self.inner.node_index()
    }
}

/// A node of a [`GatedNodeMap`].
pub struct GatedNode<'b, M: NodeMap + 'b> {
    inner: M::Node<'b>,
    map: &'b M,
    hook: Option<(&'b InitGate, &'b str)>,
}

impl<M: NodeMap> GatedNode<'_, M> {
    fn before_write(&self, written: Option<NodeValue>) -> SpinResult<()> {
        let Some((gate, serial)) = self.hook else { return Ok(()) };
        let read_this = || match self.inner.access_mode() {
            Ok(mode) if mode.is_readable() => {
                read_node(&self.inner).map_or(FoundRead::Unreadable, FoundRead::Value)
            }
            Ok(AccessMode::WO) => FoundRead::WriteOnly,
            _ => FoundRead::Unreadable,
        };
        gate.before_write(
            serial,
            self.inner.name(),
            written,
            &read_this,
            &|name| read_named(self.map, name),
        )
    }
}

impl<M: NodeMap> Node for GatedNode<'_, M> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn interface_type(&self) -> InterfaceType {
        self.inner.interface_type()
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        self.inner.access_mode()
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        self.inner.get_value()
    }

    fn set_value(&self, value: &NodeValue, verify: bool) -> SpinResult<()> {
        self.before_write(Some(value.clone()))?;
        self.inner.set_value(value, verify)
    }

    fn int_max(&self) -> SpinResult<i64> {
        self.inner.int_max()
    }

    fn to_string_value(&self) -> SpinResult<String> {
        self.inner.to_string_value()
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        self.before_write(Some(NodeValue::from(text)))?;
        self.inner.from_string(text)
    }

    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>> {
        self.inner.enum_entry_int_value(symbol)
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        // The integer does not name the selector entry (`symbolic=False`).
        self.before_write(None)?;
        self.inner.enum_set_int_value(value)
    }

    fn execute(&self) -> SpinResult<()> {
        self.inner.execute()?;
        if let Some((gate, serial)) = self.hook {
            if self.inner.name() == PTP_LATCH {
                gate.after_latch(serial, &|name| read_named(self.map, name));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// H2: error texts
// ---------------------------------------------------------------------------

/// One provoked error of hardware test H2.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorSample {
    /// The provocation.
    pub case: &'static str,
    /// `type(e).__name__`, or `None` if the call succeeded.
    pub python_type: Option<&'static str>,
    /// The returned `spinError` code of a `SpinnakerException`.
    pub code: Option<i32>,
    /// `str(e)`: what the classifier and the envelopes see.
    pub text: Option<String>,
    /// For a `SpinnakerException`: whether its message is the fixed text of
    /// `spin_api::surface::fallback_message` for that code.
    pub message_is_fallback: Option<bool>,
}

impl ErrorSample {
    fn of<T>(case: &'static str, result: SpinResult<T>) -> Self {
        match result {
            Ok(_) => Self { case, python_type: None, code: None, text: None, message_is_fallback: None },
            Err(error) => {
                let fallback = match &error {
                    SpinError::Spinnaker { code, message } => Some(message == fallback_message(*code)),
                    _ => None,
                };
                Self {
                    case,
                    python_type: Some(error.python_type_name()),
                    code: error.code().map(|c| c.0),
                    text: Some(error.to_string()),
                    message_is_fallback: fallback,
                }
            }
        }
    }

    /// The JSON form (`h2_errors.json`).
    pub fn to_json(&self) -> Value {
        json!({
            "case": self.case,
            "raised": self.python_type.is_some(),
            "type": self.python_type,
            "code": self.code,
            "text": self.text,
            "message_is_fallback": self.message_is_fallback,
        })
    }
}

/// Provoke the safe errors of H2 on the camera `serial` and return their
/// codes and texts, for comparison with PySpin's on the same camera.
///
/// **Safe** means: one updating discovery (as every `simple_pyspin.Camera()`
/// construction makes), then calls on a handle that is never initialised. No
/// `Init`, no node write, no command; the SDK answers each call locally. The
/// cases:
///
/// | case | call on the un-initialised camera |
/// |---|---|
/// | `camera_nodemap_before_init` | `GetNodeMap()` and a read of `ExposureTime` |
/// | `begin_acquisition_before_init` | `BeginAcquisition()` |
/// | `end_acquisition_before_init` | `EndAcquisition()` |
/// | `get_next_image_before_init` | `GetNextImage(10)` |
/// | `unknown_tl_device_node` | `GetTLDeviceNodeMap().GetNode("MctNoSuchNode")` (PySpin: `None`) |
/// | `unknown_serial` | `GetBySerial("0")` (PySpin: an invalid pointer, no exception) |
///
/// # Errors
///
/// The discovery failed, or no camera has that serial.
pub fn h2_safe_errors<S: SpinApi>(spin: &S, serial: &str) -> SpinResult<Vec<ErrorSample>> {
    let Some(mut camera) = spin.camera_by_serial(Discover::PYSPIN_SYSTEM, serial)? else {
        return Err(SpinError::Camera(format!("camera {serial} is not visible")));
    };
    if camera.is_initialized()? {
        return Err(SpinError::Camera(format!(
            "camera {serial} is initialised in this process; H2 needs an un-initialised handle"
        )));
    }
    let mut samples = Vec::new();
    samples.push(ErrorSample::of(
        "camera_nodemap_before_init",
        camera.node_map(NodeMapKind::Camera).and_then(|map| {
            map.node("ExposureTime")?.map(|node| node.get_value()).transpose()
        }),
    ));
    samples.push(ErrorSample::of("begin_acquisition_before_init", camera.begin_acquisition()));
    samples.push(ErrorSample::of("end_acquisition_before_init", camera.end_acquisition()));
    samples.push(ErrorSample::of(
        "get_next_image_before_init",
        camera.stream().and_then(|mut stream| {
            stream.next_image(GrabTimeout::After(Duration::from_millis(10))).map(|_image| ())
        }),
    ));
    samples.push(ErrorSample::of(
        "unknown_tl_device_node",
        camera
            .node_map(NodeMapKind::TlDevice)
            .and_then(|map| map.node("MctNoSuchNode").map(|node| node.is_some())),
    ));
    drop(camera);
    samples.push(ErrorSample::of(
        "unknown_serial",
        spin.camera_by_serial(Discover { update_interfaces: false, update_cameras: false, ..Discover::PYSPIN_SYSTEM }, "0")
            .map(|camera| camera.is_some()),
    ));
    Ok(samples)
}

/// The per-code fallback table (`spin_api::surface::fallback_message`) as
/// `(code, text)`, for the H2 report: hardware replaces each text PySpin
/// shows differently.
pub fn fallback_table() -> Vec<(i32, &'static str)> {
    (-1022..=-1001)
        .rev()
        .chain((-2010..=-2001).rev())
        .map(|code| (code, fallback_message(SpinErrorCode(code))))
        .collect()
}

/// Compare Rust's H2 samples with PySpin's (`{"case", "type", "text"}`
/// objects, as `ErrorSample::to_json` writes them): the list of differences,
/// empty when every case has the same exception type and text.
pub fn h2_differences(rust: &[Value], python: &[Value]) -> Vec<String> {
    let by_case = |samples: &[Value]| -> BTreeMap<String, (Value, Value)> {
        samples
            .iter()
            .filter_map(|s| {
                Some((s.get("case")?.as_str()?.to_owned(), (s["type"].clone(), s["text"].clone())))
            })
            .collect()
    };
    let (rust, python) = (by_case(rust), by_case(python));
    let cases: BTreeSet<&String> = rust.keys().chain(python.keys()).collect();
    let mut out = Vec::new();
    for case in cases {
        match (rust.get(case), python.get(case)) {
            (Some(r), Some(p)) if r == p => {}
            (Some(r), Some(p)) => out.push(format!(
                "{case}: rust {} {}, python {} {}",
                r.0, r.1, p.0, p.1
            )),
            (Some(_), None) => out.push(format!("{case}: missing from the Python samples")),
            (None, _) => out.push(format!("{case}: missing from the Rust samples")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hardware 2026-12-09 (BFS-PGE-31S4C): `ActionDeviceKey` is write-only.
    /// As `restore.test_write_only_node_is_recorded_not_refused`: its
    /// pre-write read must not block the write, it is recorded once and not
    /// restored; a node that is merely unreadable still refuses the write.
    #[test]
    fn write_only_node_is_recorded_not_refused() {
        let gate = InitGate::new(GateConfig::hardware(["1"]), Arc::new(NoHostEvidence), None);
        let no_other = |_: &str| -> Option<NodeValue> { None };
        for _ in 0..2 {
            gate.before_write("1", "ActionDeviceKey", Some(NodeValue::Int(7)), &|| FoundRead::WriteOnly, &no_other)
                .unwrap();
        }
        gate.before_write("1", "GevSCPD", Some(NodeValue::Int(1)), &|| FoundRead::Value(NodeValue::Int(25000)), &no_other)
            .unwrap();
        let refused = gate
            .before_write("1", "ExposureTime", Some(NodeValue::Float(1.0)), &|| FoundRead::Unreadable, &no_other)
            .unwrap_err();
        assert!(refused.to_string().contains("the found value of ExposureTime cannot be read"), "{refused}");
        // A write-only selector is still refused: its found value is needed.
        assert!(gate
            .before_write("1", "LineSelector", Some(NodeValue::from("Line2")), &|| FoundRead::WriteOnly, &no_other)
            .is_err());
        let snapshot = gate.snapshot_of("1");
        let snapshot = snapshot.lock();
        assert_eq!(snapshot.write_only, vec![("ActionDeviceKey".to_owned(), None)]);
        assert_eq!(snapshot.entries.len(), 1);
        assert_eq!(snapshot.entries[0].node, "GevSCPD");
    }

    #[test]
    fn selector_tables_match_the_harness() {
        assert_eq!(selector_of("ChunkEnable"), Some("ChunkSelector"));
        assert_eq!(selector_of("TriggerMode"), Some("TriggerSelector"));
        assert_eq!(selector_of("ExposureTime"), None);
        assert!(SELECTOR_OF.iter().all(|(node, selector)| selector_of(selector).is_none() && node != selector));
    }

    #[test]
    fn values_compare_as_the_harness_does() {
        assert!(same_value(&NodeValue::Int(15000), &NodeValue::Float(15000.0)));
        assert!(!same_value(&NodeValue::Float(15000.0), &NodeValue::Float(15000.1)));
        assert!(same_value(&NodeValue::from("Off"), &NodeValue::from("Off")));
        assert!(!same_value(&NodeValue::Bool(true), &NodeValue::Int(1)));
    }

    #[test]
    fn fallback_table_covers_every_code_once() {
        let table = fallback_table();
        assert_eq!(table.len(), 32);
        assert_eq!(table[0], (-1001, "Unknown error."));
        assert!(table.contains(&(-1002, "Camera is not initialized.")));
        assert!(table.contains(&(-1012, "Stream has been aborted.")));
        let codes: BTreeSet<i32> = table.iter().map(|(c, _)| *c).collect();
        assert_eq!(codes.len(), table.len());
    }

    #[test]
    fn h2_samples_carry_pyspin_text_and_the_fallback_flag() {
        let fallback: SpinResult<()> = Err(spin_api::surface::fallback_error(SpinErrorCode::NOT_INITIALIZED));
        let sample = ErrorSample::of("x", fallback);
        assert_eq!(sample.python_type, Some("SpinnakerException"));
        assert_eq!(sample.code, Some(-1002));
        assert_eq!(sample.text.as_deref(), Some("Spinnaker: Camera is not initialized. [-1002]"));
        assert_eq!(sample.message_is_fallback, Some(true));
        let sdk: SpinResult<()> = Err(SpinError::spinnaker(SpinErrorCode::NOT_INITIALIZED, "Camera is not initialized"));
        assert_eq!(ErrorSample::of("x", sdk).message_is_fallback, Some(false));
        let ok = ErrorSample::of("y", Ok(true));
        assert_eq!(ok.to_json()["raised"], false);

        let rust = vec![sample.to_json(), ok.to_json()];
        let mut python = rust.clone();
        assert!(h2_differences(&rust, &python).is_empty());
        python[0]["text"] = json!("Spinnaker: Camera is not initialized [-1002]");
        python.pop();
        let differences = h2_differences(&rust, &python);
        assert_eq!(differences.len(), 2, "{differences:?}");
        assert!(differences[0].starts_with("x: rust"));
        assert!(differences[1].contains("missing from the Python samples"));
    }
}
