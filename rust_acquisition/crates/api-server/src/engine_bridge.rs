//! Wiring of the routes to the real engine (WP45b).
//!
//! The routes talk to the acquisition backend only through
//! [`Recorder`](crate::state::Recorder) (the frozen `EngineHandle` plus the
//! three recorder attributes `fastapi.py` reads). This module provides that
//! trait for the real [`Engine`], and the pieces a server with a real engine
//! needs around it:
//!
//! * [`EngineRecorder`]: `Engine<S>` as a `Recorder`. It keeps what the
//!   engine does not expose (`config_file`, the loaded `camera_config`
//!   document, the exclusion set), keeps the control plane's camera-status
//!   cache in step with handle changes, and remembers the records of a trial
//!   that failed after writing sidecars (DV19).
//! * [`PreviewSlotStore`]: the server's preview slots, the concrete
//!   [`PreviewBridge`] of the engine. The grab threads store the newest frame
//!   of each camera only while a `/video_ws` viewer is connected
//!   (`preview_active`); the aligner reads the slots when it forms a row and
//!   empties them at every exit. Rendering happens on the `preview-render`
//!   thread of [`crate::routes::preview_ws`], never on a reactor thread.
//! * [`attach`]: installs an engine into an [`AppState`]: the status bus
//!   (`Recording` → progress… → `Idle` reach `/ws` in the engine's order),
//!   the recorder, and the preview slots.
//! * [`scripted`]: the `--backend scripted` engine on a [`ScriptedRig`], with
//!   the simulation grant of DV9. No SDK, no GPU, no network.
//!
//! # Control lock
//!
//! The routes hold `ctl` around configure, reset and the trial through its
//! done-callback (plan §4.2), and call the blocking methods of this module
//! from `spawn_blocking`. Read routes answer from [`AppState`] meanwhile.
//! [`EngineRecorder::status`] and [`EngineRecorder::stop_acquisition`] never
//! wait for a running trial. The one place this module touches the control
//! lock is the DV5 wait below: it queues behind the done-callback and gives
//! the lock back at once.
//!
//! # DV5: rows before `Idle`
//!
//! The engine publishes its final `Idle` from its teardown, before the
//! route's done-callback has inserted the trial's rows. [`IdleGate`] sits
//! between the engine and the server's bus and keeps that `Idle` back, so
//! `/recording_status`, `/ws` and the BUSY guards go on showing the trial
//! until the rows exist. The held `Idle` is published by whichever of these
//! comes first:
//!
//! 1. [`IdleGate::rows_committed`], for a done-callback that reports its
//!    commit (the gate is registered as a service of the [`AppState`]);
//! 2. the done-callback forcing `Idle` through
//!    [`EngineHandle::set_status`] before its `trial_failed` envelope (rows
//!    could not be stored): exactly one `Idle` is published, before the
//!    envelope;
//! 3. the done-callback releasing the control lock. When the engine returns
//!    a recorded trial, a task queues on `ctl` behind the route that holds
//!    it (the lock is FIFO), so it is woken by the release itself: nothing
//!    polls. It publishes the `Idle` while it holds the lock, so every
//!    control operation that acquires `ctl` after a trial finds `Idle`
//!    already published;
//! 4. [`EngineHandle::close`], and a wait longer than [`IDLE_HOLD_LIMIT`].
//!
//! `routes/trial.rs` does not call `rows_committed` today, so on a
//! successful trial it is path 3: the `Idle` follows the whole
//! done-callback, including its session-insights request to the DJ bridge.
//!
//! # DV19: the rows of a trial that failed part-way
//!
//! When the sidecar writer fails after it has completed records (a
//! segmented trial), plan DV19 wants those rows inserted and the trial
//! reported as `trial_failed`. The done-callback inserts rows only for a
//! trial that returned, so [`EngineRecorder::start_acquisition`] returns
//! the completed records as a success and the bridge reports the failure
//! itself: the task of path 3 above publishes the `Idle` and then the
//! `trial_failed` envelope, in the done-callback's format, once the rows
//! are committed. A failed trial without records is returned as the
//! engine's error, and the done-callback reports it.
//!
//! # Shutdown (R13, simplified)
//!
//! [`crate::shutdown`] stops a running trial through
//! [`EngineHandle::stop_acquisition`], waits for the control lock with one
//! overall bound, then calls [`EngineHandle::close`]. Once the server's
//! shutdown token is cancelled, [`EngineRecorder`] refuses every later trial
//! start, so a request that raced the signal cannot start a recording under
//! the closing engine.
//!
//! # Not done here (see the package report)
//!
//! * The preview slots copy a frame into a slab of their own, because
//!   `acquisition-core` offers no conversion from the grab thread's
//!   `PreviewLease` to the `SlabRef` a `PreviewFrame` carries. The copy is
//!   made only while a viewer is connected; [`PreviewSlotStore::cost`]
//!   measures it.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use acquisition_core::aligner::PreviewSlots;
use acquisition_core::buffers::{ArenaSpec, PreviewLease};
use acquisition_core::engine::{Engine, EngineDeps, EngineOptions, PreviewBridge, TrialOutcome};
use acquisition_core::engine_handle::PreviewFrame;
use acquisition_core::grab::PreviewTap;
use acquisition_core::sched::CamIdx;
use acquisition_core::scripted::ScriptedRig;
use acquisition_core::types::RawPixelFormat;
use acquisition_core::{
    Arena, CameraStatus, ConfigureRequest, EngineError, EngineHandle, ForceIpOutcome,
    ForceIpRequest, FrameMeta, LanePool, PreviewSink, SyncValidation, TrialRecord, TrialRequest,
};
use parking_lot::Mutex;
use pycompat::pyjson::PyValue;
use spin_api::SpinApi;

use acquisition_core::{DiagnosticEnvelope, StatusBus, StatusEvent};

use crate::ctl::{ControlOp, ControlPlane};
use crate::state::{AppState, Recorder, ServerBus};

// ---------------------------------------------------------------------------
// DV5: the final Idle waits for the rows
// ---------------------------------------------------------------------------

/// The longest a held `Idle` waits for the done-callback before it is
/// published anyway (the server must not stay busy forever).
pub const IDLE_HOLD_LIMIT: std::time::Duration = std::time::Duration::from_secs(120);

#[derive(Default)]
struct IdleHold {
    /// A trial is running: its final `Idle` is to be held.
    armed: bool,
    /// The `Idle` the engine published at the end of the trial.
    held: Option<StatusEvent>,
    /// Counts trials, so a late release of one trial leaves the next alone.
    generation: u64,
}

/// The engine's status bus in front of the server's (DV5). While a trial is
/// armed, the `Idle` the engine publishes from its teardown is kept here;
/// everything else passes through in order. See the module docs.
pub struct IdleGate {
    inner: Arc<ServerBus>,
    hold: Mutex<IdleHold>,
}

impl std::fmt::Debug for IdleGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hold = self.hold.lock();
        f.debug_struct("IdleGate")
            .field("armed", &hold.armed)
            .field("held", &hold.held.is_some())
            .finish()
    }
}

impl IdleGate {
    /// A gate in front of `inner`, passing everything until armed.
    pub fn new(inner: Arc<ServerBus>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            hold: Mutex::new(IdleHold::default()),
        })
    }

    /// A trial starts: publish an `Idle` still held from the previous one,
    /// then hold this trial's. Returns the trial's generation.
    fn arm(&self) -> u64 {
        let mut hold = self.hold.lock();
        if let Some(event) = hold.held.take() {
            self.inner.publish_status(event);
        }
        hold.armed = true;
        hold.generation += 1;
        hold.generation
    }

    /// Publish the held `Idle` (if any) and stop holding. With a
    /// `generation`, only if no later trial has started.
    fn release(&self, generation: Option<u64>) {
        let mut hold = self.hold.lock();
        if generation.is_some_and(|g| g != hold.generation) {
            return;
        }
        hold.armed = false;
        if let Some(event) = hold.held.take() {
            self.inner.publish_status(event);
        }
    }

    /// Whether an `Idle` is being held back.
    pub fn is_holding(&self) -> bool {
        self.hold.lock().held.is_some()
    }

    /// DV5: the rows of the trial that just ended are committed; publish its
    /// `Idle` now. For the done-callback, which finds the gate with
    /// `state.service::<IdleGate>()`. Does nothing when no `Idle` is held.
    pub fn rows_committed(&self) {
        self.release(None);
    }

    /// Publish the `Idle` of trial `generation` when the control lock comes
    /// free: the done-callback that holds it has committed the rows by then.
    /// The wait is a place in the lock's FIFO queue, taken now.
    ///
    /// `then` runs right after the `Idle`, still under the lock (DV19: the
    /// `trial_failed` envelope of a trial whose completed rows were stored).
    fn release_when_free(
        self: &Arc<Self>,
        ctl: &ControlPlane,
        generation: u64,
        then: Option<Box<dyn FnOnce() + Send>>,
    ) {
        let (gate, ctl) = (Arc::clone(self), ctl.clone());
        let wait = async move {
            // Published under the lock: an operation queued behind this one
            // starts with the `Idle` already out.
            let held = tokio::time::timeout(IDLE_HOLD_LIMIT, ctl.acquire(ControlOp::EngineRun));
            let _held = held.await;
            gate.release(Some(generation));
            if let Some(then) = then {
                then();
            }
        };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(wait);
            return;
        }
        // Called off the server's runtime (a direct caller): wait on a
        // thread of its own.
        let gate = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("idle-gate".to_owned())
            .spawn(move || {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                {
                    Ok(runtime) => runtime.block_on(wait),
                    Err(_) => gate.release(Some(generation)),
                }
            });
        if spawned.is_err() {
            self.release(Some(generation));
        }
    }
}

impl StatusBus for IdleGate {
    fn publish_status(&self, event: StatusEvent) {
        // Published under the lock, so a release cannot reorder events.
        let mut hold = self.hold.lock();
        if hold.armed && event.progress.is_none() && event.status == "Idle" {
            hold.held = Some(event);
            return;
        }
        if let Some(held) = hold.held.take() {
            // Something follows the trial's `Idle` (an operation that was
            // queued on the control lock): the `Idle` goes first, and
            // nothing of this trial is left to hold.
            hold.armed = false;
            self.inner.publish_status(held);
        }
        self.inner.publish_status(event);
    }

    fn publish_diagnostic(&self, envelope: DiagnosticEnvelope) {
        self.inner.publish_diagnostic(envelope);
    }
}

// ---------------------------------------------------------------------------
// Preview slots
// ---------------------------------------------------------------------------

/// Slabs each camera's preview slot can have out at once (queue design
/// T11: at most 2 slab refs per camera while active): the slot's newest
/// frame and one the renderer holds. While the renderer holds both (a row
/// queued and a row being rendered), new frames are skipped.
const PREVIEW_SLABS_PER_CAMERA: u32 = 2;

/// `true` while a preview consumer wants frames.
pub type PreviewActive = dyn Fn() -> bool + Send + Sync;

/// What the preview needs to know about one camera's frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotGeometry {
    pixel_format: RawPixelFormat,
    width: u32,
    height: u32,
}

#[derive(Default)]
struct CameraSlot {
    geometry: Option<SlotGeometry>,
    /// The slot's own slabs, created at the first frame of a given size.
    pool: Option<(usize, Arc<LanePool>)>,
    latest: Option<PreviewFrame>,
}

/// The preview slots of the server (DV13, queue design "preview mailbox"):
/// one slot per camera holding its newest frame.
///
/// * [`PreviewTap::active`] is `preview_active`: `false` when no `/video_ws`
///   viewer is connected, so the grab threads lease nothing and the slots
///   stay empty.
/// * [`PreviewSlots::clear_all`] empties every slot; the aligner calls it at
///   every exit, also with a viewer connected, and [`EngineRecorder`] calls
///   it again when the run has returned.
/// * [`PreviewTap::store`] never waits for the renderer: if the slot's slabs
///   are all out (a slow render), the frame is not stored.
pub struct PreviewSlotStore {
    active: Box<PreviewActive>,
    cameras: Mutex<Vec<CameraSlot>>,
    stored: AtomicU64,
    /// Frames not stored because the renderer held every slab of the slot.
    skipped: AtomicU64,
    /// The time the grab threads spent in [`PreviewTap::store`]: the sum
    /// and the longest call, in nanoseconds.
    store_nanos: AtomicU64,
    store_nanos_max: AtomicU64,
    /// The most slabs any one camera's slot had out at once.
    slabs_out_peak: AtomicU64,
}

/// What the preview slots cost the grab threads so far (queue design T11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewSlotCost {
    /// Frames stored.
    pub stored: u64,
    /// Frames skipped because the renderer held every slab of the slot.
    pub skipped: u64,
    /// The mean time of one store, lock and copy included.
    pub mean: std::time::Duration,
    /// The longest store.
    pub max: std::time::Duration,
    /// The most slabs one camera's slot had out at once: the slot's frame,
    /// the frames the renderer still holds, and the one being filled.
    pub slabs_out_peak: u64,
}

impl std::fmt::Debug for PreviewSlotStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreviewSlotStore")
            .field("active", &(self.active)())
            .field("occupied", &self.occupied())
            .finish()
    }
}

impl PreviewSlotStore {
    /// Slots gated by `active`.
    pub fn new(active: impl Fn() -> bool + Send + Sync + 'static) -> Arc<Self> {
        Arc::new(Self {
            active: Box::new(active),
            cameras: Mutex::new(Vec::new()),
            stored: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            store_nanos: AtomicU64::new(0),
            store_nanos_max: AtomicU64::new(0),
            slabs_out_peak: AtomicU64::new(0),
        })
    }

    /// Slots gated by the `/video_ws` viewers of `state`.
    pub fn for_state(state: &AppState) -> Arc<Self> {
        let state = state.clone();
        Self::new(move || state.ws.video_viewer_count() > 0)
    }

    /// The engine's view of these slots.
    pub fn bridge(self: &Arc<Self>) -> PreviewBridge {
        PreviewBridge {
            tap: Arc::clone(self) as Arc<dyn PreviewTap>,
            slots: Arc::clone(self) as Arc<dyn PreviewSlots>,
        }
    }

    /// Describe the cameras of the rig, in `cam_serials` order (the result of
    /// a configure). Every slot is emptied; a camera whose pixel format the
    /// preview cannot read gets no frames.
    ///
    /// The slabs of each slot are mapped and committed here, on the control
    /// thread, so that the first frame stored by a grab thread neither maps
    /// memory nor takes a page fault. They are sized for one byte per pixel
    /// (every 8-bit format); a frame of another size gets its slabs when it
    /// arrives.
    pub fn set_cameras(&self, cameras: &[CameraStatus]) {
        let prepared: Vec<CameraSlot> = cameras
            .iter()
            .map(|camera| {
                let geometry = geometry_of(camera);
                let mut slot = CameraSlot {
                    geometry,
                    ..CameraSlot::default()
                };
                let len = geometry.map_or(0, |g| g.width as usize * g.height as usize);
                if len > 0 {
                    if let Some(pool) = pool_for(&mut slot, len) {
                        pool.current().prefault();
                    }
                }
                slot
            })
            .collect();
        *self.cameras.lock() = prepared;
    }

    /// Forget the rig (reset, close): no slot, no slab.
    pub fn forget_cameras(&self) {
        self.cameras.lock().clear();
    }

    /// Frames stored into a slot since the server started (a diagnostic:
    /// it does not move while no viewer is connected).
    pub fn frames_stored(&self) -> u64 {
        self.stored.load(Ordering::Relaxed)
    }

    /// What storing frames has cost the grab threads since the server
    /// started.
    pub fn cost(&self) -> PreviewSlotCost {
        let stored = self.stored.load(Ordering::Relaxed);
        let nanos = self.store_nanos.load(Ordering::Relaxed);
        PreviewSlotCost {
            stored,
            skipped: self.skipped.load(Ordering::Relaxed),
            mean: std::time::Duration::from_nanos(nanos.checked_div(stored).unwrap_or(0)),
            max: std::time::Duration::from_nanos(self.store_nanos_max.load(Ordering::Relaxed)),
            slabs_out_peak: self.slabs_out_peak.load(Ordering::Relaxed),
        }
    }

    /// The number of slots holding a frame.
    pub fn occupied(&self) -> usize {
        self.cameras
            .lock()
            .iter()
            .filter(|slot| slot.latest.is_some())
            .count()
    }
}

fn geometry_of(camera: &CameraStatus) -> Option<SlotGeometry> {
    Some(SlotGeometry {
        pixel_format: RawPixelFormat::parse(&camera.pixel_format)?,
        width: u32::try_from(camera.width).ok()?,
        height: u32::try_from(camera.height).ok()?,
    })
}

/// The pool for frames of `len` bytes, replacing one of another size.
fn pool_for(slot: &mut CameraSlot, len: usize) -> Option<Arc<LanePool>> {
    if let Some((size, pool)) = &slot.pool {
        if *size == len {
            return Some(Arc::clone(pool));
        }
    }
    match Arena::with_spec(&ArenaSpec::fixed(len, PREVIEW_SLABS_PER_CAMERA)) {
        Ok(arena) => {
            let pool = Arc::new(LanePool::new(arena));
            slot.pool = Some((len, Arc::clone(&pool)));
            Some(pool)
        }
        Err(error) => {
            tracing::warn!("preview: no buffer for frames of {len} bytes: {error}");
            None
        }
    }
}

impl PreviewTap for PreviewSlotStore {
    fn active(&self) -> bool {
        (self.active)()
    }

    fn store(&self, cam: CamIdx, frame: PreviewLease, _meta: &FrameMeta) {
        let started = std::time::Instant::now();
        let bytes = frame.as_slice();
        let mut slots = self.cameras.lock();
        let Some(slot) = slots.get_mut(cam.index()) else {
            return;
        };
        let Some(geometry) = slot.geometry else {
            return;
        };
        let needed = geometry.width as usize * geometry.height as usize;
        if bytes.len() < needed {
            return;
        }
        let Some(pool) = pool_for(slot, bytes.len()) else {
            return;
        };
        // A free slab first. With none free, the slot's previous frame is
        // overwritten in place if the slot is its only holder. Otherwise the
        // renderer holds both slabs: the frame is skipped and the slot keeps
        // what it has.
        let mut slab = match pool.try_acquire() {
            Some(slab) => slab,
            None => match slot.latest.take() {
                Some(previous) => previous.slab,
                None => {
                    self.skipped.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            },
        };
        match slab.as_mut_slice() {
            Some(target) if target.len() >= bytes.len() => {
                target[..bytes.len()].copy_from_slice(bytes);
            }
            _ => {
                // Shared with the renderer: put it back untouched.
                slot.latest = Some(PreviewFrame {
                    camera_index: cam.0,
                    pixel_format: geometry.pixel_format,
                    width: geometry.width,
                    height: geometry.height,
                    slab,
                });
                self.skipped.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        slot.latest = Some(PreviewFrame {
            camera_index: cam.0,
            pixel_format: geometry.pixel_format,
            width: geometry.width,
            height: geometry.height,
            slab,
        });
        self.slabs_out_peak
            .fetch_max(u64::from(pool.current().lane_in_use()), Ordering::Relaxed);
        drop(slots);
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.store_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.store_nanos_max.fetch_max(nanos, Ordering::Relaxed);
        self.stored.fetch_add(1, Ordering::Relaxed);
    }
}

impl PreviewSlots for PreviewSlotStore {
    fn latest(&self, cam: CamIdx) -> Option<PreviewFrame> {
        self.cameras.lock().get(cam.index())?.latest.clone()
    }

    fn clear_all(&self) {
        for slot in self.cameras.lock().iter_mut() {
            slot.latest = None;
        }
    }
}

// ---------------------------------------------------------------------------
// The engine as a Recorder
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RecorderView {
    config_file: Option<String>,
    camera_config: Option<PyValue>,
    excluded: BTreeSet<String>,
    failed_trial_records: Vec<TrialRecord>,
}

/// The real engine as the server's [`Recorder`]. See the module docs.
pub struct EngineRecorder<S: SpinApi + 'static> {
    engine: Engine<S>,
    state: AppState,
    preview: Arc<PreviewSlotStore>,
    view: Mutex<RecorderView>,
    idle: Option<Arc<IdleGate>>,
}

impl<S: SpinApi + 'static> std::fmt::Debug for EngineRecorder<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineRecorder")
            .field("status", &self.engine.status())
            .field("config_file", &self.view.lock().config_file)
            .finish_non_exhaustive()
    }
}

/// The `trial_failed` envelope of an engine failure, as the done-callback of
/// `routes/trial.rs` sends it (`fa:1148-1176`, DV11), for the DV19 case in
/// which the route was given the completed records instead of the failure.
/// The status is `Idle` by now, so there is no `Idle` to force first.
fn publish_trial_failed(state: &AppState, failure: &EngineError) {
    tracing::error!("Trial failed: {}", failure.message);
    let traceback = format!(
        "Traceback (most recent call last):\n  File \"mct-acq\", in start_acquisition\n{}: {}\n",
        failure.exception_type, failure.message
    );
    state.broadcast_event(
        "error",
        "error",
        "trial_failed",
        &format!("Recording failed: {}", failure.message),
        Some(PyValue::dict([
            (
                "exception_type",
                PyValue::str(failure.exception_type.to_string()),
            ),
            ("traceback", PyValue::str(traceback)),
        ])),
    );
}

/// `yaml.safe_load(open(config_file))`, as the server reads
/// `acquisition.camera_config`. `None` if the file cannot be read or parsed
/// (the engine's own load reports the error).
fn load_camera_config(path: &Path) -> Option<PyValue> {
    let bytes = std::fs::read(path).ok()?;
    pycompat::yaml::load_bytes(&bytes).ok()
}

impl<S: SpinApi + 'static> EngineRecorder<S> {
    /// Wrap `engine` for the server `state`, with the server's preview slots
    /// installed into the engine.
    pub fn new(engine: Engine<S>, state: &AppState) -> Arc<Self> {
        Self::with_idle_gate(engine, state, None)
    }

    /// As [`EngineRecorder::new`], for an engine whose status bus is `idle`:
    /// the final `Idle` of a trial then waits for the done-callback (DV5).
    pub fn with_idle_gate(
        engine: Engine<S>,
        state: &AppState,
        idle: Option<Arc<IdleGate>>,
    ) -> Arc<Self> {
        let preview = PreviewSlotStore::for_state(state);
        engine.set_preview_bridge(Some(preview.bridge()));
        Arc::new(Self {
            engine,
            state: state.clone(),
            preview,
            view: Mutex::new(RecorderView::default()),
            idle,
        })
    }

    /// The wrapped engine.
    pub fn engine(&self) -> &Engine<S> {
        &self.engine
    }

    /// The server's preview slots.
    pub fn preview_slots(&self) -> &Arc<PreviewSlotStore> {
        &self.preview
    }

    /// The outcome of the last finished trial (thread exits, lane summaries).
    pub fn last_trial_outcome(&self) -> Option<TrialOutcome> {
        self.engine.last_trial_outcome()
    }

    /// DV19: the records of the last trial if it failed after writing
    /// sidecars ("rows already recorded are inserted"); empty otherwise.
    pub fn failed_trial_records(&self) -> Vec<TrialRecord> {
        self.view.lock().failed_trial_records.clone()
    }

    /// DV5: the rows of the last trial are committed; publish its `Idle`
    /// now. Without this call the `Idle` is published when the control lock
    /// is released.
    pub fn release_idle(&self) {
        if let Some(idle) = &self.idle {
            idle.release(None);
        }
    }

    /// A control operation starts (it holds the control lock, so the last
    /// trial's done-callback has returned): publish that trial's `Idle` if
    /// it is still held. An operation that publishes no status of its own
    /// (`reset`) would otherwise run with the server still showing the
    /// trial. A trial that is running is left armed.
    fn flush_held_idle(&self) {
        if let Some(idle) = &self.idle {
            if idle.is_holding() {
                idle.release(None);
            }
        }
    }

    /// The DV5 gate of this recorder, if its engine publishes through one.
    pub fn idle_gate(&self) -> Option<&Arc<IdleGate>> {
        self.idle.as_ref()
    }

    /// Handles changed or went away: the cached `/camera_status` answer and
    /// the preview's picture of the rig are stale.
    fn handles_released(&self) {
        self.preview.forget_cameras();
        self.state.ctl.clear_camera_status();
    }
}

impl<S: SpinApi + 'static> EngineHandle for EngineRecorder<S> {
    fn status(&self) -> String {
        self.engine.status()
    }

    fn set_status(&self, status: &str) {
        // The done-callback forces `Idle` before a `trial_failed` envelope.
        // The engine is `Idle` already and its `Idle` is the one held back:
        // publish that one, now, and no second.
        if status == "Idle" {
            if let Some(idle) = &self.idle {
                if idle.is_holding() {
                    idle.release(None);
                    return;
                }
            }
        }
        self.engine.set_status(status);
    }

    fn camera_serials(&self) -> Vec<String> {
        self.engine.camera_serials()
    }

    fn configure(&self, request: &ConfigureRequest) -> Result<Vec<CameraStatus>, EngineError> {
        self.flush_held_idle();
        self.handles_released();
        // Python assigns `self.config_file` and `self.camera_config` before
        // it touches a camera, so both survive a configure that then fails.
        if let Some(path) = &request.config_file {
            let mut view = self.view.lock();
            view.config_file = Some(path.to_string_lossy().into_owned());
            if let Some(document) = load_camera_config(path) {
                view.camera_config = Some(document);
            }
        }
        let cameras = self.engine.configure(request)?;
        self.preview.set_cameras(&cameras);
        Ok(cameras)
    }

    fn camera_status(&self) -> Result<Vec<CameraStatus>, EngineError> {
        self.engine.camera_status()
    }

    fn start_acquisition(
        &self,
        request: &TrialRequest,
        preview: Option<Arc<dyn PreviewSink>>,
    ) -> Result<Vec<TrialRecord>, EngineError> {
        if self.state.shutdown.is_cancelled() {
            return Err(EngineError::runtime(
                "The acquisition server is shutting down; no new trial can start.",
            ));
        }
        self.view.lock().failed_trial_records.clear();
        // Only a recorded trial has rows to wait for; a preview's `Idle`
        // is published by the engine as it happens.
        let generation = match &self.idle {
            Some(idle) if request.recording_path.is_some() => Some(idle.arm()),
            _ => None,
        };
        let outcome = self.engine.run_trial(request, preview);
        // The aligner cleared the slots at its exit; a frame stored by a grab
        // thread that outlived it must not keep a slab either.
        self.preview.clear_all();
        // DV19: a failure after completed records is reported by the bridge
        // once the done-callback has stored those records.
        let mut reported_later: Option<EngineError> = None;
        let result = match outcome {
            Ok(outcome) => match outcome.failure {
                Some(failure) => {
                    self.view
                        .lock()
                        .failed_trial_records
                        .clone_from(&outcome.records);
                    if generation.is_some() && !outcome.records.is_empty() {
                        reported_later = Some(failure);
                        Ok(outcome.records)
                    } else {
                        Err(failure)
                    }
                }
                None => Ok(outcome.records),
            },
            Err(error) => Err(error),
        };
        match (&result, generation, &self.idle) {
            // Rows follow: the `Idle` waits for the done-callback (DV5).
            (Ok(_), Some(generation), Some(idle)) => {
                let then = reported_later.map(|failure| {
                    let state = self.state.clone();
                    Box::new(move || publish_trial_failed(&state, &failure))
                        as Box<dyn FnOnce() + Send>
                });
                idle.release_when_free(&self.state.ctl, generation, then);
            }
            // No rows will be committed for a failed trial.
            _ => self.release_idle(),
        }
        result
    }

    fn validate_sync(
        &self,
        n_frames: i64,
        threshold_ms: f64,
    ) -> Result<SyncValidation, EngineError> {
        self.flush_held_idle();
        let result = self.engine.validate_sync(n_frames, threshold_ms);
        self.preview.clear_all();
        result
    }

    fn stop_acquisition(&self) {
        self.engine.stop_acquisition();
    }

    fn set_excluded_serials(&self, serials: &BTreeSet<String>) {
        self.view.lock().excluded.clone_from(serials);
        self.engine.set_excluded_serials(serials);
    }

    fn restore_camera_defaults(&self, serial: &str) -> Result<(), EngineError> {
        self.flush_held_idle();
        self.handles_released();
        self.engine.restore_camera_defaults(serial)
    }

    fn force_camera_ip(&self, request: &ForceIpRequest) -> Result<ForceIpOutcome, EngineError> {
        self.flush_held_idle();
        self.engine.force_camera_ip(request)
    }

    fn reset_cameras(&self) -> Result<(), EngineError> {
        self.flush_held_idle();
        self.handles_released();
        self.engine.reset_cameras()
    }

    fn reset(&self) -> Result<(), EngineError> {
        self.flush_held_idle();
        self.handles_released();
        self.view.lock().config_file = None;
        self.engine.reset()
    }

    fn close(&self) -> Result<(), EngineError> {
        self.release_idle();
        self.handles_released();
        self.view.lock().config_file = None;
        self.engine.close()
    }

    fn salt(&self) -> String {
        self.engine.salt()
    }

    fn set_salt(&self, salt: &str) {
        self.engine.set_salt(salt);
    }

    fn bump_config_hash(&self, reason: Option<&str>) -> String {
        self.engine.bump_config_hash(reason)
    }

    fn needs_restart(&self) -> bool {
        self.engine.needs_restart()
    }
}

impl<S: SpinApi + 'static> Recorder for EngineRecorder<S> {
    fn config_file(&self) -> Option<String> {
        self.view.lock().config_file.clone()
    }

    fn camera_config(&self) -> Option<PyValue> {
        self.view.lock().camera_config.clone()
    }

    fn excluded_serials(&self) -> BTreeSet<String> {
        self.view.lock().excluded.clone()
    }
}

// ---------------------------------------------------------------------------
// Attaching an engine to a server
// ---------------------------------------------------------------------------

/// Everything [`EngineDeps`] needs except the status bus, which [`attach`]
/// takes from the server.
pub struct EngineParts<S: SpinApi> {
    /// Takes a system reference.
    pub spin: acquisition_core::engine::SpinFactory<S>,
    /// Python's stdout.
    pub console: Arc<dyn acquisition_core::console::Console>,
    /// Time and sleeping.
    pub clock: Arc<dyn acquisition_core::Clock>,
    /// The scheduling seam.
    pub sched: Arc<dyn acquisition_core::engine::SchedSource>,
    /// Opens encoder lanes.
    pub sinks: Arc<dyn encoder::sink::SinkFactory>,
    /// The encoder capacity of this host.
    pub encoder_host: encoder::capacity::Host,
    /// Available memory.
    pub memory: Arc<dyn acquisition_core::buffers::MemoryProbe>,
    /// The system monitor.
    pub monitors: Arc<dyn acquisition_core::engine::MonitorFactory>,
    /// The host network.
    pub net: Arc<dyn acquisition_core::maintenance::NetEnv>,
    /// The safety policy.
    pub policy: Option<Arc<spin_api::policy::SafetyPolicy>>,
    /// Tunables.
    pub options: EngineOptions,
}

/// Build an engine that publishes to `state` and install it as the server's
/// recorder: from here on the routes drive the real engine.
///
/// The engine publishes `Uninitialized` while it is built, as
/// `FlirRecorder.__init__` does.
///
/// # Errors
///
/// The engine's construction error (the SDK instance or the first
/// enumeration failed); the server keeps its previous recorder.
pub fn attach<S: SpinApi + 'static>(
    state: &AppState,
    parts: EngineParts<S>,
) -> Result<Arc<EngineRecorder<S>>, EngineError> {
    let idle = IdleGate::new(state.bus());
    let engine = Engine::new(EngineDeps {
        spin: parts.spin,
        bus: Arc::clone(&idle) as Arc<dyn StatusBus>,
        console: parts.console,
        clock: parts.clock,
        sched: parts.sched,
        sinks: parts.sinks,
        encoder_host: parts.encoder_host,
        memory: parts.memory,
        monitors: parts.monitors,
        net: parts.net,
        policy: parts.policy,
        options: parts.options,
    })?;
    state.insert_service(Arc::clone(&idle));
    let recorder = EngineRecorder::with_idle_gate(engine, state, Some(idle));
    state.ctl.clear_camera_status();
    state.set_recorder(Arc::clone(&recorder) as Arc<dyn Recorder>);
    Ok(recorder)
}

/// The `--backend scripted` engine.
pub mod scripted {
    use super::*;

    use crate::routes::cameras::DestructiveGrant;
    use acquisition_core::buffers::ProcMemory;
    use acquisition_core::console::StdoutConsole;
    use acquisition_core::engine::{LiveSchedSource, NoMonitors};
    use acquisition_core::maintenance::HostNet;
    use acquisition_core::scripted::ScriptedSpin;
    use acquisition_core::SystemClock;
    use encoder::capacity::Host;
    use encoder::sink::SinkFactory;

    /// The parts of an engine on `rig`: the system clock, the live scheduler,
    /// host memory, no system monitor, and the rig's safety policy. Change
    /// fields of the result before [`attach`] as needed.
    pub fn parts(
        rig: &ScriptedRig,
        sinks: Arc<dyn SinkFactory>,
        encoder_host: Host,
    ) -> EngineParts<ScriptedSpin> {
        let clock: Arc<dyn acquisition_core::Clock> = Arc::new(SystemClock);
        let factory_rig = rig.clone();
        EngineParts {
            spin: Arc::new(move || Ok(factory_rig.system())),
            console: Arc::new(StdoutConsole),
            sched: Arc::new(LiveSchedSource::new(Arc::clone(&clock))),
            clock,
            sinks,
            encoder_host,
            memory: Arc::new(ProcMemory::new()),
            monitors: Arc::new(NoMonitors),
            net: Arc::new(HostNet),
            policy: Some(Arc::clone(rig.policy())),
            options: EngineOptions::default(),
        }
    }

    /// Attach the engine of `parts` and register what a simulated rig allows:
    /// the DV9 simulation grant (nothing real can be reset).
    ///
    /// # Errors
    ///
    /// As [`attach`].
    pub fn install(
        state: &AppState,
        parts: EngineParts<ScriptedSpin>,
    ) -> Result<Arc<EngineRecorder<ScriptedSpin>>, EngineError> {
        let recorder = attach(state, parts)?;
        state.insert_service(Arc::new(DestructiveGrant::Simulation));
        Ok(recorder)
    }
}

#[cfg(test)]
mod tests {
    //! The routes on the real engine over a `ScriptedRig` (no SDK, no GPU,
    //! no network beyond loopback on an ephemeral port). Encoding goes
    //! through the `MockEncoder` lane backend writing its on-disk mock
    //! files. With the `ffmpeg-nvenc` feature the SIGTERM tests also run on
    //! in-process libx265 and read the MKV files back with `ffprobe` and
    //! OpenCV; NVENC session counts are pending EXT-4.

    use std::net::SocketAddr;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use acquisition_core::engine::EngineOptions;
    use acquisition_core::scripted::Scenario;
    use encoder::capacity::{CpuCapacity, Host};
    use encoder::mock::{read_mock_file, MockBackend, MockEncoderConfig, MockStore};
    use encoder::segment::{SegmentOptions, SegmentSinkFactory};
    use encoder::sink::{
        Codec, EncoderSetting, EncoderSink, LaneSummary, RawFrame, SegTag, SegmentRef, SinkError,
        SinkFactory, TrialEnd,
    };
    use futures_util::StreamExt;
    use health::config::HealthConfig;
    use health::host_network::HostRoots;
    use health::run::HealthSources;
    use spin_api::GrabTimeout;

    use super::*;
    use crate::app::build_router;
    use crate::app::test_support::{raw_request, spawn, RawResponse};
    use crate::routes::db::{recdb, FsRoot};
    use crate::routes::disk::{DiskProbe, DiskUsage};
    use crate::routes::dj_proxy::BridgeClient;
    use crate::routes::health::HealthService;
    use crate::shutdown::{serve, ShutdownBounds, StepOutcome};
    use crate::state::{ServerConfig, Session};
    use crate::static_assets::test_support::fixture_path;

    /// The bound of T6r (plan §4.2): a read answers within this while the
    /// engine works.
    const PROBE_BOUND: Duration = Duration::from_millis(50);

    fn roomy_host() -> Host {
        Host {
            encoder: EncoderSetting::Cpu,
            codec: Codec::H265,
            nvenc: None,
            vaapi_fps: None,
            cpu: CpuCapacity {
                h265: 10_000.0,
                h264: 10_000.0,
                mp4v: 10_000.0,
            },
            headroom: 1.3,
        }
    }

    /// The `config:` block of a scenario file, as a camera config YAML.
    fn config_block(scenario_yaml: &str) -> String {
        let mut out = String::new();
        for line in scenario_yaml
            .lines()
            .skip_while(|l| l.trim_end() != "config:")
            .skip(1)
        {
            if !line.is_empty() && !line.starts_with(' ') {
                break;
            }
            out.push_str(line.strip_prefix("  ").unwrap_or(line));
            out.push('\n');
        }
        assert!(!out.is_empty(), "scenario has no config block");
        out
    }

    /// A server state on the real engine over the scripted rig of a WP05
    /// engine scenario.
    struct Bench {
        state: AppState,
        rig: ScriptedRig,
        recorder: Arc<EngineRecorder<acquisition_core::scripted::ScriptedSpin>>,
        /// Milliseconds every system open of the engine waits first: a
        /// scripted stall inside the real reset (T6r).
        open_stall_ms: Arc<std::sync::atomic::AtomicU64>,
        /// Everything the bench writes is under this directory.
        root: PathBuf,
        _workdir: Option<tempfile::TempDir>,
    }

    /// The `MockEncoder` lanes writing their on-disk mock files.
    fn mock_sinks() -> Arc<dyn SinkFactory> {
        Arc::new(SegmentSinkFactory::new(
            MockBackend::new(MockEncoderConfig::default(), MockStore::on_disk()),
            SegmentOptions::default(),
        ))
    }

    /// Real MKV files from in-process libx265 (no GPU).
    #[cfg(feature = "ffmpeg-nvenc")]
    fn libx265_sinks() -> Arc<dyn SinkFactory> {
        use encoder::mkv_nvenc::{LibavSinkConfig, LibavSinkFactory};
        Arc::new(LibavSinkFactory::new(
            LibavSinkConfig {
                setting: EncoderSetting::Cpu,
                ..LibavSinkConfig::default()
            },
            encoder::session_pool::SessionPool::new(0),
        ))
    }

    /// The host network of the benches: no interface, so no bench ever
    /// queries a real one (`force_camera_ip` is not exercised here).
    struct NoNet;

    impl acquisition_core::maintenance::NetEnv for NoNet {
        fn network_interface(&self) -> Option<String> {
            None
        }

        fn interface_network(
            &self,
            _interface: &str,
        ) -> Option<acquisition_core::maintenance::Ipv4Network> {
            None
        }
    }

    impl Bench {
        async fn new(scenario: &str) -> Self {
            Self::with_sinks(scenario, mock_sinks()).await
        }

        async fn with_sinks(scenario: &str, sinks: Arc<dyn SinkFactory>) -> Self {
            let workdir = tempfile::tempdir().unwrap();
            let root = workdir.path().to_path_buf();
            Self::build(root, Some(workdir), scenario, sinks).await
        }

        async fn build(
            root: PathBuf,
            workdir: Option<tempfile::TempDir>,
            scenario: &str,
            sinks: Arc<dyn SinkFactory>,
        ) -> Self {
            let root = root.as_path();
            std::fs::create_dir_all(root.join("data")).unwrap();
            std::fs::create_dir_all(root.join("configs")).unwrap();
            let yaml = fixture_path(&format!("scenarios/{scenario}.yaml"));
            let text = std::fs::read_to_string(&yaml).unwrap();
            std::fs::write(root.join("configs/rig.yaml"), config_block(&text)).unwrap();
            let scenario = Scenario::from_yaml_file(&yaml).expect("scenario");
            let rig = ScriptedRig::new(&scenario.rig).expect("rig");

            let state = AppState::with_config(ServerConfig {
                config_path: root.join("configs"),
                ..ServerConfig::default()
            });
            state.insert_service(Arc::new(FsRoot(root.to_path_buf())));
            state.insert_service(Arc::new(DiskProbe::new(|_| {
                Ok(DiskUsage {
                    total: 1_000_000_000_000,
                    free: 400_000_000_000,
                })
            })));
            // Health: host readers over an empty directory and an interface
            // that does not exist. No camera enumeration: `HealthSources::with_spin`
            // keeps a system reference for the life of the service, which
            // would hide a leak from the handle balance checked below.
            let empty = root.join("empty");
            std::fs::create_dir_all(&empty).unwrap();
            let mut sources = HealthSources::host(HostRoots {
                sys_class_net: empty.clone(),
                proc_sys: empty.clone(),
                power_supply: empty,
                ip_program: "/nonexistent/ip".to_owned(),
                powerprofilesctl_program: "/nonexistent/powerprofilesctl".to_owned(),
            });
            sources.ip_addr_runner = Arc::new(|_| Ok(String::new()));
            let env = [
                ("DEPLOYMENT_MODE", "laptop".to_owned()),
                ("NETWORK_INTERFACE", "mct-test0".to_owned()),
                (
                    "DHCP_LEASE_FILE",
                    root.join("dhcpd.leases").to_string_lossy().into_owned(),
                ),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
            state.insert_service(Arc::new(HealthService::new(
                &state,
                HealthConfig::from_env(&env),
                sources,
            )));
            // The DJ bridge: a loopback stub that knows nothing.
            let bridge = spawn(
                axum::Router::new()
                    .fallback(|| async { (http::StatusCode::SERVICE_UNAVAILABLE, "stub") }),
            )
            .await;
            state.insert_service(Arc::new(
                BridgeClient::new(&format!("http://{bridge}")).unwrap(),
            ));
            recdb(&state).unwrap();

            let mut parts = scripted::parts(&rig, sinks, roomy_host());
            parts.console = Arc::new(acquisition_core::console::NullConsole);
            parts.net = Arc::new(NoNet);
            let open_stall_ms = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let (stall, stalled_rig) = (Arc::clone(&open_stall_ms), rig.clone());
            parts.spin = Arc::new(move || {
                let wait = stall.load(Ordering::SeqCst);
                if wait > 0 {
                    std::thread::sleep(Duration::from_millis(wait));
                }
                Ok(stalled_rig.system())
            });
            parts.options = EngineOptions {
                grab_timeout: GrabTimeout::After(Duration::from_millis(20)),
                reset_settle: Duration::from_millis(50),
                ..EngineOptions::default()
            };
            let recorder = scripted::install(&state, parts).expect("engine");
            Self {
                state,
                rig,
                recorder,
                open_stall_ms,
                root: root.to_path_buf(),
                _workdir: workdir,
            }
        }

        fn session_dir(&self) -> PathBuf {
            self.root.join("data/p1/20261209")
        }

        fn open_session(&self) {
            std::fs::create_dir_all(self.session_dir()).unwrap();
            *self.state.current_session.write() = Some(Session {
                participant_name: "p1".to_owned(),
                session_date: chrono::NaiveDate::from_ymd_opt(2026, 12, 9).unwrap(),
                recording_path: self.session_dir().to_string_lossy().into_owned(),
            });
        }

        fn new_trial_body(dir: &Path, name: &str, max_frames: i64) -> Vec<u8> {
            serde_json::json!({
                "recording_dir": dir.to_string_lossy(),
                "recording_filename": name,
                "comment": "wp45b",
                "max_frames": max_frames,
            })
            .to_string()
            .into_bytes()
        }

        /// Mock video files under `dir`.
        fn videos(dir: &Path) -> Vec<PathBuf> {
            let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| p.extension().is_some_and(|x| x == "mkv"))
                        .collect()
                })
                .unwrap_or_default();
            found.sort();
            found
        }

        fn recording_rows(&self) -> usize {
            let db = recdb(&self.state).unwrap();
            db.get_recordings(Some("p1"), None)
                .map(|participants| {
                    participants
                        .iter()
                        .flat_map(|p| &p.sessions)
                        .map(|s| s.recordings.len())
                        .sum()
                })
                .unwrap_or(0)
        }

        fn assert_handles_released(&self) {
            let balance = self.rig.handle_balance();
            assert_eq!(balance.camera_handles, 0, "{balance:?}");
            assert_eq!(balance.stream_handles, 0, "{balance:?}");
            assert_eq!(balance.images_in_use, 0, "{balance:?}");
            assert_eq!(balance.system_refs, 0, "{balance:?}");
        }
    }

    async fn post_json(addr: SocketAddr, target: &str, body: &[u8]) -> RawResponse {
        let headers = vec![
            ("Host".to_owned(), "testserver".to_owned()),
            ("Content-Type".to_owned(), "application/json".to_owned()),
            ("Content-Length".to_owned(), body.len().to_string()),
        ];
        raw_request(addr, "POST", target, &headers, body).await
    }

    async fn configure(addr: SocketAddr) {
        let got = post_json(addr, "/api/v1/current_config", br#"{"config": "rig.yaml"}"#).await;
        assert_eq!(got.status, 200, "{}", got.text());
    }

    /// Collect every text message of a WebSocket endpoint until it closes.
    async fn ws_log(addr: SocketAddr, path: &str) -> Arc<Mutex<Vec<String>>> {
        let (socket, _) = tokio_tungstenite::connect_async(format!("ws://{addr}{path}"))
            .await
            .expect("websocket");
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&log);
        tokio::spawn(async move {
            let mut socket = socket;
            while let Some(Ok(message)) = socket.next().await {
                match message {
                    tokio_tungstenite::tungstenite::Message::Text(text) => {
                        sink.lock().push(text.to_string());
                    }
                    tokio_tungstenite::tungstenite::Message::Binary(bytes) => {
                        let jpeg = bytes.starts_with(&[0xFF, 0xD8]);
                        sink.lock().push(format!("binary:jpeg={jpeg}"));
                    }
                    tokio_tungstenite::tungstenite::Message::Close(frame) => {
                        let code = frame.map_or(0, |f| u16::from(f.code));
                        sink.lock().push(format!("close:{code}"));
                    }
                    _ => {}
                }
            }
        });
        log
    }

    /// A 10 Hz `/recording_status` probe; returns the slowest answer and the
    /// number of probes once `stop` is set.
    fn probe(
        addr: SocketAddr,
        stop: Arc<AtomicBool>,
    ) -> tokio::task::JoinHandle<(Duration, usize)> {
        tokio::spawn(async move {
            let (mut worst, mut count) = (Duration::ZERO, 0);
            while !stop.load(Ordering::SeqCst) {
                let started = Instant::now();
                let got = raw_request(
                    addr,
                    "GET",
                    "/api/v1/recording_status",
                    &[("Host".to_owned(), "testserver".to_owned())],
                    b"",
                )
                .await;
                worst = worst.max(started.elapsed());
                assert_eq!(got.status, 200);
                count += 1;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            (worst, count)
        })
    }

    /// DV5, the release: the bridge's task queued on the control lock behind
    /// the done-callback publishes the held `Idle` while it holds the lock.
    /// Whoever gets the lock after it (here, in FIFO order) therefore finds
    /// `Idle` published. No timed wait.
    async fn idle_soon(state: &AppState) {
        let _held = state.ctl.acquire(ControlOp::EngineRun).await;
        assert_eq!(state.recording_status(), "Idle");
        assert!(!state.service::<IdleGate>().unwrap().is_holding());
    }

    async fn wait_until(what: &str, limit: Duration, done: impl Fn() -> bool) {
        let deadline = Instant::now() + limit;
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn statuses(log: &Mutex<Vec<String>>) -> Vec<(String, bool)> {
        log.lock()
            .iter()
            .filter_map(|text| serde_json::from_str::<serde_json::Value>(text).ok())
            .filter_map(|v| {
                Some((
                    v.get("status")?.as_str()?.to_owned(),
                    v.get("progress").is_some(),
                ))
            })
            .collect()
    }

    // -- preview slots -------------------------------------------------------

    fn camera(format: &str, width: i64, height: i64) -> CameraStatus {
        CameraStatus {
            serial_number: "1".to_owned(),
            status: "Initialized".to_owned(),
            pixel_format: format.to_owned(),
            binning_horizontal: 1,
            binning_vertical: 1,
            width,
            height,
            sync_offset: 0.0,
        }
    }

    fn lease_of(pool: &LanePool, fill: u8) -> PreviewLease {
        let mut slab = pool.try_acquire().unwrap();
        slab.as_mut_slice().unwrap().fill(fill);
        PreviewLease::new(&slab)
    }

    #[test]
    fn preview_slots_follow_the_gate_and_never_wait_for_the_renderer() {
        let active = Arc::new(AtomicBool::new(false));
        let gate = Arc::clone(&active);
        let store = PreviewSlotStore::new(move || gate.load(Ordering::SeqCst));
        store.set_cameras(&[camera("BayerRG8", 8, 4), camera("NotAFormat", 8, 4)]);
        let source = LanePool::new(Arena::with_spec(&ArenaSpec::fixed(32, 4)).unwrap());
        let meta = FrameMeta::placeholder(0, acquisition_core::SegTag::default());

        // `preview_active` is what the grab thread reads before leasing.
        assert!(!PreviewTap::active(&*store));
        active.store(true, Ordering::SeqCst);
        assert!(PreviewTap::active(&*store));

        store.store(CamIdx(0), lease_of(&source, 7), &meta);
        store.store(CamIdx(1), lease_of(&source, 7), &meta); // unreadable format
        store.store(CamIdx(5), lease_of(&source, 7), &meta); // no such camera
        assert_eq!(store.occupied(), 1);
        let frame = store.latest(CamIdx(0)).unwrap();
        assert_eq!((frame.camera_index, frame.width, frame.height), (0, 8, 4));
        assert!(frame.slab.as_slice().iter().all(|b| *b == 7));
        // The source slab went back to its arena: the slot holds a copy.
        assert!(source.current().is_idle());

        // A renderer holding rows does not block the grab thread: with every
        // slab of the slot out, the new frame is dropped.
        drop(frame);
        let held: Vec<_> = (0..PREVIEW_SLABS_PER_CAMERA)
            .map(|i| {
                store.store(CamIdx(0), lease_of(&source, 10 + i as u8), &meta);
                store.latest(CamIdx(0))
            })
            .collect();
        assert!(held.iter().all(Option::is_some));
        let skipped = store.cost().skipped;
        store.store(CamIdx(0), lease_of(&source, 99), &meta);
        // Skipped, and the slot keeps the newest frame it has.
        assert_eq!(store.cost().skipped, skipped + 1);
        let kept = 10 + (PREVIEW_SLABS_PER_CAMERA - 1) as u8;
        assert_eq!(store.latest(CamIdx(0)).unwrap().slab.as_slice()[0], kept);
        assert!(source.current().is_idle());
        drop(held);
        store.store(CamIdx(0), lease_of(&source, 42), &meta);
        assert_eq!(store.latest(CamIdx(0)).unwrap().slab.as_slice()[0], 42);

        // Every aligner exit empties the slots, viewer or not.
        store.clear_all();
        assert_eq!(store.occupied(), 0);
        assert!(store.latest(CamIdx(0)).is_none());
        store.forget_cameras();
        store.store(CamIdx(0), lease_of(&source, 1), &meta);
        assert_eq!(store.occupied(), 0);
    }

    // -- the routes on the real engine ---------------------------------------

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn trial_on_the_real_engine_orders_status_and_answers_reads() {
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        let ws = ws_log(addr, "/api/v1/ws").await;
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));

        configure(addr).await;
        assert_eq!(bench.recorder.camera_serials().len(), 2);
        assert!(bench
            .recorder
            .config_file()
            .unwrap()
            .ends_with("configs/rig.yaml"));
        assert!(bench.recorder.camera_config().is_some());
        bench.open_session();

        let mut rows_expected = 0;
        for trial in ["t1", "t2"] {
            let body = Bench::new_trial_body(&bench.session_dir(), trial, 60);
            let got = post_json(addr, "/api/v1/new_trial", &body).await;
            assert_eq!(got.status, 200, "{}", got.text());
            // `ctl` is held from the request through the done-callback:
            // either it is still held, or this trial's row already exists.
            rows_expected += 1;
            assert!(bench.state.ctl.is_held() || bench.recording_rows() >= rows_expected);
            let state = bench.state.clone();
            wait_until(
                "the trial and its done-callback",
                Duration::from_secs(60),
                move || !state.ctl.is_held(),
            )
            .await;
            idle_soon(&bench.state).await;
        }
        // A camera reset and reconfigure, still probed (DV9: the scripted rig
        // is a simulation, so the route runs as in production).
        let got = post_json(addr, "/api/v1/reset_cameras", b"").await;
        assert_eq!(got.status, 200, "{}", got.text());
        assert_eq!(bench.recorder.camera_serials().len(), 2);
        assert!(bench.recorder.config_file().is_some());
        stop.store(true, Ordering::SeqCst);
        let (worst, probes) = probing.await.unwrap();

        // Rows: one per trial, committed when the control lock is released.
        assert_eq!(bench.recording_rows(), 2);
        // Videos: one finalized file per camera and trial, 60 frames each.
        let videos = Bench::videos(&bench.session_dir());
        assert_eq!(videos.len(), 4, "{videos:?}");
        for video in &videos {
            let file = read_mock_file(video).unwrap();
            assert!(file.finalized(), "{}", video.display());
            assert_eq!(file.frames.len(), 60, "{}", video.display());
        }
        // `/ws`: each trial is Recording, progress…, Idle, in that order.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let seen = statuses(&ws);
        let recording: Vec<usize> = seen
            .iter()
            .enumerate()
            .filter(|(_, s)| s.0 == "Recording" && !s.1)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(recording.len(), 2, "{seen:?}");
        for (n, start) in recording.iter().enumerate() {
            let end = recording.get(n + 1).copied().unwrap_or(seen.len());
            let trial = &seen[*start + 1..end];
            let idle = trial
                .iter()
                .position(|s| s.0 == "Idle" && !s.1)
                .expect("Idle after Recording");
            assert!(idle > 0, "no progress before Idle: {trial:?}");
            assert!(trial[..idle].iter().all(|s| s.1), "{trial:?}");
            assert!(
                trial[idle + 1..].iter().all(|s| !s.1),
                "progress after Idle: {trial:?}"
            );
        }
        assert_eq!(bench.recorder.preview_slots().occupied(), 0);
        assert!(bench.recorder.failed_trial_records().is_empty());

        // Reads were answered while configure and the trials ran.
        println!("T6r probe: {probes} probes, slowest {worst:?}");
        assert!(probes >= 3, "{probes} probes");
        assert!(
            worst <= PROBE_BOUND,
            "slowest /recording_status: {worst:?} over {probes} probes"
        );

        bench.recorder.close().unwrap();
        bench.assert_handles_released();
        assert!(bench.recorder.config_file().is_none());
        assert!(bench.recorder.camera_config().is_some());
    }

    /// DV5: when the final `Idle` of a trial reaches a `/ws` client, the
    /// trial's row is already committed. The row count is sampled by the
    /// client task at the moment each `Idle` message arrives.
    ///
    /// So that a bridge that lets the engine's `Idle` through cannot pass by
    /// luck, the database thread is kept busy from before the engine's own
    /// `Idle` until 200 ms after it: the row cannot be committed earlier
    /// than that, and the `Idle` must not arrive earlier either.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rows_are_committed_before_the_final_idle_reaches_ws() {
        let bench = Arc::new(Bench::new("clean-2cam").await);
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();

        let (socket, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/api/v1/ws"))
            .await
            .expect("websocket");
        // (rows in the database, status the server reports, time) at each
        // Idle that follows a Recording.
        let at_idle: Arc<Mutex<Vec<(usize, String, Instant)>>> = Arc::new(Mutex::new(Vec::new()));
        // When the database thread became free again in each trial.
        let db_free: Arc<Mutex<Vec<Instant>>> = Arc::new(Mutex::new(Vec::new()));
        let (sink, sampler) = (Arc::clone(&at_idle), Arc::clone(&bench));
        tokio::spawn(async move {
            let (mut socket, mut recording) = (socket, false);
            while let Some(Ok(message)) = socket.next().await {
                let tokio_tungstenite::tungstenite::Message::Text(text) = message else {
                    continue;
                };
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                match v.get("status").and_then(|s| s.as_str()) {
                    Some("Recording") => recording = true,
                    Some("Idle") if recording && v.get("progress").is_none() => {
                        recording = false;
                        let arrived = Instant::now();
                        sink.lock().push((
                            sampler.recording_rows(),
                            sampler.state.recording_status(),
                            arrived,
                        ));
                    }
                    _ => {}
                }
            }
        });

        for (n, trial) in ["t1", "t2", "t3"].into_iter().enumerate() {
            let body = Bench::new_trial_body(&bench.session_dir(), trial, 40);
            let got = post_json(addr, "/api/v1/new_trial", &body).await;
            assert_eq!(got.status, 200, "{}", got.text());
            // Occupy the database thread across the engine's own Idle.
            let (engine, freed) = (Arc::clone(&bench.recorder), Arc::clone(&db_free));
            let _stall = recdb(&bench.state).unwrap().submit(move |_| {
                let limit = Instant::now() + Duration::from_secs(60);
                while engine.status() != "Recording" && Instant::now() < limit {
                    std::thread::sleep(Duration::from_millis(1));
                }
                while engine.status() != "Idle" && Instant::now() < limit {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(200));
                freed.lock().push(Instant::now());
                Ok(())
            });
            let seen = Arc::clone(&at_idle);
            wait_until(
                "the trial's Idle on /ws",
                Duration::from_secs(60),
                move || seen.lock().len() > n,
            )
            .await;
            // The engine itself went Idle at teardown; the server did not
            // show it before the row existed.
            let (rows, status, arrived) = at_idle.lock()[n].clone();
            assert_eq!(rows, n + 1, "rows when Idle #{} arrived", n + 1);
            assert_eq!(status, "Idle");
            let free = db_free.lock()[n];
            assert!(
                arrived >= free,
                "Idle #{} reached /ws {:?} before the row could be committed",
                n + 1,
                free - arrived
            );
            let state = bench.state.clone();
            wait_until("ctl release", Duration::from_secs(60), move || {
                !state.ctl.is_held()
            })
            .await;
        }
        assert_eq!(at_idle.lock().len(), 3);
        assert_eq!(bench.recording_rows(), 3);
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sidecar_failure_is_a_trial_failed_and_the_next_trial_is_clean() {
        // DV19: the recording directory does not exist, so the sidecar
        // cannot be opened.
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        let diagnostics = ws_log(addr, "/api/v1/ws/diagnostics").await;
        configure(addr).await;
        bench.open_session();

        let missing = bench.root.join("data/p1/not-there");
        let got = post_json(
            addr,
            "/api/v1/new_trial",
            &Bench::new_trial_body(&missing, "t1", 12),
        )
        .await;
        assert_eq!(got.status, 200, "{}", got.text());
        let state = bench.state.clone();
        wait_until("the failed trial", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        idle_soon(&bench.state).await;
        assert_eq!(bench.recording_rows(), 0);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let failed: Vec<serde_json::Value> = diagnostics
            .lock()
            .iter()
            .filter_map(|t| serde_json::from_str::<serde_json::Value>(t).ok())
            .filter(|v| v["code"] == "trial_failed")
            .collect();
        assert_eq!(failed.len(), 1, "{:?}", diagnostics.lock());
        let message = failed[0]["message"].as_str().unwrap();
        assert!(message.starts_with("Recording failed: "), "{message}");
        assert!(message.contains("No such file or directory"), "{message}");

        // The next trial records normally.
        let got = post_json(
            addr,
            "/api/v1/new_trial",
            &Bench::new_trial_body(&bench.session_dir(), "t2", 12),
        )
        .await;
        assert_eq!(got.status, 200, "{}", got.text());
        let state = bench.state.clone();
        wait_until("the clean trial", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        assert_eq!(bench.recording_rows(), 1);
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// `Recording`, `progress`, `Idle` kinds of `/ws` texts, with runs of
    /// the same kind collapsed (order only).
    /// T6r, slow control operation (plan §4.2): the engine's two system opens
    /// are stalled 5 s each inside the real `reset_cameras`, which holds `ctl`
    /// throughout; the status probe and a fresh `/ws` connection are answered
    /// meanwhile. The engine's configure reuses the system it already holds,
    /// so this stall cannot reach it: the 10 s configure of §4.2 needs a
    /// scripted stall in the rig's node operations.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn t6r_reads_answer_during_a_ten_second_reset_cameras() {
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_stall_ms.store(5_000, Ordering::SeqCst);
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));

        let started = Instant::now();
        let configuring = tokio::spawn(async move {
            let got = post_json(addr, "/api/v1/reset_cameras", b"").await;
            assert_eq!(got.status, 200, "{}", got.text());
        });
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(!configuring.is_finished(), "reset_cameras is not stalled");
        assert!(
            bench.state.ctl.is_held(),
            "ctl is not held by reset_cameras"
        );
        // A WebSocket opened mid-reset is accepted and served.
        let ws_started = Instant::now();
        let _ws = ws_log(addr, "/api/v1/ws").await;
        let ws_open = ws_started.elapsed();
        configuring.await.unwrap();
        let took = started.elapsed();
        bench.open_stall_ms.store(0, Ordering::SeqCst);
        stop.store(true, Ordering::SeqCst);
        let (worst, count) = probing.await.unwrap();
        println!(
            "T6r stalled reset_cameras: reset took {:.2} s, {count} probes, slowest {:.2} ms, /ws open {:.2} ms",
            took.as_secs_f64(),
            worst.as_secs_f64() * 1e3,
            ws_open.as_secs_f64() * 1e3
        );
        assert!(
            took >= Duration::from_secs(10),
            "reset_cameras took {took:?}"
        );
        assert!(count >= 80, "only {count} probes in {took:?}");
        assert!(
            worst <= Duration::from_millis(50),
            "slowest probe {worst:?}"
        );
        assert!(ws_open <= Duration::from_millis(50), "/ws open {ws_open:?}");
    }

    fn status_kinds(texts: impl IntoIterator<Item = String>) -> Vec<String> {
        let mut kinds: Vec<String> = Vec::new();
        for text in texts {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let Some(status) = v.get("status").and_then(|s| s.as_str()) else {
                continue;
            };
            let kind = if v.get("progress").is_some() {
                "progress".to_owned()
            } else {
                status.to_owned()
            };
            if kinds.last() != Some(&kind) {
                kinds.push(kind);
            }
        }
        kinds
    }

    /// T6r (plan §4.2), the slow legs: `/recording_status` answers within
    /// the bound during a 1000-frame trial with a `/video_ws` viewer, a
    /// done-callback whose insights request takes 5 s, and a proxied DJ
    /// request (`/process_session`) that takes 30 s. The `/ws` order of the
    /// trial equals that of the Python transcript `dv10_done_callback_slow`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn t6r_reads_answer_during_slow_done_callback_and_slow_dj_request() {
        const INSIGHTS_DELAY: Duration = Duration::from_secs(5);
        const PROXY_DELAY: Duration = Duration::from_secs(30);
        let bench = Bench::new("clean-2cam").await;
        let json = [(http::header::CONTENT_TYPE, "application/json")];
        let json2 = json.clone();
        let slow = spawn(
            axum::Router::new()
                .route(
                    "/internal/session_insights",
                    axum::routing::post(move || async move {
                        tokio::time::sleep(INSIGHTS_DELAY).await;
                        (json.clone(), r#"{"found": false}"#)
                    }),
                )
                .fallback(move || async move {
                    tokio::time::sleep(PROXY_DELAY).await;
                    (json2.clone(), r#"{"stub": "slow"}"#)
                }),
        )
        .await;
        bench.state.insert_service(Arc::new(
            BridgeClient::new(&format!("http://{slow}")).unwrap(),
        ));
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();
        let ws = ws_log(addr, "/api/v1/ws").await;
        let video = ws_log(addr, "/api/v1/video_ws").await;
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));

        // The slow proxied DJ request runs beside everything else.
        let started = Instant::now();
        let proxied = tokio::spawn(async move {
            let got = post_json(addr, "/api/v1/process_session", b"{}").await;
            (got.status, got.text(), started.elapsed())
        });

        let body = Bench::new_trial_body(&bench.session_dir(), "long", 1000);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        // The engine finishes; the done-callback (rows, slow insights) runs.
        let recorder = Arc::clone(&bench.recorder);
        wait_until(
            "the engine's own Idle",
            Duration::from_secs(90),
            move || recorder.last_trial_outcome().is_some() && recorder.status() == "Idle",
        )
        .await;
        let callback_started = Instant::now();
        assert!(
            bench.state.ctl.is_held(),
            "ctl is held through the done-callback"
        );
        // DV5: the engine is Idle, the server does not show it yet.
        assert!(bench.recorder.idle_gate().unwrap().is_holding());
        assert_eq!(bench.state.recording_status(), "Recording");
        // A control request meanwhile is refused and records nothing.
        let second = Bench::new_trial_body(&bench.session_dir(), "refused", 10);
        let refused = post_json(addr, "/api/v1/new_trial", &second).await;
        assert_eq!(refused.status, 409, "{}", refused.text());
        println!(
            "new_trial during the done-callback: {} {}",
            refused.status,
            refused.text()
        );
        let state = bench.state.clone();
        wait_until("the done-callback", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        let callback = callback_started.elapsed();
        assert!(
            callback >= INSIGHTS_DELAY - Duration::from_millis(500),
            "done-callback took {callback:?}"
        );
        assert_eq!(bench.recording_rows(), 1);
        idle_soon(&bench.state).await;

        let (status, text, took) = proxied.await.unwrap();
        assert_eq!(status, 200, "{text}");
        assert!(text.contains("slow"), "{text}");
        assert!(took >= PROXY_DELAY, "{took:?}");
        stop.store(true, Ordering::SeqCst);
        let (worst, probes) = probing.await.unwrap();
        println!(
            "T6r slow legs: {probes} probes over {:?}, slowest {worst:?}; done-callback {callback:?}",
            started.elapsed()
        );
        assert!(probes >= 100, "{probes} probes");
        assert!(
            worst <= PROBE_BOUND,
            "slowest /recording_status: {worst:?} over {probes} probes"
        );

        // The viewer saw pictures; the recording kept every frame.
        let jpegs = video
            .lock()
            .iter()
            .filter(|m| *m == "binary:jpeg=true")
            .count();
        assert!(jpegs > 0, "no preview frames");
        let videos: Vec<PathBuf> = Bench::videos(&bench.session_dir())
            .into_iter()
            .filter(|p| p.to_string_lossy().contains("long"))
            .collect();
        assert_eq!(videos.len(), 2, "{videos:?}");
        for video in &videos {
            assert_eq!(read_mock_file(video).unwrap().frames.len(), 1000);
        }

        // `/ws` order (kinds only) equals Python's for a trial.
        let transcript: serde_json::Value = serde_json::from_slice(
            &std::fs::read(fixture_path("api/transcripts/dv10_done_callback_slow.json")).unwrap(),
        )
        .unwrap();
        let python = transcript["events"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["kind"] == "ws_collect" && e["name"] == "status")
            .expect("the transcript's /ws messages")["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["text"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        let python = status_kinds(python);
        assert_eq!(python, ["Recording", "progress", "Idle"]);
        // capture-system#148: the socket was greeted with the status at
        // connect (Idle), which the oracle's socket was not.
        let rust = status_kinds(ws.lock().clone());
        assert_eq!(rust.first().map(String::as_str), Some("Idle"), "{rust:?}");
        assert_eq!(rust[1..], python[..]);

        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// K32 on `teardown-dead-camera`: a camera's handle dies at frame 6 of a
    /// 20-frame trial. Python hangs at process exit after raising from the
    /// teardown read. The engine applies DV14b (D12, provisional): guarded
    /// teardown, the trial returns, one row, no `trial_failed`. The expected
    /// values are those of `fixtures/engine/teardown-dead-camera/
    /// rust_expect.json`; under DV14a this test would instead expect one
    /// `trial_failed` envelope and no row.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dead_camera_at_teardown_returns_with_one_row_and_no_hang() {
        let expect: serde_json::Value = serde_json::from_slice(
            &std::fs::read(fixture_path("engine/teardown-dead-camera/rust_expect.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(expect["deviation"], "DV14b");
        assert_eq!(expect["rust"]["outcome"], "return");
        assert!(expect["rust"]["trial_failed"].is_null());

        let bench = Bench::new("teardown-dead-camera").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        let diagnostics = ws_log(addr, "/api/v1/ws/diagnostics").await;
        configure(addr).await;
        bench.open_session();
        for (n, trial) in ["t1", "t2"].into_iter().enumerate() {
            let got = post_json(
                addr,
                "/api/v1/new_trial",
                &Bench::new_trial_body(&bench.session_dir(), trial, 20),
            )
            .await;
            assert_eq!(got.status, 200, "{}", got.text());
            let state = bench.state.clone();
            wait_until("the trial (no hang)", Duration::from_secs(30), move || {
                !state.ctl.is_held()
            })
            .await;
            idle_soon(&bench.state).await;
            assert_eq!(bench.recording_rows(), n + 1, "one record per trial");
            assert_eq!(sidecars(&bench.session_dir()), n + 1);
            if n == 0 {
                // The first trial is the scripted one: the healthy camera
                // has all 20 frames, the dead one those before the disconnect.
                let mut frames: Vec<usize> = Bench::videos(&bench.session_dir())
                    .iter()
                    .map(|video| {
                        let file = read_mock_file(video).unwrap();
                        assert!(file.finalized(), "{}", video.display());
                        file.frames.len()
                    })
                    .collect();
                frames.sort_unstable();
                assert_eq!(frames, [5, 20]);
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let failed = diagnostics
            .lock()
            .iter()
            .filter(|t| t.contains("trial_failed"))
            .count();
        assert_eq!(failed, 0, "{:?}", diagnostics.lock());
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn camera_error_mid_trial_ends_at_idle_with_finalized_files() {
        // K46/K32 family: one of four cameras raises -1002 at frame 9.
        let bench = Bench::new("minus1002-max-frame").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();
        let got = post_json(
            addr,
            "/api/v1/new_trial",
            &Bench::new_trial_body(&bench.session_dir(), "t1", 30),
        )
        .await;
        assert_eq!(got.status, 200, "{}", got.text());
        let state = bench.state.clone();
        wait_until("the trial", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        idle_soon(&bench.state).await;
        let outcome = bench.recorder.last_trial_outcome().expect("outcome");
        assert_eq!(outcome.cam_serials.len(), 4);
        for video in Bench::videos(&bench.session_dir()) {
            assert!(
                read_mock_file(&video).unwrap().finalized(),
                "{}",
                video.display()
            );
        }
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn preview_is_fed_by_the_real_aligner_only_while_a_viewer_is_connected() {
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();
        let slots = Arc::clone(bench.recorder.preview_slots());

        // No viewer: the grab threads lease nothing, the slots stay empty.
        let got = post_json(addr, "/api/v1/preview", br#"{"max_frames": 40}"#).await;
        assert_eq!(got.status, 200, "{}", got.text());
        assert_eq!(slots.frames_stored(), 0);
        assert_eq!(slots.occupied(), 0);

        // A viewer across a preview and a recorded trial.
        let video = ws_log(addr, "/api/v1/video_ws").await;
        let state = bench.state.clone();
        wait_until("the viewer", Duration::from_secs(5), move || {
            state.ws.video.viewer_count() == 1
        })
        .await;
        let got = post_json(addr, "/api/v1/preview", br#"{"max_frames": 150}"#).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let after_preview = slots.frames_stored();
        assert!(after_preview > 0, "no frame reached the slots");
        // Cleared at the aligner's exit although the viewer is still there.
        assert_eq!(bench.state.ws.video.viewer_count(), 1);
        assert_eq!(slots.occupied(), 0);

        let body = Bench::new_trial_body(&bench.session_dir(), "t1", 100);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let state = bench.state.clone();
        wait_until("the trial", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        assert!(slots.frames_stored() > after_preview);
        assert_eq!(slots.occupied(), 0);
        // The preview took nothing from the recording.
        let videos = Bench::videos(&bench.session_dir());
        assert_eq!(videos.len(), 2);
        for video in &videos {
            assert_eq!(
                read_mock_file(video).unwrap().frames.len(),
                100,
                "{}",
                video.display()
            );
        }
        assert_eq!(bench.recording_rows(), 1);

        tokio::time::sleep(Duration::from_millis(100)).await;
        let frames = video.lock().clone();
        assert!(!frames.is_empty(), "the viewer received no frame");
        assert!(frames.iter().all(|m| m == "binary:jpeg=true"), "{frames:?}");

        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// T11, in part: a `/video_ws` client that never reads stays connected
    /// across three trials. The recording keeps every frame, each trial
    /// ends on time, the slots are empty after each aligner exit, and reads
    /// stay within the bound.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_never_reading_viewer_across_trials_costs_the_recording_nothing() {
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();
        let slots = Arc::clone(bench.recorder.preview_slots());
        // Connected, never polled.
        let (stalled, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/api/v1/video_ws"))
            .await
            .expect("websocket");
        let state = bench.state.clone();
        wait_until("the viewer", Duration::from_secs(5), move || {
            state.ws.video.viewer_count() == 1
        })
        .await;
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));
        let mut stored = 0;
        for trial in ["n1", "n2", "n3"] {
            let started = Instant::now();
            let body = Bench::new_trial_body(&bench.session_dir(), trial, 200);
            let got = post_json(addr, "/api/v1/new_trial", &body).await;
            assert_eq!(got.status, 200, "{}", got.text());
            let state = bench.state.clone();
            wait_until("the trial", Duration::from_secs(60), move || {
                !state.ctl.is_held()
            })
            .await;
            // 200 frames at the rig's 100 Hz are 2 s.
            let took = started.elapsed();
            println!("T11 never-reading viewer, trial {trial}: {took:?}");
            assert!(took < Duration::from_secs(4), "trial {trial} took {took:?}");
            assert!(slots.frames_stored() > stored, "the gate was open");
            stored = slots.frames_stored();
            assert_eq!(slots.occupied(), 0, "slots after the aligner exit");
            assert_eq!(bench.state.ws.video.viewer_count(), 1);
        }
        stop.store(true, Ordering::SeqCst);
        let (worst, probes) = probing.await.unwrap();
        println!("T11 probes: {probes}, slowest {worst:?}");
        assert!(worst <= PROBE_BOUND, "slowest read {worst:?}");
        let videos = Bench::videos(&bench.session_dir());
        assert_eq!(videos.len(), 6, "{videos:?}");
        for video in &videos {
            assert_eq!(read_mock_file(video).unwrap().frames.len(), 200);
        }
        assert_eq!(bench.recording_rows(), 3);
        drop(stalled);
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// T11, the remaining cases: a `/video_ws` client that reads every
    /// picture stays connected across three trials while the selected camera
    /// is toggled ten times a second. The recording keeps every frame, each
    /// engine run takes as long as without a viewer, no camera's
    /// slot ever has more than two slabs out (T11's bound), the slots are empty
    /// after each aligner exit, and reads stay within the bound.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_fast_viewer_and_camera_toggling_cost_the_recording_nothing() {
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();
        let slots = Arc::clone(bench.recorder.preview_slots());

        // The baseline: one trial without a viewer.
        let started = Instant::now();
        let body = Bench::new_trial_body(&bench.session_dir(), "b0", 200);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let baseline_run = engine_run_time(&bench, started).await;
        let state = bench.state.clone();
        wait_until("the baseline trial", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        let baseline = started.elapsed();
        assert_eq!(slots.cost().stored, 0, "no viewer, nothing stored");

        let video = ws_log(addr, "/api/v1/video_ws").await;
        let state = bench.state.clone();
        wait_until("the viewer", Duration::from_secs(5), move || {
            state.ws.video.viewer_count() == 1
        })
        .await;
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));
        let toggling = {
            let stop = Arc::clone(&stop);
            tokio::spawn(async move {
                let mut toggles = 0_u32;
                while !stop.load(Ordering::SeqCst) {
                    let body = match toggles % 4 {
                        0 => r#"{"camera_index": 0}"#,
                        1 => r#"{"camera_index": 1}"#,
                        2 => r#"{"camera_index": null}"#,
                        // Outside the row: the grid.
                        _ => r#"{"camera_index": 7}"#,
                    };
                    let got = post_json(addr, "/api/v1/select_camera", body.as_bytes()).await;
                    assert_eq!(got.status, 200, "{}", got.text());
                    toggles += 1;
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                toggles
            })
        };
        let mut slowest = Duration::ZERO;
        let mut slowest_run = Duration::ZERO;
        let mut pictures = 0;
        for trial in ["f1", "f2", "f3"] {
            let started = Instant::now();
            let body = Bench::new_trial_body(&bench.session_dir(), trial, 200);
            let got = post_json(addr, "/api/v1/new_trial", &body).await;
            assert_eq!(got.status, 200, "{}", got.text());
            slowest_run = slowest_run.max(engine_run_time(&bench, started).await);
            let state = bench.state.clone();
            wait_until("the trial", Duration::from_secs(60), move || {
                !state.ctl.is_held()
            })
            .await;
            slowest = slowest.max(started.elapsed());
            assert_eq!(slots.occupied(), 0, "slots after the aligner exit");
            assert_eq!(bench.state.ws.video.viewer_count(), 1);
            // The viewer got pictures of this trial.
            let seen = video.lock().len();
            assert!(seen > pictures, "no picture in trial {trial}");
            pictures = seen;
        }
        stop.store(true, Ordering::SeqCst);
        let toggles = toggling.await.unwrap();
        let (worst, probes) = probing.await.unwrap();
        let cost = slots.cost();
        println!(
            "T11 fast viewer with toggling: engine runs {slowest_run:.2?} at most (no viewer: {baseline_run:.2?}), \
             whole trials {slowest:.2?} at most (no viewer: {baseline:.2?}), \
             {pictures} pictures, {toggles} toggles, {probes} probes (slowest {worst:.2?}); \
             slot store: {} frames ({} skipped), mean {:.1} us, max {:.1} us, at most {} slabs out per camera",
            cost.stored,
            cost.skipped,
            cost.mean.as_secs_f64() * 1e6,
            cost.max.as_secs_f64() * 1e6,
            cost.slabs_out_peak
        );
        assert!(toggles >= 20, "{toggles} toggles");
        assert!(video.lock().iter().all(|m| m == "binary:jpeg=true"));
        // On time: 200 frames at 100 Hz are 2 s, with or without the viewer.
        assert!(slowest < Duration::from_secs(4), "a trial took {slowest:?}");
        // The recording itself (start to the engine's own `Idle`) takes no
        // longer with the viewer. The whole trial also waits for the relay
        // to finish the picture it is rendering (`PreviewRelay::finish`),
        // which is bounded above but is not time taken from the recording.
        assert!(
            slowest_run < baseline_run + Duration::from_millis(500),
            "viewer {slowest_run:?}, no viewer {baseline_run:?}"
        );
        assert!(worst <= PROBE_BOUND, "slowest read {worst:?}");
        assert!(cost.stored > 0);
        // T11: at most 2 slab refs per camera while active.
        assert!(cost.slabs_out_peak <= 2, "{cost:?}");
        let videos = Bench::videos(&bench.session_dir());
        assert_eq!(videos.len(), 8, "{videos:?}");
        for video in &videos {
            assert_eq!(read_mock_file(video).unwrap().frames.len(), 200);
        }
        assert_eq!(bench.recording_rows(), 4);
        // Every lane ended its trials with all of its slabs back (no arena
        // swap is needed at a trial's end).
        let outcome = bench.recorder.last_trial_outcome().expect("outcome");
        assert!(outcome.lanes.iter().all(Option::is_some), "{outcome:?}");
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// The time from `started` to the engine's own `Idle` after a recording:
    /// the run itself, without the done-callback and the relay's shutdown.
    async fn engine_run_time(bench: &Bench, started: Instant) -> Duration {
        let engine = Arc::clone(&bench.recorder);
        wait_until("the engine recording", Duration::from_secs(60), move || {
            engine.status() == "Recording"
        })
        .await;
        let engine = Arc::clone(&bench.recorder);
        wait_until("the engine's Idle", Duration::from_secs(60), move || {
            engine.status() == "Idle"
        })
        .await;
        started.elapsed()
    }

    /// T11, the cost of the slot's copy for a full-size frame: 2048x1536
    /// Mono8 (3.1 MB), stored 200 times as a grab thread would while a slow
    /// renderer keeps one frame. The numbers are printed for the report; the
    /// queue design's target is a grab latency delta under 0.2 ms.
    #[test]
    fn preview_slot_copy_cost_for_a_three_megapixel_frame() {
        let slots = PreviewSlotStore::new(|| true);
        slots.set_cameras(&[camera("Mono8", 2048, 1536)]);
        let pool = LanePool::new(Arena::with_spec(&ArenaSpec::fixed(2048 * 1536, 2)).unwrap());
        let meta = FrameMeta::placeholder(0, acquisition_core::SegTag::default());
        let mut held = None;
        for n in 0..200_u32 {
            slots.store(CamIdx(0), lease_of(&pool, 7), &meta);
            if n % 10 == 0 {
                // The renderer takes a frame and keeps it for a while.
                held = slots.latest(CamIdx(0));
            }
        }
        let cost = slots.cost();
        println!(
            "T11 slot copy, 2048x1536 Mono8: {} stores, mean {:.1} us, max {:.1} us, at most {} slabs out",
            cost.stored,
            cost.mean.as_secs_f64() * 1e6,
            cost.max.as_secs_f64() * 1e6,
            cost.slabs_out_peak
        );
        assert_eq!(cost.stored, 200);
        // The slot's frame and the renderer's: never the third slab.
        assert!(cost.slabs_out_peak <= 2, "{cost:?}");
        drop(held);
        slots.clear_all();
        assert_eq!(slots.occupied(), 0);
    }

    /// Ends a trial that has no end of its own when a test fails, so the
    /// runtime does not wait for it.
    struct StopOnDrop(Arc<EngineRecorder<acquisition_core::scripted::ScriptedSpin>>);

    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.0.stop_acquisition();
        }
    }

    // -- DV5: the other ways out of the hold --------------------------------

    /// DV5 with a done-callback that reports its commit: the `Idle` is
    /// published by `IdleGate::rows_committed`, while the control lock is
    /// still held for the session-insights request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rows_committed_publishes_the_idle_while_the_done_callback_still_runs() {
        const INSIGHTS_DELAY: Duration = Duration::from_secs(3);
        let bench = Bench::new("clean-2cam").await;
        let json = [(http::header::CONTENT_TYPE, "application/json")];
        let slow = spawn(axum::Router::new().fallback(move || async move {
            tokio::time::sleep(INSIGHTS_DELAY).await;
            (json.clone(), r#"{"found": false}"#)
        }))
        .await;
        bench.state.insert_service(Arc::new(
            BridgeClient::new(&format!("http://{slow}")).unwrap(),
        ));
        let addr = spawn(build_router(bench.state.clone())).await;
        let ws = ws_log(addr, "/api/v1/ws").await;
        configure(addr).await;
        bench.open_session();
        let body = Bench::new_trial_body(&bench.session_dir(), "t1", 30);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        // The row is committed; the done-callback is in its insights request.
        let rows = bench.state.clone();
        wait_until("the row", Duration::from_secs(60), move || {
            recdb(&rows)
                .unwrap()
                .get_recordings(Some("p1"), None)
                .is_ok_and(|p| !p.is_empty())
        })
        .await;
        assert_eq!(bench.recording_rows(), 1);
        let gate = bench.state.service::<IdleGate>().expect("the gate");
        assert!(bench.state.ctl.is_held());
        assert!(gate.is_holding());
        assert_eq!(bench.state.recording_status(), "Recording");

        gate.rows_committed();
        assert_eq!(bench.state.recording_status(), "Idle");
        assert!(bench.state.ctl.is_held(), "the done-callback still runs");
        assert!(!gate.is_holding());

        // The lock release that follows publishes no second `Idle`.
        let state = bench.state.clone();
        wait_until("the done-callback", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        idle_soon(&bench.state).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            status_kinds(ws.lock().clone())
                .iter()
                .skip_while(|kind| *kind != "Recording")
                .collect::<Vec<_>>(),
            ["Recording", "progress", "Idle"]
        );
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// DV5 when the rows cannot be stored (K23: no session is open): the
    /// done-callback forces `Idle` and then sends `trial_failed`. The held
    /// `Idle` is the one that goes out: once, and before the envelope.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rows_that_cannot_be_stored_end_in_one_idle_before_trial_failed() {
        let bench = Arc::new(Bench::new("clean-2cam").await);
        let addr = spawn(build_router(bench.state.clone())).await;
        let ws = ws_log(addr, "/api/v1/ws").await;
        configure(addr).await;
        std::fs::create_dir_all(bench.session_dir()).unwrap();

        // The status the server reports when `trial_failed` arrives.
        let (socket, _) =
            tokio_tungstenite::connect_async(format!("ws://{addr}/api/v1/ws/diagnostics"))
                .await
                .expect("websocket");
        let at_failure: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let (sink, sampler) = (Arc::clone(&at_failure), Arc::clone(&bench));
        tokio::spawn(async move {
            let mut socket = socket;
            while let Some(Ok(message)) = socket.next().await {
                let tokio_tungstenite::tungstenite::Message::Text(text) = message else {
                    continue;
                };
                if text.contains("trial_failed") {
                    sink.lock()
                        .push((sampler.state.recording_status(), text.to_string()));
                }
            }
        });

        let body = Bench::new_trial_body(&bench.session_dir(), "t1", 30);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        // Queued on the control lock while the trial runs, so ahead of the
        // bridge's own wait: this gets the lock straight from the
        // done-callback, before the lock release could publish anything.
        assert!(bench.state.ctl.is_held());
        let ctl = bench.state.ctl.clone();
        let first = tokio::spawn(async move { ctl.acquire(ControlOp::EngineRun).await });
        let held = first.await.unwrap();
        assert_eq!(
            bench.state.recording_status(),
            "Idle",
            "the forced Idle was published by the done-callback itself"
        );
        assert!(!bench.recorder.idle_gate().unwrap().is_holding());
        drop(held);
        let seen = Arc::clone(&at_failure);
        wait_until("trial_failed", Duration::from_secs(60), move || {
            !seen.lock().is_empty()
        })
        .await;
        let (status, envelope) = at_failure.lock()[0].clone();
        assert_eq!(status, "Idle", "status when trial_failed arrived");
        assert!(envelope.contains("AttributeError"), "{envelope}");
        let state = bench.state.clone();
        wait_until("the done-callback", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        idle_soon(&bench.state).await;
        assert_eq!(bench.recording_rows(), 0);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let idles = statuses(&ws)
            .iter()
            .skip_while(|s| s.0 != "Recording")
            .filter(|s| s.0 == "Idle" && !s.1)
            .count();
        assert_eq!(idles, 1, "{:?}", statuses(&ws));
        assert_eq!(at_failure.lock().len(), 1);
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// DV19 on a segmented trial: the session directory disappears after two
    /// segments, so the sidecar of a later segment cannot be opened. The
    /// rows of the completed segments are inserted, and `trial_failed`
    /// follows them and the `Idle`, in the same form as the done-callback's
    /// own envelope for a trial that failed without records.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sidecar_failure_mid_trial_stores_the_completed_rows_before_trial_failed() {
        let bench = Arc::new(Bench::new("continuous-rollover-stop-2cam").await);
        let _stop = StopOnDrop(Arc::clone(&bench.recorder));
        let addr = spawn(build_router(bench.state.clone())).await;
        let ws = ws_log(addr, "/api/v1/ws").await;
        configure(addr).await;
        bench.open_session();

        // (rows, status, envelope) when each `trial_failed` arrives.
        let (socket, _) =
            tokio_tungstenite::connect_async(format!("ws://{addr}/api/v1/ws/diagnostics"))
                .await
                .expect("websocket");
        let failures: Arc<Mutex<Vec<(usize, String, serde_json::Value)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let (sink, sampler) = (Arc::clone(&failures), Arc::clone(&bench));
        tokio::spawn(async move {
            let mut socket = socket;
            while let Some(Ok(message)) = socket.next().await {
                let tokio_tungstenite::tungstenite::Message::Text(text) = message else {
                    continue;
                };
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                if v["code"] == "trial_failed" {
                    let status = sampler.state.recording_status();
                    sink.lock().push((sampler.recording_rows(), status, v));
                }
            }
        });
        let failed = |n: usize| {
            let seen = Arc::clone(&failures);
            wait_until("trial_failed", Duration::from_secs(60), move || {
                seen.lock().len() >= n
            })
        };

        // The done-callback's own envelope: a trial that fails with no record.
        let missing = bench.root.join("data/p1/not-there");
        let body = Bench::new_trial_body(&missing, "none", 100_000);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        // A continuous trial ends when it is stopped: let it run past three
        // more segment boundaries first.
        let grabbed =
            |bench: &Bench| -> u64 { bench.rig.stats().values().map(|c| c.grabbed).min().unwrap() };
        let run_on = |frames: u64| {
            let (bench, from) = (Arc::clone(&bench), grabbed(&bench));
            wait_until("more frames", Duration::from_secs(30), move || {
                grabbed(&bench) >= from + frames
            })
        };
        run_on(20).await;
        let got = post_json(addr, "/api/v1/stop", b"").await;
        assert_eq!(got.status, 200, "{}", got.text());
        failed(1).await;
        idle_soon(&bench.state).await;
        assert_eq!(bench.recording_rows(), 0);
        assert!(bench.recorder.failed_trial_records().is_empty());

        // The segmented trial that loses its directory after two segments.
        let body = Bench::new_trial_body(&bench.session_dir(), "seg", 100_000);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let session = bench.session_dir();
        wait_until("two segments", Duration::from_secs(30), || {
            sidecars(&session) >= 2
        })
        .await;
        let moved = bench.root.join("data/p1/moved-away");
        std::fs::rename(&session, &moved).unwrap();
        run_on(20).await;
        assert!(failures.lock().len() == 1 && bench.state.ctl.is_held());
        let got = post_json(addr, "/api/v1/stop", b"").await;
        assert_eq!(got.status, 200, "{}", got.text());
        failed(2).await;
        idle_soon(&bench.state).await;

        let seen = failures.lock().clone();
        assert_eq!(seen.len(), 2, "{seen:?}");
        let (rows, status, envelope) = &seen[1];
        let records = bench.recorder.failed_trial_records();
        assert!(records.len() >= 2, "{records:?}");
        assert_eq!(sidecars(&moved), records.len(), "one record per sidecar");
        // The rows were there, and the status was Idle, when it arrived.
        assert_eq!(*rows, records.len(), "rows when trial_failed arrived");
        assert_eq!(status, "Idle");
        assert_eq!(bench.recording_rows(), records.len());
        assert_eq!(envelope["details"]["exception_type"], "FileNotFoundError");
        let message = envelope["message"].as_str().unwrap();
        assert!(
            message.starts_with("Recording failed: [Errno 2] "),
            "{message}"
        );
        assert!(message.contains("No such file or directory"), "{message}");
        // The same form as the done-callback's envelope.
        let route = &seen[0].2;
        let keys = |v: &serde_json::Value| -> Vec<String> {
            v.as_object().unwrap().keys().cloned().collect()
        };
        assert_eq!(keys(envelope), keys(route));
        assert_eq!(keys(&envelope["details"]), keys(&route["details"]));
        for field in ["type", "level", "code"] {
            assert_eq!(envelope[field], route[field], "{field}");
        }
        assert_eq!(
            envelope["details"]["exception_type"],
            route["details"]["exception_type"]
        );
        let frames = |v: &serde_json::Value| -> Vec<String> {
            let text = v["details"]["traceback"].as_str().unwrap();
            text.lines().take(2).map(str::to_owned).collect()
        };
        assert_eq!(frames(envelope), frames(route));
        let traceback = envelope["details"]["traceback"].as_str().unwrap();
        assert!(
            traceback.ends_with(&format!(
                "{}\n",
                message.replace("Recording failed: ", "FileNotFoundError: ")
            )),
            "{traceback}"
        );
        // One Idle per trial on `/ws`, none after the envelope.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let idles = statuses(&ws)
            .iter()
            .skip_while(|s| s.0 != "Recording")
            .filter(|s| s.0 == "Idle" && !s.1)
            .count();
        assert_eq!(idles, 2, "{:?}", statuses(&ws));

        // The next trial records normally.
        bench.open_session();
        let body = Bench::new_trial_body(&bench.session_dir(), "next", 100_000);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let session = bench.session_dir();
        wait_until("a segment", Duration::from_secs(30), || {
            sidecars(&session) >= 1
        })
        .await;
        let got = post_json(addr, "/api/v1/stop", b"").await;
        assert_eq!(got.status, 200, "{}", got.text());
        let state = bench.state.clone();
        wait_until("the stopped trial", Duration::from_secs(60), move || {
            !state.ctl.is_held()
        })
        .await;
        idle_soon(&bench.state).await;
        assert_eq!(failures.lock().len(), 2, "no further trial_failed");
        assert_eq!(
            bench.recording_rows(),
            records.len() + sidecars(&bench.session_dir())
        );
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    // -- T6r, the preview leg; a held Idle and a silent queued operation ------

    /// T6r, preview (WP45b row): `POST /api/v1/preview` holds `ctl` for a
    /// three-second run with a `/video_ws` viewer; the 10 Hz status probe
    /// and a `/ws` connection opened in the middle are answered within the
    /// bound, and a preview's `Idle` is not held back (it has no rows).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn t6r_reads_answer_during_a_preview() {
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        let early = ws_log(addr, "/api/v1/ws").await;
        let video = ws_log(addr, "/api/v1/video_ws").await;
        let state = bench.state.clone();
        wait_until("the viewer", Duration::from_secs(5), move || {
            state.ws.video.viewer_count() == 1
        })
        .await;
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));

        let started = Instant::now();
        let previewing = tokio::spawn(async move {
            let got = post_json(addr, "/api/v1/preview", br#"{"max_frames": 300}"#).await;
            assert_eq!(got.status, 200, "{}", got.text());
        });
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(!previewing.is_finished(), "the preview is over already");
        assert!(bench.state.ctl.is_held(), "ctl is not held by the preview");
        let during = bench.state.recording_status();
        assert_ne!(during, "Idle");
        let ws_started = Instant::now();
        let late = ws_log(addr, "/api/v1/ws").await;
        let ws_open = ws_started.elapsed();
        previewing.await.unwrap();
        let took = started.elapsed();
        // K22: the answer comes after the run, and the `Idle` with it.
        assert_eq!(bench.state.recording_status(), "Idle");
        assert!(!bench.state.service::<IdleGate>().unwrap().is_holding());
        stop.store(true, Ordering::SeqCst);
        let (worst, count) = probing.await.unwrap();
        println!(
            "T6r preview: took {:.2} s (status {during:?}), {count} probes, slowest {:.2} ms, /ws open {:.2} ms, {} pictures",
            took.as_secs_f64(),
            worst.as_secs_f64() * 1e3,
            ws_open.as_secs_f64() * 1e3,
            video.lock().len()
        );
        assert!(took >= Duration::from_secs(3), "the preview took {took:?}");
        assert!(count >= 20, "only {count} probes in {took:?}");
        assert!(worst <= PROBE_BOUND, "slowest probe {worst:?}");
        assert!(ws_open <= PROBE_BOUND, "/ws open {ws_open:?}");
        assert!(!video.lock().is_empty(), "the viewer received no picture");
        tokio::time::sleep(Duration::from_millis(100)).await;
        for log in [&early, &late] {
            assert_eq!(
                statuses(log).last().map(|s| s.0.as_str()),
                Some("Idle"),
                "{:?}",
                log.lock()
            );
        }
        assert_eq!(bench.recording_rows(), 0);
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    /// DV5 and a queued operation that publishes no status: `POST
    /// /current_config` with an empty config (the engine's `reset()`) is
    /// queued during a trial and gets the control lock right after the
    /// done-callback, ahead of the gate's own task. The trial's `Idle` is
    /// published when the reset starts, with the row committed, not when
    /// the (here two-second) reset is over.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_reset_queued_during_a_trial_starts_with_the_idle_published() {
        const DEINIT_STALL: Duration = Duration::from_secs(2);
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        configure(addr).await;
        bench.open_session();
        let log = ws_log(addr, "/api/v1/ws").await;

        let body = Bench::new_trial_body(&bench.session_dir(), "t1", 100);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let state = bench.state.clone();
        wait_until("Recording", Duration::from_secs(30), move || {
            state.recording_status() == "Recording"
        })
        .await;
        bench.rig.set_call_stall("DeInit", Some(DEINIT_STALL));
        let resetting = tokio::spawn(async move {
            let got = post_json(addr, "/api/v1/current_config", br#"{"config": ""}"#).await;
            assert_eq!(got.status, 200, "{}", got.text());
        });
        let rig = bench.rig.clone();
        wait_until("the reset's DeInit", Duration::from_secs(60), move || {
            rig.calls_stalled("DeInit") > 0
        })
        .await;
        // Inside the reset: the trial is over for every reader.
        assert!(!resetting.is_finished());
        assert!(bench.state.ctl.is_held(), "ctl is not held by the reset");
        assert_eq!(bench.state.recording_status(), "Idle");
        assert!(!bench.state.service::<IdleGate>().unwrap().is_holding());
        assert_eq!(bench.recording_rows(), 1);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let seen: Vec<String> = statuses(&log).into_iter().map(|s| s.0).collect();
        assert_eq!(seen.last().map(String::as_str), Some("Idle"), "{seen:?}");
        assert!(rig_still_stalled(&bench.rig), "the reset ended too early");
        resetting.await.unwrap();
        bench.rig.set_call_stall("DeInit", None);
        // One `Idle` for the trial, none added by the gate's late task. The
        // reset released every handle, so the status it leaves is
        // `Uninitialized` (capture-system#148), not the trial's `Idle`.
        {
            let _held = bench.state.ctl.acquire(ControlOp::EngineRun).await;
            assert_eq!(bench.state.recording_status(), "Uninitialized");
            assert!(!bench.state.service::<IdleGate>().unwrap().is_holding());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let seen: Vec<String> = statuses(&log).into_iter().map(|s| s.0).collect();
        let after_recording = seen
            .iter()
            .rposition(|s| s == "Recording")
            .expect("Recording");
        let idles = seen[after_recording..]
            .iter()
            .filter(|s| *s == "Idle")
            .count();
        assert_eq!(idles, 1, "{seen:?}");
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    fn rig_still_stalled(rig: &ScriptedRig) -> bool {
        rig.calls_stalled("DeInit") > 0
    }

    // -- T6r, the configure leg ------------------------------------------------

    /// T6r, configure (plan §4.2): every camera `Init` of the real configure
    /// waits 10 s on the scripted rig (the engine initializes its cameras in
    /// parallel), so `POST /current_config` holds `ctl` for at least 10 s. The 10 Hz status probe and a `/ws` connection
    /// opened in the middle are answered within the bound, and the `/ws`
    /// client sees `Configuring` while the configure is still running.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn t6r_reads_answer_during_a_ten_second_configure() {
        const INIT_STALL: Duration = Duration::from_secs(10);
        let bench = Bench::new("clean-2cam").await;
        let addr = spawn(build_router(bench.state.clone())).await;
        bench.rig.set_call_stall("Init", Some(INIT_STALL));
        let early = ws_log(addr, "/api/v1/ws").await;
        let stop = Arc::new(AtomicBool::new(false));
        let probing = probe(addr, Arc::clone(&stop));

        let started = Instant::now();
        let configuring = tokio::spawn(async move {
            let got = post_json(addr, "/api/v1/current_config", br#"{"config": "rig.yaml"}"#).await;
            assert_eq!(got.status, 200, "{}", got.text());
        });
        tokio::time::sleep(Duration::from_secs(3)).await;
        // The request is inside the engine's configure, in a camera `Init`.
        assert!(!configuring.is_finished(), "configure is not stalled");
        assert!(bench.state.ctl.is_held(), "ctl is not held by configure");
        assert!(bench.rig.calls_stalled("Init") > 0, "no Init is waiting");
        assert_eq!(bench.state.recording_status(), "Configuring");
        assert!(
            statuses(&early).iter().any(|s| s.0 == "Configuring"),
            "{:?}",
            early.lock()
        );
        // A WebSocket opened mid-configure is accepted and served.
        let ws_started = Instant::now();
        let late = ws_log(addr, "/api/v1/ws").await;
        let ws_open = ws_started.elapsed();
        // `/camera_status` answers from the cache meanwhile (rule 6).
        let cameras_started = Instant::now();
        let cameras = raw_request(
            addr,
            "GET",
            "/api/v1/camera_status",
            &[("Host".to_owned(), "testserver".to_owned())],
            b"",
        )
        .await;
        let cameras_took = cameras_started.elapsed();
        assert_eq!(cameras.status, 200, "{}", cameras.text());

        configuring.await.unwrap();
        let took = started.elapsed();
        bench.rig.set_call_stall("Init", None);
        stop.store(true, Ordering::SeqCst);
        let (worst, count) = probing.await.unwrap();
        println!(
            "T6r stalled configure: configure took {:.2} s, {count} probes, slowest {:.2} ms, /ws open {:.2} ms, /camera_status {:.2} ms",
            took.as_secs_f64(),
            worst.as_secs_f64() * 1e3,
            ws_open.as_secs_f64() * 1e3,
            cameras_took.as_secs_f64() * 1e3
        );
        assert!(took >= Duration::from_secs(10), "configure took {took:?}");
        assert!(count >= 80, "only {count} probes in {took:?}");
        assert!(worst <= PROBE_BOUND, "slowest probe {worst:?}");
        assert!(ws_open <= PROBE_BOUND, "/ws open {ws_open:?}");
        assert!(
            cameras_took <= PROBE_BOUND,
            "/camera_status {cameras_took:?}"
        );
        // The configure finished normally, and the late client saw its end.
        assert_eq!(bench.recorder.camera_serials().len(), 2);
        assert_eq!(bench.state.recording_status(), "Idle");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            statuses(&late).last().map(|s| s.0.as_str()),
            Some("Idle"),
            "{:?}",
            late.lock()
        );
        let seen: Vec<String> = statuses(&early).into_iter().map(|s| s.0).collect();
        let configuring_at = seen
            .iter()
            .position(|s| s == "Configuring")
            .expect("Configuring");
        let idle_at = seen.iter().rposition(|s| s == "Idle").expect("Idle");
        assert!(configuring_at < idle_at, "{seen:?}");
        bench.recorder.close().unwrap();
        bench.assert_handles_released();
    }

    // -- SIGTERM (plan §4.6, R13 simplified) ----------------------------------

    /// Holds every lane at a segment boundary: the push of the first frame
    /// of segment `tag` waits here until [`BoundaryPin::open`] (or 5 s).
    struct BoundaryPin {
        tag: u32,
        lanes_waiting: std::sync::atomic::AtomicUsize,
        opened: Mutex<bool>,
        changed: parking_lot::Condvar,
    }

    impl BoundaryPin {
        fn at(tag: u32) -> Arc<Self> {
            Arc::new(Self {
                tag,
                lanes_waiting: std::sync::atomic::AtomicUsize::new(0),
                opened: Mutex::new(false),
                changed: parking_lot::Condvar::new(),
            })
        }

        fn lanes_waiting(&self) -> usize {
            self.lanes_waiting.load(Ordering::SeqCst)
        }

        fn hold(&self) {
            let mut opened = self.opened.lock();
            if *opened {
                return;
            }
            self.lanes_waiting.fetch_add(1, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !*opened {
                if self.changed.wait_until(&mut opened, deadline).timed_out() {
                    break;
                }
            }
            self.lanes_waiting.fetch_sub(1, Ordering::SeqCst);
        }

        fn open(&self) {
            *self.opened.lock() = true;
            self.changed.notify_all();
        }
    }

    struct PinnedSinks {
        inner: Arc<dyn SinkFactory>,
        pin: Arc<BoundaryPin>,
    }

    impl SinkFactory for PinnedSinks {
        fn open_lane(
            &self,
            spec: &encoder::sink::LaneSpec,
            assignment: &encoder::LaneAssignment,
        ) -> Result<Box<dyn EncoderSink>, SinkError> {
            Ok(Box::new(PinnedSink {
                inner: self.inner.open_lane(spec, assignment)?,
                pin: Arc::clone(&self.pin),
                segment: None,
            }))
        }
    }

    struct PinnedSink {
        inner: Box<dyn EncoderSink>,
        pin: Arc<BoundaryPin>,
        segment: Option<SegTag>,
    }

    impl EncoderSink for PinnedSink {
        fn lane(&self) -> &encoder::sink::LaneSpec {
            self.inner.lane()
        }

        fn begin_trial(&mut self) -> Result<(), SinkError> {
            self.segment = None;
            self.inner.begin_trial()
        }

        fn push_frame(
            &mut self,
            segment: SegmentRef<'_>,
            frame: RawFrame<'_>,
        ) -> Result<(), SinkError> {
            if self.segment != Some(segment.tag) {
                // The first frame of a segment: the rollover.
                self.segment = Some(segment.tag);
                if segment.tag.0 == self.pin.tag {
                    self.pin.hold();
                }
            }
            self.inner.push_frame(segment, frame)
        }

        fn push_placeholders(
            &mut self,
            segment: SegmentRef<'_>,
            count: u32,
        ) -> Result<(), SinkError> {
            self.inner.push_placeholders(segment, count)
        }

        fn end_trial(&mut self, end: TrialEnd) -> Result<LaneSummary, SinkError> {
            self.inner.end_trial(end)
        }

        fn deferred_sync(&mut self) -> Result<(), SinkError> {
            self.inner.deferred_sync()
        }
    }

    fn sidecars(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                    .count()
            })
            .unwrap_or(0)
    }

    /// Serve on an ephemeral port, start a trial, deliver the termination
    /// signal when the engine is in the phase `in_phase` describes, and check
    /// the shutdown. With `pinned`, the phase is one the test holds the
    /// engine in: it must still hold once the shutdown has asked the engine
    /// to stop, and `unpin` then lets the engine go on.
    async fn sigterm_case(
        bench: Bench,
        sinks: &str,
        max_frames: i64,
        min_videos: usize,
        in_phase: impl Fn(&Bench) -> bool,
        pinned: Option<&dyn Fn(&Bench)>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert_ne!(addr.port(), 8000);
        let (signal_tx, signal_rx) = tokio::sync::oneshot::channel::<()>();
        let bounds = ShutdownBounds {
            in_flight: Duration::from_secs(5),
            websockets: Duration::from_secs(2),
            health_poller: Duration::from_secs(2),
            trial: Duration::from_secs(20),
            close: Duration::from_secs(10),
        };
        let serving = tokio::spawn(serve(
            listener,
            build_router(bench.state.clone()),
            bench.state.clone(),
            async move {
                let _ = signal_rx.await;
            },
            bounds,
        ));
        let ws = ws_log(addr, "/api/v1/ws").await;
        configure(addr).await;
        bench.open_session();
        let body = Bench::new_trial_body(&bench.session_dir(), "t1", max_frames);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        wait_until("the signal point", Duration::from_secs(30), || {
            in_phase(&bench)
        })
        .await;
        // The engine is inside the trial: it has not returned an outcome and
        // the route holds the control lock.
        assert!(bench.recorder.last_trial_outcome().is_none());
        assert!(bench.state.ctl.is_held());

        let started = Instant::now();
        signal_tx.send(()).unwrap();
        if let Some(unpin) = pinned {
            // The shutdown has closed the hubs and asked the engine to stop
            // (steps 2 to 4 take no time here); the engine is still where
            // the test holds it.
            let state = bench.state.clone();
            wait_until("the shutdown", Duration::from_secs(5), move || {
                state.shutdown.is_cancelled()
            })
            .await;
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert!(in_phase(&bench), "the engine left the pinned phase");
            assert!(bench.recorder.last_trial_outcome().is_none());
            unpin(&bench);
        }
        let report = serving.await.unwrap().unwrap();
        let elapsed = started.elapsed();

        assert_eq!(report.exit_code(), 0, "{report:?}");
        assert_eq!(
            report.outcome("stop_trial"),
            Some(StepOutcome::Completed),
            "{report:?}"
        );
        assert_eq!(
            report.outcome("close_engine"),
            Some(StepOutcome::Completed),
            "{report:?}"
        );
        assert!(
            elapsed < Duration::from_secs(30),
            "shutdown took {elapsed:?}"
        );
        // Handle balance zero: cameras, streams, images and the SDK instance.
        bench.assert_handles_released();
        for (serial, camera) in bench.rig.stats() {
            assert!(!camera.streaming, "{serial} is still streaming");
            assert!(!camera.initialized, "{serial} is still initialized");
            assert_eq!(camera.grab_waiters, 0, "{serial} has a grab waiting");
        }
        // Every video that was started is finalized and readable.
        let videos = Bench::videos(&bench.session_dir());
        assert!(videos.len() >= min_videos, "{videos:?}");
        for video in &videos {
            assert!(readable_frames(video, sinks) > 0, "{}", video.display());
        }
        // DV20: the sidecars that are complete, and a row for each.
        let written = sidecars(&bench.session_dir());
        assert!(written >= 1, "no sidecar");
        assert_eq!(bench.recording_rows(), written);
        // WS clients observe close code 1001.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            ws.lock().iter().any(|m| m == "close:1001"),
            "{:?}",
            ws.lock()
        );
        // No trial can start under the closing engine.
        let refused = bench
            .recorder
            .start_acquisition(&TrialRequest::default(), None);
        assert!(refused.is_err());
        assert_eq!(bench.recorder.preview_slots().occupied(), 0);
        println!(
            "SIGTERM: shutdown {elapsed:.2?}, {} videos, {written} sidecars and rows; {report:?}",
            videos.len()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_mid_segment() {
        // One segment per camera for the whole trial, so any moment of
        // `Recording` with frames already written is mid-segment.
        let bench = Bench::new("clean-2cam").await;
        sigterm_case(
            bench,
            "mock",
            100_000,
            2,
            |bench| {
                let videos = Bench::videos(&bench.session_dir());
                bench.state.recording_status() == "Recording"
                    && videos.len() == 2
                    && bench.rig.stats().values().all(|c| c.grabbed >= 20)
            },
            None,
        )
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_at_a_rollover() {
        sigterm_at_a_rollover_on("mock", mock_sinks()).await;
    }

    /// The rollover case with real MKV segments from libx265.
    #[cfg(feature = "ffmpeg-nvenc")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_at_a_rollover_libx265() {
        sigterm_at_a_rollover_on("libx265", libx265_sinks()).await;
    }

    /// The teardown case with real MKV files from libx265.
    #[cfg(feature = "ffmpeg-nvenc")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_during_teardown_libx265() {
        sigterm_during_teardown_on("libx265", libx265_sinks()).await;
    }

    async fn sigterm_at_a_rollover_on(kind: &str, inner: Arc<dyn SinkFactory>) {
        // Continuous with 6-frame segments. Both lanes are held on the first
        // frame of their third segment: the signal and the engine's stop
        // arrive while the lanes stand on that boundary.
        let pin = BoundaryPin::at(2);
        let sinks = Arc::new(PinnedSinks {
            inner,
            pin: Arc::clone(&pin),
        });
        let bench = Bench::with_sinks("continuous-rollover-stop-2cam", sinks).await;
        let lanes = bench.rig.serials().len();
        let waiting = Arc::clone(&pin);
        sigterm_case(
            bench,
            kind,
            100_000,
            2 * lanes,
            move |bench| {
                waiting.lanes_waiting() == lanes && bench.state.recording_status() == "Recording"
            },
            Some(&|_| pin.open()),
        )
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_during_teardown() {
        sigterm_during_teardown_on("mock", mock_sinks()).await;
    }

    async fn sigterm_during_teardown_on(kind: &str, sinks: Arc<dyn SinkFactory>) {
        // A 30-frame trial whose teardown is held in the cameras'
        // `EndAcquisition`: the signal arrives after the last frame, while
        // the engine stops its cameras.
        let bench = Bench::with_sinks("clean-2cam", sinks).await;
        bench
            .rig
            .set_call_stall("EndAcquisition", Some(Duration::from_millis(1500)));
        sigterm_case(
            bench,
            kind,
            30,
            2,
            |bench| bench.rig.calls_stalled("EndAcquisition") > 0,
            Some(&|bench| {
                // Every frame of the trial was grabbed before the signal.
                assert!(bench.rig.stats().values().all(|c| c.grabbed >= 30));
            }),
        )
        .await;
    }

    // -- SIGTERM in a real process ---------------------------------------------

    /// The directory of the server process ([`sigterm_child_server`]).
    const CHILD_ROOT: &str = "MCT_WP45B_SIGTERM_CHILD_ROOT";
    /// `mock` (default) or `libx265`.
    const CHILD_SINKS: &str = "MCT_WP45B_SIGTERM_CHILD_SINKS";

    /// Not a test of its own: the server process of the
    /// `sigterm_in_a_real_process_*` tests, which run this test binary again
    /// with [`CHILD_ROOT`] set. It is what `mct-acq` is (`main.rs`: a
    /// 4-worker runtime, [`termination_signal`], [`serve`] with the default
    /// bounds, the report's exit code as the process's), on an ephemeral
    /// loopback port and with the real engine on the scripted rig attached.
    /// Without the variable it does nothing.
    #[test]
    fn sigterm_child_server() {
        let Ok(root) = std::env::var(CHILD_ROOT) else {
            return;
        };
        let root = PathBuf::from(root);
        let sinks = match std::env::var(CHILD_SINKS).as_deref() {
            #[cfg(feature = "ffmpeg-nvenc")]
            Ok("libx265") => libx265_sinks(),
            Ok("mock") | Err(_) => mock_sinks(),
            Ok(other) => panic!("{CHILD_SINKS}={other} is not available in this build"),
        };
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap();
        let code = runtime.block_on(async {
            let bench = Bench::build(root.clone(), None, "clean-2cam", sinks).await;
            bench.open_session();
            let signal = crate::shutdown::termination_signal().unwrap();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            assert_ne!(port, 8000);
            std::fs::write(root.join("port.tmp"), port.to_string()).unwrap();
            std::fs::rename(root.join("port.tmp"), root.join("port")).unwrap();
            let report = serve(
                listener,
                build_router(bench.state.clone()),
                bench.state.clone(),
                signal,
                ShutdownBounds::default(),
            )
            .await
            .unwrap();
            // What only this process can see, for the parent to judge.
            let balance = bench.rig.handle_balance();
            let cameras: Vec<serde_json::Value> = bench
                .rig
                .stats()
                .into_iter()
                .map(|(serial, c)| {
                    serde_json::json!({
                        "serial": serial,
                        "initialized": c.initialized,
                        "streaming": c.streaming,
                        "handles": c.handles,
                        "streams": c.streams,
                        "images_in_use": c.images_in_use,
                        "grab_waiters": c.grab_waiters,
                        "grabbed": c.grabbed,
                    })
                })
                .collect();
            // The threads of this process by name. Encoder library workers
            // carry the name of the engine thread that started them and can
            // take a moment to end after `close()` returned: wait for them,
            // and report how long that took.
            let thread_names = || {
                let mut names: Vec<String> = std::fs::read_dir("/proc/self/task")
                    .unwrap()
                    .filter_map(Result::ok)
                    .filter_map(|task| std::fs::read_to_string(task.path().join("comm")).ok())
                    .map(|name| name.trim().to_owned())
                    .collect();
                names.sort();
                names
            };
            let of_engine = |names: &[String]| {
                names
                    .iter()
                    .filter(|name| ENGINE_THREAD_PREFIXES.iter().any(|p| name.starts_with(p)))
                    .count()
            };
            let threads_at_close = thread_names();
            let settling = Instant::now();
            while of_engine(&thread_names()) > 0 && settling.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
            }
            let (threads, settled) = (thread_names(), settling.elapsed());
            let steps: Vec<serde_json::Value> = report
                .steps
                .iter()
                .map(|step| {
                    serde_json::json!({
                        "name": step.name,
                        "outcome": format!("{:?}", step.outcome),
                        "seconds": step.elapsed.as_secs_f64(),
                    })
                })
                .collect();
            let summary = serde_json::json!({
                "exit_code": report.exit_code(),
                "steps": steps,
                "balance": {
                    "camera_handles": balance.camera_handles,
                    "stream_handles": balance.stream_handles,
                    "images_in_use": balance.images_in_use,
                    "system_refs": balance.system_refs,
                },
                "cameras": cameras,
                "threads": threads,
                "threads_at_close": threads_at_close,
                "threads_settled_ms": settled.as_secs_f64() * 1e3,
                "preview_slots_occupied": bench.recorder.preview_slots().occupied(),
                "idle_held": bench.recorder.idle_gate().unwrap().is_holding(),
                "engine_status": bench.recorder.status(),
            });
            std::fs::write(
                root.join("shutdown_report.json"),
                serde_json::to_vec_pretty(&summary).unwrap(),
            )
            .unwrap();
            report.exit_code()
        });
        drop(runtime);
        std::process::exit(code);
    }

    /// One run of the server process on `root`.
    struct ServerProcess {
        child: std::process::Child,
        addr: SocketAddr,
        root: PathBuf,
    }

    impl Drop for ServerProcess {
        fn drop(&mut self) {
            // A failed test must not leave its server behind.
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    impl ServerProcess {
        async fn start(root: &Path, sinks: &str) -> Self {
            let _ = std::fs::remove_file(root.join("port"));
            let _ = std::fs::remove_file(root.join("shutdown_report.json"));
            let log = |name: &str| {
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(root.join(name))
                    .unwrap()
            };
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "engine_bridge::tests::sigterm_child_server",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_ROOT, root)
                .env(CHILD_SINKS, sinks)
                .env("MCT_NO_HW", "1")
                .env_remove("MCT_PRODUCTION")
                .stdin(std::process::Stdio::null())
                .stdout(log("server.stdout"))
                .stderr(log("server.stderr"))
                .spawn()
                .expect("the server process");
            let port_file = root.join("port");
            wait_until("the server's port", Duration::from_secs(60), || {
                port_file.exists()
            })
            .await;
            let port: u16 = std::fs::read_to_string(&port_file)
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            assert_ne!(port, 8000);
            Self {
                child,
                addr: SocketAddr::from(([127, 0, 0, 1], port)),
                root: root.to_path_buf(),
            }
        }

        async fn status(&self) -> String {
            let got = raw_request(
                self.addr,
                "GET",
                "/api/v1/recording_status",
                &[("Host".to_owned(), "testserver".to_owned())],
                b"",
            )
            .await;
            assert_eq!(got.status, 200, "{}", got.text());
            got.text()
        }

        /// Send SIGTERM and wait for the process to exit by itself.
        async fn terminate(mut self) -> (i32, Duration, serde_json::Value) {
            let pid = nix::unistd::Pid::from_raw(i32::try_from(self.child.id()).unwrap());
            let started = Instant::now();
            nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM).unwrap();
            let status = loop {
                if let Some(status) = self.child.try_wait().unwrap() {
                    break status;
                }
                if started.elapsed() > Duration::from_secs(60) {
                    let _ = self.child.kill();
                    panic!(
                        "the server did not exit after SIGTERM; stderr:\n{}",
                        std::fs::read_to_string(self.root.join("server.stderr"))
                            .unwrap_or_default()
                    );
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            };
            let elapsed = started.elapsed();
            // An exit code, not a death by signal.
            let code = status.code().unwrap_or_else(|| {
                panic!(
                    "the server was killed ({status}); stderr:\n{}",
                    std::fs::read_to_string(self.root.join("server.stderr")).unwrap_or_default()
                )
            });
            let report = std::fs::read(self.root.join("shutdown_report.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .unwrap_or(serde_json::Value::Null);
            (code, elapsed, report)
        }
    }

    /// What the exited server process reported about itself: every shutdown
    /// step done, nothing outstanding on the rig, no engine thread left.
    fn assert_clean_exit(code: i32, report: &serde_json::Value) {
        assert_eq!(code, 0, "{report:#}");
        assert_eq!(report["exit_code"], 0, "{report:#}");
        let steps = report["steps"].as_array().expect("steps");
        let names: Vec<&str> = steps.iter().map(|s| s["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            [
                "stop_accepting",
                "close_websockets",
                "stop_health_poller",
                "stop_trial",
                "close_engine"
            ]
        );
        for step in steps {
            let outcome = step["outcome"].as_str().unwrap();
            assert!(
                outcome == "Completed" || outcome == "NotNeeded",
                "{report:#}"
            );
        }
        assert_eq!(steps[4]["outcome"], "Completed", "{report:#}");
        for counter in [
            "camera_handles",
            "stream_handles",
            "images_in_use",
            "system_refs",
        ] {
            assert_eq!(report["balance"][counter], 0, "{counter}: {report:#}");
        }
        let cameras = report["cameras"].as_array().expect("cameras");
        assert_eq!(cameras.len(), 2);
        for camera in cameras {
            assert_eq!(camera["initialized"], false, "{camera}");
            assert_eq!(camera["streaming"], false, "{camera}");
            assert_eq!(camera["grab_waiters"], 0, "{camera}");
        }
        assert_eq!(report["preview_slots_occupied"], 0);
        assert_eq!(report["idle_held"], false);
        let threads: Vec<&str> = report["threads"]
            .as_array()
            .expect("threads")
            .iter()
            .filter_map(|t| t.as_str())
            .collect();
        let engine_threads: Vec<&&str> = threads
            .iter()
            .filter(|name| ENGINE_THREAD_PREFIXES.iter().any(|p| name.starts_with(p)))
            .collect();
        assert!(engine_threads.is_empty(), "{threads:?}");
    }

    /// The names the engine and its lanes give their threads.
    const ENGINE_THREAD_PREFIXES: [&str; 9] = [
        "grab-",
        "aligner",
        "enc-",
        "mux-",
        "json-writer",
        "init-cam-",
        "system_monitor",
        "preview-render",
        "idle-gate",
    ];

    /// The rows of the database file under `root`, read by this process
    /// after the server process is gone.
    fn rows_on_disk(root: &Path) -> Vec<String> {
        let db =
            ::recdb::store::RecDb::open(root.join("data/recordings.db")).expect("the database");
        db.get_recordings(Some("p1"), None)
            .expect("recordings")
            .iter()
            .flat_map(|p| &p.sessions)
            .flat_map(|s| &s.recordings)
            .map(|r| r.filename.clone())
            .collect()
    }

    /// Frames of a finished video file, as an independent reader counts
    /// them. Mock files: the mock reader, which fails on a file that was not
    /// finalized. MKV: `ffprobe -count_frames` and an OpenCV read loop.
    fn readable_frames(video: &Path, sinks: &str) -> usize {
        if sinks == "mock" {
            let file = read_mock_file(video).unwrap_or_else(|e| panic!("{}: {e}", video.display()));
            assert!(file.finalized(), "{}", video.display());
            return file.frames.len();
        }
        let probe = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
            .args(["-show_entries", "stream=codec_name,nb_read_frames"])
            .args(["-of", "default=noprint_wrappers=1"])
            .arg(video)
            .output()
            .expect("ffprobe");
        let text = String::from_utf8_lossy(&probe.stdout).into_owned();
        assert!(
            probe.status.success() && probe.stderr.is_empty(),
            "ffprobe {}: {text} {}",
            video.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
        assert!(text.contains("codec_name=hevc"), "{text}");
        let counted: usize = text
            .lines()
            .find_map(|line| line.strip_prefix("nb_read_frames="))
            .and_then(|n| n.trim().parse().ok())
            .unwrap_or_else(|| panic!("ffprobe {}: {text}", video.display()));
        let cv2 = std::process::Command::new("python3")
            .arg("-c")
            .arg(
                "import sys, cv2\n\
                 cap = cv2.VideoCapture(sys.argv[1])\n\
                 assert cap.isOpened(), 'cv2 cannot open the file'\n\
                 n = 0\n\
                 while cap.read()[0]:\n    n += 1\n\
                 print(n)",
            )
            .arg(video)
            .output()
            .expect("python3 with cv2");
        let decoded = String::from_utf8_lossy(&cv2.stdout).trim().to_owned();
        assert!(
            cv2.status.success(),
            "cv2 {}: {}",
            video.display(),
            String::from_utf8_lossy(&cv2.stderr)
        );
        assert_eq!(decoded, counted.to_string(), "cv2 and ffprobe disagree");
        counted
    }

    /// Plan §4.6 in a real process: SIGTERM, as `docker stop` sends it, in
    /// the middle of a trial. The process exits by itself with code 0 within
    /// the bound, leaves no handle and no engine thread, every video file is
    /// readable and matches the sidecar, the trial's row is in the database
    /// file, the `/ws` client was closed with 1001, and a new server process
    /// on the same directory records again.
    async fn sigterm_in_a_real_process(sinks: &str) {
        let workdir = tempfile::tempdir().unwrap();
        let root = workdir.path();
        let session = root.join("data/p1/20261209");
        let server = ServerProcess::start(root, sinks).await;
        let addr = server.addr;
        let ws = ws_log(addr, "/api/v1/ws").await;
        configure(addr).await;
        let body = Bench::new_trial_body(&session, "interrupted", 100_000);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        // Mid-trial: recording, with video data already in both files.
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let videos = Bench::videos(&session);
            let written = videos
                .iter()
                .filter(|v| std::fs::metadata(v).is_ok_and(|m| m.len() > 2_000))
                .count();
            if written == 2 && server.status().await.contains("Recording") {
                break;
            }
            assert!(Instant::now() < deadline, "the trial did not start");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(server.status().await.contains("Recording"));
        assert_eq!(sidecars(&session), 0, "the trial is still running");

        let (code, elapsed, report) = server.terminate().await;
        println!("SIGTERM mid-trial ({sinks}): exit code {code} after {elapsed:.2?}; {report}");
        println!(
            "  engine threads gone {:.1} ms after close(); at close: {}",
            report["threads_settled_ms"].as_f64().unwrap_or(f64::NAN),
            report["threads_at_close"]
        );
        assert_clean_exit(code, &report);
        assert_eq!(report["steps"][3]["outcome"], "Completed", "{report:#}");
        assert!(elapsed < Duration::from_secs(30), "exit took {elapsed:?}");
        // The port is closed.
        assert!(tokio::net::TcpStream::connect(addr).await.is_err());
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            ws.lock().iter().any(|m| m == "close:1001"),
            "{:?}",
            ws.lock()
        );

        // Files: one sidecar, one readable video per camera, all agreeing.
        assert_eq!(sidecars(&session), 1);
        let sidecar = std::fs::read_dir(&session)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "json"))
            .unwrap();
        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).expect("the sidecar parses");
        let rows_in_sidecar = sidecar["timestamps"].as_array().expect("timestamps").len();
        assert!(rows_in_sidecar >= 20, "{rows_in_sidecar} rows");
        let videos = Bench::videos(&session);
        assert_eq!(videos.len(), 2, "{videos:?}");
        for video in &videos {
            // K5: a grab thread runs to its own stop frame, so a stopped
            // trial's video can have a few frames more than the sidecar has
            // rows (at most the 10 clean-up frames).
            let frames = readable_frames(video, sinks);
            println!(
                "  {}: {frames} frames, {rows_in_sidecar} sidecar rows",
                video.display()
            );
            assert!(
                frames >= rows_in_sidecar && frames <= rows_in_sidecar + 10,
                "{}: {frames} frames, {rows_in_sidecar} sidecar rows",
                video.display()
            );
        }
        // The row of the interrupted trial is on disk (DV20).
        let rows = rows_on_disk(root);
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert!(rows[0].contains("interrupted"), "{rows:?}");

        // State restored: a new process on the same directory records.
        let server = ServerProcess::start(root, sinks).await;
        let addr = server.addr;
        assert_eq!(server.status().await, r#""Uninitialized""#);
        configure(addr).await;
        let body = Bench::new_trial_body(&session, "after", 40);
        let got = post_json(addr, "/api/v1/new_trial", &body).await;
        assert_eq!(got.status, 200, "{}", got.text());
        let deadline = Instant::now() + Duration::from_secs(60);
        while rows_on_disk(root).len() < 2 {
            assert!(Instant::now() < deadline, "the second trial has no row");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        wait_idle(&server).await;
        let (code, elapsed, report) = server.terminate().await;
        println!("SIGTERM when idle ({sinks}): exit code {code} after {elapsed:.2?}");
        assert_clean_exit(code, &report);
        assert_eq!(report["steps"][3]["outcome"], "NotNeeded", "{report:#}");
        let after: Vec<PathBuf> = Bench::videos(&session)
            .into_iter()
            .filter(|v| v.to_string_lossy().contains("after"))
            .collect();
        assert_eq!(after.len(), 2, "{after:?}");
        for video in &after {
            assert_eq!(readable_frames(video, sinks), 40, "{}", video.display());
        }
        assert_eq!(rows_on_disk(root).len(), 2);
    }

    async fn wait_idle(server: &ServerProcess) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !server.status().await.contains("Idle") {
            assert!(Instant::now() < deadline, "the server did not go Idle");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_in_a_real_process_mid_trial() {
        sigterm_in_a_real_process("mock").await;
    }

    /// As above with real MKV files from libx265, checked with `ffprobe
    /// -count_frames` and OpenCV.
    #[cfg(feature = "ffmpeg-nvenc")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sigterm_in_a_real_process_mid_trial_libx265() {
        sigterm_in_a_real_process("libx265").await;
    }
}
