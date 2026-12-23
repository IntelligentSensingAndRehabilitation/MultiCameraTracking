//! The backend a run records on: [`RunSpin`].
//!
//! It is the gated real backend ([`crate::spin_real::GatedSpin`]) plus two
//! things the WP70 hardware stages need, as one more [`SpinApi`] wrapper so
//! that the engine runs on it unchanged:
//!
//! * **Measurement.** Every stream, image, `BeginAcquisition` /
//!   `EndAcquisition`, camera-list call and the interface's `ActionCommand`
//!   reports to the run's [`Meter`] (first-frame latency, TL-stream deltas,
//!   discovery calls during a recording, grab service time and gaps). The
//!   only calls this adds are reads of TL-stream nodes, which are host-local.
//! * **SynthSpin lanes** (`rs_engine record --synth-lanes K`, H4m "mixed
//!   rig", plan §8 L-D). A second backend, in practice
//!   `acquisition_core::synth::SynthSpin`, contributes `K` synthetic
//!   cameras to the same engine:
//!   - a synthetic serial is opened on the synthetic backend only, and no
//!     call for it ever reaches the real one (no discovery, no `Init`);
//!   - on the interface that shows an allocated real camera, the synthetic
//!     cameras are listed after the real ones, so the engine selects that
//!     interface with the whole rig;
//!   - writes to the interface's `GevAction*` nodes and the `ActionCommand`
//!     go to the real interface first and then to the synthetic one, so one
//!     scheduled start triggers both kinds. The synthetic streams take the
//!     written `GevActionTime` as their first timestamp, which keeps their
//!     timestamps on the real cameras' PTP time base.
//!
//! The synthetic backend has its own (parity) safety policy and never sees
//! the pre-Init gate: nothing it does can reach a camera.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use serde_json::{Map, Value};
use spin_api::{
    AccessMode, Discover, GrabTimeout, ImageOps, ImageStatus, InterfaceOps, InterfaceType,
    LibraryVersion, Node, NodeMap, NodeMapKind, NodeValue, RawCamera, SpinApi, SpinResult, StreamOps,
};

use crate::meter::{CamMeter, Meter, STREAM_BUFFER_NODES, TL_STREAM_COUNTERS};
use crate::spin_real::read_named;
use crate::write_log::value_json;

/// The interface command that starts a trial.
pub const ACTION_COMMAND: &str = "ActionCommand";

/// A handle of the real backend or of the synthetic one.
#[derive(Debug)]
pub enum Either<A, B> {
    /// The real (gated) backend.
    Real(A),
    /// The synthetic backend.
    Synth(B),
}

macro_rules! either {
    ($value:expr, $inner:ident => $body:expr) => {
        match $value {
            Either::Real($inner) => $body,
            Either::Synth($inner) => $body,
        }
    };
}

/// The SynthSpin lanes of a run.
pub struct SynthPart<B: SpinApi> {
    /// The synthetic backend.
    pub spin: B,
    /// Its camera serials. Only these are ever asked of it.
    pub serials: BTreeSet<String>,
    /// The real serials of the run: the interface that lists one of them
    /// also lists the synthetic cameras.
    pub attach_to: BTreeSet<String>,
}

/// See the module documentation.
pub struct RunSpin<A: SpinApi, B: SpinApi> {
    real: A,
    synth: Option<Arc<SynthPart<B>>>,
    meter: Arc<Meter>,
}

impl<A: SpinApi, B: SpinApi> RunSpin<A, B> {
    /// `real`, measured by `meter`, with the lanes of `synth` if any.
    pub fn new(real: A, synth: Option<Arc<SynthPart<B>>>, meter: Arc<Meter>) -> Self {
        if let Some(part) = &synth {
            meter.set_synthetic(part.serials.iter().cloned());
        }
        Self { real, synth, meter }
    }

    /// The real backend.
    pub fn real(&self) -> &A {
        &self.real
    }

    fn wrap(&self, inner: Either<A::Camera, B::Camera>) -> RunCamera<A::Camera, B::Camera> {
        RunCamera { inner, meter: Arc::clone(&self.meter), cam: OnceLock::new() }
    }
}

fn updating(discover: Discover) -> bool {
    discover.update_cameras || discover.update_interfaces
}

impl<A: SpinApi + 'static, B: SpinApi + 'static> SpinApi for RunSpin<A, B> {
    type Camera = RunCamera<A::Camera, B::Camera>;
    type Interface = RunInterface<A, B>;
    type NodeMap<'a>
        = A::NodeMap<'a>
    where
        Self: 'a;

    fn library_version(&self) -> SpinResult<LibraryVersion> {
        self.real.library_version()
    }

    fn interfaces(&self) -> SpinResult<Vec<Self::Interface>> {
        Ok(self
            .real
            .interfaces()?
            .into_iter()
            .map(|real| RunInterface {
                real,
                part: self.synth.clone(),
                synth: OnceLock::new(),
                meter: Arc::clone(&self.meter),
            })
            .collect())
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>> {
        self.meter.discovery(updating(discover));
        let mut cameras: Vec<Self::Camera> =
            self.real.cameras(discover)?.into_iter().map(|c| self.wrap(Either::Real(c))).collect();
        if let Some(part) = &self.synth {
            cameras.extend(part.spin.cameras(discover)?.into_iter().map(|c| self.wrap(Either::Synth(c))));
        }
        Ok(cameras)
    }

    fn camera_by_serial(&self, discover: Discover, serial: &str) -> SpinResult<Option<Self::Camera>> {
        if let Some(part) = self.synth.as_ref().filter(|part| part.serials.contains(serial)) {
            // A synthetic serial never reaches the real backend.
            return Ok(part.spin.camera_by_serial(discover, serial)?.map(|c| self.wrap(Either::Synth(c))));
        }
        self.meter.discovery(updating(discover));
        Ok(self.real.camera_by_serial(discover, serial)?.map(|c| self.wrap(Either::Real(c))))
    }

    /// The no-config path: an index into the real cameras only.
    fn camera_by_index(&self, discover: Discover, index: usize) -> SpinResult<Option<Self::Camera>> {
        self.meter.discovery(updating(discover));
        Ok(self.real.camera_by_index(discover, index)?.map(|c| self.wrap(Either::Real(c))))
    }

    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>> {
        self.real.tl_node_map()
    }

    fn release_instance(&self) -> SpinResult<()> {
        let real = self.real.release_instance();
        let synth = self.synth.as_ref().map_or(Ok(()), |part| part.spin.release_instance());
        real.and(synth)
    }
}

// ---------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------

/// A real interface; with SynthSpin lanes, also their interface.
pub struct RunInterface<A: SpinApi, B: SpinApi> {
    real: A::Interface,
    part: Option<Arc<SynthPart<B>>>,
    /// The synthetic interfaces, taken at the first nodemap access.
    synth: OnceLock<Vec<B::Interface>>,
    meter: Arc<Meter>,
}

fn tl_serial<C: RawCamera>(camera: &C) -> Option<String> {
    let map = camera.node_map(NodeMapKind::TlDevice).ok()?;
    match read_named(&map, "DeviceSerialNumber") {
        Some(NodeValue::Str(serial)) if !serial.is_empty() => Some(serial),
        _ => None,
    }
}

impl<A: SpinApi, B: SpinApi> RunInterface<A, B> {
    fn synth_interfaces(&self) -> &[B::Interface] {
        self.synth.get_or_init(|| match &self.part {
            Some(part) => part.spin.interfaces().unwrap_or_else(|error| {
                tracing::warn!(%error, "the synthetic backend lists no interface");
                Vec::new()
            }),
            None => Vec::new(),
        })
    }
}

impl<A: SpinApi + 'static, B: SpinApi + 'static> InterfaceOps for RunInterface<A, B> {
    type Camera = RunCamera<A::Camera, B::Camera>;
    type NodeMap<'a>
        = IfaceMap<'a, <A::Interface as InterfaceOps>::NodeMap<'a>, <B::Interface as InterfaceOps>::NodeMap<'a>>
    where
        Self: 'a;

    fn update_cameras(&mut self) -> SpinResult<bool> {
        self.meter.discovery(true);
        self.real.update_cameras()
    }

    fn cameras(&self, discover: Discover) -> SpinResult<Vec<Self::Camera>> {
        self.meter.discovery(updating(discover));
        let wrap = |inner| RunCamera { inner, meter: Arc::clone(&self.meter), cam: OnceLock::new() };
        let real = self.real.cameras(discover)?;
        // The synthetic cameras join the interface of the run's real cameras
        // (the serial is a host-side TL read the engine makes anyway).
        let attach = self
            .part
            .as_ref()
            .filter(|part| real.iter().filter_map(tl_serial).any(|serial| part.attach_to.contains(&serial)));
        let mut cameras: Vec<Self::Camera> = real.into_iter().map(|c| wrap(Either::Real(c))).collect();
        if let Some(part) = attach {
            let synthetic = part.spin.cameras(Discover::PYSPIN_SYSTEM)?;
            cameras.extend(synthetic.into_iter().map(|c| wrap(Either::Synth(c))));
        }
        Ok(cameras)
    }

    fn is_in_use(&self) -> SpinResult<bool> {
        self.real.is_in_use()
    }

    fn tl_node_map(&self) -> SpinResult<Self::NodeMap<'_>> {
        let synth =
            self.synth_interfaces().iter().map(InterfaceOps::tl_node_map).collect::<SpinResult<Vec<_>>>()?;
        Ok(IfaceMap { real: self.real.tl_node_map()?, synth, meter: &self.meter })
    }
}

/// The interface nodemap: the real one, with writes and commands repeated on
/// the synthetic interfaces.
pub struct IfaceMap<'a, MA: NodeMap, MB: NodeMap> {
    real: MA,
    synth: Vec<MB>,
    meter: &'a Meter,
}

impl<MA: NodeMap, MB: NodeMap> NodeMap for IfaceMap<'_, MA, MB> {
    type Node<'b>
        = IfaceNode<'b, MA, MB>
    where
        Self: 'b;

    fn kind(&self) -> NodeMapKind {
        self.real.kind()
    }

    fn node(&self, name: &str) -> SpinResult<Option<Self::Node<'_>>> {
        let Some(real) = self.real.node(name)? else { return Ok(None) };
        let mut synth = Vec::with_capacity(self.synth.len());
        for map in &self.synth {
            if let Some(node) = map.node(name)? {
                synth.push(node);
            }
        }
        Ok(Some(IfaceNode { real, synth, meter: self.meter }))
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        self.real.node_index()
    }
}

/// A node of an [`IfaceMap`].
pub struct IfaceNode<'b, MA: NodeMap + 'b, MB: NodeMap + 'b> {
    real: MA::Node<'b>,
    synth: Vec<MB::Node<'b>>,
    meter: &'b Meter,
}

impl<MA: NodeMap, MB: NodeMap> Node for IfaceNode<'_, MA, MB> {
    fn name(&self) -> &str {
        self.real.name()
    }

    fn interface_type(&self) -> InterfaceType {
        self.real.interface_type()
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        self.real.access_mode()
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        self.real.get_value()
    }

    fn set_value(&self, value: &NodeValue, verify: bool) -> SpinResult<()> {
        self.real.set_value(value, verify)?;
        self.synth.iter().try_for_each(|node| node.set_value(value, verify))
    }

    fn int_max(&self) -> SpinResult<i64> {
        self.real.int_max()
    }

    fn to_string_value(&self) -> SpinResult<String> {
        self.real.to_string_value()
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        self.real.from_string(text)?;
        self.synth.iter().try_for_each(|node| node.from_string(text))
    }

    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>> {
        self.real.enum_entry_int_value(symbol)
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        self.real.enum_set_int_value(value)?;
        self.synth.iter().try_for_each(|node| node.enum_set_int_value(value))
    }

    fn execute(&self) -> SpinResult<()> {
        if self.real.name() == ACTION_COMMAND {
            // Before the call, as `pyspin_guard` stamps its log entry.
            self.meter.action();
        }
        self.real.execute()?;
        self.synth.iter().try_for_each(Node::execute)
    }
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

/// A camera of a [`RunSpin`].
pub struct RunCamera<CA: RawCamera, CB: RawCamera> {
    inner: Either<CA, CB>,
    meter: Arc<Meter>,
    /// The camera's meter, resolved from its TL serial at first need.
    cam: OnceLock<Option<Arc<CamMeter>>>,
}

fn tl_stream_counters<C: RawCamera>(camera: &C) -> BTreeMap<String, i64> {
    let Ok(map) = camera.node_map(NodeMapKind::TlStream) else { return BTreeMap::new() };
    TL_STREAM_COUNTERS
        .iter()
        .filter_map(|name| Some(((*name).to_owned(), read_named(&map, name)?.as_int()?)))
        .collect()
}

fn stream_buffer<C: RawCamera>(camera: &C) -> Map<String, Value> {
    let Ok(map) = camera.node_map(NodeMapKind::TlStream) else { return Map::new() };
    STREAM_BUFFER_NODES
        .iter()
        .filter_map(|name| Some(((*name).to_owned(), value_json(&read_named(&map, name)?))))
        .collect()
}

impl<CA: RawCamera, CB: RawCamera> RunCamera<CA, CB> {
    /// Whether this is a SynthSpin lane.
    pub fn is_synthetic(&self) -> bool {
        matches!(self.inner, Either::Synth(_))
    }

    fn slot(&self) -> Option<&Arc<CamMeter>> {
        self.cam
            .get_or_init(|| {
                let serial = either!(&self.inner, camera => tl_serial(camera))?;
                Some(self.meter.cam(&serial))
            })
            .as_ref()
    }

    fn counters(&self) -> BTreeMap<String, i64> {
        either!(&self.inner, camera => tl_stream_counters(camera))
    }
}

impl<CA: RawCamera, CB: RawCamera> RawCamera for RunCamera<CA, CB> {
    type NodeMap<'a>
        = EitherMap<CA::NodeMap<'a>, CB::NodeMap<'a>>
    where
        Self: 'a;
    type Stream = RunStream<CA::Stream, CB::Stream>;

    fn is_valid(&self) -> bool {
        either!(&self.inner, camera => camera.is_valid())
    }

    fn is_initialized(&self) -> SpinResult<bool> {
        either!(&self.inner, camera => camera.is_initialized())
    }

    fn is_streaming(&self) -> SpinResult<bool> {
        either!(&self.inner, camera => camera.is_streaming())
    }

    fn init(&mut self) -> SpinResult<()> {
        either!(&mut self.inner, camera => camera.init())
    }

    fn deinit(&mut self) -> SpinResult<()> {
        either!(&mut self.inner, camera => camera.deinit())
    }

    fn begin_acquisition(&mut self) -> SpinResult<()> {
        either!(&mut self.inner, camera => camera.begin_acquisition())?;
        if let Some(cam) = self.slot() {
            let buffer = either!(&self.inner, camera => stream_buffer(camera));
            self.meter.begin_acquisition(cam, self.counters(), buffer);
        }
        Ok(())
    }

    fn end_acquisition(&mut self) -> SpinResult<()> {
        if let Some(cam) = self.cam.get().and_then(Option::as_ref) {
            if cam.needs_end_sample() {
                cam.end_sample(self.counters(), "end_acquisition");
            }
        }
        let result = either!(&mut self.inner, camera => camera.end_acquisition());
        if let Some(cam) = self.cam.get().and_then(Option::as_ref) {
            self.meter.end_acquisition(cam);
        }
        result
    }

    fn node_map(&self, kind: NodeMapKind) -> SpinResult<Self::NodeMap<'_>> {
        // The first access after the camera's grab thread ended is where the
        // engine reads its own end-of-trial stream stats: sample here too.
        if let Some(cam) = self.cam.get().and_then(Option::as_ref) {
            if cam.take_end_due() {
                cam.end_sample(self.counters(), "grab_end");
            }
        }
        Ok(match &self.inner {
            Either::Real(camera) => EitherMap::Real(camera.node_map(kind)?),
            Either::Synth(camera) => EitherMap::Synth(camera.node_map(kind)?),
        })
    }

    fn stream(&self) -> SpinResult<Self::Stream> {
        let inner = match &self.inner {
            Either::Real(camera) => Either::Real(camera.stream()?),
            Either::Synth(camera) => Either::Synth(camera.stream()?),
        };
        Ok(RunStream { inner, cam: self.slot().cloned(), meter: Arc::clone(&self.meter), called: false })
    }
}

/// A camera nodemap of either backend.
pub enum EitherMap<MA: NodeMap, MB: NodeMap> {
    /// Of a real camera.
    Real(MA),
    /// Of a synthetic camera.
    Synth(MB),
}

impl<MA: NodeMap, MB: NodeMap> NodeMap for EitherMap<MA, MB> {
    type Node<'b>
        = Either<MA::Node<'b>, MB::Node<'b>>
    where
        Self: 'b;

    fn kind(&self) -> NodeMapKind {
        match self {
            Self::Real(map) => map.kind(),
            Self::Synth(map) => map.kind(),
        }
    }

    fn node(&self, name: &str) -> SpinResult<Option<Self::Node<'_>>> {
        Ok(match self {
            Self::Real(map) => map.node(name)?.map(Either::Real),
            Self::Synth(map) => map.node(name)?.map(Either::Synth),
        })
    }

    fn node_index(&self) -> SpinResult<Vec<(String, InterfaceType)>> {
        match self {
            Self::Real(map) => map.node_index(),
            Self::Synth(map) => map.node_index(),
        }
    }
}

impl<NA: Node, NB: Node> Node for Either<NA, NB> {
    fn name(&self) -> &str {
        either!(self, node => node.name())
    }

    fn interface_type(&self) -> InterfaceType {
        either!(self, node => node.interface_type())
    }

    fn access_mode(&self) -> SpinResult<AccessMode> {
        either!(self, node => node.access_mode())
    }

    fn get_value(&self) -> SpinResult<NodeValue> {
        either!(self, node => node.get_value())
    }

    fn set_value(&self, value: &NodeValue, verify: bool) -> SpinResult<()> {
        either!(self, node => node.set_value(value, verify))
    }

    fn int_max(&self) -> SpinResult<i64> {
        either!(self, node => node.int_max())
    }

    fn to_string_value(&self) -> SpinResult<String> {
        either!(self, node => node.to_string_value())
    }

    fn from_string(&self, text: &str) -> SpinResult<()> {
        either!(self, node => node.from_string(text))
    }

    fn enum_entry_int_value(&self, symbol: &str) -> SpinResult<Option<i64>> {
        either!(self, node => node.enum_entry_int_value(symbol))
    }

    fn enum_set_int_value(&self, value: i64) -> SpinResult<()> {
        either!(self, node => node.enum_set_int_value(value))
    }

    fn execute(&self) -> SpinResult<()> {
        either!(self, node => node.execute())
    }
}

// ---------------------------------------------------------------------------
// Stream and image
// ---------------------------------------------------------------------------

/// The image stream of a [`RunCamera`], timed.
pub struct RunStream<SA: StreamOps, SB: StreamOps> {
    inner: Either<SA, SB>,
    cam: Option<Arc<CamMeter>>,
    meter: Arc<Meter>,
    /// `GetNextImage` was called on this stream (the start-stall sample is taken once).
    called: bool,
}

impl<SA: StreamOps, SB: StreamOps> StreamOps for RunStream<SA, SB> {
    type Image<'a>
        = RunImage<'a, SA::Image<'a>, SB::Image<'a>>
    where
        Self: 'a;

    fn next_image(&mut self, timeout: GrabTimeout) -> SpinResult<Self::Image<'_>> {
        if let Some(cam) = self.cam.as_deref() {
            if !self.called {
                self.called = true;
                let (action, now) = self.meter.clock(Instant::now());
                cam.called(action, now);
            }
        }
        let image = match &mut self.inner {
            Either::Real(stream) => Either::Real(stream.next_image(timeout)?),
            Either::Synth(stream) => Either::Synth(stream.next_image(timeout)?),
        };
        let returned = Instant::now();
        let cam = self.cam.as_deref();
        if let Some(cam) = cam {
            let (action, now) = self.meter.clock(returned);
            cam.returned(returned, action, now);
        }
        Ok(RunImage { inner: Some(image), cam, returned, complete: Cell::new(None) })
    }
}

impl<SA: StreamOps, SB: StreamOps> Drop for RunStream<SA, SB> {
    fn drop(&mut self) {
        // The grab thread owns the stream: dropping it ends the grabbing.
        if let Some(cam) = &self.cam {
            cam.grab_ended();
        }
    }
}

/// One grabbed image of a [`RunStream`].
pub struct RunImage<'a, IA: ImageOps, IB: ImageOps> {
    /// `None` once released.
    inner: Option<Either<IA, IB>>,
    cam: Option<&'a CamMeter>,
    returned: Instant,
    /// What `IsIncomplete()` answered, negated.
    complete: Cell<Option<bool>>,
}

impl<IA: ImageOps, IB: ImageOps> RunImage<'_, IA, IB> {
    fn image(&self) -> &Either<IA, IB> {
        // Only `release` and `drop` take the image, and both consume `self`.
        self.inner.as_ref().unwrap_or_else(|| unreachable!("the image is present until release"))
    }

    fn finished(&self) {
        if let Some(cam) = self.cam {
            cam.released(self.returned, Instant::now(), self.complete.get());
        }
    }
}

impl<IA: ImageOps, IB: ImageOps> ImageOps for RunImage<'_, IA, IB> {
    fn is_incomplete(&self) -> SpinResult<bool> {
        let incomplete = either!(self.image(), image => image.is_incomplete())?;
        self.complete.set(Some(!incomplete));
        Ok(incomplete)
    }

    fn status(&self) -> SpinResult<ImageStatus> {
        either!(self.image(), image => image.status())
    }

    fn status_description(&self, status: ImageStatus) -> String {
        either!(self.image(), image => image.status_description(status))
    }

    fn timestamp(&self) -> SpinResult<u64> {
        either!(self.image(), image => image.timestamp())
    }

    fn frame_id(&self) -> SpinResult<u64> {
        either!(self.image(), image => image.frame_id())
    }

    fn chunk_frame_id(&self) -> SpinResult<i64> {
        either!(self.image(), image => image.chunk_frame_id())
    }

    fn width(&self) -> SpinResult<u32> {
        either!(self.image(), image => image.width())
    }

    fn height(&self) -> SpinResult<u32> {
        either!(self.image(), image => image.height())
    }

    fn stride(&self) -> SpinResult<u32> {
        either!(self.image(), image => image.stride())
    }

    fn data(&self) -> SpinResult<&[u8]> {
        either!(self.image(), image => image.data())
    }

    fn release(mut self) -> SpinResult<()> {
        let result = match self.inner.take() {
            Some(Either::Real(image)) => image.release(),
            Some(Either::Synth(image)) => image.release(),
            None => Ok(()),
        };
        self.finished();
        result
    }
}

impl<IA: ImageOps, IB: ImageOps> Drop for RunImage<'_, IA, IB> {
    fn drop(&mut self) {
        // Dropped without `Release()`: the buffer goes back now.
        if self.inner.take().is_some() {
            self.finished();
        }
    }
}
