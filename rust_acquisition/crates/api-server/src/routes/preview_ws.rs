//! `preview_ws` routes (plan Appendix B, §7.10): the `/video_ws` WebSocket
//! and the preview path that feeds it. Implemented by WP45a.
//!
//! | Route | Python | Frames |
//! |---|---|---|
//! | WS `/api/v1/video_ws` | `video_websocket_endpoint` (`fa:1987`) | binary JPEG |
//! | WS `/api/v1/video_ws?codec=h264` or `auto` | none (Rust only, DV29) | `CV01` H.264 |
//!
//! [`PreviewRelay`] is the preview callback handed to the engine for
//! `/new_trial` and `/preview` (`receive_frames_wrapper` → `receive_frames`,
//! `fa:1885-1960`):
//!
//! * the engine's aligner thread only **stores** the newest row (the frames
//!   are slab leases, so nothing is copied) and wakes the renderer;
//! * a dedicated `preview-render` thread composes the single-camera or grid
//!   view, encodes the JPEG and offers it to the single-slot mailbox. The
//!   reactor never renders (plan §4.2 rule 1);
//! * a row that arrives while the mailbox still holds an unsent frame is
//!   dropped (`if not state.preview_queue.empty(): return`), as is a row the
//!   pacer refuses (`preview.max_fps`, D24);
//! * an empty row produces nothing (K34); a `selected_camera` outside the
//!   row falls back to the grid; the end marker (`preview_callback(None)`)
//!   never enqueues anything and releases every frame still held.
//! * with H.264 viewers connected (DV29, [`crate::preview_h264`]) each row is
//!   composed once, encoded to H.264 and published to every H.264 viewer; a
//!   new viewer's connection forces an IDR. JPEG viewers get exactly the
//!   frames they got before.

use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use acquisition_core::engine_handle::PreviewFrame as RowFrame;
use acquisition_core::PreviewSink;
use axum::routing::any;
use axum::Router;
use bytes::Bytes;
use parking_lot::{Condvar, Mutex};
use preview::compositor::{default_max_fps, Composed, Pacer, PreviewFrame, Renderer};
use preview::cv01;

use crate::preview_h264::{AccessUnit, H264Encoder};
use crate::state::AppState;
use crate::ws;

/// The routes of this group.
pub fn router() -> Router<AppState> {
    Router::new().route("/api/v1/video_ws", any(ws::endpoints::video))
}

#[derive(Default)]
struct Slot {
    /// The newest row not yet rendered.
    row: Option<Vec<RowFrame>>,
    /// Set by the end marker: the renderer exits.
    done: bool,
}

#[derive(Default)]
struct Shared {
    slot: Mutex<Slot>,
    wake: Condvar,
}

/// The preview callback of one engine run. See the module documentation.
pub struct PreviewRelay {
    state: AppState,
    shared: Arc<Shared>,
    renderer: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for PreviewRelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreviewRelay").finish_non_exhaustive()
    }
}

impl PreviewRelay {
    /// Start the render thread for a run on the cameras `serials` (in
    /// `cam_serials` order: a frame's `camera_index` selects its label).
    ///
    /// # Errors
    ///
    /// The OS error when the thread cannot be started.
    pub fn start(state: &AppState, serials: Vec<String>) -> std::io::Result<Arc<Self>> {
        let shared = Arc::new(Shared::default());
        let renderer = {
            let (state, shared) = (state.clone(), Arc::clone(&shared));
            std::thread::Builder::new()
                .name("preview-render".to_owned())
                .spawn(move || render_loop(&state, &shared, &serials))?
        };
        Ok(Arc::new(Self {
            state: state.clone(),
            shared,
            renderer: Mutex::new(Some(renderer)),
        }))
    }

    /// Stop the render thread and wait for it; every held frame is released.
    /// Called when the engine run is over, whether or not the engine sent
    /// its end marker. Idempotent. Blocking (bounded by one render).
    pub fn finish(&self) {
        {
            let mut slot = self.shared.slot.lock();
            slot.row = None;
            slot.done = true;
        }
        self.shared.wake.notify_all();
        if let Some(renderer) = self.renderer.lock().take() {
            if renderer.join().is_err() {
                tracing::error!("preview-render thread panicked");
            }
        }
    }
}

impl Drop for PreviewRelay {
    fn drop(&mut self) {
        self.finish();
    }
}

impl PreviewSink for PreviewRelay {
    fn on_row(&self, frames: &[RowFrame]) {
        // `fa:1887`: nothing to do while the previous JPEG is unsent (and no
        // H.264 viewer wants the row, DV29). Checked here too so no slab
        // lease is held for a row that will be dropped.
        if wanted(&self.state) == Wanted::NONE {
            return;
        }
        let mut slot = self.shared.slot.lock();
        if slot.done {
            return;
        }
        slot.row = Some(frames.to_vec());
        drop(slot);
        self.shared.wake.notify_one();
    }

    fn on_end(&self) {
        // `fa:1890-1892`: the end marker enqueues nothing.
        let mut slot = self.shared.slot.lock();
        slot.row = None;
        slot.done = true;
        drop(slot);
        self.shared.wake.notify_all();
    }
}

/// `state.selected_camera` as the compositor takes it. An integer beyond
/// `i64` is out of every row's range, like any other too-large index.
fn selected_camera(state: &AppState) -> Option<i64> {
    state.selected_camera.read().as_ref().map(|index| {
        index.to_i64().unwrap_or(if index.is_negative() {
            i64::MIN
        } else {
            i64::MAX
        })
    })
}

/// What the next rendered row is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Wanted {
    /// The JPEG mailbox is empty (`fa:1887`), and the row is not only for
    /// H.264 viewers.
    jpeg: bool,
    /// An H.264 viewer is connected and the encoder is available (DV29).
    h264: bool,
}

impl Wanted {
    const NONE: Self = Self {
        jpeg: false,
        h264: false,
    };
}

fn wanted(state: &AppState) -> Wanted {
    let hub = &state.ws.video_h264;
    let h264 = hub.viewer_count() > 0 && hub.available();
    // Without H.264 viewers this is exactly Python's rule. With only H.264
    // viewers no JPEG is encoded: it would sit in the slot unread.
    let jpeg_for_nobody = h264 && state.ws.video.viewer_count() == 0;
    Wanted {
        jpeg: state.ws.video.is_empty() && !jpeg_for_nobody,
        h264,
    }
}

/// The longest time between two IDRs of the H.264 preview. The encoder's GOP
/// counts frames, and the preview's frame rate depends on the rig.
const IDR_INTERVAL: Duration = Duration::from_secs(1);

fn idr_due(last_idr: Option<Instant>, now: Instant) -> bool {
    last_idr.is_none_or(|last| now.duration_since(last) >= IDR_INTERVAL)
}

/// The H.264 side of one render thread (DV29): the encoder, opened while
/// H.264 viewers are connected and reopened when the composed size changes
/// (grid / single camera), whose first frame is then an IDR.
struct H264Stream {
    encoder: Option<Box<dyn H264Encoder>>,
    started: Instant,
    last_idr: Option<Instant>,
    units: Vec<AccessUnit>,
}

impl H264Stream {
    fn new() -> Self {
        Self {
            encoder: None,
            started: Instant::now(),
            last_idr: None,
            units: Vec::new(),
        }
    }

    /// Encode `img` and publish its access units to the H.264 viewers.
    fn encode(&mut self, state: &AppState, img: &Composed<'_>) {
        let hub = &state.ws.video_h264;
        let size = encoder::preview_h264::coded_size(img.width, img.height);
        if self.encoder.as_ref().map(|e| e.size()) != size {
            self.encoder = None;
            let Some(factory) = hub.factory() else {
                return;
            };
            match factory.open(img.width, img.height) {
                Ok(encoder) => self.encoder = Some(encoder),
                Err(error) => {
                    // Not retried for every row: H.264 is switched off and
                    // new connections get JPEG.
                    tracing::error!(
                        "H.264 preview: cannot open {} for {}x{}: {error}; H.264 disabled",
                        factory.name(),
                        img.width,
                        img.height
                    );
                    hub.set_factory(None);
                    return;
                }
            }
        }
        let Some(encoder) = self.encoder.as_mut() else {
            return;
        };
        let now = Instant::now();
        // Not short-circuited: the request is consumed either way.
        let force_idr = hub.take_idr_request() | idr_due(self.last_idr, now);
        self.units.clear();
        if let Err(error) = encoder.encode(img.pixels, img.width, img.height, force_idr, &mut self.units) {
            tracing::warn!("H.264 preview frame dropped: {error}");
            // Start the next frame from a fresh encoder (an IDR).
            self.encoder = None;
            return;
        }
        let (width, height) = encoder.size();
        let pts_us = now.duration_since(self.started).as_micros() as i64;
        for unit in self.units.drain(..) {
            let message = cv01::h264_message(&unit.data, unit.key, width, height, pts_us);
            let keyframe = cv01::Header::parse(&message).is_some_and(|(h, _)| h.is_keyframe());
            if keyframe {
                self.last_idr = Some(now);
            }
            hub.publish(Bytes::from(message), keyframe);
        }
    }
}

fn render_loop(state: &AppState, shared: &Shared, serials: &[String]) {
    let mut renderer = Renderer::new();
    let mut pacer = Pacer::new(default_max_fps(serials.len()));
    let mut jpeg = Vec::new();
    let mut h264 = H264Stream::new();
    loop {
        let row = {
            let mut slot = shared.slot.lock();
            loop {
                if let Some(row) = slot.row.take() {
                    break row;
                }
                if slot.done {
                    return;
                }
                shared.wake.wait(&mut slot);
            }
        };
        let want = wanted(state);
        if !want.h264 {
            // The next H.264 viewer starts a new stream.
            h264.encoder = None;
        }
        if want == Wanted::NONE || !pacer.try_start(Instant::now()) {
            continue;
        }
        let frames: Vec<PreviewFrame<'_>> = row
            .iter()
            .map(|frame| PreviewFrame {
                data: frame.slab.as_slice(),
                width: frame.width as usize,
                height: frame.height as usize,
                stride: frame.width as usize,
                format: frame.pixel_format,
                serial: serials
                    .get(usize::from(frame.camera_index))
                    .map_or("?", String::as_str),
            })
            .collect();
        let result = renderer.render_with(
            &frames,
            selected_camera(state),
            want.jpeg.then_some(&mut jpeg),
            |img| {
                if want.h264 {
                    h264.encode(state, img);
                }
            },
        );
        match result {
            Ok(Some(_layout)) => {
                if want.jpeg {
                    state.ws.video.offer(Bytes::from(std::mem::take(&mut jpeg)));
                }
            }
            // K34: an empty row is a silent no-op.
            Ok(None) => {}
            // Python raises inside the un-awaited task; the row is dropped.
            Err(error) => tracing::debug!("preview row dropped: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    //! The scenarios of the other route packages, replayed in full now that
    //! every route of the application has a handler. (`dj_stubbed`,
    //! `dj_unreachable` and `lifespan_sync_failure` need the real bridge's
    //! validation and the startup task; the DJ-proxy package replays them.) See [`crate::routes::trial::replay`].

    use crate::routes::trial::replay::run;

    macro_rules! replay_tests {
        ($($name:ident),* $(,)?) => {$(
            #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
            async fn $name() {
                let compared = run(stringify!($name)).await;
                assert!(compared.http + compared.ws > 0, "{compared:?}");
            }
        )*};
    }

    use std::time::{Duration, Instant};

    use acquisition_core::PreviewSink;
    use pycompat::pyjson::PyInt;

    use super::{selected_camera, PreviewRelay};
    use crate::state::AppState;

    /// K34 and the end marker: an empty row and `preview_callback(None)`
    /// never put anything into the mailbox, and the render thread ends.
    #[test]
    fn empty_rows_and_the_end_marker_enqueue_nothing() {
        let state = AppState::new();
        let relay = PreviewRelay::start(&state, vec!["20000001".to_owned()]).unwrap();
        relay.on_row(&[]);
        std::thread::sleep(Duration::from_millis(50));
        assert!(state.ws.video.is_empty());
        relay.on_end();
        // Rows after the end marker are ignored.
        relay.on_row(&[]);
        relay.finish();
        relay.finish();
        assert!(state.ws.video.is_empty());
    }

    /// `selected_camera` reaches the compositor as an index that is out of
    /// range when it does not fit (the grid is shown, `fa:1894-1906`).
    #[test]
    fn selected_camera_saturates() {
        let state = AppState::new();
        assert_eq!(selected_camera(&state), None);
        *state.selected_camera.write() = Some(PyInt::from(1_i64));
        assert_eq!(selected_camera(&state), Some(1));
        *state.selected_camera.write() = PyInt::parse_decimal("99999999999999999999999");
        assert_eq!(selected_camera(&state), Some(i64::MAX));
        *state.selected_camera.write() = PyInt::parse_decimal("-99999999999999999999999");
        assert_eq!(selected_camera(&state), Some(i64::MIN));
    }

    // -- H.264 preview (DV29) ---------------------------------------------

    use std::sync::Arc;

    use acquisition_core::buffers::ArenaSpec;
    use acquisition_core::engine_handle::PreviewFrame as RowFrame;
    use acquisition_core::types::RawPixelFormat;
    use acquisition_core::{Arena, LanePool};
    use futures_util::StreamExt;
    use parking_lot::Mutex;
    use preview::cv01;
    use tokio_tungstenite::tungstenite::Message;

    use super::{idr_due, wanted, Wanted, IDR_INTERVAL};
    use crate::preview_h264::{AccessUnit, H264Encoder, H264EncoderFactory};
    use crate::ws::test_support::{manual_ctx, settle, FakeSocket};
    use crate::ws::{Keepalive, Outgoing};

    const SPS_PPS: &[u8] = &[0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce];
    const IDR: &[u8] = &[0, 0, 0, 1, 0x65, 0x88];
    const P: &[u8] = &[0, 0, 0, 1, 0x41, 0x9a];

    /// Records what it was asked to encode; the first frame and every forced
    /// one are keyframes (SPS + PPS + IDR), the others P slices.
    #[derive(Default)]
    struct FakeLog {
        opened: Mutex<Vec<(usize, usize)>>,
        forced: Mutex<Vec<bool>>,
        fail_open: bool,
    }

    struct FakeFactory(Arc<FakeLog>);

    struct FakeEncoder {
        log: Arc<FakeLog>,
        size: (u16, u16),
        frames: usize,
    }

    impl H264EncoderFactory for FakeFactory {
        fn open(&self, width: usize, height: usize) -> Result<Box<dyn H264Encoder>, String> {
            if self.0.fail_open {
                return Err("no encoder".to_owned());
            }
            self.0.opened.lock().push((width, height));
            let size = encoder::preview_h264::coded_size(width, height).ok_or("size")?;
            Ok(Box::new(FakeEncoder {
                log: Arc::clone(&self.0),
                size,
                frames: 0,
            }))
        }

        fn name(&self) -> &str {
            "fake"
        }
    }

    impl H264Encoder for FakeEncoder {
        fn size(&self) -> (u16, u16) {
            self.size
        }

        fn encode(
            &mut self,
            bgr: &[u8],
            width: usize,
            height: usize,
            force_idr: bool,
            out: &mut Vec<AccessUnit>,
        ) -> Result<(), String> {
            assert_eq!(bgr.len(), width * height * 3);
            self.log.forced.lock().push(force_idr);
            let key = self.frames == 0 || force_idr;
            self.frames += 1;
            out.push(AccessUnit {
                data: if key { [SPS_PPS, IDR].concat() } else { P.to_vec() },
                key,
            });
            Ok(())
        }
    }

    fn with_fake_h264(state: &AppState) -> Arc<FakeLog> {
        let log = Arc::new(FakeLog::default());
        state
            .ws
            .video_h264
            .set_factory(Some(Arc::new(FakeFactory(Arc::clone(&log)))));
        log
    }

    fn binaries(sent: &[Outgoing]) -> Vec<Vec<u8>> {
        sent.iter()
            .filter_map(|f| match f {
                Outgoing::Binary(b) => Some(b.to_vec()),
                _ => None,
            })
            .collect()
    }

    /// One Mono8 camera row of `w x h`.
    fn row(pool: &LanePool, w: u32, h: u32, fill: u8) -> Vec<RowFrame> {
        let mut slab = pool.try_acquire().unwrap();
        slab.as_mut_slice().unwrap().fill(fill);
        vec![RowFrame {
            camera_index: 0,
            pixel_format: RawPixelFormat::Mono8,
            width: w,
            height: h,
            slab,
        }]
    }

    async fn wait_until(mut done: impl FnMut() -> bool) {
        for _ in 0..500 {
            if done() {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        panic!("condition not reached");
    }

    /// Without H.264 viewers the rule is Python's (`fa:1887`); with only
    /// H.264 viewers no JPEG is encoded; without an encoder nothing is H.264.
    #[tokio::test]
    async fn wanted_follows_the_viewers() {
        let state = AppState::new();
        state.ws.video_h264.set_factory(None);
        assert_eq!(wanted(&state), Wanted { jpeg: true, h264: false });
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        let (socket, _log, _tx) = FakeSocket::new();
        let hub = state.ws.video_h264.clone();
        let task = {
            let ctx = ctx.clone();
            tokio::spawn(async move { hub.serve(socket, &ctx).await })
        };
        settle().await;
        assert_eq!(state.ws.video_h264.viewer_count(), 1);
        // A viewer but no encoder: as before.
        assert_eq!(wanted(&state), Wanted { jpeg: true, h264: false });
        with_fake_h264(&state);
        assert_eq!(wanted(&state), Wanted { jpeg: false, h264: true });
        let (socket, _log2, _tx2) = FakeSocket::new();
        let mailbox = state.ws.video.clone();
        let jpeg_task = {
            let ctx = ctx.clone();
            tokio::spawn(async move { mailbox.serve(socket, &ctx).await })
        };
        settle().await;
        assert_eq!(wanted(&state), Wanted { jpeg: true, h264: true });
        assert!(state.ws.video.offer(bytes::Bytes::from_static(b"\xff\xd8")));
        // The JPEG slot is busy until the JPEG viewer takes it; H.264 is not
        // held back by it.
        let busy = wanted(&state);
        assert!(busy.h264);
        shutdown.cancel();
        task.await.unwrap();
        jpeg_task.await.unwrap();
        assert_eq!(state.ws.video_viewer_count(), 0);
    }

    #[test]
    fn an_idr_is_due_first_and_after_the_interval() {
        let now = Instant::now();
        assert!(idr_due(None, now));
        assert!(!idr_due(Some(now), now + IDR_INTERVAL / 2));
        assert!(idr_due(Some(now), now + IDR_INTERVAL));
    }

    /// The whole path: rows from the engine reach an H.264 viewer as `CV01`
    /// messages starting with a keyframe, a second viewer forces an IDR,
    /// a size change reopens the encoder, and the JPEG mailbox is not used
    /// when nobody watches JPEG.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn relay_streams_h264_to_h264_viewers() {
        let state = AppState::new();
        let log = with_fake_h264(&state);
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        let mut viewers = Vec::new();
        let connect = |viewers: &mut Vec<_>| {
            let (socket, sent, tx) = FakeSocket::new();
            let (hub, ctx) = (state.ws.video_h264.clone(), ctx.clone());
            let task = tokio::spawn(async move { hub.serve(socket, &ctx).await });
            viewers.push((sent, tx, task));
        };
        connect(&mut viewers);
        wait_until(|| state.ws.video_h264.viewer_count() == 1).await;

        let relay = PreviewRelay::start(&state, vec!["20000001".to_owned()]).unwrap();
        let pool = LanePool::new(Arena::with_spec(&ArenaSpec::fixed(64 * 48, 4)).unwrap());
        let frames_of = |sent: &Arc<crate::ws::test_support::SocketLog>| binaries(&sent.sent.lock());
        for n in 0..3 {
            relay.on_row(&row(&pool, 64, 48, 10 + n));
            let want = usize::from(n) + 1;
            wait_until(|| frames_of(&viewers[0].0).len() == want).await;
        }
        let first = frames_of(&viewers[0].0);
        let headers: Vec<cv01::Header> = first.iter().map(|m| cv01::Header::parse(m).unwrap().0).collect();
        assert_eq!(headers[0].flags, cv01::FLAG_KEYFRAME | cv01::FLAG_CONFIG);
        assert_eq!(headers[0].codec, cv01::CODEC_H264);
        assert_eq!((headers[0].stream_index, headers[0].stream_count), (0, 1));
        assert!(!headers[1].is_keyframe() && !headers[2].is_keyframe());
        assert!(headers.iter().all(|h| (h.width, h.height) == (headers[0].width, headers[0].height)));
        assert!(headers[0].width.is_multiple_of(2) && headers[0].height.is_multiple_of(2));
        assert!(headers.windows(2).all(|w| w[0].pts_us <= w[1].pts_us));
        assert_eq!(cv01::Header::parse(&first[1]).unwrap().1, P);
        // The connection asked for an IDR; the first frame consumed it.
        assert!(log.forced.lock()[0]);
        assert!(state.ws.video.is_empty(), "no JPEG viewer: no JPEG rendered");

        // A second viewer: the next frame is a forced IDR, which both get;
        // the newcomer never sees a P-frame first.
        connect(&mut viewers);
        wait_until(|| state.ws.video_h264.viewer_count() == 2).await;
        relay.on_row(&row(&pool, 64, 48, 50));
        wait_until(|| frames_of(&viewers[1].0).len() == 1).await;
        wait_until(|| frames_of(&viewers[0].0).len() == 4).await;
        assert!(cv01::Header::parse(&frames_of(&viewers[1].0)[0]).unwrap().0.is_keyframe());
        assert!(cv01::Header::parse(&frames_of(&viewers[0].0)[3]).unwrap().0.is_keyframe());
        assert_eq!(log.forced.lock().as_slice(), [true, false, false, true]);

        // Another aspect ratio (the composed size follows it): a new
        // encoder, starting with a keyframe.
        relay.on_row(&row(&pool, 64, 32, 60));
        wait_until(|| frames_of(&viewers[1].0).len() == 2).await;
        assert_eq!(log.opened.lock().len(), 2);
        let (resized, _) = cv01::Header::parse(&frames_of(&viewers[1].0)[1]).unwrap();
        assert!(resized.is_keyframe());
        assert_ne!((resized.width, resized.height), (headers[0].width, headers[0].height));

        relay.finish();
        shutdown.cancel();
        for (_, _, task) in viewers {
            task.await.unwrap();
        }
        assert_eq!(state.ws.video_h264.viewer_count(), 0);
    }

    /// Camera rows to a real socket with the real libx264: the default
    /// connection gets JPEGs, `?codec=h264` gets `CV01` access units that
    /// start with SPS + PPS + IDR.
    #[cfg(feature = "ffmpeg-nvenc")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn video_ws_streams_jpeg_and_libx264() {
        let state = AppState::new();
        state
            .ws
            .video_h264
            .set_factory(crate::preview_h264::default_factory(Some(Default::default())));
        let app = crate::app::with_contract_layers(super::router(), state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let connect = |query: &'static str| async move {
            let url = format!("ws://{addr}/api/v1/video_ws{query}");
            tokio_tungstenite::connect_async(url).await.unwrap().0
        };
        let mut jpeg = connect("").await;
        let mut h264 = connect("?codec=h264").await;
        wait_until(|| (state.ws.video.viewer_count(), state.ws.video_h264.viewer_count()) == (1, 1)).await;

        let relay = PreviewRelay::start(&state, vec!["20000001".to_owned()]).unwrap();
        let pool = LanePool::new(Arena::with_spec(&ArenaSpec::fixed(640 * 480, 4)).unwrap());
        let mut flags = Vec::new();
        for n in 0..3 {
            relay.on_row(&row(&pool, 640, 480, 40 * n));
            let Some(Ok(Message::Binary(frame))) = h264.next().await else {
                panic!("no H.264");
            };
            let (header, payload) = cv01::Header::parse(&frame).unwrap();
            assert!(payload.starts_with(&[0, 0, 0, 1]), "{:?}", &payload[..8]);
            assert_eq!(header.flags, cv01::annexb_flags(payload));
            flags.push(header.flags);
            if n == 0 {
                let types = cv01::annexb_nal_types(payload);
                assert!(types.starts_with(&[7, 8]) && types.contains(&5), "{types:?}");
            }
            let Some(Ok(Message::Binary(frame))) = jpeg.next().await else {
                panic!("no JPEG");
            };
            assert!(frame.starts_with(&[0xff, 0xd8]));
        }
        assert_eq!(flags[0], cv01::FLAG_KEYFRAME | cv01::FLAG_CONFIG);
        relay.finish();
        server.abort();
    }

    /// An encoder that cannot be opened switches H.264 off for new
    /// connections instead of failing every row.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn encoder_open_failure_disables_h264() {
        let state = AppState::new();
        let log = Arc::new(FakeLog {
            fail_open: true,
            ..FakeLog::default()
        });
        state
            .ws
            .video_h264
            .set_factory(Some(Arc::new(FakeFactory(Arc::clone(&log)))));
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        let (socket, _sent, _tx) = FakeSocket::new();
        let task = {
            let hub = state.ws.video_h264.clone();
            tokio::spawn(async move { hub.serve(socket, &ctx).await })
        };
        wait_until(|| state.ws.video_h264.viewer_count() == 1).await;
        let relay = PreviewRelay::start(&state, vec!["20000001".to_owned()]).unwrap();
        let pool = LanePool::new(Arena::with_spec(&ArenaSpec::fixed(64 * 48, 2)).unwrap());
        relay.on_row(&row(&pool, 64, 48, 1));
        wait_until(|| !state.ws.video_h264.available()).await;
        relay.finish();
        shutdown.cancel();
        task.await.unwrap();
    }

    /// Over a real socket: the default and `codec=jpeg` are Python's JPEG
    /// stream; `codec=h264` and `codec=auto` get `CV01` when an encoder is
    /// available and JPEG otherwise.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn video_ws_negotiates_the_codec() {
        let state = AppState::new();
        state.ws.video_h264.set_factory(None);
        let app = crate::app::with_contract_layers(super::router(), state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert_ne!(addr.port(), 8000);
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let connect = |query: &'static str| async move {
            let url = format!("ws://{addr}/api/v1/video_ws{query}");
            tokio_tungstenite::connect_async(url).await.unwrap().0
        };
        let expect_jpeg = |n: usize| {
            let state = state.clone();
            async move { wait_until(|| state.ws.video.viewer_count() == n).await }
        };

        // No encoder: everything is JPEG.
        let mut sockets = Vec::new();
        for (n, query) in ["", "?codec=jpeg", "?codec=h264", "?codec=auto", "?codec=vp9"].iter().enumerate() {
            sockets.push(connect(query).await);
            expect_jpeg(n + 1).await;
        }
        assert_eq!(state.ws.video_h264.viewer_count(), 0);
        assert!(state.ws.video.offer(bytes::Bytes::from_static(b"\xff\xd8jpeg")));
        for socket in &mut sockets {
            let Some(Ok(Message::Binary(frame))) = socket.next().await else {
                panic!("no JPEG");
            };
            assert_eq!(frame, b"\xff\xd8jpeg");
        }

        // With an encoder: h264 and auto are H.264, the rest stays JPEG.
        with_fake_h264(&state);
        let mut h264 = vec![connect("?codec=h264").await, connect("?x=1&codec=AUTO").await];
        wait_until(|| state.ws.video_h264.viewer_count() == 2).await;
        let mut plain = connect("").await;
        expect_jpeg(6).await;
        assert!(state.ws.video_h264.take_idr_request(), "a new H.264 viewer asks for an IDR");
        let message = cv01::h264_message(&[SPS_PPS, IDR].concat(), true, 64, 48, 0);
        state.ws.video_h264.publish(bytes::Bytes::from(message.clone()), true);
        for socket in &mut h264 {
            let Some(Ok(Message::Binary(frame))) = socket.next().await else {
                panic!("no H.264");
            };
            assert_eq!(frame, message);
        }
        assert!(state.ws.video.offer(bytes::Bytes::from_static(b"\xff\xd8two")));
        let Some(Ok(Message::Binary(frame))) = plain.next().await else {
            panic!("no JPEG");
        };
        assert_eq!(frame, b"\xff\xd8two");
        drop((sockets, h264, plain));
        wait_until(|| state.ws.video_viewer_count() == 0).await;
        server.abort();
    }

    replay_tests!(
        contract_static,
        session_routes,
        recordings_routes,
        status_disk,
        upload_image,
        dj_errors,
        dv10_dj_reads_slow,
        dv10_process_session_slow,
    );
}
