//! WebSocket hubs: `/ws` (status and progress), `/ws/diagnostics` (envelopes)
//! and the `/video_ws` preview mailbox (plan §4.2 rule 7, §4.6 step 2, §7.10
//! "WebSocket keepalive", Appendix B).
//!
//! # Ordering
//!
//! A [`Hub`] is Python's `ConnectionManager`/`DiagnosticsManager`. Publishing
//! appends the frame to every connection's own **unbounded** queue while
//! holding the hub's registry lock, so
//!
//! * producers on any thread never block on a client (only on that short
//!   lock),
//! * all connections observe one total order, the order of publication
//!   (`Recording → progress… → Idle` cannot be reordered), and
//! * a slow or silent client delays nobody else: each connection is drained
//!   by its own task, which is also what Python's per-connection
//!   `asyncio.Lock` achieved (one writer per socket).
//!
//! # Connection lifetime
//!
//! [`Hub::serve`] runs one connection until the peer closes, a send fails,
//! the keepalive times out (close code 1011) or the server shuts down (close
//! code 1001). Client messages are read and ignored. As in Python, a
//! connection whose send failed is unregistered; and a frame that cannot be
//! serialized (a lone surrogate) unregisters **every** connection of the hub
//! without closing the sockets (`_send_one` returns `False` for all of them).
//!
//! # Keepalive
//!
//! uvicorn's `websockets` backend pings every 20 s and closes a connection
//! whose pong does not arrive within 20 s. [`Keepalive`] reproduces that loop
//! (`sleep(interval)`, ping, wait for the pong up to `timeout`). Time comes
//! from a [`Sleeper`], so tests drive it with [`ManualSleeper`].
//!
//! # Preview (DV6)
//!
//! [`PreviewMailbox`] is Python's single-slot `preview_queue`: the renderer
//! fills it only when it is empty (`fa:1887`). Unlike Python, where several
//! viewers split the frames, every `/video_ws` client receives each frame.
//!
//! # H.264 preview (DV29)
//!
//! [`H264Hub`] serves `/video_ws?codec=h264|auto` when an encoder is
//! available ([`crate::preview_h264`]): `CV01`-framed access units to every
//! viewer through a bounded per-viewer queue, a new or overflowing viewer
//! waiting for the next keyframe and asking the renderer for an IDR.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::async_trait;
use axum::body::Bytes;
use axum::extract::ws::{CloseFrame, Message, WebSocket};
use parking_lot::Mutex;
use pycompat::pyjson::PyValue;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::preview_h264::H264EncoderFactory;
use crate::wire::{self, Profile};

/// Close code sent when the server shuts down ("going away").
pub const CLOSE_GOING_AWAY: u16 = 1001;
/// Close code sent when a keepalive ping is not answered ("internal error",
/// the code the `websockets` library uses).
pub const CLOSE_KEEPALIVE_TIMEOUT: u16 = 1011;

// ---------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------

/// A future that completes after a delay.
pub type Sleep = Pin<Box<dyn Future<Output = ()> + Send>>;

/// The source of delays for keepalive and send timeouts.
pub trait Sleeper: Send + Sync + 'static {
    /// A future that completes `duration` from now.
    fn sleep(&self, duration: Duration) -> Sleep;
}

/// Real time (`tokio::time`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TokioSleeper;

impl Sleeper for TokioSleeper {
    fn sleep(&self, duration: Duration) -> Sleep {
        Box::pin(tokio::time::sleep(duration))
    }
}

/// Virtual time for tests: a sleep completes only when [`ManualSleeper::advance`]
/// moves the clock past its deadline.
#[derive(Debug, Default)]
pub struct ManualSleeper {
    inner: Mutex<ManualInner>,
}

#[derive(Debug, Default)]
struct ManualInner {
    now: Duration,
    sleepers: Vec<(Duration, tokio::sync::oneshot::Sender<()>)>,
}

impl ManualSleeper {
    /// A clock at time zero.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Virtual time elapsed so far.
    pub fn now(&self) -> Duration {
        self.inner.lock().now
    }

    /// Number of sleeps that have not completed yet.
    pub fn pending(&self) -> usize {
        let mut inner = self.inner.lock();
        inner.sleepers.retain(|(_, tx)| !tx.is_closed());
        inner.sleepers.len()
    }

    /// Move the clock forward and complete every sleep that is due, earliest
    /// first.
    pub fn advance(&self, by: Duration) {
        let due: Vec<_> = {
            let mut inner = self.inner.lock();
            inner.now += by;
            let now = inner.now;
            let (mut due, keep): (Vec<_>, Vec<_>) =
                inner.sleepers.drain(..).partition(|(at, _)| *at <= now);
            inner.sleepers = keep;
            due.sort_by_key(|(at, _)| *at);
            due
        };
        for (_, tx) in due {
            let _ = tx.send(());
        }
    }
}

impl Sleeper for ManualSleeper {
    fn sleep(&self, duration: Duration) -> Sleep {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let mut inner = self.inner.lock();
        let at = inner.now + duration;
        inner.sleepers.push((at, tx));
        Box::pin(async move {
            // A dropped sender (the clock itself was dropped) never fires.
            if rx.await.is_err() {
                std::future::pending::<()>().await;
            }
        })
    }
}

/// Keepalive settings (uvicorn `ws_ping_interval` / `ws_ping_timeout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Keepalive {
    /// Delay before each ping, counted from the previous pong (or from the
    /// accept).
    pub interval: Duration,
    /// How long a pong may take; also the bound on a single send.
    pub timeout: Duration,
}

impl Default for Keepalive {
    /// 20 s / 20 s (plan §7.10).
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(20),
            timeout: Duration::from_secs(20),
        }
    }
}

// ---------------------------------------------------------------------------
// Sockets
// ---------------------------------------------------------------------------

/// A frame the server sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outgoing {
    /// A text frame (JSON).
    Text(Arc<str>),
    /// A binary frame (a preview JPEG).
    Binary(Bytes),
    /// A keepalive ping.
    Ping(Vec<u8>),
    /// A close frame with a code.
    Close(u16),
}

/// A frame the server received. Payloads other than a pong's are ignored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Incoming {
    /// A text or binary message, or a ping (answered by the transport).
    Ignored,
    /// A pong with its payload.
    Pong(Vec<u8>),
    /// A close frame.
    Close,
}

/// The peer is gone or the transport failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocketClosed;

/// The transport of one connection. Implemented for axum's [`WebSocket`];
/// tests implement it with scripted fakes.
#[async_trait]
pub trait WsSocket: Send {
    /// Send one frame.
    async fn send(&mut self, frame: Outgoing) -> Result<(), SocketClosed>;
    /// The next frame; `None` when the connection is closed. Must be
    /// cancel-safe.
    async fn recv(&mut self) -> Option<Incoming>;
}

#[async_trait]
impl WsSocket for WebSocket {
    async fn send(&mut self, frame: Outgoing) -> Result<(), SocketClosed> {
        let message = match frame {
            Outgoing::Text(text) => Message::Text(text.to_string()),
            Outgoing::Binary(bytes) => Message::Binary(bytes.to_vec()),
            Outgoing::Ping(payload) => Message::Ping(payload),
            Outgoing::Close(code) => Message::Close(Some(CloseFrame {
                code,
                reason: "".into(),
            })),
        };
        WebSocket::send(self, message)
            .await
            .map_err(|_| SocketClosed)
    }

    async fn recv(&mut self) -> Option<Incoming> {
        match WebSocket::recv(self).await {
            Some(Ok(Message::Pong(payload))) => Some(Incoming::Pong(payload)),
            Some(Ok(Message::Close(_))) => Some(Incoming::Close),
            Some(Ok(_)) => Some(Incoming::Ignored),
            Some(Err(_)) | None => None,
        }
    }
}

/// Why a connection ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseReason {
    /// The peer closed, or the transport reported end of stream.
    PeerClosed,
    /// A send failed or did not complete within the keepalive timeout.
    SendFailed,
    /// No pong within the timeout; a 1011 close frame was sent.
    KeepaliveTimeout,
    /// The server is shutting down; a 1001 close frame was sent.
    Shutdown,
}

/// What a connection needs besides its socket.
#[derive(Clone)]
pub struct ConnContext {
    /// Keepalive settings.
    pub keepalive: Keepalive,
    /// The time source.
    pub sleeper: Arc<dyn Sleeper>,
    /// Cancelled at shutdown.
    pub shutdown: CancellationToken,
}

impl std::fmt::Debug for ConnContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConnContext")
            .field("keepalive", &self.keepalive)
            .finish_non_exhaustive()
    }
}

impl ConnContext {
    /// Real time, the given keepalive and shutdown token.
    pub fn new(keepalive: Keepalive, shutdown: CancellationToken) -> Self {
        Self {
            keepalive,
            sleeper: Arc::new(TokioSleeper),
            shutdown,
        }
    }
}

/// Send with the keepalive timeout as a bound, so a peer that stopped reading
/// cannot hold the connection task forever.
async fn send_bounded<S: WsSocket>(
    socket: &mut S,
    frame: Outgoing,
    ctx: &ConnContext,
) -> Result<(), SocketClosed> {
    let timeout = ctx.sleeper.sleep(ctx.keepalive.timeout);
    tokio::select! {
        result = socket.send(frame) => result,
        () = timeout => Err(SocketClosed),
    }
}

/// The source of the frames one connection sends.
#[async_trait]
trait Feed: Send {
    /// The next frame; `None` when there will be no more. Must be
    /// cancel-safe.
    async fn next(&mut self) -> Option<Outgoing>;
}

/// Run one connection: forward `feed` to the socket, ignore client messages,
/// keep the connection alive, and close it at shutdown.
///
/// When the feed ends the connection stays open and idle (see the module
/// docs: an unregistered connection is not closed).
async fn run_connection<S: WsSocket, F: Feed>(
    socket: &mut S,
    feed: &mut F,
    ctx: &ConnContext,
) -> CloseReason {
    let mut ping_seq: u32 = 0;
    // `None` while waiting to send the next ping; the payload while waiting
    // for its pong.
    let mut awaiting_pong: Option<Vec<u8>> = None;
    let mut timer = ctx.sleeper.sleep(ctx.keepalive.interval);
    let mut feed_open = true;
    loop {
        tokio::select! {
            biased;
            () = ctx.shutdown.cancelled() => {
                let _ = send_bounded(socket, Outgoing::Close(CLOSE_GOING_AWAY), ctx).await;
                return CloseReason::Shutdown;
            }
            incoming = socket.recv() => match incoming {
                None | Some(Incoming::Close) => return CloseReason::PeerClosed,
                Some(Incoming::Pong(payload)) => {
                    if awaiting_pong.as_deref() == Some(payload.as_slice()) {
                        awaiting_pong = None;
                        timer = ctx.sleeper.sleep(ctx.keepalive.interval);
                    }
                }
                Some(Incoming::Ignored) => {}
            },
            () = &mut timer => {
                if awaiting_pong.is_some() {
                    let _ = send_bounded(socket, Outgoing::Close(CLOSE_KEEPALIVE_TIMEOUT), ctx).await;
                    return CloseReason::KeepaliveTimeout;
                }
                ping_seq = ping_seq.wrapping_add(1);
                let payload = ping_seq.to_be_bytes().to_vec();
                // Arm the pong timer before sending: a peer that does not
                // read must still be reaped `timeout` after the ping was due.
                timer = ctx.sleeper.sleep(ctx.keepalive.timeout);
                awaiting_pong = Some(payload.clone());
                let send = socket.send(Outgoing::Ping(payload));
                tokio::select! {
                    result = send => if result.is_err() { return CloseReason::SendFailed },
                    () = &mut timer => {
                        return CloseReason::KeepaliveTimeout;
                    }
                }
            }
            frame = feed.next(), if feed_open => match frame {
                Some(frame) => {
                    if send_bounded(socket, frame, ctx).await.is_err() {
                        return CloseReason::SendFailed;
                    }
                }
                None => feed_open = false,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Text hubs
// ---------------------------------------------------------------------------

type ConnId = u64;

#[derive(Debug)]
struct HubInner {
    name: &'static str,
    next_id: AtomicU64,
    connections: Mutex<Vec<(ConnId, mpsc::UnboundedSender<Arc<str>>)>>,
}

/// A fan-out of JSON text frames to every connected client, in publication
/// order. Cheap to clone; clones share the registry.
#[derive(Debug, Clone)]
pub struct Hub {
    inner: Arc<HubInner>,
}

/// One registered connection: its queue of frames. Dropping it unregisters
/// the connection (`manager.disconnect`, idempotent).
#[derive(Debug)]
pub struct Registration {
    hub: Hub,
    id: ConnId,
    rx: mpsc::UnboundedReceiver<Arc<str>>,
}

impl Registration {
    /// The next frame, or `None` once the hub dropped this connection.
    pub async fn next(&mut self) -> Option<Arc<str>> {
        self.rx.recv().await
    }

    /// Every frame queued so far (for tests and synchronous callers).
    pub fn drain(&mut self) -> Vec<String> {
        std::iter::from_fn(|| self.rx.try_recv().ok())
            .map(|frame| frame.to_string())
            .collect()
    }

    /// `manager.disconnect(websocket)`: unregister now. Idempotent.
    pub fn disconnect(&self) {
        self.hub.unregister(self.id);
    }

    /// `true` while the hub still delivers to this connection.
    pub fn is_registered(&self) -> bool {
        self.hub
            .inner
            .connections
            .lock()
            .iter()
            .any(|(id, _)| *id == self.id)
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.hub.unregister(self.id);
    }
}

impl Hub {
    /// An empty hub. `name` appears in log lines.
    pub fn new(name: &'static str) -> Self {
        Self {
            inner: Arc::new(HubInner {
                name,
                next_id: AtomicU64::new(1),
                connections: Mutex::new(Vec::new()),
            }),
        }
    }

    /// `manager.connect(websocket)`: register a connection. Frames published
    /// from now on are queued for it.
    pub fn register(&self) -> Registration {
        self.register_with(None)
    }

    /// [`Hub::register`] with `initial` queued ahead of every frame
    /// published after the registration (capture-system#148: `/ws` greets a
    /// new client with the current status).
    pub fn register_with(&self, initial: Option<Arc<str>>) -> Registration {
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(initial) = initial {
            // The receiver is alive: cannot fail.
            let _ = tx.send(initial);
        }
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        self.inner.connections.lock().push((id, tx));
        tracing::debug!(hub = self.inner.name, id, "websocket connected");
        Registration {
            hub: self.clone(),
            id,
            rx,
        }
    }

    fn unregister(&self, id: ConnId) {
        let mut connections = self.inner.connections.lock();
        let before = connections.len();
        connections.retain(|(other, _)| *other != id);
        if connections.len() != before {
            tracing::debug!(hub = self.inner.name, id, "websocket disconnected");
        }
    }

    /// `len(manager.active_connections)`.
    pub fn connection_count(&self) -> usize {
        self.inner.connections.lock().len()
    }

    /// `manager.broadcast(message)`: serialize once in the WS profile and
    /// queue the frame for every connection. With no connections this is a
    /// no-op. Callable from any thread; never blocks on a client.
    pub fn publish_json(&self, message: &PyValue) {
        match wire::dumps(message, Profile::Ws) {
            Ok(text) => self.publish_text(text),
            Err(error) => {
                // Python: send_json raises for every connection, and
                // broadcast() then drops them all from the manager.
                let mut connections = self.inner.connections.lock();
                tracing::warn!(
                    hub = self.inner.name,
                    dropped = connections.len(),
                    "WS send failed, dropping connection: {error}"
                );
                connections.clear();
            }
        }
    }

    /// Queue an already-serialized text frame for every connection.
    pub fn publish_text(&self, text: impl Into<Arc<str>>) {
        let text: Arc<str> = text.into();
        let mut connections = self.inner.connections.lock();
        // A closed queue belongs to a connection task that has ended.
        connections.retain(|(_, tx)| tx.send(Arc::clone(&text)).is_ok());
    }

    /// Serve one accepted connection until it ends; see the module docs.
    pub async fn serve<S: WsSocket>(&self, socket: S, ctx: &ConnContext) -> CloseReason {
        self.serve_registered(self.register(), socket, ctx).await
    }

    /// [`Hub::serve`] for a connection registered by the caller (e.g. with
    /// [`Hub::register_with`]).
    pub async fn serve_registered<S: WsSocket>(
        &self,
        mut registration: Registration,
        mut socket: S,
        ctx: &ConnContext,
    ) -> CloseReason {
        let reason = run_connection(&mut socket, &mut HubFeed(&mut registration.rx), ctx).await;
        if reason == CloseReason::SendFailed {
            tracing::warn!(hub = self.inner.name, "WS send failed, dropping connection");
        }
        drop(registration);
        reason
    }
}

struct HubFeed<'a>(&'a mut mpsc::UnboundedReceiver<Arc<str>>);

#[async_trait]
impl Feed for HubFeed<'_> {
    async fn next(&mut self) -> Option<Outgoing> {
        // `recv` on an unbounded receiver is cancel-safe.
        self.0.recv().await.map(Outgoing::Text)
    }
}

// ---------------------------------------------------------------------------
// Preview
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct MailboxInner {
    /// `true` from `offer` until a connection picks the frame up
    /// (`preview_queue.empty()` is `false`).
    full: AtomicBool,
    seq: AtomicU64,
    latest: watch::Sender<Option<(u64, Bytes)>>,
}

/// The single-slot preview mailbox behind `/video_ws`. Cheap to clone.
#[derive(Debug, Clone)]
pub struct PreviewMailbox {
    inner: Arc<MailboxInner>,
}

impl Default for PreviewMailbox {
    fn default() -> Self {
        Self::new()
    }
}

impl PreviewMailbox {
    /// An empty mailbox.
    pub fn new() -> Self {
        let (latest, _) = watch::channel(None);
        Self {
            inner: Arc::new(MailboxInner {
                full: AtomicBool::new(false),
                seq: AtomicU64::new(0),
                latest,
            }),
        }
    }

    /// `preview_queue.empty()`: the renderer skips its work unless this is
    /// `true` (`fa:1887`).
    pub fn is_empty(&self) -> bool {
        !self.inner.full.load(Ordering::SeqCst)
    }

    /// Put a rendered JPEG into the slot if it is empty. Returns `false`
    /// (and drops the frame) if the previous frame has not been picked up.
    pub fn offer(&self, jpeg: Bytes) -> bool {
        if self.inner.full.swap(true, Ordering::SeqCst) {
            return false;
        }
        let seq = self.inner.seq.fetch_add(1, Ordering::SeqCst) + 1;
        self.inner.latest.send_replace(Some((seq, jpeg)));
        true
    }

    /// Number of `/video_ws` connections being served. The engine bridge
    /// gates preview work on it (`preview_active`).
    pub fn viewer_count(&self) -> usize {
        self.inner.latest.receiver_count()
    }

    /// Serve one `/video_ws` connection: every frame offered while it is
    /// connected, plus a frame already waiting in the slot.
    pub async fn serve<S: WsSocket>(&self, mut socket: S, ctx: &ConnContext) -> CloseReason {
        let rx = self.inner.latest.subscribe();
        // A frame that was waiting when this viewer connected is delivered
        // first, as Python's queue would.
        let last_seen = if self.is_empty() {
            rx.borrow().as_ref().map_or(0, |(seq, _)| *seq)
        } else {
            0
        };
        let mut feed = VideoFeed {
            inner: Arc::clone(&self.inner),
            rx,
            last_seen,
        };
        run_connection(&mut socket, &mut feed, ctx).await
    }
}

struct VideoFeed {
    inner: Arc<MailboxInner>,
    rx: watch::Receiver<Option<(u64, Bytes)>>,
    last_seen: u64,
}

#[async_trait]
impl Feed for VideoFeed {
    async fn next(&mut self) -> Option<Outgoing> {
        loop {
            let fresh = self
                .rx
                .borrow_and_update()
                .as_ref()
                .filter(|(seq, _)| *seq > self.last_seen)
                .cloned();
            if let Some((seq, jpeg)) = fresh {
                self.last_seen = seq;
                self.inner.full.store(false, Ordering::SeqCst);
                return Some(Outgoing::Binary(jpeg));
            }
            // `changed` is cancel-safe.
            if self.rx.changed().await.is_err() {
                return None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// H.264 preview (DV29)
// ---------------------------------------------------------------------------

/// Messages an H.264 viewer may have queued before it is considered too
/// slow; it then skips to the next keyframe.
pub const H264_QUEUE_LEN: usize = 16;

#[derive(Debug)]
struct H264Viewer {
    tx: mpsc::Sender<Bytes>,
    /// Drop everything until the next keyframe (a new viewer, or one whose
    /// queue overflowed: a P-frame without its predecessors is useless).
    needs_key: bool,
}

struct H264Inner {
    next_id: AtomicU64,
    viewers: Mutex<Vec<(ConnId, H264Viewer)>>,
    /// Set when a viewer needs a keyframe; the renderer forces an IDR.
    idr: AtomicBool,
    factory: parking_lot::RwLock<Option<Arc<dyn H264EncoderFactory>>>,
}

/// The `/video_ws?codec=h264|auto` viewers (DV29). Unlike the JPEG mailbox
/// every viewer receives every access unit, in order, through its own
/// bounded queue: H.264 frames depend on their predecessors, so nothing is
/// coalesced. A viewer starts at a keyframe (its connection asks the
/// renderer for an IDR) and, if its queue overflows, drops frames until the
/// next keyframe and asks for one again. Cheap to clone.
#[derive(Clone)]
pub struct H264Hub {
    inner: Arc<H264Inner>,
}

impl std::fmt::Debug for H264Hub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H264Hub")
            .field("viewers", &self.viewer_count())
            .field("available", &self.available())
            .finish_non_exhaustive()
    }
}

impl Default for H264Hub {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Hub {
    /// No viewers and no encoder (H.264 unavailable).
    pub fn new() -> Self {
        Self {
            inner: Arc::new(H264Inner {
                next_id: AtomicU64::new(1),
                viewers: Mutex::new(Vec::new()),
                idr: AtomicBool::new(false),
                factory: parking_lot::RwLock::new(None),
            }),
        }
    }

    /// Install (or remove) the encoder factory. Without one every
    /// connection is served JPEG.
    pub fn set_factory(&self, factory: Option<Arc<dyn H264EncoderFactory>>) {
        *self.inner.factory.write() = factory;
    }

    /// The encoder factory, if H.264 is available.
    pub fn factory(&self) -> Option<Arc<dyn H264EncoderFactory>> {
        self.inner.factory.read().clone()
    }

    /// `true` if new connections can be served H.264.
    pub fn available(&self) -> bool {
        self.inner.factory.read().is_some()
    }

    /// Number of H.264 viewers connected.
    pub fn viewer_count(&self) -> usize {
        self.inner.viewers.lock().len()
    }

    /// Ask the renderer for an IDR.
    pub fn request_idr(&self) {
        self.inner.idr.store(true, Ordering::SeqCst);
    }

    /// The renderer's side of [`H264Hub::request_idr`]: `true` once per
    /// request.
    pub fn take_idr_request(&self) -> bool {
        self.inner.idr.swap(false, Ordering::SeqCst)
    }

    /// Deliver one `CV01` message to every viewer. Never blocks.
    pub fn publish(&self, message: Bytes, keyframe: bool) {
        let mut want_idr = false;
        self.inner.viewers.lock().retain_mut(|(_, viewer)| {
            if viewer.needs_key && !keyframe {
                return !viewer.tx.is_closed();
            }
            match viewer.tx.try_send(message.clone()) {
                Ok(()) => {
                    viewer.needs_key = false;
                    true
                }
                Err(mpsc::error::TrySendError::Full(_)) => {
                    viewer.needs_key = true;
                    want_idr = true;
                    true
                }
                Err(mpsc::error::TrySendError::Closed(_)) => false,
            }
        });
        if want_idr {
            self.request_idr();
        }
    }

    fn register(&self) -> H264Registration {
        let (tx, rx) = mpsc::channel(H264_QUEUE_LEN);
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        self.inner.viewers.lock().push((
            id,
            H264Viewer {
                tx,
                needs_key: true,
            },
        ));
        self.request_idr();
        H264Registration {
            hub: self.clone(),
            id,
            rx,
        }
    }

    /// Serve one H.264 viewer until it disconnects or the server shuts down.
    pub async fn serve<S: WsSocket>(&self, mut socket: S, ctx: &ConnContext) -> CloseReason {
        let mut feed = self.register();
        run_connection(&mut socket, &mut feed, ctx).await
    }
}

/// One registered H.264 viewer; dropping it unregisters the viewer.
struct H264Registration {
    hub: H264Hub,
    id: ConnId,
    rx: mpsc::Receiver<Bytes>,
}

impl Drop for H264Registration {
    fn drop(&mut self) {
        self.hub
            .inner
            .viewers
            .lock()
            .retain(|(id, _)| *id != self.id);
    }
}

#[async_trait]
impl Feed for H264Registration {
    async fn next(&mut self) -> Option<Outgoing> {
        self.rx.recv().await.map(Outgoing::Binary)
    }
}

/// The three WebSocket endpoints' shared state.
#[derive(Debug, Clone)]
pub struct Hubs {
    /// `/api/v1/ws`: `{"status": s}` and `{"status": s, "progress": p}`.
    pub status: Hub,
    /// `/api/v1/ws/diagnostics`: envelopes (Appendix C).
    pub diagnostics: Hub,
    /// `/api/v1/video_ws`: preview JPEGs.
    pub video: PreviewMailbox,
    /// `/api/v1/video_ws?codec=h264|auto`: H.264 preview viewers (DV29).
    pub video_h264: H264Hub,
    /// Keepalive settings for every endpoint.
    pub keepalive: Keepalive,
}

impl Hubs {
    /// Empty hubs with the given keepalive settings.
    pub fn new(keepalive: Keepalive) -> Self {
        Self {
            status: Hub::new("ws"),
            diagnostics: Hub::new("ws/diagnostics"),
            video: PreviewMailbox::new(),
            video_h264: H264Hub::new(),
            keepalive,
        }
    }

    /// The same hubs with the H.264 preview encoder factory installed
    /// (`None`: H.264 unavailable, every viewer gets JPEG).
    #[must_use]
    pub fn with_h264_factory(self, factory: Option<Arc<dyn H264EncoderFactory>>) -> Self {
        self.video_h264.set_factory(factory);
        self
    }

    /// Number of `/video_ws` connections of either format.
    pub fn video_viewer_count(&self) -> usize {
        self.video.viewer_count() + self.video_h264.viewer_count()
    }

    /// The connection context for real sockets.
    pub fn context(&self, shutdown: &CancellationToken) -> ConnContext {
        ConnContext::new(self.keepalive, shutdown.clone())
    }
}

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

/// The three WebSocket handlers. The route module registers them at
/// `/api/v1/ws`, `/api/v1/ws/diagnostics` and `/api/v1/video_ws`; each
/// accepts the handshake (no subprotocol) and serves the connection until it
/// ends.
pub mod endpoints {
    use axum::extract::ws::WebSocketUpgrade;
    use axum::extract::{RawQuery, State};
    use axum::response::Response;

    use crate::preview_h264::{self, VideoCodec};
    use crate::state::AppState;

    /// `websocket_endpoint` (`fa:1791`): status and progress.
    pub async fn status(upgrade: WebSocketUpgrade, State(state): State<AppState>) -> Response {
        upgrade.on_upgrade(move |socket| async move {
            let ctx = state.ws.context(&state.shutdown);
            // capture-system#148: the current status first, so a client that
            // (re)connects after a transition is not left on a stale badge.
            let registration = state.register_status_client();
            let reason = state.ws.status.serve_registered(registration, socket, &ctx).await;
            tracing::info!("Websocket disconnected: {reason:?}");
        })
    }

    /// `diagnostics_websocket_endpoint` (`fa:1825`): diagnostic envelopes.
    pub async fn diagnostics(upgrade: WebSocketUpgrade, State(state): State<AppState>) -> Response {
        upgrade.on_upgrade(move |socket| async move {
            let ctx = state.ws.context(&state.shutdown);
            let reason = state.ws.diagnostics.serve(socket, &ctx).await;
            tracing::info!("Diagnostics websocket disconnected: {reason:?}");
        })
    }

    /// `video_websocket_endpoint` (`fa:1987`): preview JPEGs, or with
    /// `?codec=h264|auto` the H.264 preview when it is available (DV29).
    pub async fn video(
        upgrade: WebSocketUpgrade,
        State(state): State<AppState>,
        RawQuery(query): RawQuery,
    ) -> Response {
        let requested = preview_h264::codec_param(query.as_deref());
        let codec = preview_h264::negotiate(requested.as_deref(), state.ws.video_h264.available());
        upgrade.on_upgrade(move |socket| async move {
            tracing::info!("Video Websocket connected");
            let ctx = state.ws.context(&state.shutdown);
            let reason = match codec {
                VideoCodec::Jpeg => state.ws.video.serve(socket, &ctx).await,
                VideoCodec::H264 => {
                    tracing::info!("Video websocket: H.264 preview");
                    state.ws.video_h264.serve(socket, &ctx).await
                }
            };
            tracing::info!("Video websocket exited: {reason:?}");
        })
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// What a [`FakeSocket`] saw, shared with the test.
    #[derive(Debug, Default)]
    pub struct SocketLog {
        pub sent: Mutex<Vec<Outgoing>>,
        pub in_flight: AtomicU64,
        pub max_in_flight: AtomicU64,
        pub order: Mutex<Vec<String>>,
    }

    impl SocketLog {
        pub fn texts(&self) -> Vec<String> {
            self.sent
                .lock()
                .iter()
                .filter_map(|f| match f {
                    Outgoing::Text(t) => Some(t.to_string()),
                    _ => None,
                })
                .collect()
        }

        pub fn closes(&self) -> Vec<u16> {
            self.sent
                .lock()
                .iter()
                .filter_map(|f| match f {
                    Outgoing::Close(code) => Some(*code),
                    _ => None,
                })
                .collect()
        }

        pub fn pings(&self) -> Vec<Vec<u8>> {
            self.sent
                .lock()
                .iter()
                .filter_map(|f| match f {
                    Outgoing::Ping(p) => Some(p.clone()),
                    _ => None,
                })
                .collect()
        }
    }

    /// The port of the Python tests' `FakeWebSocket`: records sends, can
    /// fail them, never produces input unless the test injects it.
    pub struct FakeSocket {
        pub log: Arc<SocketLog>,
        pub fail_sends: bool,
        /// Never complete a send (a peer whose TCP window is full).
        pub stall_sends: bool,
        /// Answer every ping with its pong.
        pub auto_pong: bool,
        pub incoming: mpsc::UnboundedReceiver<Incoming>,
        loopback: mpsc::UnboundedSender<Incoming>,
    }

    impl FakeSocket {
        pub fn new() -> (Self, Arc<SocketLog>, mpsc::UnboundedSender<Incoming>) {
            let (tx, rx) = mpsc::unbounded_channel();
            let log = Arc::new(SocketLog::default());
            let socket = Self {
                log: Arc::clone(&log),
                fail_sends: false,
                stall_sends: false,
                auto_pong: false,
                incoming: rx,
                loopback: tx.clone(),
            };
            (socket, log, tx)
        }
    }

    #[async_trait]
    impl WsSocket for FakeSocket {
        async fn send(&mut self, frame: Outgoing) -> Result<(), SocketClosed> {
            if self.fail_sends {
                return Err(SocketClosed);
            }
            if self.stall_sends {
                std::future::pending::<()>().await;
            }
            let label = match &frame {
                Outgoing::Text(t) => t.to_string(),
                other => format!("{other:?}"),
            };
            let now = self.log.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.log.max_in_flight.fetch_max(now, Ordering::SeqCst);
            self.log.order.lock().push(format!("start:{label}"));
            tokio::task::yield_now().await;
            self.log.order.lock().push(format!("end:{label}"));
            self.log.in_flight.fetch_sub(1, Ordering::SeqCst);
            if self.auto_pong {
                if let Outgoing::Ping(payload) = &frame {
                    let _ = self.loopback.send(Incoming::Pong(payload.clone()));
                }
            }
            self.log.sent.lock().push(frame);
            Ok(())
        }

        async fn recv(&mut self) -> Option<Incoming> {
            self.incoming.recv().await
        }
    }

    /// Let spawned tasks run until they are all parked.
    pub async fn settle() {
        for _ in 0..50 {
            tokio::task::yield_now().await;
        }
    }

    /// A context on virtual time.
    pub fn manual_ctx(
        keepalive: Keepalive,
    ) -> (ConnContext, Arc<ManualSleeper>, CancellationToken) {
        let sleeper = ManualSleeper::new();
        let shutdown = CancellationToken::new();
        let ctx = ConnContext {
            keepalive,
            sleeper: Arc::clone(&sleeper) as Arc<dyn Sleeper>,
            shutdown: shutdown.clone(),
        };
        (ctx, sleeper, shutdown)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::state::AppState;
    use acquisition_core::{StatusBus, StatusEvent};

    fn envelope(code: &str) -> PyValue {
        PyValue::dict([
            ("type", PyValue::str("x")),
            ("level", PyValue::str("ok")),
            ("code", PyValue::str(code)),
            ("message", PyValue::str("m")),
        ])
    }

    /// The cases shared by `test_main_ws_broadcast.py` and
    /// `test_diagnostics_manager.py`, run against each hub.
    mod manager {
        use super::*;

        pub async fn connect_accepts_and_registers(hub: &Hub) {
            assert_eq!(hub.connection_count(), 0);
            let registration = hub.register();
            assert_eq!(hub.connection_count(), 1);
            assert!(registration.is_registered());
        }

        pub async fn disconnect_unregisters_and_drops_lock(hub: &Hub) {
            let registration = hub.register();
            registration.disconnect();
            assert_eq!(hub.connection_count(), 0);
            assert!(!registration.is_registered());
            // Nothing is queued for a disconnected connection.
            let mut registration = registration;
            hub.publish_json(&envelope("A"));
            assert!(registration.drain().is_empty());
        }

        pub async fn disconnect_is_idempotent(hub: &Hub) {
            let registration = hub.register();
            let other = hub.register();
            registration.disconnect();
            registration.disconnect();
            drop(registration);
            assert_eq!(hub.connection_count(), 1);
            assert!(other.is_registered());
        }

        pub async fn broadcast_reaches_all_connections(hub: &Hub) {
            let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
            let mut logs = Vec::new();
            let mut tasks = Vec::new();
            for _ in 0..3 {
                let (socket, log, _tx) = FakeSocket::new();
                logs.push((log, _tx));
                let (hub, ctx) = (hub.clone(), ctx.clone());
                tasks.push(tokio::spawn(async move { hub.serve(socket, &ctx).await }));
            }
            settle().await;
            assert_eq!(hub.connection_count(), 3);
            hub.publish_json(&envelope("A"));
            hub.publish_json(&envelope("B"));
            settle().await;
            for (log, _) in &logs {
                assert_eq!(
                    log.texts(),
                    [
                        r#"{"type":"x","level":"ok","code":"A","message":"m"}"#,
                        r#"{"type":"x","level":"ok","code":"B","message":"m"}"#
                    ]
                );
            }
            shutdown.cancel();
            for task in tasks {
                assert_eq!(task.await.unwrap(), CloseReason::Shutdown);
            }
            assert_eq!(hub.connection_count(), 0);
        }

        pub async fn broadcast_with_no_connections_is_a_noop(hub: &Hub) {
            hub.publish_json(&envelope("A"));
            assert_eq!(hub.connection_count(), 0);
            // A connection that registers later does not see earlier frames.
            let mut late = hub.register();
            assert!(late.drain().is_empty());
        }

        pub async fn dead_connection_is_dropped(hub: &Hub) {
            let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
            let (mut dead, dead_log, _dead_tx) = FakeSocket::new();
            dead.fail_sends = true;
            let (alive, alive_log, _alive_tx) = FakeSocket::new();
            let dead_task = {
                let (hub, ctx) = (hub.clone(), ctx.clone());
                tokio::spawn(async move { hub.serve(dead, &ctx).await })
            };
            let alive_task = {
                let (hub, ctx) = (hub.clone(), ctx.clone());
                tokio::spawn(async move { hub.serve(alive, &ctx).await })
            };
            settle().await;
            assert_eq!(hub.connection_count(), 2);
            hub.publish_json(&envelope("A"));
            settle().await;
            assert_eq!(dead_task.await.unwrap(), CloseReason::SendFailed);
            assert_eq!(hub.connection_count(), 1, "the dead connection was dropped");
            assert!(dead_log.texts().is_empty());
            hub.publish_json(&envelope("B"));
            settle().await;
            assert_eq!(
                alive_log.texts().len(),
                2,
                "the healthy connection got both frames"
            );
            shutdown.cancel();
            alive_task.await.unwrap();
        }

        pub async fn per_connection_lock_serializes_concurrent_broadcasts(hub: &Hub) {
            let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
            let (socket, log, _tx) = FakeSocket::new();
            let task = {
                let (hub, ctx) = (hub.clone(), ctx.clone());
                tokio::spawn(async move { hub.serve(socket, &ctx).await })
            };
            settle().await;
            // Three broadcasts issued concurrently from three tasks.
            let mut publishers = Vec::new();
            for code in ["A", "B", "C"] {
                let hub = hub.clone();
                publishers.push(tokio::spawn(
                    async move { hub.publish_json(&envelope(code)) },
                ));
            }
            for p in publishers {
                p.await.unwrap();
            }
            settle().await;
            assert_eq!(
                log.max_in_flight.load(Ordering::SeqCst),
                1,
                "sends on one socket must not interleave"
            );
            let order = log.order.lock().clone();
            assert_eq!(order.len(), 6);
            for pair in order.chunks(2) {
                assert!(pair[0].starts_with("start:") && pair[1].starts_with("end:"));
                assert_eq!(pair[0]["start:".len()..], pair[1]["end:".len()..]);
            }
            shutdown.cancel();
            task.await.unwrap();
        }
    }

    macro_rules! manager_ports {
        ($module:ident, $hub:expr, [$($name:ident),+ $(,)?]) => {
            mod $module {
                use super::*;
                $(
                    #[tokio::test]
                    async fn $name() {
                        let hub: Hub = $hub;
                        manager::$name(&hub).await;
                    }
                )+
            }
        };
    }

    // tests/acquisition/test_main_ws_broadcast.py: TestConnectionManagerLifecycle
    // and TestConnectionManagerBroadcast (7 of its 11 functions).
    manager_ports!(
        main_ws_broadcast,
        AppState::new().ws.status,
        [
            connect_accepts_and_registers,
            disconnect_unregisters_and_drops_lock,
            disconnect_is_idempotent,
            broadcast_reaches_all_connections,
            broadcast_with_no_connections_is_a_noop,
            dead_connection_is_dropped,
            per_connection_lock_serializes_concurrent_broadcasts,
        ]
    );

    // tests/acquisition/test_diagnostics_manager.py: TestConnectionLifecycle
    // and TestBroadcast (7 of its 9 functions).
    manager_ports!(
        diagnostics_manager,
        AppState::new().ws.diagnostics,
        [
            connect_accepts_and_registers,
            disconnect_unregisters_and_drops_lock,
            disconnect_is_idempotent,
            broadcast_reaches_all_connections,
            broadcast_with_no_connections_is_a_noop,
            dead_connection_is_dropped,
            per_connection_lock_serializes_concurrent_broadcasts,
        ]
    );

    /// `test_main_ws_broadcast.py::TestReceiveStatusCrossThread` and
    /// `TestLifespanCapturesRunningLoop` (the remaining 4 of 11).
    mod main_ws_receive_status {
        use super::*;

        #[tokio::test]
        async fn status_callback_from_worker_thread_reaches_main_ws() {
            let state = AppState::new();
            let mut conn = state.ws.status.register();
            let bus = state.bus();
            std::thread::spawn(move || {
                bus.publish_status(StatusEvent {
                    status: "Recording".into(),
                    progress: None,
                });
            })
            .join()
            .unwrap();
            assert_eq!(
                conn.next().await.as_deref(),
                Some(r#"{"status":"Recording"}"#)
            );
            assert_eq!(state.recording_status(), "Recording");
        }

        #[tokio::test]
        async fn status_callback_from_loop_thread_reaches_main_ws() {
            let state = AppState::new();
            let mut conn = state.ws.status.register();
            state.bus().publish_status(StatusEvent {
                status: "Idle".into(),
                progress: None,
            });
            assert_eq!(conn.next().await.as_deref(), Some(r#"{"status":"Idle"}"#));
        }

        #[tokio::test]
        async fn progress_update_includes_progress_field() {
            let state = AppState::new();
            let mut conn = state.ws.status.register();
            state.bus().publish_status(StatusEvent {
                status: "Recording".into(),
                progress: Some(0.5),
            });
            assert_eq!(
                conn.next().await.as_deref(),
                Some(r#"{"status":"Recording","progress":0.5}"#)
            );
        }

        /// Python had to rebind the module-level `loop` to the running loop in
        /// the lifespan, or cross-thread callbacks were lost. The Rust bus
        /// needs no loop: one created before any runtime exists still reaches
        /// a connection served later inside one.
        #[test]
        fn lifespan_rebinds_loop_to_running_loop() {
            let state = AppState::new();
            let bus = state.bus();
            let mut conn = state.ws.status.register();
            bus.publish_status(StatusEvent {
                status: "Configuring".into(),
                progress: None,
            });
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let frame = runtime.block_on(async { conn.next().await });
            assert_eq!(frame.as_deref(), Some(r#"{"status":"Configuring"}"#));
        }
    }

    /// `test_diagnostics_manager.py::TestBroadcastEvent` (the remaining 2 of 9).
    mod diagnostics_broadcast_event {
        use super::*;

        fn check(frame: &str) {
            let env = pycompat::pyjson::loads(frame).unwrap();
            assert_eq!(
                env.get("type").and_then(PyValue::as_str),
                Some("health_report")
            );
            assert_eq!(env.get("level").and_then(PyValue::as_str), Some("error"));
            assert_eq!(
                env.get("code").and_then(PyValue::as_str),
                Some("dhcp_service_down")
            );
            assert_eq!(
                env.get("details"),
                Some(&PyValue::dict([("systemctl", PyValue::str("inactive"))]))
            );
            assert!(env
                .get("ts")
                .and_then(PyValue::as_str)
                .unwrap()
                .ends_with('Z'));
        }

        fn fire(state: &AppState) {
            state.broadcast_event(
                "health_report",
                "error",
                "dhcp_service_down",
                "The camera IP server is not running.",
                Some(PyValue::dict([("systemctl", PyValue::str("inactive"))])),
            );
        }

        #[tokio::test]
        async fn broadcast_event_from_loop_thread() {
            let state = AppState::new();
            let mut conn = state.ws.diagnostics.register();
            fire(&state);
            check(&conn.next().await.unwrap());
            assert!(conn.drain().is_empty(), "exactly one envelope");
        }

        #[tokio::test]
        async fn broadcast_event_from_non_asyncio_thread() {
            let state = AppState::new();
            let mut conn = state.ws.diagnostics.register();
            let s2 = state.clone();
            std::thread::spawn(move || fire(&s2)).join().unwrap();
            check(&conn.next().await.unwrap());
        }
    }

    /// Plan §4.2 rule 7: `/ws` order is preserved with producers on several
    /// threads, and `/recording_status` never disagrees with the last frame.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn order_is_preserved_with_producers_on_several_threads() {
        const THREADS: usize = 6;
        const PER_THREAD: usize = 400;
        let state = AppState::new();
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        let mut logs = Vec::new();
        let mut tasks = Vec::new();
        for _ in 0..3 {
            let (socket, log, tx) = FakeSocket::new();
            logs.push((log, tx));
            let (hub, ctx) = (state.ws.status.clone(), ctx.clone());
            tasks.push(tokio::spawn(async move { hub.serve(socket, &ctx).await }));
        }
        while state.ws.status.connection_count() < 3 {
            tokio::task::yield_now().await;
        }
        let mut reference = state.ws.status.register();

        let producers: Vec<_> = (0..THREADS)
            .map(|t| {
                let state = state.clone();
                std::thread::spawn(move || {
                    for i in 0..PER_THREAD {
                        state.set_status(
                            &format!("t{t}"),
                            Some(PyValue::from(i64::try_from(i).unwrap())),
                        );
                    }
                })
            })
            .collect();
        for p in producers {
            p.join().unwrap();
        }
        let expected = reference.drain();
        assert_eq!(expected.len(), THREADS * PER_THREAD);
        // Per producer, its own frames are in its own order.
        for t in 0..THREADS {
            let mine: Vec<_> = expected
                .iter()
                .filter(|f| f.contains(&format!("\"t{t}\"")))
                .collect();
            for (i, frame) in mine.iter().enumerate() {
                assert_eq!(**frame, format!("{{\"status\":\"t{t}\",\"progress\":{i}}}"));
            }
        }
        // The stored status is the status of the last frame.
        let last = pycompat::pyjson::loads(expected.last().unwrap()).unwrap();
        assert_eq!(
            last.get("status").and_then(PyValue::as_str),
            Some(state.recording_status().as_str())
        );
        // Every connection saw exactly the same sequence.
        for (log, _) in &logs {
            for _ in 0..2000 {
                if log.texts().len() == expected.len() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            assert_eq!(log.texts(), expected);
        }
        shutdown.cancel();
        for task in tasks {
            task.await.unwrap();
        }
    }

    /// A frame that cannot be encoded drops every connection from the hub but
    /// leaves the sockets open, as `ConnectionManager.broadcast` does.
    #[tokio::test]
    async fn unserializable_frame_unregisters_every_connection() {
        let hub = Hub::new("test");
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        let (socket, log, _tx) = FakeSocket::new();
        let task = {
            let (hub, ctx) = (hub.clone(), ctx.clone());
            tokio::spawn(async move { hub.serve(socket, &ctx).await })
        };
        settle().await;
        let lone = PyValue::Str(pycompat::pyjson::PyStr::from_code_points(&[0xd800]).unwrap());
        hub.publish_json(&PyValue::dict([("status", lone)]));
        settle().await;
        assert_eq!(hub.connection_count(), 0);
        assert!(!task.is_finished(), "the socket stays open");
        hub.publish_json(&envelope("A"));
        settle().await;
        assert!(
            log.texts().is_empty(),
            "an unregistered connection receives nothing"
        );
        shutdown.cancel();
        assert_eq!(task.await.unwrap(), CloseReason::Shutdown);
        assert_eq!(log.closes(), [CLOSE_GOING_AWAY]);
    }

    /// Plan §7.10: ping every 20 s, 20 s for the pong; a healthy peer stays.
    #[tokio::test]
    async fn keepalive_pings_every_interval_and_keeps_answering_peers() {
        let hub = Hub::new("test");
        let (ctx, sleeper, shutdown) = manual_ctx(Keepalive::default());
        let (mut socket, log, _tx) = FakeSocket::new();
        socket.auto_pong = true;
        let task = {
            let (hub, ctx) = (hub.clone(), ctx.clone());
            tokio::spawn(async move { hub.serve(socket, &ctx).await })
        };
        settle().await;
        sleeper.advance(Duration::from_secs(19));
        settle().await;
        assert!(log.pings().is_empty(), "no ping before 20 s");
        sleeper.advance(Duration::from_secs(1));
        settle().await;
        assert_eq!(log.pings().len(), 1, "first ping at 20 s");
        // The pong arrived at once; the next ping is 20 s after it.
        for expected in 2..=5 {
            sleeper.advance(Duration::from_secs(20));
            settle().await;
            assert_eq!(log.pings().len(), expected);
        }
        assert_eq!(sleeper.now(), Duration::from_secs(100));
        assert!(!task.is_finished());
        assert_eq!(hub.connection_count(), 1);
        assert!(log.closes().is_empty());
        // Distinct payloads, so a stale pong cannot satisfy a later ping.
        let pings = log.pings();
        assert!(pings.windows(2).all(|w| w[0] != w[1]));
        shutdown.cancel();
        assert_eq!(task.await.unwrap(), CloseReason::Shutdown);
    }

    /// Plan §7.10 test: a silent peer (accepts, never pongs) is reaped at
    /// 40 s on the injected clock (not at 39 s), with close code 1011; one
    /// that does not even read is dropped at the 20 s send bound. Either way
    /// it is out of the hub before the next broadcast and never delays the
    /// healthy peers.
    #[tokio::test]
    async fn silent_peer_is_reaped_within_40_seconds() {
        for stalls_writes in [false, true] {
            let hub = Hub::new("test");
            let (ctx, sleeper, shutdown) = manual_ctx(Keepalive::default());
            let mut healthy = Vec::new();
            let mut tasks = Vec::new();
            for _ in 0..4 {
                let (mut socket, log, tx) = FakeSocket::new();
                socket.auto_pong = true;
                healthy.push((log, tx));
                let (hub, ctx) = (hub.clone(), ctx.clone());
                tasks.push(tokio::spawn(async move { hub.serve(socket, &ctx).await }));
            }
            let (mut silent, silent_log, _silent_tx) = FakeSocket::new();
            // The peer never answers; in the second round it does not even
            // read, so writes to it never complete.
            silent.stall_sends = stalls_writes;
            let silent_task = {
                let (hub, ctx) = (hub.clone(), ctx.clone());
                tokio::spawn(async move { hub.serve(silent, &ctx).await })
            };
            settle().await;
            assert_eq!(hub.connection_count(), 5);

            // A broadcast reaches the healthy peers at once, silent peer or not.
            hub.publish_json(&envelope("A"));
            settle().await;
            for (log, _) in &healthy {
                assert_eq!(
                    log.texts().len(),
                    1,
                    "healthy peers are not delayed (stall={stalls_writes})"
                );
            }

            sleeper.advance(Duration::from_secs(20));
            settle().await;
            if stalls_writes {
                // The broadcast at t=0 could not be written: a single send is
                // bounded by the same 20 s, so this peer is gone already.
                assert!(
                    silent_task.is_finished(),
                    "a stalled write is abandoned after 20 s"
                );
                assert_eq!(silent_task.await.unwrap(), CloseReason::SendFailed);
                sleeper.advance(Duration::from_secs(20));
                settle().await;
            } else {
                assert_eq!(silent_log.pings().len(), 1, "pinged at 20 s");
                sleeper.advance(Duration::from_secs(19));
                settle().await;
                assert!(
                    !silent_task.is_finished(),
                    "still within the pong timeout at 39 s"
                );
                assert_eq!(hub.connection_count(), 5);
                sleeper.advance(Duration::from_secs(1));
                settle().await;
                assert!(silent_task.is_finished(), "reaped at 40 s");
                assert_eq!(silent_task.await.unwrap(), CloseReason::KeepaliveTimeout);
                assert_eq!(
                    silent_log.closes(),
                    [CLOSE_KEEPALIVE_TIMEOUT],
                    "closed with 1011"
                );
            }
            assert_eq!(sleeper.now(), Duration::from_secs(40));
            assert_eq!(
                hub.connection_count(),
                4,
                "removed from the hub before the next broadcast"
            );

            hub.publish_json(&envelope("B"));
            settle().await;
            for (log, _) in &healthy {
                assert_eq!(log.texts().len(), 2);
                assert!(log.closes().is_empty());
            }
            shutdown.cancel();
            for task in tasks {
                assert_eq!(task.await.unwrap(), CloseReason::Shutdown);
            }
        }
    }

    /// §4.6 step 2: every connection gets a normal close frame with code 1001.
    #[tokio::test]
    async fn shutdown_closes_every_connection_with_1001() {
        let hubs = Hubs::new(Keepalive::default());
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        let mut logs = Vec::new();
        let mut tasks = Vec::new();
        for kind in 0..3 {
            let (socket, log, tx) = FakeSocket::new();
            logs.push((log, tx));
            let (hubs, ctx) = (hubs.clone(), ctx.clone());
            tasks.push(tokio::spawn(async move {
                match kind {
                    0 => hubs.status.serve(socket, &ctx).await,
                    1 => hubs.diagnostics.serve(socket, &ctx).await,
                    _ => hubs.video.serve(socket, &ctx).await,
                }
            }));
        }
        settle().await;
        shutdown.cancel();
        for task in tasks {
            assert_eq!(task.await.unwrap(), CloseReason::Shutdown);
        }
        for (log, _) in &logs {
            assert_eq!(log.closes(), [CLOSE_GOING_AWAY]);
        }
        assert_eq!(
            hubs.status.connection_count() + hubs.diagnostics.connection_count(),
            0
        );
        assert_eq!(hubs.video.viewer_count(), 0);
    }

    #[tokio::test]
    async fn peer_close_ends_the_connection_and_client_messages_are_ignored() {
        let hub = Hub::new("test");
        let (ctx, _sleeper, _shutdown) = manual_ctx(Keepalive::default());
        let (socket, log, tx) = FakeSocket::new();
        let task = {
            let (hub, ctx) = (hub.clone(), ctx.clone());
            tokio::spawn(async move { hub.serve(socket, &ctx).await })
        };
        settle().await;
        tx.send(Incoming::Ignored).unwrap(); // "hello"
        tx.send(Incoming::Pong(vec![9, 9])).unwrap(); // unsolicited pong
        hub.publish_json(&envelope("A"));
        settle().await;
        assert_eq!(log.texts().len(), 1);
        assert_eq!(hub.connection_count(), 1);
        tx.send(Incoming::Close).unwrap();
        assert_eq!(task.await.unwrap(), CloseReason::PeerClosed);
        assert_eq!(hub.connection_count(), 0);
    }

    /// The preview mailbox: single slot, filled only when empty; every viewer
    /// gets each frame (DV6).
    #[tokio::test]
    async fn preview_mailbox_is_single_slot_and_fans_out() {
        let mailbox = PreviewMailbox::new();
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        assert!(mailbox.is_empty());
        assert_eq!(mailbox.viewer_count(), 0);
        // No viewer: the first frame stays in the slot, later ones are refused.
        assert!(mailbox.offer(Bytes::from_static(b"f1")));
        assert!(!mailbox.is_empty());
        assert!(!mailbox.offer(Bytes::from_static(b"f2")));

        let mut logs = Vec::new();
        let mut tasks = Vec::new();
        for _ in 0..2 {
            let (socket, log, tx) = FakeSocket::new();
            logs.push((log, tx));
            let (mailbox, ctx) = (mailbox.clone(), ctx.clone());
            tasks.push(tokio::spawn(
                async move { mailbox.serve(socket, &ctx).await },
            ));
            settle().await;
        }
        assert_eq!(mailbox.viewer_count(), 2);
        // The waiting frame went to the first viewer, which emptied the slot.
        assert!(mailbox.is_empty());
        assert_eq!(
            *logs[0].0.sent.lock(),
            [Outgoing::Binary(Bytes::from_static(b"f1"))]
        );
        assert!(logs[1].0.sent.lock().is_empty());

        assert!(mailbox.offer(Bytes::from_static(b"f3")));
        settle().await;
        assert!(mailbox.is_empty());
        assert_eq!(
            logs[0].0.sent.lock().last(),
            Some(&Outgoing::Binary(Bytes::from_static(b"f3")))
        );
        assert_eq!(
            *logs[1].0.sent.lock(),
            [Outgoing::Binary(Bytes::from_static(b"f3"))]
        );

        shutdown.cancel();
        for task in tasks {
            assert_eq!(task.await.unwrap(), CloseReason::Shutdown);
        }
    }

    fn binaries(log: &SocketLog) -> Vec<Bytes> {
        log.sent
            .lock()
            .iter()
            .filter_map(|f| match f {
                Outgoing::Binary(b) => Some(b.clone()),
                _ => None,
            })
            .collect()
    }

    /// DV29: an H.264 viewer starts at a keyframe and asks for one when it
    /// connects; every viewer gets every unit after that, in order.
    #[tokio::test]
    async fn h264_viewers_start_at_a_keyframe_and_get_every_unit() {
        let hub = H264Hub::new();
        let (ctx, _sleeper, shutdown) = manual_ctx(Keepalive::default());
        assert!(!hub.available());
        assert!(!hub.take_idr_request());
        let mut logs = Vec::new();
        let mut tasks = Vec::new();
        let connect = |logs: &mut Vec<_>, tasks: &mut Vec<_>| {
            let (socket, log, tx) = FakeSocket::new();
            logs.push((log, tx));
            let (hub, ctx) = (hub.clone(), ctx.clone());
            tasks.push(tokio::spawn(async move { hub.serve(socket, &ctx).await }));
        };
        connect(&mut logs, &mut tasks);
        settle().await;
        assert_eq!(hub.viewer_count(), 1);
        assert!(hub.take_idr_request(), "connecting asks for an IDR");
        assert!(!hub.take_idr_request(), "once");

        hub.publish(Bytes::from_static(b"p0"), false);
        hub.publish(Bytes::from_static(b"k1"), true);
        hub.publish(Bytes::from_static(b"p2"), false);
        settle().await;
        assert_eq!(binaries(&logs[0].0), [&b"k1"[..], b"p2"]);

        connect(&mut logs, &mut tasks);
        settle().await;
        assert!(hub.take_idr_request());
        hub.publish(Bytes::from_static(b"p3"), false);
        hub.publish(Bytes::from_static(b"k4"), true);
        settle().await;
        assert_eq!(binaries(&logs[0].0), [&b"k1"[..], b"p2", b"p3", b"k4"]);
        assert_eq!(binaries(&logs[1].0), [&b"k4"[..]]);

        // A viewer that leaves is unregistered.
        logs[1].1.send(Incoming::Close).unwrap();
        assert_eq!(tasks.pop().unwrap().await.unwrap(), CloseReason::PeerClosed);
        assert_eq!(hub.viewer_count(), 1);
        shutdown.cancel();
        assert_eq!(tasks.pop().unwrap().await.unwrap(), CloseReason::Shutdown);
        assert_eq!(hub.viewer_count(), 0);
    }

    /// DV29: a viewer that cannot keep up is never waited for; once its
    /// queue is full it skips to the next keyframe and an IDR is requested,
    /// while a healthy viewer keeps getting every unit.
    #[tokio::test]
    async fn slow_h264_viewer_skips_to_the_next_keyframe() {
        let hub = H264Hub::new();
        let (ctx, sleeper, shutdown) = manual_ctx(Keepalive::default());
        let (mut slow, slow_log, _slow_tx) = FakeSocket::new();
        slow.stall_sends = true;
        let (fast, fast_log, _fast_tx) = FakeSocket::new();
        let mut tasks = Vec::new();
        for socket in [slow, fast] {
            let (hub, ctx) = (hub.clone(), ctx.clone());
            tasks.push(tokio::spawn(async move { hub.serve(socket, &ctx).await }));
            settle().await;
        }
        assert!(hub.take_idr_request());
        hub.publish(Bytes::from_static(b"k"), true);
        settle().await;
        // The slow viewer holds one unit in its stalled send; fill its queue.
        for _ in 0..H264_QUEUE_LEN {
            hub.publish(Bytes::from_static(b"p"), false);
            settle().await;
        }
        assert!(!hub.take_idr_request(), "the queue is just full");
        hub.publish(Bytes::from_static(b"p-over"), false);
        assert!(hub.take_idr_request(), "overflow asks for an IDR");
        settle().await;
        assert_eq!(binaries(&fast_log).len(), H264_QUEUE_LEN + 2);
        assert!(binaries(&slow_log).is_empty(), "its send never completes");
        // Further P-frames are not even queued for the slow viewer, so it
        // cannot overflow again before the keyframe.
        hub.publish(Bytes::from_static(b"p-skip"), false);
        assert!(!hub.take_idr_request());
        assert_eq!(hub.viewer_count(), 2);
        shutdown.cancel();
        // The stalled send ends at its bound (the keepalive timeout).
        sleeper.advance(Duration::from_secs(21));
        for task in tasks {
            task.await.unwrap();
        }
    }

    #[tokio::test]
    async fn manual_sleeper_fires_in_deadline_order() {
        let sleeper = ManualSleeper::new();
        let order = Arc::new(Mutex::new(Vec::new()));
        for secs in [30_u64, 10, 20] {
            let sleep = sleeper.sleep(Duration::from_secs(secs));
            let order = Arc::clone(&order);
            tokio::spawn(async move {
                sleep.await;
                order.lock().push(secs);
            });
        }
        settle().await;
        assert_eq!(sleeper.pending(), 3);
        sleeper.advance(Duration::from_secs(9));
        settle().await;
        assert!(order.lock().is_empty());
        sleeper.advance(Duration::from_secs(11));
        settle().await;
        assert_eq!(*order.lock(), [10, 20]);
        sleeper.advance(Duration::from_secs(60));
        settle().await;
        assert_eq!(*order.lock(), [10, 20, 30]);
        assert_eq!(sleeper.pending(), 0);
    }
}
