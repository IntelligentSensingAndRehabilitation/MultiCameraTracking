//! Opening the database file, the crate's error type, and the dedicated
//! database thread (plan §6.3, §4.3 rule 1).
//!
//! # Opening
//!
//! [`open_connection`] does what Python's `get_db()` does on every request:
//! open (or create) the file, `create_all`, then the two column migrations.
//! In addition it sets the 5000 ms busy timeout and turns foreign-key
//! enforcement off, because the bundled SQLite is compiled with enforcement
//! on by default while Python's is not. It **never** changes the journal
//! mode: a rollback-journal file stays one, and a file someone switched to
//! WAL stays WAL.
//!
//! The parent directory is not created. Like Python, opening
//! `data/recordings.db` without `data/` fails with `unable to open database
//! file`.
//!
//! # The database thread
//!
//! [`RecDb`] owns one connection on one thread named `recdb`. Callers hand
//! it closures; they run strictly in submission order. This keeps SQLite
//! (which may wait up to the busy timeout for the Python bridge's write
//! lock) off the async runtime, and it gives the ordering the server needs:
//! a trial's recordings are committed before a later job, such as the read
//! behind `GET /prior_recordings`, runs.
//!
//! * [`RecDb::call`] blocks the calling thread until the job is done. Call it
//!   from a blocking context (`tokio::task::spawn_blocking`).
//! * [`RecDb::submit`] returns at once with a [`Pending`] handle.
//! * [`RecDb::submit_then`] runs a completion callback on the database
//!   thread, for bridging into an async channel without parking a thread.
//!
//! The typed methods (`add_recording`, `get_recordings`, ...) are blocking
//! wrappers over [`crate::crud`].
//!
//! # Fairness to the other process
//!
//! The Python bridge writes the same file. So that a run of writes here
//! cannot starve it, every write transaction is a [`WriteTurn`]: after a
//! write, the thread leaves the write lock alone for as long as it held it.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::NaiveDate;
use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use parking_lot::Mutex;
use pycompat::pyjson::DumpError;
use rusqlite::{Connection, OpenFlags};

use crate::crud;
use crate::encodings::DecodeError;
use crate::migrations;
use crate::models::{
    NewPhoto, NewRecording, ParticipantByFinOut, ParticipantOut, RecordingMetadata, SessionRow,
    ValidationError,
};
use crate::schema;

/// SQLite's busy timeout for the recording database (plan §6.3). It equals
/// the default `timeout=5.0` of Python's `sqlite3.connect`, which the
/// SQLAlchemy engine on the other side of the file uses.
pub const BUSY_TIMEOUT: Duration = Duration::from_millis(5000);

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A failure reported by SQLite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SqliteError {
    /// SQLite's extended result code, when the failure came from SQLite.
    pub extended_code: Option<i32>,
    /// The message in the wording of Python's `sqlite3` module
    /// (`sqlite3_errmsg`), e.g. `database is locked` or
    /// `UNIQUE constraint failed: participant_fin.participant_id`.
    pub message: String,
}

impl SqliteError {
    /// SQLite's primary result code (`SQLITE_BUSY`, ...).
    #[must_use]
    pub fn primary_code(&self) -> Option<i32> {
        self.extended_code.map(|code| code & 0xff)
    }

    /// The `sqlite3` exception class Python raises for this result code
    /// (CPython 3.10 `_pysqlite_seterror`); SQLAlchemy re-raises it under the
    /// same class name.
    #[must_use]
    pub fn python_exception(&self) -> &'static str {
        match self.primary_code() {
            Some(2 | 12) => "InternalError",
            Some(7) => "MemoryError",
            Some(1 | 3 | 4 | 5 | 6 | 8 | 9 | 10 | 13 | 14 | 15 | 16 | 17) => "OperationalError",
            Some(18) => "DataError",
            Some(19 | 20) => "IntegrityError",
            Some(21) => "ProgrammingError",
            _ => "DatabaseError",
        }
    }
}

/// `sqlite3_errstr` for a primary result code.
fn sqlite_errstr(primary: i32) -> &'static str {
    match primary {
        0 => "not an error",
        1 => "SQL logic error",
        3 => "access permission denied",
        4 => "query aborted",
        5 => "database is locked",
        6 => "database table is locked",
        7 => "out of memory",
        8 => "attempt to write a readonly database",
        9 => "interrupted",
        10 => "disk I/O error",
        11 => "database disk image is malformed",
        12 => "unknown operation",
        13 => "database or disk is full",
        14 => "unable to open database file",
        15 => "locking protocol",
        17 => "database schema has changed",
        18 => "string or blob too big",
        19 => "constraint failed",
        20 => "datatype mismatch",
        21 => "bad parameter or other API misuse",
        22 => "large file support is disabled",
        23 => "authorization denied",
        25 => "column index out of range",
        26 => "file is not a database",
        27 => "notification message",
        28 => "warning message",
        _ => "unknown error",
    }
}

/// Everything that can go wrong in this crate.
///
/// Where the Python code raises an exception in the same situation,
/// [`RecDbError::python_exception`] names its class and `Display` gives its
/// `str()`, so the HTTP layer can map errors the way `fastapi.py` does
/// (`ValueError` → 404, `FileExistsError` → 409, the rest → 500 or a
/// `trial_failed` envelope).
#[derive(Debug)]
pub enum RecDbError {
    /// SQLite reported a failure (`sqlite3.OperationalError`,
    /// `IntegrityError`, ...).
    Sqlite(SqliteError),
    /// A stored value could not be decoded.
    Decode {
        /// Table of the offending row.
        table: &'static str,
        /// Column of the offending value.
        column: &'static str,
        /// The row's `id`.
        row_id: i64,
        /// What was wrong with it.
        source: DecodeError,
    },
    /// A row does not satisfy its output model (pydantic `ValidationError`).
    Validation(ValidationError),
    /// A value could not be serialized to JSON.
    Json(DumpError),
    /// No such recording (`ValueError`; HTTP 404).
    NotFound(String),
    /// A rename target was refused (`ValueError`; HTTP 404, as in Python).
    InvalidFilename(String),
    /// The rename target exists in the database or on disk
    /// (`FileExistsError`; HTTP 409).
    AlreadyExists(String),
    /// Any other `ValueError` the Python code raises.
    Value(String),
    /// A filesystem operation failed (`OSError`).
    Io {
        /// What was being done.
        context: String,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The database thread has stopped; the job was not run or its result
    /// was lost.
    Closed,
    /// A job panicked on the database thread. The thread keeps running.
    Panicked(String),
    /// A bug in this crate or an unexpected driver error.
    Internal(String),
}

impl RecDbError {
    pub(crate) fn decode(
        table: &'static str,
        column: &'static str,
        row_id: i64,
        source: DecodeError,
    ) -> Self {
        RecDbError::Decode {
            table,
            column,
            row_id,
            source,
        }
    }

    /// The class name of the exception the Python code raises in the same
    /// situation, or `None` for failures that have no Python counterpart.
    #[must_use]
    pub fn python_exception(&self) -> Option<&'static str> {
        match self {
            RecDbError::Sqlite(error) => Some(error.python_exception()),
            RecDbError::Decode { source, .. } => Some(source.python_exception()),
            RecDbError::Validation(_) => Some("ValidationError"),
            RecDbError::Json(error) => error.python_exception(),
            RecDbError::NotFound(_) | RecDbError::InvalidFilename(_) | RecDbError::Value(_) => {
                Some("ValueError")
            }
            RecDbError::AlreadyExists(_) => Some("FileExistsError"),
            RecDbError::Io { .. } => Some("OSError"),
            RecDbError::Closed | RecDbError::Panicked(_) | RecDbError::Internal(_) => None,
        }
    }

    /// The SQLite failure, if this is one.
    #[must_use]
    pub fn as_sqlite(&self) -> Option<&SqliteError> {
        match self {
            RecDbError::Sqlite(error) => Some(error),
            _ => None,
        }
    }
}

impl fmt::Display for RecDbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecDbError::Sqlite(error) => f.write_str(&error.message),
            RecDbError::Decode {
                table,
                column,
                row_id,
                source,
            } => write!(f, "{table}.{column} of row {row_id}: {source}"),
            RecDbError::Validation(error) => error.fmt(f),
            RecDbError::Json(error) => error.fmt(f),
            RecDbError::NotFound(message)
            | RecDbError::InvalidFilename(message)
            | RecDbError::AlreadyExists(message)
            | RecDbError::Value(message) => f.write_str(message),
            RecDbError::Io { context, source } => write!(f, "{context}: {source}"),
            RecDbError::Closed => f.write_str("the recording database thread has stopped"),
            RecDbError::Panicked(message) => {
                write!(f, "a recording database job panicked: {message}")
            }
            RecDbError::Internal(message) => write!(f, "recdb internal error: {message}"),
        }
    }
}

impl std::error::Error for RecDbError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RecDbError::Decode { source, .. } => Some(source),
            RecDbError::Validation(error) => Some(error),
            RecDbError::Json(error) => Some(error),
            RecDbError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<rusqlite::Error> for RecDbError {
    fn from(error: rusqlite::Error) -> Self {
        match error {
            rusqlite::Error::SqliteFailure(failure, message) => RecDbError::Sqlite(SqliteError {
                extended_code: Some(failure.extended_code),
                message: message
                    .unwrap_or_else(|| sqlite_errstr(failure.extended_code & 0xff).to_owned()),
            }),
            other => RecDbError::Internal(other.to_string()),
        }
    }
}

impl From<DumpError> for RecDbError {
    fn from(error: DumpError) -> Self {
        RecDbError::Json(error)
    }
}

impl From<ValidationError> for RecDbError {
    fn from(error: ValidationError) -> Self {
        RecDbError::Validation(error)
    }
}

// ---------------------------------------------------------------------------
// Opening
// ---------------------------------------------------------------------------

/// Where the database lives and how it is opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecDbConfig {
    /// The database file. Python uses `data/recordings.db` relative to the
    /// working directory.
    pub path: PathBuf,
    /// SQLite busy timeout; [`BUSY_TIMEOUT`] in production.
    pub busy_timeout: Duration,
    /// Directory against which the relative recording paths stored in the
    /// database are resolved when a recording is renamed on disk. Empty
    /// means the process working directory, as in Python.
    pub fs_root: PathBuf,
}

impl RecDbConfig {
    /// The production settings for the file at `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        RecDbConfig {
            path: path.into(),
            busy_timeout: BUSY_TIMEOUT,
            fs_root: PathBuf::new(),
        }
    }

    /// Sets [`RecDbConfig::fs_root`].
    #[must_use]
    pub fn with_fs_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.fs_root = root.into();
        self
    }

    /// Sets [`RecDbConfig::busy_timeout`].
    #[must_use]
    pub fn with_busy_timeout(mut self, timeout: Duration) -> Self {
        self.busy_timeout = timeout;
        self
    }
}

/// Opens a connection the way both implementations must see the file:
/// read-write, created if absent, with the busy timeout set and foreign-key
/// enforcement off. No schema work is done and the journal mode is not
/// touched.
///
/// # Errors
///
/// `unable to open database file` (`OperationalError`) when the file cannot
/// be opened or created, or any other SQLite failure.
pub fn open_raw(path: &Path, busy_timeout: Duration) -> Result<Connection, RecDbError> {
    // As `sqlite3.connect(path)`: no URI interpretation of the path.
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags).map_err(|error| match error {
        // rusqlite appends the path to the message; Python reports the bare text.
        rusqlite::Error::SqliteFailure(failure, _) => RecDbError::Sqlite(SqliteError {
            extended_code: Some(failure.extended_code),
            message: sqlite_errstr(failure.extended_code & 0xff).to_owned(),
        }),
        other => RecDbError::from(other),
    })?;
    conn.busy_timeout(busy_timeout)?;
    // The bundled SQLite is built with SQLITE_DEFAULT_FOREIGN_KEYS=1; Python's
    // library, and therefore every existing database, runs without enforcement.
    conn.pragma_update(None, "foreign_keys", false)?;
    Ok(conn)
}

/// Python's `get_db()`: [`open_raw`], then `create_all`, then
/// `_ensure_session_fin_column` and `_ensure_recording_metadata_columns`.
///
/// # Errors
///
/// Any failure of the steps above. A failed migration is rolled back.
pub fn open_connection(config: &RecDbConfig) -> Result<Connection, RecDbError> {
    let mut conn = open_raw(&config.path, config.busy_timeout)?;
    schema::create_all(&mut conn)?;
    migrations::ensure_session_fin_column(&mut conn)?;
    migrations::ensure_recording_metadata_columns(&mut conn)?;
    Ok(conn)
}

// ---------------------------------------------------------------------------
// Sharing the write lock with the other process
// ---------------------------------------------------------------------------

/// The longest pause [`WriteTurn`] imposes. SQLite's busy handler retries at
/// most every 100 ms, so a lock left free for longer than that is certain to
/// be seen by a waiting connection; a longer pause buys nothing.
pub const MAX_WRITE_PAUSE: Duration = Duration::from_millis(110);

thread_local! {
    /// When this thread may take the write lock again.
    static NEXT_WRITE_NOT_BEFORE: std::cell::Cell<Option<Instant>> =
        const { std::cell::Cell::new(None) };
}

/// One turn at the database's write lock, taken by every write transaction
/// of [`crate::crud`].
///
/// SQLite's file lock is not fair. A connection that waits for it does not
/// queue: its busy handler sleeps (1, 2, 5, ... up to 100 ms) and tries
/// again, and it gets the lock only if a try happens to fall where nobody
/// holds it. A writer that commits and at once begins the next transaction
/// therefore holds the lock almost all the time and can keep the other
/// process (the Python DataJoint bridge, with `sqlite3`'s 5 s timeout) out
/// until that process fails with `database is locked`. Measured on the
/// acquisition host: with 21 ms transactions 3 ms apart, single inserts of
/// a concurrent Python writer took up to 6.7 s.
///
/// The rule here: **after a write transaction, this thread stays off the
/// write lock for as long as it held it** (at most [`MAX_WRITE_PAUSE`]). A
/// run of back-to-back writes thus holds the lock at most half of the time,
/// so every retry of a waiting connection succeeds with probability one
/// half or better, instead of a few percent. Writes that are further apart
/// than they are long, which is every write the server makes in normal
/// operation, are not delayed at all, and reads never are.
///
/// The pause is taken before the *next* write begins, not after the commit,
/// so the caller of a write gets its result immediately.
#[derive(Debug)]
pub struct WriteTurn {
    acquired: Option<Instant>,
}

impl WriteTurn {
    /// Waits until this thread may write again. Call it before `BEGIN
    /// IMMEDIATE`, and [`WriteTurn::lock_acquired`] right after; keep the
    /// value alive until the transaction has ended.
    #[must_use]
    pub fn wait() -> WriteTurn {
        if let Some(not_before) = NEXT_WRITE_NOT_BEFORE.with(std::cell::Cell::take) {
            let pause = not_before.saturating_duration_since(Instant::now());
            if !pause.is_zero() {
                thread::sleep(pause);
            }
        }
        WriteTurn { acquired: None }
    }

    /// The write lock is now held (the transaction has begun).
    pub fn lock_acquired(&mut self) {
        self.acquired = Some(Instant::now());
    }
}

impl Drop for WriteTurn {
    fn drop(&mut self) {
        // Committed, rolled back or failed: the lock is free again.
        if let Some(acquired) = self.acquired {
            let released = Instant::now();
            let held = released.duration_since(acquired);
            NEXT_WRITE_NOT_BEFORE.with(|next| next.set(Some(released + held.min(MAX_WRITE_PAUSE))));
        }
    }
}

/// `BEGIN IMMEDIATE` as one [`WriteTurn`]: waits for this thread's turn,
/// then for the lock (busy timeout). Declare the returned turn before
/// anything that borrows the transaction so that it is dropped last.
pub(crate) fn begin_write(
    conn: &mut Connection,
) -> Result<(WriteTurn, rusqlite::Transaction<'_>), RecDbError> {
    let mut turn = WriteTurn::wait();
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    turn.lock_acquired();
    Ok((turn, tx))
}

// ---------------------------------------------------------------------------
// The database thread
// ---------------------------------------------------------------------------

type Job = Box<dyn FnOnce(&mut Connection) + Send + 'static>;

struct Inner {
    /// `None` only while dropping.
    jobs: Option<Sender<Job>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    config: RecDbConfig,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // Closing the channel lets the thread finish the queued jobs and exit.
        self.jobs = None;
        if let Some(handle) = self.thread.lock().take() {
            // The last handle can be dropped by a completion callback running
            // on the database thread itself; joining there would deadlock.
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

/// The result of a job submitted with [`RecDb::submit`].
#[derive(Debug)]
pub struct Pending<T> {
    result: Receiver<Result<T, RecDbError>>,
}

impl<T> Pending<T> {
    /// Blocks until the job has run.
    ///
    /// # Errors
    ///
    /// The job's own error, or [`RecDbError::Closed`] if the database thread
    /// stopped before running it.
    pub fn wait(self) -> Result<T, RecDbError> {
        self.result.recv().unwrap_or(Err(RecDbError::Closed))
    }

    /// Blocks for at most `timeout`. Returns `Err(self)` if the job has not
    /// finished by then, so the caller can keep waiting.
    ///
    /// # Errors
    ///
    /// `Err(self)` on timeout; the inner result is as for [`Pending::wait`].
    pub fn wait_timeout(self, timeout: Duration) -> Result<Result<T, RecDbError>, Self> {
        match self.result.recv_timeout(timeout) {
            Ok(result) => Ok(result),
            Err(RecvTimeoutError::Disconnected) => Ok(Err(RecDbError::Closed)),
            Err(RecvTimeoutError::Timeout) => Err(self),
        }
    }
}

/// Handle to the recording database. Cheap to clone; all clones share one
/// connection on one thread. The thread stops, after finishing the queued
/// jobs, when the last handle is dropped.
#[derive(Clone)]
pub struct RecDb {
    inner: Arc<Inner>,
}

impl fmt::Debug for RecDb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecDb").field("config", &self.inner.config).finish()
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_owned())
}

impl RecDb {
    /// Opens `path` with the production settings ([`RecDbConfig::new`]).
    ///
    /// # Errors
    ///
    /// As for [`RecDb::open_with`].
    pub fn open(path: impl Into<PathBuf>) -> Result<RecDb, RecDbError> {
        RecDb::open_with(RecDbConfig::new(path))
    }

    /// Starts the database thread and opens the file on it
    /// ([`open_connection`]): the file is created if absent, missing tables
    /// are created and the column migrations run before this returns.
    ///
    /// # Errors
    ///
    /// Any failure to open or migrate the file; no thread is left running.
    pub fn open_with(config: RecDbConfig) -> Result<RecDb, RecDbError> {
        let (jobs, queue) = unbounded::<Job>();
        let (opened_tx, opened_rx) = bounded::<Result<(), RecDbError>>(1);
        let thread_config = config.clone();
        let handle = thread::Builder::new()
            .name("recdb".to_owned())
            .spawn(move || {
                let mut conn = match open_connection(&thread_config) {
                    Ok(conn) => {
                        let _ = opened_tx.send(Ok(()));
                        conn
                    }
                    Err(error) => {
                        let _ = opened_tx.send(Err(error));
                        return;
                    }
                };
                for job in queue {
                    job(&mut conn);
                    // A job that failed or panicked inside a transaction must
                    // not leave it open for the next one.
                    if !conn.is_autocommit() {
                        tracing::warn!("recdb: rolling back a transaction left open by a job");
                        let _ = conn.execute_batch("ROLLBACK");
                    }
                }
            })
            .map_err(|source| RecDbError::Io {
                context: "spawning the recdb thread".to_owned(),
                source,
            })?;
        match opened_rx.recv() {
            Ok(Ok(())) => Ok(RecDb {
                inner: Arc::new(Inner {
                    jobs: Some(jobs),
                    thread: Mutex::new(Some(handle)),
                    config,
                }),
            }),
            Ok(Err(error)) => {
                let _ = handle.join();
                Err(error)
            }
            Err(_) => {
                let _ = handle.join();
                Err(RecDbError::Closed)
            }
        }
    }

    /// The configuration this database was opened with.
    #[must_use]
    pub fn config(&self) -> &RecDbConfig {
        &self.inner.config
    }

    /// The canonical path of the database file, for the start-up log line
    /// both processes print (plan §5.3).
    ///
    /// # Errors
    ///
    /// The I/O error of `realpath`.
    pub fn realpath(&self) -> std::io::Result<PathBuf> {
        std::fs::canonicalize(&self.inner.config.path)
    }

    /// Queues `job` and calls `then` with its result on the database thread.
    /// If the thread has stopped, `then` is called at once on this thread
    /// with [`RecDbError::Closed`].
    ///
    /// `then` must be quick and must not block: it delays every later job.
    pub fn submit_then<T, F, C>(&self, job: F, then: C)
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T, RecDbError> + Send + 'static,
        C: FnOnce(Result<T, RecDbError>) + Send + 'static,
    {
        // The callback travels in a shared slot so that it can still be
        // called if the queue turns out to be closed.
        let slot = Arc::new(Mutex::new(Some(then)));
        let job_slot = Arc::clone(&slot);
        let boxed: Job = Box::new(move |conn| {
            let result = catch_unwind(AssertUnwindSafe(|| job(conn)))
                .unwrap_or_else(|payload| Err(RecDbError::Panicked(panic_message(&*payload))));
            if let Some(then) = job_slot.lock().take() {
                then(result);
            }
        });
        let sent = self
            .inner
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(boxed).is_ok());
        if !sent {
            if let Some(then) = slot.lock().take() {
                then(Err(RecDbError::Closed));
            }
        }
    }

    /// Queues `job` and returns a handle to its result.
    pub fn submit<T, F>(&self, job: F) -> Pending<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T, RecDbError> + Send + 'static,
    {
        let (tx, rx) = bounded(1);
        self.submit_then(job, move |result| {
            let _ = tx.send(result);
        });
        Pending { result: rx }
    }

    /// Runs `job` on the database thread and waits for it. Blocks the calling
    /// thread, possibly for the busy timeout.
    ///
    /// # Errors
    ///
    /// The job's error, [`RecDbError::Panicked`] if it panicked, or
    /// [`RecDbError::Closed`].
    pub fn call<T, F>(&self, job: F) -> Result<T, RecDbError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T, RecDbError> + Send + 'static,
    {
        self.submit(job).wait()
    }

    /// [`crud::add_recording`].
    ///
    /// # Errors
    ///
    /// See [`crud::add_recording`].
    pub fn add_recording(&self, recording: NewRecording) -> Result<i64, RecDbError> {
        self.call(move |conn| crud::add_recording(conn, &recording))
    }

    /// [`crud::add_photo`].
    ///
    /// # Errors
    ///
    /// See [`crud::add_photo`].
    pub fn add_photo(&self, photo: NewPhoto) -> Result<i64, RecDbError> {
        self.call(move |conn| crud::add_photo(conn, &photo))
    }

    /// [`crud::store_fin`].
    ///
    /// # Errors
    ///
    /// See [`crud::store_fin`].
    pub fn store_fin(
        &self,
        participant_name: &str,
        session_date: NaiveDate,
        session_path: &str,
        fin: &str,
    ) -> Result<SessionRow, RecDbError> {
        let (name, path, fin) = (participant_name.to_owned(), session_path.to_owned(), fin.to_owned());
        self.call(move |conn| crud::store_fin(conn, &name, session_date, &path, &fin))
    }

    /// [`crud::get_fin`].
    ///
    /// # Errors
    ///
    /// See [`crud::get_fin`].
    pub fn get_fin(
        &self,
        participant_name: &str,
        session_date: NaiveDate,
    ) -> Result<Option<String>, RecDbError> {
        let name = participant_name.to_owned();
        self.call(move |conn| crud::get_fin(conn, &name, session_date))
    }

    /// [`crud::get_participant_by_fin`].
    ///
    /// # Errors
    ///
    /// See [`crud::get_participant_by_fin`].
    pub fn get_participant_by_fin(
        &self,
        fin: &str,
    ) -> Result<Option<ParticipantByFinOut>, RecDbError> {
        let fin = fin.to_owned();
        self.call(move |conn| crud::get_participant_by_fin(conn, &fin))
    }

    /// [`crud::get_recordings`].
    ///
    /// # Errors
    ///
    /// See [`crud::get_recordings`].
    pub fn get_recordings(
        &self,
        participant_name: Option<&str>,
        filter_by_session_date: Option<NaiveDate>,
    ) -> Result<Vec<ParticipantOut>, RecDbError> {
        let name = participant_name.map(str::to_owned);
        self.call(move |conn| crud::get_recordings(conn, name.as_deref(), filter_by_session_date))
    }

    /// [`crud::modify_recording_entry`].
    ///
    /// # Errors
    ///
    /// See [`crud::modify_recording_entry`].
    pub fn modify_recording_entry(
        &self,
        participant_name: &str,
        filename: &str,
        metadata: RecordingMetadata,
        should_process: bool,
    ) -> Result<(), RecDbError> {
        let (name, filename) = (participant_name.to_owned(), filename.to_owned());
        self.call(move |conn| {
            crud::modify_recording_entry(conn, &name, &filename, &metadata, should_process)
        })
    }

    /// [`crud::rename_recording_entry`], with paths resolved against
    /// [`RecDbConfig::fs_root`].
    ///
    /// # Errors
    ///
    /// See [`crud::rename_recording_entry`].
    pub fn rename_recording_entry(
        &self,
        participant_name: &str,
        old_filename: &str,
        new_filename: &str,
    ) -> Result<(), RecDbError> {
        let (name, old, new) = (
            participant_name.to_owned(),
            old_filename.to_owned(),
            new_filename.to_owned(),
        );
        let root = self.inner.config.fs_root.clone();
        self.call(move |conn| crud::rename_recording_entry(conn, &root, &name, &old, &new))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exception_classes_follow_pysqlite() {
        let class = |code| {
            SqliteError {
                extended_code: Some(code),
                message: String::new(),
            }
            .python_exception()
        };
        assert_eq!(class(5), "OperationalError"); // SQLITE_BUSY
        assert_eq!(class(8), "OperationalError"); // SQLITE_READONLY
        assert_eq!(class(2067), "IntegrityError"); // SQLITE_CONSTRAINT_UNIQUE
        assert_eq!(class(11), "DatabaseError"); // SQLITE_CORRUPT
        assert_eq!(class(26), "DatabaseError"); // SQLITE_NOTADB
        assert_eq!(class(21), "ProgrammingError"); // SQLITE_MISUSE
    }
}
